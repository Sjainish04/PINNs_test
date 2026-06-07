"""Train v0 U-Net on the 59-design viable dataset.

Setup:
  - 40 train / 6 val / 6 test-IID / 7 test-OOD (Type A)
  - Loss: masked field MSE on (u, v, p), equally weighted
  - Optimizer: Adam, lr=1e-3
  - LR schedule: cosine annealing over 100 epochs
  - Save best checkpoint by val loss
  - Final eval on Test-IID and Test-OOD with ΔP MAE + pass/fail accuracy

Run from `experimentation/v0/`:
    PYTHONPATH=src uv run python scripts/06_train_unet.py

Expected runtime: ~30 min CPU / ~5 min GPU.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from optibatt_v0 import losses, metrics, normalize
from optibatt_v0.data import (
    HFlipAugmented, OptiBattDataset, build_splits, compute_sample_weights,
)
from optibatt_v0.model import UNet, count_parameters

# ── Hyperparameters ────────────────────────────────────────────────
NUM_EPOCHS = 100
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
BASE_CHANNELS = 16     # 2.07M params; sized for 40 train samples
LAMBDA_DP = 1.0           # v6: reverted from v5's 5.0 — too aggressive broke U-Net
PRESSURE_WEIGHT = 3.0
EARLY_STOP_PATIENCE = 15
USE_SAMPLE_WEIGHTS = True  # inverse-frequency by ΔP bin (kept from v5)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Output paths (overridden by --suffix)
V0 = Path(__file__).resolve().parents[1]


def make_loaders(seed: int = 0):
    splits = build_splits(seed=seed, viable_only=True)
    print(f"  train={len(splits['train'])}, val={len(splits['val'])}, "
          f"test_iid={len(splits['test_iid'])}, test_ood={len(splits['test_ood'])}, "
          f"test_ref={len(splits['test_ref'])}")
    # Sample weights: inverse-frequency by ΔP bin, computed over TRAIN only.
    weights = compute_sample_weights(splits["train"]) if USE_SAMPLE_WEIGHTS else {}
    if weights:
        wlist = list(weights.values())
        print(f"  sample weights: min={min(wlist):.2f}  max={max(wlist):.2f}  mean={sum(wlist)/len(wlist):.2f}")
    # Train uses horizontal-flip augmentation. Val/test do NOT.
    train_base = OptiBattDataset(splits["train"], sample_weights=weights)
    train_ds = HFlipAugmented(train_base, flip_prob=0.5, seed=seed)
    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=_collate),
        DataLoader(OptiBattDataset(splits["val"]), batch_size=BATCH_SIZE, shuffle=False,
                   collate_fn=_collate),
        DataLoader(OptiBattDataset(splits["test_iid"]), batch_size=1, shuffle=False,
                   collate_fn=_collate),
        DataLoader(OptiBattDataset(splits["test_ood"]), batch_size=1, shuffle=False,
                   collate_fn=_collate),
    )


def _collate(batch: list[dict]) -> dict:
    """Custom collate: stack tensor fields, keep design_id/family as lists."""
    out: dict = {}
    keys = batch[0].keys()
    for k in keys:
        if k in ("design_id", "family"):
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out


def _step_loss(model, batch, device, use_weights: bool = True):
    x = batch["input"].to(device)
    y = batch["target"].to(device)
    mask = batch["fluid_mask"].to(device)
    inlet_m = batch["solver_inlet_mask"].to(device)
    outlet_m = batch["solver_outlet_mask"].to(device)
    true_dp = batch["delta_p_bar"].to(device)
    sw = batch.get("sample_weight")
    sw = sw.to(device) if (sw is not None and use_weights) else None
    pred = model(x)
    loss, parts = losses.combined_unet_loss(
        pred, y, mask, inlet_m, outlet_m, true_dp,
        lambda_dp=LAMBDA_DP,
        channel_weights=torch.tensor([1.0, 1.0, PRESSURE_WEIGHT]),
        sample_weights=sw,
    )
    return loss, parts, x.size(0)


def train_one_epoch(model, loader, optimizer, device) -> dict:
    model.train()
    total = {"total": 0.0, "field": 0.0, "dp": 0.0, "n": 0}
    for batch in loader:
        optimizer.zero_grad()
        loss, parts, bs = _step_loss(model, batch, device, use_weights=True)
        loss.backward()
        optimizer.step()
        total["total"] += loss.item() * bs
        total["field"] += parts["field"] * bs
        total["dp"]    += parts["dp"] * bs
        total["n"]     += bs
    n = total["n"]
    return {"total": total["total"]/n, "field": total["field"]/n, "dp": total["dp"]/n}


def eval_loss(model, loader, device) -> dict:
    """Val/test eval uses UNWEIGHTED loss so we measure raw quality, not weighted."""
    model.eval()
    total = {"total": 0.0, "field": 0.0, "dp": 0.0, "n": 0}
    with torch.no_grad():
        for batch in loader:
            loss, parts, bs = _step_loss(model, batch, device, use_weights=False)
            total["total"] += loss.item() * bs
            total["field"] += parts["field"] * bs
            total["dp"]    += parts["dp"] * bs
            total["n"]     += bs
    n = total["n"]
    return {"total": total["total"]/n, "field": total["field"]/n, "dp": total["dp"]/n}


def detailed_eval(model, loader, device, label: str) -> dict:
    """Run model on each design, compute per-sample ΔP MAE + field RMSE."""
    model.eval()
    rows = []
    rmse_per_channel = torch.zeros(3, device=device)
    n_active_total = 0.0

    with torch.no_grad():
        for batch in loader:
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            mask = batch["fluid_mask"].to(device)

            pred = model(x)
            pred_phys = metrics.denormalize_prediction(pred)
            target_phys = metrics.denormalize_prediction(y)

            # Per-channel RMSE accumulator (mass over batch)
            mask_4d = (mask.unsqueeze(1) > 0.5).float().expand_as(pred_phys)
            sq_err = (pred_phys - target_phys) ** 2 * mask_4d
            rmse_per_channel += sq_err.sum(dim=(0, 2, 3))
            n_active_total += mask_4d[:, 0:1].sum().item()

            # Per-sample ΔP computation (using solver-detected inlet/outlet from the design)
            for i in range(x.size(0)):
                u_pred = pred_phys[i, 0]
                v_pred = pred_phys[i, 1]
                p_pred = pred_phys[i, 2]
                inlet  = batch["solver_inlet_mask"][i].to(device)
                outlet = batch["solver_outlet_mask"][i].to(device)
                dp_pred = metrics.compute_edge_only_dp_bar(p_pred, u_pred, v_pred, inlet, outlet)
                dp_true = float(batch["delta_p_bar"][i].item())
                rows.append({
                    "design_id": batch["design_id"][i],
                    "family":    batch["family"][i],
                    "dp_pred_bar": float(dp_pred.item()) if torch.isfinite(dp_pred) else None,
                    "dp_true_bar": dp_true,
                })

    rmse = torch.sqrt(rmse_per_channel / max(n_active_total, 1.0))
    valid_rows = [r for r in rows if r["dp_pred_bar"] is not None]
    if valid_rows:
        dp_errs = [abs(r["dp_pred_bar"] - r["dp_true_bar"]) for r in valid_rows]
        dp_mae = sum(dp_errs) / len(dp_errs)
        # Pass/fail accuracy
        pred_pass = [r["dp_pred_bar"] <= 0.28 for r in valid_rows]
        true_pass = [r["dp_true_bar"] <= 0.28 for r in valid_rows]
        n_correct = sum(p == t for p, t in zip(pred_pass, true_pass))
        pf_acc = n_correct / len(valid_rows)
    else:
        dp_mae = float("nan")
        pf_acc = float("nan")

    summary = {
        "label": label,
        "n_samples": len(rows),
        "dp_mae_bar": dp_mae,
        "pass_fail_accuracy": pf_acc,
        "rmse_u_m_s": float(rmse[0]),
        "rmse_v_m_s": float(rmse[1]),
        "rmse_p_pa":  float(rmse[2]),
        "per_sample": rows,
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", type=str, default="", help="appended to checkpoint/output dir names")
    ap.add_argument("--base-channels", type=int, default=BASE_CHANNELS)
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    args = ap.parse_args()

    # Set all seeds deterministically
    global SEED
    SEED = args.seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    suffix = f"_{args.suffix}" if args.suffix else ""
    ckpt_dir = V0 / "checkpoints" / f"unet{suffix}"
    out_dir = V0 / "outputs"

    print("=" * 70)
    print(f"U-Net training  (device={DEVICE})  seed={args.seed}  suffix='{args.suffix}'")
    print("=" * 70)

    print("\n[1] Build dataloaders")
    # Use seed=0 for SPLIT so ensemble members see the same train/val/test partition,
    # but each model's random init / data ordering uses its own seed.
    train_loader, val_loader, test_iid_loader, test_ood_loader = make_loaders(seed=0)
    print(f"  batches: train={len(train_loader)}, val={len(val_loader)}")

    print(f"\n[2] Build U-Net (base_channels={args.base_channels})")
    model = UNet(in_channels=7, out_channels=3, base_channels=args.base_channels).to(DEVICE)
    print(f"  parameters: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[3] Train for up to {args.epochs} epochs (early-stop patience={args.patience})")
    history = []
    best_val = float("inf")
    best_epoch = -1
    epochs_since_improvement = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
        val_loss = eval_loss(model, val_loader, DEVICE)
        scheduler.step()
        epoch_dt = time.time() - t0

        improved = val_loss["total"] < best_val
        if improved:
            best_val = val_loss["total"]
            best_epoch = epoch
            epochs_since_improvement = 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "val_loss": val_loss["total"], "config": {
                            "base_channels": args.base_channels,
                            "in_channels": 7, "out_channels": 3,
                        }},
                       ckpt_dir / "best.pt")
        else:
            epochs_since_improvement += 1

        lr = optimizer.param_groups[0]["lr"]
        print(f"  ep {epoch:3d}  "
              f"train(t {train_loss['total']:.4f}  f {train_loss['field']:.4f}  dp {train_loss['dp']:.4f})  "
              f"val(t {val_loss['total']:.4f}  f {val_loss['field']:.4f}  dp {val_loss['dp']:.4f})  "
              f"lr={lr:.2e}  ({epoch_dt:.1f}s)"
              + ("  *" if improved else ""))
        history.append({"epoch": epoch, "train": train_loss, "val": val_loss,
                        "lr": lr, "improved": improved, "seconds": epoch_dt})

        if epochs_since_improvement >= args.patience:
            print(f"  Early stop: no improvement in {args.patience} epochs")
            break

    total_dt = time.time() - t_start
    print(f"\n[4] Training complete  ({total_dt/60:.1f} min total)")
    print(f"    best val loss: {best_val:.5f} at epoch {best_epoch}")

    # Load best checkpoint for eval
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    print(f"\n[5] Evaluate on Test-IID")
    iid_summary = detailed_eval(model, test_iid_loader, DEVICE, "test_iid")
    print(f"    ΔP MAE: {iid_summary['dp_mae_bar']:.4f} bar")
    print(f"    Pass/fail accuracy @ 0.28 bar: {iid_summary['pass_fail_accuracy']*100:.0f}%")
    print(f"    RMSE u: {iid_summary['rmse_u_m_s']:.3f} m/s")
    print(f"    RMSE v: {iid_summary['rmse_v_m_s']:.3f} m/s")
    print(f"    RMSE p: {iid_summary['rmse_p_pa']:.0f} Pa")
    for r in iid_summary["per_sample"]:
        if r["dp_pred_bar"] is not None:
            err = r["dp_pred_bar"] - r["dp_true_bar"]
            print(f"      {r['family']}/{r['design_id']:15s}  "
                  f"pred={r['dp_pred_bar']:.4f}  true={r['dp_true_bar']:.4f}  err={err:+.4f}")

    print(f"\n[6] Evaluate on Test-OOD (Type A)")
    ood_summary = detailed_eval(model, test_ood_loader, DEVICE, "test_ood")
    print(f"    ΔP MAE: {ood_summary['dp_mae_bar']:.4f} bar")
    print(f"    Pass/fail accuracy @ 0.28 bar: {ood_summary['pass_fail_accuracy']*100:.0f}%")
    print(f"    Gap (OOD - IID): {ood_summary['dp_mae_bar'] - iid_summary['dp_mae_bar']:+.4f} bar")
    for r in ood_summary["per_sample"]:
        if r["dp_pred_bar"] is not None:
            err = r["dp_pred_bar"] - r["dp_true_bar"]
            print(f"      {r['family']}/{r['design_id']:15s}  "
                  f"pred={r['dp_pred_bar']:.4f}  true={r['dp_true_bar']:.4f}  err={err:+.4f}")

    # Save full report
    report = {
        "model": "unet",
        "seed": args.seed,
        "suffix": args.suffix,
        "base_channels": args.base_channels,
        "n_params": count_parameters(model),
        "num_epochs_requested": args.epochs,
        "actual_epochs": len(history),
        "early_stop_patience": args.patience,
        "batch_size": BATCH_SIZE,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "training_time_seconds": total_dt,
        "history": history,
        "test_iid": iid_summary,
        "test_ood": ood_summary,
    }
    report_name = f"unet{suffix}_training_report.json"
    (out_dir / report_name).write_text(json.dumps(report, indent=2))
    print(f"\n[7] Report saved to {out_dir / report_name}")


if __name__ == "__main__":
    main()
