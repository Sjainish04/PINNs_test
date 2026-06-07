"""Train v0 GINO on the 59-design viable dataset.

Setup mirrors `06_train_unet.py` so results are directly comparable:
  - 40 train / 6 val / 6 test-IID / 7 test-OOD (Type A) — same split, same seed
  - Loss: per-point MSE on (u, v, p), equally weighted (no mask needed —
    we only sample fluid pixels)
  - Optimizer: Adam, lr=1e-3
  - LR schedule: cosine annealing over `NUM_EPOCHS`
  - Save best checkpoint by val loss
  - Final eval at full resolution: query GINO at all fluid pixels per design,
    reconstruct rasters, compute ΔP via the same edge-only method as labels

Differences vs U-Net:
  - 2048 fluid points sampled per design (fresh random sample each epoch
    for regularization — same as standard point-cloud training practice).
  - Forward pass needs (input_geom, latent_queries, output_queries, x).
  - Slower per-epoch than U-Net (~70-100 s vs ~30 s for U-Net on CPU).

Run from `experimentation/v0/`:
    PYTHONPATH=src uv run python scripts/07_train_gino.py

Expected runtime: ~1.5-2.5 hours CPU / ~10-15 min GPU at 100 epochs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from optibatt_v0 import losses as losses_mod
from optibatt_v0 import metrics, normalize
from optibatt_v0.data import OptiBattDataset, build_splits, compute_sample_weights
from optibatt_v0.gino_model import build_gino_model, count_parameters, make_latent_grid
from optibatt_v0.pointcloud import (
    build_pointcloud_sample,
    build_pointcloud_sample_with_edges,
    sample_fluid_points,
    sample_raster_at_points,
)

# ── Hyperparameters ────────────────────────────────────────────────
NUM_EPOCHS = 100
N_POINTS_TRAIN = 2048
BATCH_SIZE = 1     # GINO's native (open3d-free) neighbor search doesn't batch
LEARNING_RATE = 1e-3
LATENT_GRID_N = 32
FNO_HIDDEN = 32
FNO_LAYERS = 2
FNO_MODES = (16, 16)
GNO_RADIUS = 0.05
LAMBDA_DP = 1.0           # v6: reverted from v5's 5.0
PRESSURE_WEIGHT = 3.0
RESEED_EVERY = 5
EARLY_STOP_PATIENCE = 15
USE_SAMPLE_WEIGHTS = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

V0 = Path(__file__).resolve().parents[1]


class GinoPointCloudDataset(Dataset):
    """Wraps OptiBattDataset (with sample weights) to produce GINO point-cloud
    samples that include inlet/outlet edge cells (for direct ΔP supervision).
    """

    def __init__(
        self,
        design_dirs,
        n_points: int = N_POINTS_TRAIN,
        epoch_seed_offset: int = 0,
        sample_weights: dict[str, float] | None = None,
    ) -> None:
        self._raw = OptiBattDataset(design_dirs, sample_weights=sample_weights)
        self.n_points = n_points
        self.epoch_seed_offset = epoch_seed_offset

    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, idx: int) -> dict:
        raw = self._raw[idx]
        seed = idx * 10000 + self.epoch_seed_offset
        pc = build_pointcloud_sample_with_edges(raw, n_random=self.n_points, seed=seed)
        pc["sample_weight"] = raw.get("sample_weight", torch.tensor(1.0))
        return pc

    def set_epoch_seed(self, offset: int) -> None:
        self.epoch_seed_offset = offset


def _collate(batch: list[dict]) -> dict:
    """Single-design batches; n_inlet/n_outlet vary per design."""
    assert len(batch) == 1, "GINO training uses batch_size=1"
    b = batch[0]
    return {
        "design_id":     [b["design_id"]],
        "family":        [b["family"]],
        "coords":        b["coords"].unsqueeze(0),
        "features":      b["features"].unsqueeze(0),
        "labels":        b["labels"].unsqueeze(0),
        "n_random":      b["n_random"],
        "n_inlet":       b["n_inlet"],
        "n_outlet":      b["n_outlet"],
        "delta_p_bar":   b["delta_p_bar"].unsqueeze(0),
        "sample_weight": b.get("sample_weight", torch.tensor(1.0)).unsqueeze(0),
    }


def gino_forward(model, batch: dict, latent_grid: torch.Tensor) -> torch.Tensor:
    """Run GINO forward pass on a batched point-cloud sample.

    Returns predictions of shape [B, N, 3].
    """
    B = batch["coords"].size(0)
    # `.expand()` returns a non-contiguous view; GINO's internal `.view(-1, d)` needs
    # contiguous memory. `.repeat()` allocates a contiguous copy, which is safe.
    latent_b = latent_grid.unsqueeze(0).repeat(B, 1, 1, 1)
    pred = model(
        input_geom=batch["coords"],
        latent_queries=latent_b,
        output_queries=batch["coords"],
        x=batch["features"],
    )
    return pred


def _step_loss(model, batch, latent_grid, device, use_weights: bool = True):
    batch_dev = {
        "coords":   batch["coords"].to(device),
        "features": batch["features"].to(device),
        "labels":   batch["labels"].to(device),
    }
    pred = gino_forward(model, batch_dev, latent_grid)

    n_random = batch["n_random"]
    n_inlet  = batch["n_inlet"]
    n_outlet = batch["n_outlet"]
    pred_random = pred[:, :n_random]
    pred_inlet  = pred[:, n_random : n_random + n_inlet]
    pred_outlet = pred[:, n_random + n_inlet : n_random + n_inlet + n_outlet]
    target_random = batch_dev["labels"][:, :n_random]
    true_dp = batch["delta_p_bar"].to(device)
    sw = batch.get("sample_weight")
    sw = sw.to(device) if (sw is not None and use_weights) else None

    loss, parts = losses_mod.combined_gino_loss(
        pred_random, target_random,
        pred_inlet, pred_outlet,
        true_dp,
        lambda_dp=LAMBDA_DP,
        channel_weights=torch.tensor([1.0, 1.0, PRESSURE_WEIGHT]),
        sample_weights=sw,
    )
    return loss, parts


def train_one_epoch(model, loader, optimizer, latent_grid, device) -> dict:
    model.train()
    total = {"total": 0.0, "field": 0.0, "dp": 0.0, "n": 0}
    for batch in loader:
        optimizer.zero_grad()
        loss, parts = _step_loss(model, batch, latent_grid, device, use_weights=True)
        loss.backward()
        optimizer.step()
        total["total"] += loss.item()
        total["field"] += parts["field"]
        total["dp"]    += parts["dp"]
        total["n"]     += 1
    n = max(total["n"], 1)
    return {"total": total["total"]/n, "field": total["field"]/n, "dp": total["dp"]/n}


def eval_loss(model, loader, latent_grid, device) -> dict:
    """Val/test eval uses UNWEIGHTED loss for raw quality measurement."""
    model.eval()
    total = {"total": 0.0, "field": 0.0, "dp": 0.0, "n": 0}
    with torch.no_grad():
        for batch in loader:
            loss, parts = _step_loss(model, batch, latent_grid, device, use_weights=False)
            total["total"] += loss.item()
            total["field"] += parts["field"]
            total["dp"]    += parts["dp"]
            total["n"]     += 1
    n = max(total["n"], 1)
    return {"total": total["total"]/n, "field": total["field"]/n, "dp": total["dp"]/n}


def detailed_eval(model, design_dirs, latent_grid, device, label: str) -> dict:
    """Full-resolution eval: query GINO at all fluid pixels per design,
    reconstruct rasters, then compute ΔP via the same edge-only method as labels.

    Returns dict with per-sample ΔP error + per-channel field RMSE.
    """
    model.eval()
    raw_ds = OptiBattDataset(design_dirs)
    rows = []
    rmse_per_channel = torch.zeros(3, device=device)
    n_active_total = 0.0

    with torch.no_grad():
        for raw_idx in range(len(raw_ds)):
            raw = raw_ds[raw_idx]
            design_id = raw["design_id"]
            family = raw["family"]

            # Query at ALL fluid pixels (no sampling)
            fluid_mask_np = raw["fluid_mask"].cpu().numpy()
            H, W = fluid_mask_np.shape
            pix = np.argwhere(fluid_mask_np > 0.5)              # (n_fluid, 2) (row, col)
            n_fluid = len(pix)
            if n_fluid == 0:
                continue

            rows_idx = pix[:, 0]
            cols_idx = pix[:, 1]
            coords = np.stack([
                cols_idx.astype(np.float32) / (W - 1),
                rows_idx.astype(np.float32) / (H - 1),
            ], axis=1)
            input_chw = raw["input"].cpu().numpy()
            features = np.stack([
                sample_raster_at_points(input_chw[1], pix),
                sample_raster_at_points(input_chw[2], pix),
                sample_raster_at_points(input_chw[3], pix),
                sample_raster_at_points(input_chw[4], pix),
                sample_raster_at_points(input_chw[5], pix),
                sample_raster_at_points(input_chw[6], pix),
            ], axis=1)

            coords_t = torch.from_numpy(coords).unsqueeze(0).to(device)
            features_t = torch.from_numpy(features).unsqueeze(0).to(device)
            latent_b = latent_grid.unsqueeze(0).to(device)

            pred = model(
                input_geom=coords_t,
                latent_queries=latent_b,
                output_queries=coords_t,
                x=features_t,
            )                                                          # [1, n_fluid, 3]
            pred = pred.squeeze(0).cpu().numpy()                       # (n_fluid, 3) normalized

            # Reconstruct raster of (u, v, p) in physical units
            u_raster = np.zeros((H, W), dtype=np.float32)
            v_raster = np.zeros((H, W), dtype=np.float32)
            p_raster = np.zeros((H, W), dtype=np.float32)
            u_raster[rows_idx, cols_idx] = pred[:, 0] * normalize.SCALE_VELOCITY
            v_raster[rows_idx, cols_idx] = pred[:, 1] * normalize.SCALE_VELOCITY
            p_raster[rows_idx, cols_idx] = pred[:, 2] * normalize.SCALE_PRESSURE

            # Ground truth (physical units)
            u_gt = raw["u_raw"].cpu().numpy()
            v_gt = raw["v_raw"].cpu().numpy()
            p_gt = raw["p_pa_raw"].cpu().numpy()

            # Per-channel RMSE on fluid pixels
            mask_bool = fluid_mask_np > 0.5
            rmse_per_channel[0] += float(((u_raster - u_gt) ** 2 * mask_bool).sum())
            rmse_per_channel[1] += float(((v_raster - v_gt) ** 2 * mask_bool).sum())
            rmse_per_channel[2] += float(((p_raster - p_gt) ** 2 * mask_bool).sum())
            n_active_total += float(mask_bool.sum())

            # Compute predicted ΔP using the same edge-only method as labels
            inlet_mask = raw["solver_inlet_mask"].cpu().numpy()
            outlet_mask = raw["solver_outlet_mask"].cpu().numpy()
            dp_pred = metrics.compute_edge_only_dp_bar(
                torch.from_numpy(p_raster),
                torch.from_numpy(u_raster),
                torch.from_numpy(v_raster),
                torch.from_numpy(inlet_mask),
                torch.from_numpy(outlet_mask),
            )
            dp_true = float(raw["delta_p_bar"].item())
            rows.append({
                "design_id": design_id,
                "family":    family,
                "dp_pred_bar": float(dp_pred.item()) if torch.isfinite(dp_pred) else None,
                "dp_true_bar": dp_true,
            })

    rmse = torch.sqrt(rmse_per_channel / max(n_active_total, 1.0))
    valid_rows = [r for r in rows if r["dp_pred_bar"] is not None]
    if valid_rows:
        dp_errs = [abs(r["dp_pred_bar"] - r["dp_true_bar"]) for r in valid_rows]
        dp_mae = sum(dp_errs) / len(dp_errs)
        n_correct = sum((r["dp_pred_bar"] <= 0.28) == (r["dp_true_bar"] <= 0.28)
                        for r in valid_rows)
        pf_acc = n_correct / len(valid_rows)
    else:
        dp_mae = float("nan")
        pf_acc = float("nan")

    return {
        "label": label,
        "n_samples": len(rows),
        "dp_mae_bar": dp_mae,
        "pass_fail_accuracy": pf_acc,
        "rmse_u_m_s": float(rmse[0]),
        "rmse_v_m_s": float(rmse[1]),
        "rmse_p_pa":  float(rmse[2]),
        "per_sample": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--fno-hidden", type=int, default=FNO_HIDDEN)
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    ap.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    suffix = f"_{args.suffix}" if args.suffix else ""
    ckpt_dir = V0 / "checkpoints" / f"gino{suffix}"
    out_dir = V0 / "outputs"

    print("=" * 70)
    print(f"GINO training  (device={DEVICE})  seed={args.seed}  suffix='{args.suffix}'")
    print("=" * 70)

    print("\n[1] Build splits")
    # seed=0 for SPLIT (same partition across ensemble members)
    splits = build_splits(seed=0, viable_only=True)
    print(f"  train={len(splits['train'])}, val={len(splits['val'])}, "
          f"test_iid={len(splits['test_iid'])}, test_ood={len(splits['test_ood'])}, "
          f"test_ref={len(splits['test_ref'])}")

    train_weights = compute_sample_weights(splits["train"]) if USE_SAMPLE_WEIGHTS else {}
    if train_weights:
        wlist = list(train_weights.values())
        print(f"  sample weights: min={min(wlist):.2f}  max={max(wlist):.2f}  mean={sum(wlist)/len(wlist):.2f}")

    train_ds = GinoPointCloudDataset(splits["train"], sample_weights=train_weights)
    val_ds   = GinoPointCloudDataset(splits["val"])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=_collate)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=_collate)
    print(f"  batches: train={len(train_loader)}, val={len(val_loader)}")

    print(f"\n[2] Build GINO  (fno_hidden={args.fno_hidden}, fno_layers={FNO_LAYERS}, "
          f"modes={FNO_MODES}, latent_grid={LATENT_GRID_N})")
    model = build_gino_model(
        in_channels=6,
        out_channels=3,
        fno_hidden_channels=args.fno_hidden,
        fno_n_layers=FNO_LAYERS,
        fno_n_modes=FNO_MODES,
        gno_radius=GNO_RADIUS,
    ).to(DEVICE)
    n_params = count_parameters(model)
    print(f"  parameters: {n_params:,}")

    latent_grid = make_latent_grid(n=LATENT_GRID_N, device=torch.device(DEVICE))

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
        if epoch % RESEED_EVERY == 1:
            train_ds.set_epoch_seed((epoch // RESEED_EVERY) * 1000)
        train_loss = train_one_epoch(model, train_loader, optimizer, latent_grid, DEVICE)
        val_loss = eval_loss(model, val_loader, latent_grid, DEVICE)
        scheduler.step()
        epoch_dt = time.time() - t0

        improved = val_loss["total"] < best_val
        if improved:
            best_val = val_loss["total"]
            best_epoch = epoch
            epochs_since_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_loss": val_loss["total"],
                "config": {
                    "fno_hidden_channels": args.fno_hidden,
                    "fno_n_layers": FNO_LAYERS,
                    "fno_n_modes": list(FNO_MODES),
                    "gno_radius": GNO_RADIUS,
                    "latent_grid_n": LATENT_GRID_N,
                    "in_channels": 6, "out_channels": 3,
                },
            }, ckpt_dir / "best.pt")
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

    # Load best for eval
    ckpt = torch.load(ckpt_dir / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    print(f"\n[5] Evaluate on Test-IID (full resolution)")
    iid_summary = detailed_eval(model, splits["test_iid"], latent_grid, DEVICE, "test_iid")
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

    print(f"\n[6] Evaluate on Test-OOD (Type A, full resolution)")
    ood_summary = detailed_eval(model, splits["test_ood"], latent_grid, DEVICE, "test_ood")
    print(f"    ΔP MAE: {ood_summary['dp_mae_bar']:.4f} bar")
    print(f"    Pass/fail accuracy @ 0.28 bar: {ood_summary['pass_fail_accuracy']*100:.0f}%")
    print(f"    Gap (OOD - IID): {ood_summary['dp_mae_bar'] - iid_summary['dp_mae_bar']:+.4f} bar")
    for r in ood_summary["per_sample"]:
        if r["dp_pred_bar"] is not None:
            err = r["dp_pred_bar"] - r["dp_true_bar"]
            print(f"      {r['family']}/{r['design_id']:15s}  "
                  f"pred={r['dp_pred_bar']:.4f}  true={r['dp_true_bar']:.4f}  err={err:+.4f}")

    report = {
        "model": "gino",
        "seed": args.seed,
        "suffix": args.suffix,
        "config": ckpt["config"],
        "n_params": n_params,
        "num_epochs_requested": args.epochs,
        "actual_epochs": len(history),
        "early_stop_patience": args.patience,
        "batch_size": BATCH_SIZE,
        "n_points_train": N_POINTS_TRAIN,
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "training_time_seconds": total_dt,
        "history": history,
        "test_iid": iid_summary,
        "test_ood": ood_summary,
    }
    report_name = f"gino{suffix}_training_report.json"
    (out_dir / report_name).write_text(json.dumps(report, indent=2))
    print(f"\n[7] Report saved to {out_dir / report_name}")


if __name__ == "__main__":
    main()
