"""Evaluate the 5-seed ensembles.

For each test sample:
  - Run all 5 U-Net seeds, average the predicted (u, v, p) fields, compute ΔP
  - Run all 5 GINO seeds, average the predicted point fields, reconstruct
    raster, compute ΔP
  - Per-seed dispersion (std across seeds) tells us prediction uncertainty

Optional section: "Reference verification" — if `REFERENCE_IDS` is non-empty
in data.py, the listed designs are evaluated as a separate held-out set.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch

from optibatt_v0 import losses as losses_mod
from optibatt_v0 import metrics, normalize
from optibatt_v0.data import OptiBattDataset, build_splits, family_of, REFERENCE_IDS
from optibatt_v0.gino_model import build_gino_model, make_latent_grid
from optibatt_v0.model import UNet
from optibatt_v0.pointcloud import sample_raster_at_points

V0 = Path(__file__).resolve().parents[1]
DATA_FAMILIES = V0.parents[1] / "data" / "families"
SEEDS = (0, 1, 2, 3, 4)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Load ensembles ───────────────────────────────────────────────

def load_unet_ensemble() -> list[UNet]:
    models = []
    for seed in SEEDS:
        ckpt = torch.load(V0 / "checkpoints" / f"unet_seed_{seed}" / "best.pt",
                          map_location=DEVICE, weights_only=False)
        cfg = ckpt["config"]
        m = UNet(in_channels=cfg["in_channels"], out_channels=cfg["out_channels"],
                 base_channels=cfg["base_channels"]).to(DEVICE)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models.append(m)
    return models


def load_gino_ensemble() -> list:
    models = []
    for seed in SEEDS:
        ckpt = torch.load(V0 / "checkpoints" / f"gino_seed_{seed}" / "best.pt",
                          map_location=DEVICE, weights_only=False)
        cfg = ckpt["config"]
        m = build_gino_model(
            in_channels=cfg["in_channels"], out_channels=cfg["out_channels"],
            fno_hidden_channels=cfg["fno_hidden_channels"],
            fno_n_layers=cfg["fno_n_layers"],
            fno_n_modes=tuple(cfg["fno_n_modes"]),
            gno_radius=cfg["gno_radius"],
        ).to(DEVICE)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models.append(m)
    return models


# ── Per-design eval ──────────────────────────────────────────────

def predict_unet_ensemble(models, raw_sample: dict) -> dict:
    """Run all U-Net seeds, return ensemble-mean and per-seed ΔP."""
    x = raw_sample["input"].unsqueeze(0).to(DEVICE)
    inlet_m = raw_sample["solver_inlet_mask"].to(DEVICE)
    outlet_m = raw_sample["solver_outlet_mask"].to(DEVICE)

    per_seed_dp = []
    pred_sum = None
    with torch.no_grad():
        for m in models:
            pred = m(x)                                        # [1, 3, H, W] normalized
            pred_sum = pred if pred_sum is None else pred_sum + pred
            dp = losses_mod.differentiable_dp_bar_batch(
                pred, inlet_m.unsqueeze(0), outlet_m.unsqueeze(0))[0]
            per_seed_dp.append(float(dp))

    pred_mean = pred_sum / len(models)                         # [1, 3, H, W]
    dp_ensemble = losses_mod.differentiable_dp_bar_batch(
        pred_mean, inlet_m.unsqueeze(0), outlet_m.unsqueeze(0))[0]

    # Per-channel field RMSE vs ground truth
    target = raw_sample["target"].unsqueeze(0).to(DEVICE)
    mask = raw_sample["fluid_mask"].unsqueeze(0).to(DEVICE)
    pred_phys = metrics.denormalize_prediction(pred_mean)
    target_phys = metrics.denormalize_prediction(target)
    mask_4d = (mask.unsqueeze(1) > 0.5).float().expand_as(pred_phys)
    sq_err = (pred_phys - target_phys) ** 2 * mask_4d
    n_act = mask_4d[:, 0:1].sum().item()
    rmse = torch.sqrt(sq_err.sum(dim=(0, 2, 3)) / max(n_act, 1.0))

    return {
        "dp_pred_bar": float(dp_ensemble),
        "dp_per_seed_bar": per_seed_dp,
        "dp_std_bar": float(pstdev(per_seed_dp)) if len(per_seed_dp) > 1 else 0.0,
        "rmse_u": float(rmse[0]),
        "rmse_v": float(rmse[1]),
        "rmse_p": float(rmse[2]),
    }


def predict_gino_ensemble(models, raw_sample: dict, latent_grid: torch.Tensor) -> dict:
    """Run all GINO seeds at full resolution, average, return ensemble ΔP."""
    fluid_mask_np = raw_sample["fluid_mask"].cpu().numpy()
    H, W = fluid_mask_np.shape
    pix = np.argwhere(fluid_mask_np > 0.5)
    rows_idx = pix[:, 0]
    cols_idx = pix[:, 1]
    coords = np.stack([
        cols_idx.astype(np.float32) / (W - 1),
        rows_idx.astype(np.float32) / (H - 1),
    ], axis=1)
    input_chw = raw_sample["input"].cpu().numpy()
    features = np.stack([
        sample_raster_at_points(input_chw[1], pix),
        sample_raster_at_points(input_chw[2], pix),
        sample_raster_at_points(input_chw[3], pix),
        sample_raster_at_points(input_chw[4], pix),
        sample_raster_at_points(input_chw[5], pix),
        sample_raster_at_points(input_chw[6], pix),
    ], axis=1)
    coords_t = torch.from_numpy(coords).unsqueeze(0).to(DEVICE)
    features_t = torch.from_numpy(features).unsqueeze(0).to(DEVICE)
    latent_b = latent_grid.unsqueeze(0).to(DEVICE)
    inlet_mask = raw_sample["solver_inlet_mask"].cpu().numpy()
    outlet_mask = raw_sample["solver_outlet_mask"].cpu().numpy()

    per_seed_dp = []
    pred_sum = None
    with torch.no_grad():
        for m in models:
            pred = m(input_geom=coords_t, latent_queries=latent_b,
                     output_queries=coords_t, x=features_t)        # [1, n_fluid, 3]
            pred_sum = pred if pred_sum is None else pred_sum + pred
            arr = pred.squeeze(0).cpu().numpy()
            u_r = np.zeros((H, W), dtype=np.float32)
            v_r = np.zeros((H, W), dtype=np.float32)
            p_r = np.zeros((H, W), dtype=np.float32)
            u_r[rows_idx, cols_idx] = arr[:, 0] * normalize.SCALE_VELOCITY
            v_r[rows_idx, cols_idx] = arr[:, 1] * normalize.SCALE_VELOCITY
            p_r[rows_idx, cols_idx] = arr[:, 2] * normalize.SCALE_PRESSURE
            dp = metrics.compute_edge_only_dp_bar(
                torch.from_numpy(p_r), torch.from_numpy(u_r), torch.from_numpy(v_r),
                torch.from_numpy(inlet_mask), torch.from_numpy(outlet_mask))
            per_seed_dp.append(float(dp))

    pred_mean = pred_sum / len(models)
    arr = pred_mean.squeeze(0).cpu().numpy()
    u_r = np.zeros((H, W), dtype=np.float32)
    v_r = np.zeros((H, W), dtype=np.float32)
    p_r = np.zeros((H, W), dtype=np.float32)
    u_r[rows_idx, cols_idx] = arr[:, 0] * normalize.SCALE_VELOCITY
    v_r[rows_idx, cols_idx] = arr[:, 1] * normalize.SCALE_VELOCITY
    p_r[rows_idx, cols_idx] = arr[:, 2] * normalize.SCALE_PRESSURE
    dp_ensemble = metrics.compute_edge_only_dp_bar(
        torch.from_numpy(p_r), torch.from_numpy(u_r), torch.from_numpy(v_r),
        torch.from_numpy(inlet_mask), torch.from_numpy(outlet_mask))

    # Field RMSE
    u_gt = raw_sample["u_raw"].cpu().numpy()
    v_gt = raw_sample["v_raw"].cpu().numpy()
    p_gt = raw_sample["p_pa_raw"].cpu().numpy()
    mb = fluid_mask_np > 0.5
    rmse_u = float(np.sqrt(((u_r - u_gt) ** 2 * mb).sum() / mb.sum()))
    rmse_v = float(np.sqrt(((v_r - v_gt) ** 2 * mb).sum() / mb.sum()))
    rmse_p = float(np.sqrt(((p_r - p_gt) ** 2 * mb).sum() / mb.sum()))

    return {
        "dp_pred_bar": float(dp_ensemble),
        "dp_per_seed_bar": per_seed_dp,
        "dp_std_bar": float(pstdev(per_seed_dp)) if len(per_seed_dp) > 1 else 0.0,
        "rmse_u": rmse_u, "rmse_v": rmse_v, "rmse_p": rmse_p,
    }


def evaluate_split(label: str, design_dirs, u_models, g_models, latent_grid) -> dict:
    raw_ds = OptiBattDataset(design_dirs)
    rows = []
    for i in range(len(raw_ds)):
        raw = raw_ds[i]
        u_res = predict_unet_ensemble(u_models, raw)
        g_res = predict_gino_ensemble(g_models, raw, latent_grid)
        rows.append({
            "design_id": raw["design_id"], "family": raw["family"],
            "dp_true_bar": float(raw["delta_p_bar"].item()),
            "unet": u_res, "gino": g_res,
        })

    def agg(rows, key):
        errs = [abs(r[key]["dp_pred_bar"] - r["dp_true_bar"]) for r in rows]
        pf_correct = sum(((r[key]["dp_pred_bar"] <= 0.28) == (r["dp_true_bar"] <= 0.28))
                         for r in rows)
        return {
            "n": len(rows),
            "dp_mae_bar": mean(errs) if errs else float("nan"),
            "dp_max_err": max(errs) if errs else float("nan"),
            "pass_fail_accuracy": pf_correct / len(rows) if rows else float("nan"),
        }

    return {"label": label, "rows": rows,
            "unet_summary": agg(rows, "unet"),
            "gino_summary": agg(rows, "gino")}


def main() -> None:
    print("=" * 70)
    print(f"Ensemble evaluation  (device={DEVICE}, {len(SEEDS)} seeds each)")
    print("=" * 70)

    print("\n[1] Load ensembles")
    u_models = load_unet_ensemble()
    g_models = load_gino_ensemble()
    latent = make_latent_grid(n=32, device=torch.device(DEVICE))
    print(f"  U-Net seeds: {[f'seed_{s}' for s in SEEDS]}")
    print(f"  GINO  seeds: {[f'seed_{s}' for s in SEEDS]}")

    print("\n[2] Build splits (seed=0 baseline)")
    splits = build_splits(seed=0, viable_only=True)
    for k in ("train", "val", "test_iid", "test_ood", "test_ref"):
        print(f"  {k:10s} {len(splits[k]):2d}")

    print("\n[3] Test-IID evaluation")
    iid = evaluate_split("test_iid", splits["test_iid"], u_models, g_models, latent)
    for r in iid["rows"]:
        u = r["unet"]; g = r["gino"]
        print(f"  {r['family']}/{r['design_id']:15s}  true={r['dp_true_bar']:.4f}  "
              f"unet={u['dp_pred_bar']:.4f}±{u['dp_std_bar']:.3f}  "
              f"gino={g['dp_pred_bar']:.4f}±{g['dp_std_bar']:.3f}")
    print(f"  Aggregate: U-Net ΔP MAE = {iid['unet_summary']['dp_mae_bar']:.4f} bar, "
          f"pass/fail {iid['unet_summary']['pass_fail_accuracy']*100:.0f}%")
    print(f"             GINO  ΔP MAE = {iid['gino_summary']['dp_mae_bar']:.4f} bar, "
          f"pass/fail {iid['gino_summary']['pass_fail_accuracy']*100:.0f}%")

    print("\n[4] Test-OOD evaluation")
    ood = evaluate_split("test_ood", splits["test_ood"], u_models, g_models, latent)
    for r in ood["rows"]:
        u = r["unet"]; g = r["gino"]
        print(f"  {r['family']}/{r['design_id']:15s}  true={r['dp_true_bar']:.4f}  "
              f"unet={u['dp_pred_bar']:.4f}±{u['dp_std_bar']:.3f}  "
              f"gino={g['dp_pred_bar']:.4f}±{g['dp_std_bar']:.3f}")
    print(f"  Aggregate: U-Net ΔP MAE = {ood['unet_summary']['dp_mae_bar']:.4f} bar, "
          f"pass/fail {ood['unet_summary']['pass_fail_accuracy']*100:.0f}%")
    print(f"             GINO  ΔP MAE = {ood['gino_summary']['dp_mae_bar']:.4f} bar, "
          f"pass/fail {ood['gino_summary']['pass_fail_accuracy']*100:.0f}%")

    # ── Test-REF: optional held-out references (set REFERENCE_IDS in data.py) ──
    ref = None
    if splits["test_ref"]:
        print("\n[5] Test-REF: held-out references")
        ref = evaluate_split("test_ref", splits["test_ref"], u_models, g_models, latent)
        for r in ref["rows"]:
            u = r["unet"]; g = r["gino"]
            err_u = u["dp_pred_bar"] - r["dp_true_bar"]
            err_g = g["dp_pred_bar"] - r["dp_true_bar"]
            print(f"  {r['family']}/{r['design_id']:10s}  true={r['dp_true_bar']:.4f}  "
                  f"unet={u['dp_pred_bar']:.4f}±{u['dp_std_bar']:.3f} err={err_u:+.4f}  "
                  f"gino={g['dp_pred_bar']:.4f}±{g['dp_std_bar']:.3f} err={err_g:+.4f}")
        print(f"  Aggregate: U-Net ΔP MAE = {ref['unet_summary']['dp_mae_bar']:.4f} bar  "
              f"({ref['unet_summary']['pass_fail_accuracy']*100:.0f}% pass/fail)")
        print(f"             GINO  ΔP MAE = {ref['gino_summary']['dp_mae_bar']:.4f} bar  "
              f"({ref['gino_summary']['pass_fail_accuracy']*100:.0f}% pass/fail)")

    # Save
    out = {
        "n_seeds": len(SEEDS),
        "test_iid": iid,
        "test_ood": ood,
    }
    if ref is not None:
        out["references"] = ref
    out_path = V0 / "outputs" / "ensemble_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[6] Saved {out_path}")


if __name__ == "__main__":
    main()
