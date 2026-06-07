"""Metrics for v0 evaluation.

All metrics operate on physical-unit tensors (after denormalization).
- Field RMSE per channel, masked to fluid region.
- ΔP from predicted pressure via the edge-only method (surface-average total
  pressure at just the leftmost inlet/outlet column).
"""

from __future__ import annotations

import torch

from . import normalize


def denormalize_prediction(pred_norm: torch.Tensor) -> torch.Tensor:
    """Convert normalized model output to physical units.

    pred_norm channels: 0=u, 1=v, 2=p (each normalized by its scale).
    """
    out = pred_norm.clone()
    out[..., 0:1, :, :] = pred_norm[..., 0:1, :, :] * normalize.SCALE_VELOCITY
    out[..., 1:2, :, :] = pred_norm[..., 1:2, :, :] * normalize.SCALE_VELOCITY
    out[..., 2:3, :, :] = pred_norm[..., 2:3, :, :] * normalize.SCALE_PRESSURE
    return out


def field_rmse(
    pred_phys: torch.Tensor,           # [B, C, H, W] physical units
    target_phys: torch.Tensor,         # [B, C, H, W] physical units
    mask: torch.Tensor,                # [B, H, W] or [B, 1, H, W] fluid mask
) -> torch.Tensor:
    """Per-channel RMSE over fluid cells. Returns shape [C]."""
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask_active = (mask > 0.5).float().expand_as(pred_phys)
    sq_err = (pred_phys - target_phys) ** 2 * mask_active
    n_per_ch = mask_active[:, 0:1].sum().clamp(min=1.0)
    # Sum over B, H, W; keep C
    per_ch_sum = sq_err.sum(dim=(0, 2, 3))
    return torch.sqrt(per_ch_sum / n_per_ch)


def compute_edge_only_dp_bar(
    pressure_pa: torch.Tensor,         # [H, W] absolute pressure in Pa
    u: torch.Tensor,                   # [H, W] m/s
    v: torch.Tensor,                   # [H, W] m/s
    inlet_mask: torch.Tensor,          # [H, W] bool/float — solver-detected inlet
    outlet_mask: torch.Tensor,         # [H, W] bool/float — solver-detected outlet
    rho: float = 1076.0,
) -> torch.Tensor:
    """ΔP via the edge-only method: surface-averaged total pressure at the
    leftmost cells of the inlet/outlet column, in bar (Pa × 1e-5).
    """
    speed_sq = u * u + v * v
    total_p_pa = pressure_pa + 0.5 * rho * speed_sq

    inlet_bool = inlet_mask > 0.5
    outlet_bool = outlet_mask > 0.5

    if not inlet_bool.any() or not outlet_bool.any():
        return torch.tensor(float("nan"), device=pressure_pa.device)

    # Find the leftmost x-column with any port cell, then restrict to just that
    # column (matches "edge_only_leftmost_port_cells")
    inlet_cols = torch.where(inlet_bool.any(dim=0))[0]
    outlet_cols = torch.where(outlet_bool.any(dim=0))[0]
    inlet_x = inlet_cols.min()
    outlet_x = outlet_cols.min()

    H, W = pressure_pa.shape
    inlet_edge = inlet_bool.clone()
    inlet_edge[:, inlet_x.item() + 1:] = False
    outlet_edge = outlet_bool.clone()
    outlet_edge[:, outlet_x.item() + 1:] = False

    inlet_p = total_p_pa[inlet_edge].mean()
    outlet_p = total_p_pa[outlet_edge].mean()
    return (inlet_p - outlet_p) * 1.0e-5


def pass_fail_accuracy(
    pred_delta_p_bar: torch.Tensor,    # [B]
    true_delta_p_bar: torch.Tensor,    # [B]
    threshold: float = 0.28,
) -> tuple[float, dict]:
    """Classify each design as pass (ΔP ≤ threshold) or fail (ΔP > threshold)
    and report accuracy plus confusion-matrix counts.
    """
    pred_pass = pred_delta_p_bar <= threshold
    true_pass = true_delta_p_bar <= threshold
    correct = (pred_pass == true_pass).float()
    accuracy = float(correct.mean())
    tp = int((pred_pass & true_pass).sum())
    tn = int((~pred_pass & ~true_pass).sum())
    fp = int((pred_pass & ~true_pass).sum())
    fn = int((~pred_pass & true_pass).sum())
    return accuracy, {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
