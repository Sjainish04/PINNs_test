"""Losses for v0 training.

Two key additions in this rev:
- `weighted_masked_field_mse`: per-channel weighted MSE (pressure usually gets
  3x weight because of higher dynamic range).
- `differentiable_dp_bar`: computes ΔP from a predicted (u, v, p) field via
  the same edge-only method as ground truth, but autograd-clean so we can use
  it as a supervised loss term.
- `combined_unet_loss`: field MSE + λ · (pred_ΔP − true_ΔP)² to directly
  supervise the screening metric instead of just bulk-pixel field error.
"""

from __future__ import annotations

import torch

from . import normalize

# Coolant density used in total-pressure formula (kg/m^3).
# Default value corresponds to a 50/50 ethylene-glycol/water mix.
RHO = 1076.0


def weighted_masked_field_mse(
    pred: torch.Tensor,            # [B, C, H, W] normalized
    target: torch.Tensor,          # [B, C, H, W] normalized
    mask: torch.Tensor,            # [B, H, W] or [B, 1, H, W] — True in fluid
    channel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared error over fluid pixels, per-channel weighted."""
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask_active = (mask > 0.5).float()
    mask_4d = mask_active.expand_as(pred)

    sq_err = (pred - target) ** 2
    if channel_weights is not None:
        w = channel_weights.view(1, -1, 1, 1).to(pred.device)
        sq_err = sq_err * w
    masked = sq_err * mask_4d
    n_active = mask_4d.sum().clamp(min=1.0)
    return masked.sum() / n_active


def masked_field_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    channel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Backwards-compatible alias."""
    return weighted_masked_field_mse(pred, target, mask, channel_weights)


def _edge_only_dp_single(
    p_pa: torch.Tensor,            # [H, W]
    u: torch.Tensor,                # [H, W]
    v: torch.Tensor,                # [H, W]
    inlet_mask: torch.Tensor,       # [H, W] bool/float
    outlet_mask: torch.Tensor,
    rho: float = RHO,
) -> torch.Tensor:
    """Compute ΔP for one design via the edge-only method.

    Differentiable in p_pa, u, v.  inlet/outlet masks are treated as fixed
    (their leftmost-column indices are non-differentiable integer ops, but
    they parameterize WHERE to gather, not what to predict).
    """
    speed_sq = u * u + v * v
    total_p = p_pa + 0.5 * rho * speed_sq

    inlet_bool = inlet_mask > 0.5
    outlet_bool = outlet_mask > 0.5

    if not inlet_bool.any() or not outlet_bool.any():
        return torch.zeros((), device=p_pa.device, dtype=p_pa.dtype)

    inlet_cols = torch.where(inlet_bool.any(dim=0))[0]
    outlet_cols = torch.where(outlet_bool.any(dim=0))[0]
    inlet_x = int(inlet_cols.min().item())
    outlet_x = int(outlet_cols.min().item())

    inlet_edge = inlet_bool.clone()
    inlet_edge[:, inlet_x + 1:] = False
    outlet_edge = outlet_bool.clone()
    outlet_edge[:, outlet_x + 1:] = False

    inlet_p = total_p[inlet_edge].mean()
    outlet_p = total_p[outlet_edge].mean()
    return (inlet_p - outlet_p) * 1.0e-5     # → bar


def differentiable_dp_bar_batch(
    pred_normalized: torch.Tensor,   # [B, 3, H, W] normalized (u, v, p)
    inlet_masks: torch.Tensor,       # [B, H, W]
    outlet_masks: torch.Tensor,      # [B, H, W]
) -> torch.Tensor:
    """Predicted ΔP per design in batch (bar).

    Denormalizes the model output internally so caller passes pure model output.
    Returns [B] tensor, autograd-clean.
    """
    B = pred_normalized.size(0)
    u_phys = pred_normalized[:, 0] * normalize.SCALE_VELOCITY
    v_phys = pred_normalized[:, 1] * normalize.SCALE_VELOCITY
    p_phys = pred_normalized[:, 2] * normalize.SCALE_PRESSURE
    out = []
    for i in range(B):
        out.append(_edge_only_dp_single(p_phys[i], u_phys[i], v_phys[i],
                                        inlet_masks[i], outlet_masks[i]))
    return torch.stack(out)


def _per_sample_masked_field_mse(
    pred: torch.Tensor,            # [B, C, H, W]
    target: torch.Tensor,
    mask: torch.Tensor,            # [B, 1, H, W] or [B, H, W]
    channel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Returns [B]: per-sample masked field MSE."""
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask_active = (mask > 0.5).float().expand_as(pred)
    sq_err = (pred - target) ** 2
    if channel_weights is not None:
        w = channel_weights.view(1, -1, 1, 1).to(pred.device)
        sq_err = sq_err * w
    masked = sq_err * mask_active                              # [B, C, H, W]
    per_sample_sum = masked.sum(dim=(1, 2, 3))                 # [B]
    n_per_sample = mask_active.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return per_sample_sum / n_per_sample                        # [B]


def combined_unet_loss(
    pred: torch.Tensor,              # [B, 3, H, W] normalized model output
    target: torch.Tensor,            # [B, 3, H, W] normalized ground truth
    fluid_mask: torch.Tensor,        # [B, H, W]
    inlet_masks: torch.Tensor,       # [B, H, W]
    outlet_masks: torch.Tensor,      # [B, H, W]
    true_dp_bar: torch.Tensor,       # [B]
    lambda_dp: float = 1.0,
    channel_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,    # [B] per-design weights, mean ~1
) -> tuple[torch.Tensor, dict]:
    """Combined loss for U-Net: weighted field MSE + ΔP MSE, per-sample weighted."""
    if channel_weights is None:
        channel_weights = torch.tensor([1.0, 1.0, 3.0])

    per_sample_field = _per_sample_masked_field_mse(pred, target, fluid_mask, channel_weights)  # [B]
    pred_dp = differentiable_dp_bar_batch(pred, inlet_masks, outlet_masks)                       # [B]
    per_sample_dp = (pred_dp - true_dp_bar) ** 2                                                 # [B]

    if sample_weights is not None:
        w = sample_weights.to(pred.device)
        w_sum = w.sum().clamp(min=1.0)
        field_loss = (per_sample_field * w).sum() / w_sum
        dp_loss = (per_sample_dp * w).sum() / w_sum
    else:
        field_loss = per_sample_field.mean()
        dp_loss = per_sample_dp.mean()

    total = field_loss + lambda_dp * dp_loss
    return total, {"field": float(field_loss), "dp": float(dp_loss),
                   "pred_dp_mean": float(pred_dp.mean()),
                   "true_dp_mean": float(true_dp_bar.mean())}


def combined_gino_loss(
    pred_random: torch.Tensor,       # [B, N_random, 3] normalized — at sampled fluid points
    target_random: torch.Tensor,     # [B, N_random, 3] normalized
    pred_inlet: torch.Tensor,        # [B, N_inlet, 3] normalized — at inlet edge cells
    pred_outlet: torch.Tensor,       # [B, N_outlet, 3] normalized — at outlet edge cells
    true_dp_bar: torch.Tensor,       # [B]
    lambda_dp: float = 1.0,
    channel_weights: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,    # [B] per-design weights, mean ~1
) -> tuple[torch.Tensor, dict]:
    """Combined loss for GINO. No mask needed (we only sample fluid points).

    ΔP is computed from edge-cell predictions: surface-averaged total pressure
    at inlet minus at outlet, in bar. With per-sample weights, the loss is a
    weighted average across the batch (mean weighting recovers unweighted).
    """
    if channel_weights is None:
        channel_weights = torch.tensor([1.0, 1.0, 3.0])

    # Per-sample field MSE
    sq_err = (pred_random - target_random) ** 2                  # [B, N, 3]
    w_ch = channel_weights.view(1, 1, -1).to(pred_random.device)
    per_sample_field = (sq_err * w_ch).mean(dim=(1, 2))          # [B]

    # ΔP from edge cells
    def total_p_bar(pred_edge: torch.Tensor) -> torch.Tensor:
        u_phys = pred_edge[..., 0] * normalize.SCALE_VELOCITY
        v_phys = pred_edge[..., 1] * normalize.SCALE_VELOCITY
        p_phys = pred_edge[..., 2] * normalize.SCALE_PRESSURE
        speed_sq = u_phys * u_phys + v_phys * v_phys
        total = p_phys + 0.5 * RHO * speed_sq                     # Pa
        return total.mean(dim=-1) * 1.0e-5                        # → bar, [B]

    inlet_p_bar = total_p_bar(pred_inlet)
    outlet_p_bar = total_p_bar(pred_outlet)
    pred_dp = inlet_p_bar - outlet_p_bar
    per_sample_dp = (pred_dp - true_dp_bar) ** 2                  # [B]

    if sample_weights is not None:
        w = sample_weights.to(pred_random.device)
        w_sum = w.sum().clamp(min=1.0)
        field_loss = (per_sample_field * w).sum() / w_sum
        dp_loss = (per_sample_dp * w).sum() / w_sum
    else:
        field_loss = per_sample_field.mean()
        dp_loss = per_sample_dp.mean()

    total = field_loss + lambda_dp * dp_loss
    return total, {"field": float(field_loss), "dp": float(dp_loss),
                   "pred_dp_mean": float(pred_dp.mean()),
                   "true_dp_mean": float(true_dp_bar.mean())}
