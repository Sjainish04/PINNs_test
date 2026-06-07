"""GINO model wrapper for v0 ΔP screening surrogate.

GINO (Li et al., NeurIPS 2023) is a geometry-aware neural operator:
  - GNO encoder maps a point cloud + per-point features to a regular latent grid
  - FNO operates on the latent grid via spectral convolution
  - GNO decoder maps the latent grid back to a query point cloud

For our problem:
  Input  point cloud: ~2048 points sampled from a design's fluid region
  Input  features:    6 channels (battery_layout, inlet_mask, outlet_mask, SDF,
                                  v_inlet, T_coolant) — same as U-Net minus the
                                  raster mask itself (which is implicit in the
                                  point cloud)
  Latent grid:        regular 32x32 grid over the unit square (normalized coords)
  Output queries:     same as input point cloud (we predict at every input point)
  Outputs:            3 channels (u, v, p) per point, in normalized units
"""

from __future__ import annotations

import torch
import torch.nn as nn
from neuralop.models import GINO


def build_gino_model(
    in_channels: int = 6,
    out_channels: int = 3,
    fno_hidden_channels: int = 32,
    fno_n_layers: int = 2,
    fno_n_modes: tuple[int, int] = (16, 16),
    gno_radius: float = 0.05,
) -> GINO:
    """Build a 2D GINO sized for our 58-sample regime.

    Uses `nonlinear_kernelonly` for both GNO encoder/decoder transforms: an MLP
    consumes (relative_coords, feature) per neighbor and outputs a transformed
    feature, then we sum over neighbors. Avoids the dim-matching constraint of
    the `linear` transform (which multiplies features by something of the same
    dimension as the features, requiring careful alignment).
    """
    return GINO(
        in_channels=in_channels,
        out_channels=out_channels,
        gno_coord_dim=2,
        fno_n_modes=fno_n_modes,
        fno_hidden_channels=fno_hidden_channels,
        fno_in_channels=fno_hidden_channels,    # FNO operates at its hidden width
        fno_n_layers=fno_n_layers,
        in_gno_radius=gno_radius,
        out_gno_radius=gno_radius,
        in_gno_transform_type="nonlinear_kernelonly",
        out_gno_transform_type="nonlinear_kernelonly",
        gno_use_open3d=False,            # open3d not installed
        gno_use_torch_scatter=False,     # torch_scatter not installed
    )


def make_latent_grid(n: int = 32, device: torch.device | None = None) -> torch.Tensor:
    """Build the regular latent grid for GINO's FNO layer.

    Coordinates are in [0, 1] — matches our normalized point-cloud convention.
    Returns shape (n, n, 2) — GINO infers grid dims from this shape.
    """
    xs = torch.linspace(0, 1, n)
    ys = torch.linspace(0, 1, n)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1)   # (n, n, 2)
    if device is not None:
        grid = grid.to(device)
    return grid


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
