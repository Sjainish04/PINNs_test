"""Normalization for v0 model inputs and outputs.

Goal: keep tensors roughly in [-1, 1] so the model trains stably. Scales are
chosen from the actual data range observed in `MANIFEST.csv`:
  - speed_max across 64 designs: typically 2-10 m/s, with outliers up to 20
  - p_pa across 64 designs: typically 10k-200k Pa, with outliers up to ~9 MPa
  - SDF in pixels: range roughly [-256, 256] for our 256x256 grids

Out-of-range tensors are NOT clamped at normalization time — the model sees
whatever scale we give it. Outliers (the 6 numerical-blowup designs, before
rescue) would propagate as large values. That's the right behavior for now.
"""

from __future__ import annotations

import torch

# Field normalization scales (will divide raw values by these)
SCALE_VELOCITY = 5.0           # m/s — healthy speed_max range is 2-8
SCALE_PRESSURE = 50000.0       # Pa — healthy p_pa range is 10k-150k
SCALE_SDF = 128.0              # pixels — half the grid size

# OC envelope
OC_RANGES = {
    "v_inlet": (1.5, 3.0),        # m/s
    "T_coolant": (20.0, 30.0),    # °C
    "T_battery_initial": (25.0, 60.0),
    "Q_pack": (500.0, 3000.0),
}


def normalize_velocity(x: torch.Tensor) -> torch.Tensor:
    return x / SCALE_VELOCITY


def denormalize_velocity(x: torch.Tensor) -> torch.Tensor:
    return x * SCALE_VELOCITY


def normalize_pressure(x: torch.Tensor) -> torch.Tensor:
    return x / SCALE_PRESSURE


def denormalize_pressure(x: torch.Tensor) -> torch.Tensor:
    return x * SCALE_PRESSURE


def normalize_sdf(x: torch.Tensor) -> torch.Tensor:
    return x / SCALE_SDF


def normalize_oc_scalar(value: float, name: str) -> float:
    """Normalize an OC scalar to [0, 1] using its declared envelope."""
    lo, hi = OC_RANGES[name]
    return (value - lo) / (hi - lo)


def denormalize_oc_scalar(value: float, name: str) -> float:
    lo, hi = OC_RANGES[name]
    return value * (hi - lo) + lo
