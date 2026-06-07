"""Differentiable surrogate for 2D incompressible Navier–Stokes screening.

Modules:
    data        — per-design NPZ loading, dataset splits, OptiBattDataset
    normalize   — input/output normalization scales
    model       — U-Net architecture (geometry raster → field prediction)
    gino_model  — GINO (Geometry-Informed Neural Operator) wrapper
    pointcloud  — raster → point-cloud sampling for GINO
    losses      — masked field MSE + differentiable ΔP loss
    metrics     — field RMSE, edge-only ΔP, pass/fail accuracy
"""
