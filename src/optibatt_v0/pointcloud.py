"""Convert raster geometry + CFD labels to point-cloud format for GINO.

GINO consumes:
  input_geom  : (N, 2) — XY coordinates of input points, normalized to [0, 1]
  features    : (N, in_channels) — per-point features
  output_queries: (N_out, 2) — XY where predictions are produced
  labels      : (N_out, out_channels) — supervised target at each query point

For our problem we sample fluid-region pixels uniformly. Coordinates are
normalized by dividing pixel indices by (W - 1) and (H - 1) so they land in
[0, 1]. The same coordinate system is used for the GINO latent grid.
"""

from __future__ import annotations

import numpy as np
import torch


def sample_fluid_points(
    fluid_mask: np.ndarray,           # (H, W) bool/float, fluid where > 0.5
    n_points: int = 2048,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample n_points from the fluid region.

    Returns:
      - coords_normalized: (n_points, 2) float32 in [0, 1] (x first, then y)
      - pixel_indices:     (n_points, 2) int64 (row, col) — for sampling rasters
    """
    H, W = fluid_mask.shape
    rng = np.random.default_rng(seed)
    fluid_pixels = np.argwhere(fluid_mask > 0.5)   # (n_fluid, 2) — (row, col)
    n_fluid = len(fluid_pixels)
    if n_fluid == 0:
        raise ValueError("Fluid mask has no fluid cells")
    n_take = min(n_points, n_fluid)
    sel = rng.choice(n_fluid, size=n_take, replace=(n_fluid < n_points))
    pix = fluid_pixels[sel]                          # (n_take, 2)
    rows = pix[:, 0]
    cols = pix[:, 1]
    coords = np.stack([
        cols.astype(np.float32) / (W - 1),           # x in [0, 1]
        rows.astype(np.float32) / (H - 1),           # y in [0, 1]
    ], axis=1)
    return coords, pix


def sample_raster_at_points(raster: np.ndarray, pixel_indices: np.ndarray) -> np.ndarray:
    """Lookup raster values at given (row, col) pixel indices.

    Args:
      raster: (H, W) array.
      pixel_indices: (N, 2) int64 (row, col).
    Returns:
      (N,) float32.
    """
    return raster[pixel_indices[:, 0], pixel_indices[:, 1]].astype(np.float32)


def find_edge_only_pixels(port_mask: np.ndarray) -> np.ndarray:
    """Return pixel indices (row, col) of the leftmost-column cells of a port.

    Used for the edge-only ΔP method (surface-average total pressure across
    just the inlet/outlet edge column).
    Returns shape (n_edge, 2) int64. Empty if port_mask has no cells.
    """
    ys, xs = np.where(port_mask > 0.5)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    x_min = int(xs.min())
    sel = xs == x_min
    return np.stack([ys[sel], np.full(sel.sum(), x_min)], axis=1).astype(np.int64)


def build_pointcloud_sample_with_edges(
    sample: dict,
    n_random: int = 2048,
    seed: int = 0,
) -> dict:
    """Sample n_random fluid points PLUS all inlet/outlet edge cells.

    Output dict has:
      - coords (N, 2), features (N, 6), labels (N, 3) — concatenated:
            [random fluid points (n_random),
             inlet edge cells (n_inlet),
             outlet edge cells (n_outlet)]
      - n_random, n_inlet, n_outlet, total_n: ints for slicing the output
      - true_dp_bar: ground truth ΔP

    The edge cells are appended deterministically (same indices every call for
    a given design — only the random fluid sample varies with seed).
    """
    fluid_mask = sample["fluid_mask"].cpu().numpy()
    H, W = fluid_mask.shape

    # Random fluid points
    coords_r, pix_r = sample_fluid_points(fluid_mask, n_points=n_random, seed=seed)

    # Inlet/outlet edge cells (from the SAME solver-derived masks the labels used)
    inlet_mask  = sample["solver_inlet_mask"].cpu().numpy()
    outlet_mask = sample["solver_outlet_mask"].cpu().numpy()
    pix_in = find_edge_only_pixels(inlet_mask)
    pix_out = find_edge_only_pixels(outlet_mask)

    # If a port has no edge cells, fall back to all port cells. Avoids div-by-zero
    # for designs where the edge-only restriction would leave zero cells.
    if len(pix_in) == 0:
        ys, xs = np.where(inlet_mask > 0.5)
        pix_in = np.stack([ys, xs], axis=1).astype(np.int64)
    if len(pix_out) == 0:
        ys, xs = np.where(outlet_mask > 0.5)
        pix_out = np.stack([ys, xs], axis=1).astype(np.int64)

    def coords_from_pix(pix):
        return np.stack([
            pix[:, 1].astype(np.float32) / (W - 1),
            pix[:, 0].astype(np.float32) / (H - 1),
        ], axis=1)

    coords_in = coords_from_pix(pix_in)
    coords_out = coords_from_pix(pix_out)

    # Concat
    pix_all = np.concatenate([pix_r, pix_in, pix_out], axis=0)
    coords_all = np.concatenate([coords_r, coords_in, coords_out], axis=0)

    input_chw = sample["input"].cpu().numpy()
    feats_all = np.stack([
        sample_raster_at_points(input_chw[1], pix_all),
        sample_raster_at_points(input_chw[2], pix_all),
        sample_raster_at_points(input_chw[3], pix_all),
        sample_raster_at_points(input_chw[4], pix_all),
        sample_raster_at_points(input_chw[5], pix_all),
        sample_raster_at_points(input_chw[6], pix_all),
    ], axis=1)

    target_chw = sample["target"].cpu().numpy()
    labels_all = np.stack([
        sample_raster_at_points(target_chw[0], pix_all),
        sample_raster_at_points(target_chw[1], pix_all),
        sample_raster_at_points(target_chw[2], pix_all),
    ], axis=1)

    return {
        "design_id": sample["design_id"],
        "family": sample["family"],
        "coords":   torch.from_numpy(coords_all),
        "features": torch.from_numpy(feats_all),
        "labels":   torch.from_numpy(labels_all),
        "n_random": n_random,
        "n_inlet":  len(pix_in),
        "n_outlet": len(pix_out),
        "delta_p_bar": sample["delta_p_bar"],
    }


def build_pointcloud_sample(
    sample: dict,
    n_points: int = 2048,
    seed: int = 0,
) -> dict:
    """Convert a `OptiBattDataset.__getitem__` sample to GINO point-cloud format.

    Input sample is the dict returned by `OptiBattDataset` (with raw fields).
    Output dict has:
      - coords: (N, 2) float32 in [0, 1]
      - features: (N, 6) float32 per-point input features
      - labels: (N, 3) float32 normalized (u, v, p) at each point
      - design_id, family: pass-through metadata
    """
    # Pull arrays from torch tensors (sample fields are torch.Tensor)
    fluid_mask = sample["fluid_mask"].cpu().numpy()
    coords, pix = sample_fluid_points(fluid_mask, n_points=n_points, seed=seed)

    # Per-point features come from the U-Net's 7-channel input minus the design mask
    # itself (which is implicit because we only sample fluid points):
    #   ch 0: battery_layout
    #   ch 1: inlet_mask
    #   ch 2: outlet_mask
    #   ch 3: SDF (normalized)
    #   ch 4: v_inlet (broadcast scalar, already normalized)
    #   ch 5: T_coolant broadcast
    input_chw = sample["input"].cpu().numpy()          # (7, H, W)
    # Channels in input_chw: 0=design, 1=battery_layout, 2=inlet, 3=outlet, 4=sdf, 5=v_in, 6=T_c
    feat_per_pt = np.stack([
        sample_raster_at_points(input_chw[1], pix),
        sample_raster_at_points(input_chw[2], pix),
        sample_raster_at_points(input_chw[3], pix),
        sample_raster_at_points(input_chw[4], pix),
        sample_raster_at_points(input_chw[5], pix),
        sample_raster_at_points(input_chw[6], pix),
    ], axis=1)  # (N, 6)

    target_chw = sample["target"].cpu().numpy()       # (3, H, W) normalized (u, v, p)
    labels_per_pt = np.stack([
        sample_raster_at_points(target_chw[0], pix),
        sample_raster_at_points(target_chw[1], pix),
        sample_raster_at_points(target_chw[2], pix),
    ], axis=1)  # (N, 3)

    return {
        "design_id": sample["design_id"],
        "family": sample["family"],
        "coords":   torch.from_numpy(coords),
        "features": torch.from_numpy(feat_per_pt),
        "labels":   torch.from_numpy(labels_per_pt),
        "delta_p_bar": sample["delta_p_bar"],
    }
