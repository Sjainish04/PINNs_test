"""Data loading for v0 ΔP-screening surrogate.

Per-design data is now organized at the project root under
`data/families/<family>/<design_id>/`:

  sample.npz                  - geometry + normalized fields (always present)
  design.npy                  - raw binary mask (sometimes; for solver input)
  cfd_solution/
    coarse_xy_solution.npz    - PHYSICAL UNITS (u, v in m/s, p_pa in Pa) at 256x256
    pressure_drop_report.json - ΔP in bar, computed two ways
    run_meta.json             - solver settings used
    solver_log.json           - per-iteration log
  viz.png                     - visualization

This module loads sample.npz (geometry) + cfd_solution (physical-unit labels)
together and provides train/val/test/test-OOD splits.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

from . import normalize


# ── Paths & constants ────────────────────────────────────────────────

PROJ_ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT = PROJ_ROOT / "data" / "families"

FAMILIES = ("A", "B", "C", "D")
HELD_OUT_FAMILY = "A"            # held-out family for the OOD generalization test

# Optional: designs to hold out as a separate "reference" validation set,
# never seen during training. Leave empty to skip the Test-REF split.
REFERENCE_IDS: tuple[str, ...] = ()

# Reference split counts (assumes 59 viable designs and 3 held-out references)
SPLIT_COUNTS = {
    "train":    37,
    "val":       6,
    "test_iid":  6,
    "test_ood":  7,
    "test_ref":  3,
}


# ── Per-design loaders ───────────────────────────────────────────────

@dataclass
class CfdLabels:
    """Physical-unit CFD labels for one design."""
    u: np.ndarray            # (256, 256) m/s
    v: np.ndarray            # (256, 256) m/s
    p_pa: np.ndarray         # (256, 256) Pa
    total_p_pa: np.ndarray   # (256, 256) Pa (p_pa + 0.5*rho*speed²)
    speed: np.ndarray        # (256, 256) m/s
    mask: np.ndarray         # (256, 256) bool — fluid region
    inlet_mask: np.ndarray   # (256, 256) bool — auto-detected by solver
    outlet_mask: np.ndarray  # (256, 256) bool
    delta_p_bar_edge: float  # ΔP from edge-only method
    delta_p_bar_patch: float # ΔP from entire-patch method


def load_cfd_labels(design_dir: Path) -> CfdLabels:
    """Load physical-unit CFD labels for one design."""
    sol = np.load(design_dir / "cfd_solution" / "coarse_xy_solution.npz")
    rep = json.loads((design_dir / "cfd_solution" / "pressure_drop_report.json").read_text())
    edge = next(m for m in rep["methods"] if m["method"] == "edge_only_leftmost_port_cells")
    patch = next(m for m in rep["methods"] if m["method"] == "entire_inlet_outlet_patches")
    return CfdLabels(
        u=sol["u"].astype(np.float32),
        v=sol["v"].astype(np.float32),
        p_pa=sol["p_pa"].astype(np.float32),
        total_p_pa=sol["total_pressure_pa"].astype(np.float32),
        speed=sol["speed"].astype(np.float32),
        mask=sol["mask"].astype(bool),
        inlet_mask=sol["inlet_mask"].astype(bool),
        outlet_mask=sol["outlet_mask"].astype(bool),
        delta_p_bar_edge=float(edge["delta_p_bar"]),
        delta_p_bar_patch=float(patch["delta_p_bar"]),
    )


def load_geometry(design_dir: Path) -> dict[str, np.ndarray]:
    """Load geometry inputs from sample.npz (per-design)."""
    s = np.load(design_dir / "sample.npz")
    out = {}
    for k in ("design", "battery_layout", "inlet_mask", "outlet_mask",
              "initial_temp", "heat_source"):
        out[k] = s[k].astype(np.float32)
    return out


def flip_sample_horizontal(sample: dict) -> dict:
    """Mirror an OptiBattDataset sample horizontally (along x-axis).

    Physics is reflection-invariant if we also negate the x-velocity (u).
    Pressure is a scalar and y-velocity v is unchanged.
    """
    out = dict(sample)
    # Spatial tensors (last dim is W): flip
    for k in (
        "input", "target", "fluid_mask", "battery_layout",
        "solver_inlet_mask", "solver_outlet_mask",
        "u_raw", "v_raw", "p_pa_raw", "speed_raw",
    ):
        if k in out and isinstance(out[k], torch.Tensor):
            out[k] = torch.flip(out[k], dims=[-1])

    # Negate x-velocity (channel 0 of `target`; raw u field)
    if "target" in out:
        t = out["target"].clone()
        t[0] = -t[0]
        out["target"] = t
    if "u_raw" in out:
        out["u_raw"] = -out["u_raw"]
    return out


def compute_sdf(fluid_mask: np.ndarray) -> np.ndarray:
    """Signed distance field from a binary fluid mask.

    Positive inside the fluid region (distance to nearest wall),
    negative outside (distance to nearest fluid cell), in pixel units.
    """
    binary = fluid_mask > 0.5
    if binary.all():
        return np.full_like(fluid_mask, float(max(fluid_mask.shape)), dtype=np.float32)
    if not binary.any():
        return np.full_like(fluid_mask, -float(max(fluid_mask.shape)), dtype=np.float32)
    inside = distance_transform_edt(binary)
    outside = distance_transform_edt(~binary)
    return (inside - outside).astype(np.float32)


def load_shared_masks(family: str) -> dict[str, np.ndarray]:
    """Load the family-shared masks (battery_cells, inlet, outlet, bolts, design_space).

    These are the SAME for every design in the family — they define the template
    that channel patterns vary within.
    """
    shared_dir = DATA_ROOT / family / "_shared_masks"
    out = {}
    for name in ("battery_cells", "inlet", "outlet", "bolts", "design_space"):
        p = shared_dir / f"{name}.npy"
        if p.exists():
            out[name] = np.load(p).astype(np.float32)
    return out


# ── Dataset enumeration ──────────────────────────────────────────────

def family_of(design_id: str) -> str:
    """Infer family from design_id (a_*_layout → A, B-* → B, C-C-* → C, D-C-* → D)."""
    if design_id.startswith("a_") and "_layout" in design_id:
        return "A"
    if design_id.startswith("B-"):
        return "B"
    if design_id.startswith("C-C-"):
        return "C"
    if design_id.startswith("D-C-"):
        return "D"
    raise ValueError(f"Cannot determine family for design_id: {design_id!r}")


def _load_broken_ids_from_manifest() -> set[str]:
    """Read data/MANIFEST.csv and return the set of design_ids flagged with an issue.

    Returns an empty set if the manifest doesn't exist (e.g., before verification
    has been run). When the manifest is present, the `issue` column being
    non-empty marks the design as unphysical / not viable for training.
    """
    import csv
    manifest = DATA_ROOT.parent / "MANIFEST.csv"
    if not manifest.exists():
        return set()
    broken: set[str] = set()
    with manifest.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            issue = row.get("issue", "").strip()
            if issue:
                broken.add(row["design_id"])
    return broken


def list_design_dirs(
    require_cfd: bool = True,
    viable_only: bool = True,
) -> dict[str, list[Path]]:
    """List all design directories, grouped by family.

    Args:
      require_cfd: only return designs that have `cfd_solution/coarse_xy_solution.npz`.
      viable_only: also skip designs flagged with an `issue` in `MANIFEST.csv`
                   (designs with unphysical / numerically-blown-up CFD labels).
    """
    broken = _load_broken_ids_from_manifest() if viable_only else set()
    out: dict[str, list[Path]] = {f: [] for f in FAMILIES}
    for family in FAMILIES:
        fam_dir = DATA_ROOT / family
        if not fam_dir.exists():
            continue
        for design_dir in sorted(d for d in fam_dir.iterdir()
                                 if d.is_dir() and not d.name.startswith("_")):
            if require_cfd:
                if not (design_dir / "cfd_solution" / "coarse_xy_solution.npz").exists():
                    continue
            if design_dir.name in broken:
                continue
            out[family].append(design_dir)
    return out


def compute_sample_weights(
    design_dirs: Sequence[Path],
    bin_edges: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.75, 1.0, float("inf")),
    smoothing: float = 1.0,
) -> dict[str, float]:
    """Compute per-design sample weights based on inverse-frequency in ΔP bins.

    Designs with rare ΔP values get higher weight. Smoothing prevents extreme
    weights from very-low-count bins. Weights are normalized so the mean
    weight across `design_dirs` is 1.0.

    Returns a dict: design_id → weight (float).
    """
    # Load each design's edge-only ΔP from cfd_solution
    dp_by_id: dict[str, float] = {}
    for d in design_dirs:
        try:
            rep = json.loads((d / "cfd_solution" / "pressure_drop_report.json").read_text())
            edge = next(m for m in rep["methods"] if m["method"] == "edge_only_leftmost_port_cells")
            dp_by_id[d.name] = float(edge["delta_p_bar"])
        except Exception:
            dp_by_id[d.name] = 0.5   # fall-back: median-ish

    # Assign each design to a bin
    def bin_of(dp: float) -> int:
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] <= dp < bin_edges[i + 1]:
                return i
        return len(bin_edges) - 2

    bin_assignment: dict[str, int] = {did: bin_of(dp) for did, dp in dp_by_id.items()}
    bin_counts: dict[int, int] = {}
    for b in bin_assignment.values():
        bin_counts[b] = bin_counts.get(b, 0) + 1

    # Raw inverse-frequency weights (smoothed)
    raw_weights = {did: 1.0 / (bin_counts[b] + smoothing)
                   for did, b in bin_assignment.items()}
    # Normalize so mean weight = 1
    mean_w = sum(raw_weights.values()) / max(len(raw_weights), 1)
    return {did: w / mean_w for did, w in raw_weights.items()}


class HFlipAugmented(Dataset):
    """Wrap an `OptiBattDataset` and apply random horizontal flip per sample."""

    def __init__(self, base: Dataset, flip_prob: float = 0.5, seed: int = 0) -> None:
        self.base = base
        self.flip_prob = flip_prob
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        s = self.base[idx]
        if self.rng.random() < self.flip_prob:
            s = flip_sample_horizontal(s)
        return s


def build_splits(seed: int = 0, viable_only: bool = True) -> dict[str, list[Path]]:
    """Build train/val/test splits with an optional held-out reference set.

    Splits:
      - Test-REF:  designs listed in `REFERENCE_IDS` (empty by default)
      - Test-OOD:  all viable designs in `HELD_OUT_FAMILY`
      - Test-IID:  2 each from the remaining families
      - Val:       2 each from the remaining families
      - Train:     all other viable designs in the remaining families

    With `viable_only=True` (default), designs flagged in MANIFEST.csv are excluded.
    """
    rng = np.random.default_rng(seed)
    by_family = list_design_dirs(require_cfd=True, viable_only=viable_only)

    splits = {"train": [], "val": [], "test_iid": [], "test_ood": [], "test_ref": []}

    # Test-OOD = all Type A
    splits["test_ood"] = list(by_family[HELD_OUT_FAMILY])

    # Extract references from B/C/D family pools (none are Type A)
    ref_dirs = []
    for fam in ("B", "C", "D"):
        keep = []
        for d in by_family[fam]:
            if d.name in REFERENCE_IDS:
                ref_dirs.append(d)
            else:
                keep.append(d)
        by_family[fam] = keep
    # Sort references in canonical order so reports are stable
    splits["test_ref"] = sorted(ref_dirs, key=lambda p: REFERENCE_IDS.index(p.name))

    # Remaining B/C/D feed into Train/Val/Test-IID
    for fam in ("B", "C", "D"):
        items = by_family[fam]
        idx = rng.permutation(len(items))
        shuffled = [items[i] for i in idx]
        splits["test_iid"].extend(shuffled[:2])
        splits["val"].extend(shuffled[2:4])
        splits["train"].extend(shuffled[4:])
    return splits


# ── PyTorch Dataset ──────────────────────────────────────────────────

class OptiBattDataset(Dataset):
    """Per-design dataset returning (geometry tensors, OC scalars, labels).

    Use this for training the v0 ΔP-screening surrogate. Returns a dict so
    downstream code can pick exactly the channels it needs.

    OC inputs are baked into the sample as broadcast channels. For v0 we train
    at fixed OCs; the model sees constant OC channels but the API surface is
    forward-compatible with varied OCs.
    """

    # Default training OCs (raw values, normalized at sample-build time)
    OC_TRAINING = {
        "v_inlet":    2.266357052749891,   # m/s
        "T_coolant":  25.0,                # °C
    }

    def __init__(
        self,
        design_dirs: Sequence[Path],
        sample_weights: dict[str, float] | None = None,
    ) -> None:
        self.design_dirs = list(design_dirs)
        self.sample_weights = sample_weights or {}
        self._cache: dict[int, dict] = {}   # cache loaded samples (64 fit easily in RAM)

    def __len__(self) -> int:
        return len(self.design_dirs)

    def __getitem__(self, idx: int) -> dict:
        if idx in self._cache:
            return self._cache[idx]

        design_dir = self.design_dirs[idx]
        design_id = design_dir.name
        family = family_of(design_id)

        geom = load_geometry(design_dir)
        labels = load_cfd_labels(design_dir)

        sdf = compute_sdf(geom["design"])

        # Normalize OC scalars to [0, 1] and broadcast as constant channels.
        H, W = geom["design"].shape
        oc_v_inlet = normalize.normalize_oc_scalar(self.OC_TRAINING["v_inlet"], "v_inlet")
        oc_T_coolant = normalize.normalize_oc_scalar(self.OC_TRAINING["T_coolant"], "T_coolant")

        # Build the 7-channel input tensor in the canonical order matching `model.UNet`.
        input_chw = torch.from_numpy(np.stack([
            geom["design"],                                            # ch 0
            geom["battery_layout"],                                    # ch 1
            geom["inlet_mask"],                                        # ch 2
            geom["outlet_mask"],                                       # ch 3
            sdf / normalize.SCALE_SDF,                                 # ch 4 (normalized)
            np.full((H, W), oc_v_inlet, dtype=np.float32),             # ch 5
            np.full((H, W), oc_T_coolant, dtype=np.float32),           # ch 6
        ], axis=0))

        # Output target tensor (3 channels) — normalized.
        target_chw = torch.from_numpy(np.stack([
            labels.u / normalize.SCALE_VELOCITY,
            labels.v / normalize.SCALE_VELOCITY,
            labels.p_pa / normalize.SCALE_PRESSURE,
        ], axis=0))

        sample = {
            "design_id": design_id,
            "family": family,
            # Model-ready tensors
            "input":  input_chw,          # [7, 256, 256] float32 normalized
            "target": target_chw,         # [3, 256, 256] float32 normalized
            # Masks (raw, not normalized)
            "fluid_mask":         torch.from_numpy(labels.mask.astype(np.float32)),
            "battery_layout":     torch.from_numpy(geom["battery_layout"]),
            "solver_inlet_mask":  torch.from_numpy(labels.inlet_mask.astype(np.float32)),
            "solver_outlet_mask": torch.from_numpy(labels.outlet_mask.astype(np.float32)),
            # Raw labels (physical units)
            "u_raw":     torch.from_numpy(labels.u),
            "v_raw":     torch.from_numpy(labels.v),
            "p_pa_raw":  torch.from_numpy(labels.p_pa),
            "speed_raw": torch.from_numpy(labels.speed),
            # Scalar labels (bar)
            "delta_p_bar":       torch.tensor(labels.delta_p_bar_edge, dtype=torch.float32),
            "delta_p_bar_patch": torch.tensor(labels.delta_p_bar_patch, dtype=torch.float32),
            # Per-sample weight for loss weighting (defaults to 1.0)
            "sample_weight":     torch.tensor(self.sample_weights.get(design_id, 1.0),
                                              dtype=torch.float32),
        }
        self._cache[idx] = sample
        return sample
