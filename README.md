# dp-surrogate

Differentiable surrogate for 2D incompressible Navier–Stokes screening on
geometry-conditioned designs. Compares a U-Net (raster-domain) and a GINO
(geometry-informed neural operator on point clouds), both trained to predict
the steady-state (u, v, p) field from a binary design mask and operating
conditions, and supervised jointly on field MSE and a differentiable
pressure-drop (ΔP) loss.

The goal is a fast, differentiable proxy for a costly CFD solve, so that
ΔP screening of candidate designs can be done in milliseconds per design and
gradients flow cleanly through to design parameters for downstream
optimization or generative work.

## What's in here

- **U-Net surrogate** (`src/optibatt_v0/model.py`) — 4-level residual U-Net
  with GroupNorm + SiLU. Takes a 7-channel raster input (design mask, port
  masks, SDF, broadcast OC scalars), predicts a 3-channel (u, v, p) output
  at the input resolution. ~2.1 M params at `base_channels=16`.

- **GINO surrogate** (`src/optibatt_v0/gino_model.py`) — wraps
  `neuralop.models.GINO` with `nonlinear_kernelonly` GNO transforms.
  Takes ~2 k fluid-region points + per-point features, lifts to a 32×32
  latent grid, runs an FNO in between, decodes back to the point cloud.
  ~0.6 M params.

- **Edge-only ΔP loss** (`src/optibatt_v0/losses.py`) — ΔP is computed as a
  surface average of total pressure at just the leftmost cell column of the
  inlet and outlet ports, in bar. The implementation is autograd-clean, so
  it can be added to the field MSE as a supervised loss term that directly
  optimizes the screening metric. Combined loss = `field_MSE + λ · (Δ̂P − ΔP)²`.

- **Sample-importance weighting** (`src/optibatt_v0/data.py`) —
  inverse-frequency weights over ΔP bins, so rare designs in the
  high/low-ΔP tail get more weight per gradient step.

- **5-seed ensembling** (`scripts/08_train_ensembles.py`) — sequential
  retraining across seeds, ensemble mean used at eval time, per-seed std
  as a cheap uncertainty proxy.

- **Held-out reference set** (optional) — `REFERENCE_IDS` in `data.py` lets
  you mark a small set of designs to hold out entirely from train/val/test
  and report on separately (`Test-REF` in the evaluator). Leave empty to skip.

## Layout

```
.
├── pyproject.toml
├── src/optibatt_v0/
│   ├── data.py         per-design NPZ loader, splits, OptiBattDataset
│   ├── normalize.py    velocity / pressure / SDF / OC scales
│   ├── model.py        U-Net
│   ├── gino_model.py   GINO wrapper + latent grid
│   ├── pointcloud.py   raster → point cloud + edge-cell lookups
│   ├── losses.py       weighted masked field MSE + differentiable ΔP loss
│   └── metrics.py      field RMSE, edge-only ΔP, pass/fail accuracy
└── scripts/
    ├── 04_sanity_test_unet.py    dataset round-trip + 1-batch overfit
    ├── 05_sanity_test_gino.py    same for GINO
    ├── 06_train_unet.py          single-seed U-Net training
    ├── 07_train_gino.py          single-seed GINO training
    ├── 08_train_ensembles.py     5-seed driver
    └── 09_ensemble_eval.py       ensemble mean + per-seed std, Test-IID / OOD / REF
```

(Scripts 01–03 — CFD label generation — are not included; this repo
assumes you have pre-computed CFD labels in the expected layout, see below.)

## Data layout expected

Per-design data is read from `data/families/<family>/<design_id>/`:

```
sample.npz                  geometry + normalized fields
cfd_solution/
    coarse_xy_solution.npz  PHYSICAL UNITS (u, v in m/s, p_pa in Pa) at 256×256
    pressure_drop_report.json
    run_meta.json
    solver_log.json
```

A `data/MANIFEST.csv` at the data root lets you flag designs with an
`issue` column to exclude them from training (numerical blow-ups, etc.).

## Quickstart

```bash
uv sync                                              # install deps
uv run python scripts/04_sanity_test_unet.py         # quick forward-pass + overfit check
uv run python scripts/06_train_unet.py               # train single U-Net seed
uv run python scripts/07_train_gino.py               # train single GINO seed
uv run python scripts/08_train_ensembles.py          # 5+5 seed ensemble
uv run python scripts/09_ensemble_eval.py            # evaluate ensembles
```

## Design choices worth flagging

- **Loss weighting**: pressure channel gets a 3× weight in the field MSE
  because its dynamic range across the dataset is larger than the velocity
  channels. The combined loss adds `λ_DP × (Δ̂P − ΔP)²` with `λ_DP = 1.0`
  by default — higher values destabilized U-Net by letting it game the
  few-pixel ΔP computation.
- **Horizontal-flip augmentation** is applied to U-Net training only
  (`HFlipAugmented`); it negates u and mirrors all spatial tensors. Physics
  is reflection-invariant given that negation.
- **GINO batched training** is not native to `neuralop.models.GINO`'s
  neighbor search; `07_train_gino.py` runs at `batch_size=1`.
- **Channel order matters**: the 7-channel U-Net input and 6-channel GINO
  feature vector are documented in their respective module docstrings.
  GINO's 6 features mirror the U-Net's input minus the design-mask raster
  (implicit because GINO only samples fluid pixels).

## What this is NOT

- Not a generator — the repo only handles forward prediction. A generator
  that proposes designs (diffusion / flow-matching / topology optimization)
  is out of scope and would consume this surrogate's gradients as a guide.
- Not a thermal model — only the hydrodynamic (u, v, p) head is trained.
- Not a full-resolution unsteady solver — predictions are steady-state
  fields on a 256×256 grid.
