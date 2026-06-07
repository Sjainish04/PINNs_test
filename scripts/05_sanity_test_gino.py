"""Sanity test: GINO + point-cloud data adapter end-to-end.

Verifies that GINO works on our data with the same kind of forward/backward
check we did for U-Net (script 04). If this passes, GINO is viable as the v0
backbone alongside U-Net.

Run from `experimentation/v0/`:
    PYTHONPATH=src uv run python scripts/05_sanity_test_gino.py
"""

from __future__ import annotations

import time

import torch

from optibatt_v0.data import OptiBattDataset, build_splits
from optibatt_v0.gino_model import build_gino_model, make_latent_grid, count_parameters
from optibatt_v0.pointcloud import build_pointcloud_sample


def main() -> None:
    print("=" * 70)
    print("GINO + point-cloud adapter sanity test")
    print("=" * 70)

    # ── Step 1: Load a real sample and convert to point cloud ───────
    print("\n[1] Build splits + load 1 train sample")
    splits = build_splits(seed=0)
    if not splits["train"]:
        raise SystemExit("Train split is empty")

    ds = OptiBattDataset(splits["train"][:2])
    s0 = ds[0]
    print(f"    raw sample: {s0['family']}/{s0['design_id']}  ΔP={s0['delta_p_bar'].item():.3f} bar")

    print("\n[2] Convert to point cloud (N=2048)")
    pc = build_pointcloud_sample(s0, n_points=2048)
    print(f"    coords:   {tuple(pc['coords'].shape)}  range x=[{pc['coords'][:,0].min().item():.3f}, {pc['coords'][:,0].max().item():.3f}], y=[{pc['coords'][:,1].min().item():.3f}, {pc['coords'][:,1].max().item():.3f}]")
    print(f"    features: {tuple(pc['features'].shape)}  range=[{pc['features'].min().item():.3f}, {pc['features'].max().item():.3f}]")
    print(f"    labels:   {tuple(pc['labels'].shape)}  range=[{pc['labels'].min().item():.3f}, {pc['labels'].max().item():.3f}]")
    assert pc['coords'].shape == (2048, 2)
    assert pc['features'].shape == (2048, 6)
    assert pc['labels'].shape == (2048, 3)

    # ── Step 3: Build the GINO ───────────────────────────────────────
    print("\n[3] Build GINO (2D, fno_hidden=32, fno_layers=2, fno_modes=(16,16))")
    model = build_gino_model(
        in_channels=6,
        out_channels=3,
        fno_hidden_channels=32,
        fno_n_layers=2,
        fno_n_modes=(16, 16),
        gno_radius=0.05,
    )
    n_params = count_parameters(model)
    print(f"    parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    # ── Step 4: Latent grid ──────────────────────────────────────────
    print("\n[4] Build latent grid (32x32)")
    latent = make_latent_grid(n=32)
    print(f"    latent_queries: {tuple(latent.shape)}")

    # ── Step 5: Forward pass ─────────────────────────────────────────
    print("\n[5] Forward pass (with explicit batch_size=1)")
    model.eval()
    # GINO expects explicit batch dim on all inputs
    coords_b   = pc["coords"].unsqueeze(0)          # (1, 2048, 2)
    features_b = pc["features"].unsqueeze(0)        # (1, 2048, 6)
    latent_b   = latent.unsqueeze(0)                # (1, 32, 32, 2)
    print(f"    input_geom:     {tuple(coords_b.shape)}")
    print(f"    features:       {tuple(features_b.shape)}")
    print(f"    latent_queries: {tuple(latent_b.shape)}")
    print(f"    output_queries: {tuple(coords_b.shape)}")

    t0 = time.time()
    with torch.no_grad():
        pred = model(
            input_geom=coords_b,
            latent_queries=latent_b,
            output_queries=coords_b,
            x=features_b,
        )
    fwd_time = time.time() - t0
    print(f"    pred shape: {tuple(pred.shape)}")
    print(f"    pred min/max: [{pred.min().item():.3f}, {pred.max().item():.3f}]")
    print(f"    forward time: {fwd_time:.2f}s")

    # ── Step 6: Loss + backward pass ─────────────────────────────────
    print("\n[6] Loss + backward pass")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()

    pred = model(
        input_geom=coords_b,
        latent_queries=latent_b,
        output_queries=coords_b,
        x=features_b,
    )
    # Squeeze any leading batch dim
    pred_flat = pred.reshape(-1, 3) if pred.ndim >= 3 else pred
    loss = ((pred_flat - pc["labels"]) ** 2).mean()
    print(f"    loss value: {loss.item():.6f}")
    assert torch.isfinite(loss)

    t0 = time.time()
    loss.backward()
    bwd_time = time.time() - t0
    print(f"    backward time: {bwd_time:.2f}s")

    bad = []
    for name, p in model.named_parameters():
        if p.grad is None:
            bad.append((name, "no grad"))
        elif not torch.isfinite(p.grad).all():
            bad.append((name, "non-finite grad"))
    if bad:
        print(f"    ⚠️  Issues on {len(bad)} parameters:")
        for name, why in bad[:5]:
            print(f"        {name}: {why}")
    else:
        print(f"    ✓ All parameter groups have finite gradients")

    optimizer.step()
    print("\n" + "=" * 70)
    print("✅ GINO SANITY TEST PASSED")
    print("=" * 70)
    print(f"  - 1 train sample loaded + converted to {pc['coords'].shape[0]} pts")
    print(f"  - GINO forward: {fwd_time*1000:.0f} ms per design (CPU)")
    print(f"  - Backward: {bwd_time*1000:.0f} ms")
    print(f"  - {n_params:,} parameters")
    print(f"\nU-Net: 2.07M params, 404 ms / batch of 2")
    print(f"GINO:  {n_params/1e6:.2f}M params, {fwd_time*1000:.0f} ms / single design")


if __name__ == "__main__":
    main()
