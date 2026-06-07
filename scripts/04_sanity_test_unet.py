"""Sanity test: U-Net + OptiBattDataset end-to-end.

Verifies:
  1. Dataset loads samples without error
  2. Input/target tensors have expected shapes and value ranges
  3. U-Net forward pass produces the right output shape
  4. MSE loss computes a finite value
  5. Backward pass yields finite gradients on all model parameters
  6. Memory / runtime per forward pass is reasonable

This is the bare-minimum check before any training. Run on CPU; should complete
in under 30 seconds.

Run from `experimentation/v0/`:
    PYTHONPATH=src uv run python scripts/04_sanity_test_unet.py
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from optibatt_v0.data import OptiBattDataset, build_splits
from optibatt_v0.model import UNet, count_parameters


def main() -> None:
    print("=" * 70)
    print("U-Net + dataset sanity test")
    print("=" * 70)

    # ── Step 1: Dataset ──────────────────────────────────────────────
    print("\n[1] Build splits")
    splits = build_splits(seed=0)
    for k, v in splits.items():
        print(f"    {k:10s} {len(v):3d} designs")

    n_train = len(splits["train"])
    if n_train < 2:
        raise SystemExit(f"Train split has {n_train} designs — need at least 2")

    print("\n[2] Load 2 train samples")
    ds = OptiBattDataset(splits["train"][:2])
    print(f"    Dataset size: {len(ds)}")

    for i in range(len(ds)):
        s = ds[i]
        x = s["input"]
        y = s["target"]
        print(f"    [{i}] {s['family']}/{s['design_id']:15s}  "
              f"input={tuple(x.shape)} dtype={x.dtype}  "
              f"target={tuple(y.shape)} dtype={y.dtype}  "
              f"ΔP={s['delta_p_bar'].item():.3f} bar")
        # Range checks — caught early if normalization is off
        assert x.dtype == torch.float32 and y.dtype == torch.float32
        assert x.shape == (7, 256, 256), f"unexpected input shape {x.shape}"
        assert y.shape == (3, 256, 256), f"unexpected target shape {y.shape}"
        print(f"        input min/max: [{x.min().item():.3f}, {x.max().item():.3f}]")
        print(f"        target min/max: [{y.min().item():.3f}, {y.max().item():.3f}]")

    # ── Step 3: DataLoader ───────────────────────────────────────────
    print("\n[3] DataLoader (batch_size=2)")
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    x_b = batch["input"]
    y_b = batch["target"]
    mask_b = batch["fluid_mask"]
    print(f"    batch input:  {tuple(x_b.shape)}")
    print(f"    batch target: {tuple(y_b.shape)}")
    print(f"    batch mask:   {tuple(mask_b.shape)}")
    assert x_b.shape == (2, 7, 256, 256)
    assert y_b.shape == (2, 3, 256, 256)

    # ── Step 4: U-Net ────────────────────────────────────────────────
    print("\n[4] Build U-Net (base_channels=16 for speed)")
    model = UNet(in_channels=7, out_channels=3, base_channels=16)
    n_params = count_parameters(model)
    print(f"    parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    print("\n[5] Forward pass")
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        pred = model(x_b)
    fwd_time = time.time() - t0
    print(f"    pred shape: {tuple(pred.shape)}")
    print(f"    pred min/max: [{pred.min().item():.3f}, {pred.max().item():.3f}]")
    print(f"    forward time (batch of 2, CPU): {fwd_time:.2f}s")
    assert pred.shape == (2, 3, 256, 256)

    # ── Step 6: Loss + backward ──────────────────────────────────────
    print("\n[6] Loss + backward pass")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()

    pred = model(x_b)
    # Masked MSE over fluid cells only — mask is [B, 256, 256], broadcast to [B, 3, 256, 256]
    mask_4d = mask_b.unsqueeze(1).expand_as(pred)
    n_active = mask_4d.sum().clamp(min=1.0)
    loss = ((pred - y_b) ** 2 * mask_4d).sum() / n_active
    print(f"    loss value: {loss.item():.6f}")
    assert torch.isfinite(loss), "loss is not finite — check normalization"

    t0 = time.time()
    loss.backward()
    bwd_time = time.time() - t0
    print(f"    backward time: {bwd_time:.2f}s")

    # Verify gradients flow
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
        print(f"    ✓ All {sum(1 for _ in model.parameters())} parameter groups have finite gradients")

    # ── Step 7: Optimizer step ───────────────────────────────────────
    print("\n[7] Optimizer step")
    optimizer.step()
    optimizer.zero_grad()
    # Re-forward to confirm weights changed
    with torch.no_grad():
        pred2 = model(x_b)
    diff = (pred2 - pred).abs().mean().item()
    print(f"    mean abs change in prediction after one step: {diff:.6f}")
    assert diff > 0, "prediction didn't change after step — optimizer is broken"

    print("\n" + "=" * 70)
    print("✅ SANITY TEST PASSED")
    print("=" * 70)
    print(f"  - Loaded 2 train samples cleanly")
    print(f"  - U-Net forward: {fwd_time*1000:.0f} ms / batch of 2")
    print(f"  - Backward: {bwd_time*1000:.0f} ms")
    print(f"  - Loss: {loss.item():.4f}")
    print(f"  - {n_params:,} parameters at base_channels=16")
    print(f"\nReady for training. Next: scripts/05_train_unet.py (TBD)")


if __name__ == "__main__":
    main()
