"""U-Net model for v0 ΔP screening surrogate.

Architecture:
- Encoder: 4 levels, each `ResidualConvBlock` then `MaxPool(2)`. Channels: base → 16 base.
- Bottleneck: `ResidualConvBlock` at 16x base.
- Decoder: 4 levels, each bilinear upsample → concat with encoder skip → `ResidualConvBlock`.
- Head: 1x1 conv to output channels.
- GroupNorm + SiLU throughout — small batches don't behave well with BatchNorm.

Inputs (7 channels per default, all 256x256):
  ch 0: design mask         (1 = fluid, 0 = solid)
  ch 1: battery_layout      (1 = battery, 0 = elsewhere)
  ch 2: inlet_mask          (per design)
  ch 3: outlet_mask         (per design)
  ch 4: SDF                 (signed distance from wall, normalized to [-1, 1])
  ch 5: v_inlet (broadcast) (normalized to [0, 1])
  ch 6: T_coolant broadcast (normalized to [0, 1])

Outputs (3 channels at 256x256):
  ch 0: u (m/s)             (normalized)
  ch 1: v (m/s)             (normalized)
  ch 2: p (Pa)              (normalized)

Normalization is handled by `normalize.py`. The model itself operates on the
normalized tensors directly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_c), num_channels=out_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_c), num_channels=out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    """Two-layer conv with residual skip (1x1 conv if channels differ)."""

    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.body = ConvBlock(in_c, out_c)
        self.skip = (
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
            if in_c != out_c
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class UNet(nn.Module):
    """4-level U-Net for 256x256 geometry → (u, v, p) field prediction.

    With `base_channels=32`, parameter count ≈ 7M (small enough for 58 samples).
    """

    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 3,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = ResidualConvBlock(in_channels, c)
        self.enc2 = ResidualConvBlock(c, 2 * c)
        self.enc3 = ResidualConvBlock(2 * c, 4 * c)
        self.enc4 = ResidualConvBlock(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResidualConvBlock(8 * c, 16 * c)

        self.dec4 = ResidualConvBlock(16 * c + 8 * c, 8 * c)
        self.dec3 = ResidualConvBlock(8 * c + 4 * c, 4 * c)
        self.dec2 = ResidualConvBlock(4 * c + 2 * c, 2 * c)
        self.dec1 = ResidualConvBlock(2 * c + c, c)

        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        z = self.bottleneck(self.pool(s4))

        y = F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.dec4(torch.cat([y, s4], dim=1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.dec3(torch.cat([y, s3], dim=1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.dec2(torch.cat([y, s2], dim=1))
        y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.dec1(torch.cat([y, s1], dim=1))

        return self.head(y)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
