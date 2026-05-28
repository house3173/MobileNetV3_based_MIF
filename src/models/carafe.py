"""CARAFE: Content-Aware ReAssembly of FEatures (Wang et al., 2019).

This is a from-scratch PyTorch implementation of the upsampler operator that
predicts per-pixel reassembly kernels.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CARAFEUpsample(nn.Module):
    """Content-aware upsampling by an integer scale factor.

    Args:
        channels: number of input/output channels (CARAFE preserves channels).
        scale: integer upsampling factor.
        k_up: size of the dynamic reassembly kernel.
        k_enc: kernel size of the content-encoder conv.
        compressed: bottleneck channel count for the content encoder.
    """

    def __init__(
        self,
        channels: int,
        scale: int = 2,
        k_up: int = 5,
        k_enc: int = 3,
        compressed: int = 16,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.scale = scale
        self.k_up = k_up
        self.compress = nn.Conv2d(channels, compressed, kernel_size=1)
        self.content_encoder = nn.Conv2d(
            compressed,
            (scale ** 2) * (k_up ** 2),
            kernel_size=k_enc,
            padding=k_enc // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Predict reassembly kernels and pixel-shuffle to high resolution.
        kernels = self.content_encoder(self.compress(x))
        kernels = F.pixel_shuffle(kernels, self.scale)               # (B, k_up^2, sH, sW)
        kernels = F.softmax(kernels, dim=1)

        # Unfold input neighborhoods and broadcast them to the high-res grid.
        patches = F.unfold(x, kernel_size=self.k_up, padding=self.k_up // 2)
        patches = patches.view(B, C, self.k_up * self.k_up, H, W)
        patches = patches.repeat_interleave(self.scale, dim=-2)
        patches = patches.repeat_interleave(self.scale, dim=-1)      # (B, C, k_up^2, sH, sW)

        out = (patches * kernels.unsqueeze(1)).sum(dim=2)             # (B, C, sH, sW)
        return out
