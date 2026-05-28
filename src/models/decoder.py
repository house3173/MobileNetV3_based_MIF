"""Multi-scale decoder with CARAFE upsampling, window cross-attention, gate, refine."""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention, window_merge, window_partition
from .carafe import CARAFEUpsample
from .fusion import ConvBNAct


class DecoderWindowCrossAttention(nn.Module):
    """Window cross-attention with decoder feature as Q and skip feature as K/V.

    The output channel count equals ``d_channels`` so that the adaptive gate
    can combine it with the decoder feature directly.
    """

    def __init__(
        self,
        d_channels: int,
        s_channels: int,
        window_size: int = 8,
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.q = nn.Conv2d(d_channels, d_channels, 1)
        self.k = nn.Conv2d(s_channels, d_channels, 1)
        self.v = nn.Conv2d(s_channels, d_channels, 1)
        self.attn = MultiHeadAttention(d_channels, num_heads=num_heads)

    @staticmethod
    def _to_tokens(x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)

    def forward(self, d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        B = d.size(0)
        q = self.q(d)
        k = self.k(s)
        v = self.v(s)

        qw, pad = window_partition(q, self.window_size)
        kw, _ = window_partition(k, self.window_size)
        vw, _ = window_partition(v, self.window_size)

        out = self.attn(self._to_tokens(qw), self._to_tokens(kw), self._to_tokens(vw))
        out_map = out.transpose(1, 2).reshape(-1, q.shape[1], self.window_size, self.window_size)

        H, W = d.shape[-2:]
        h_padded, w_padded = H + pad[0], W + pad[1]
        return window_merge(out_map, self.window_size, B, h_padded, w_padded, pad)


class AdaptiveGate(nn.Module):
    """``G = sigmoid(BN(Conv3x3(Concat(D, R))))``; output ``G*R + (1-G)*D``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.Sigmoid()

    def forward(self, d: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        g = self.act(self.bn(self.conv(torch.cat([d, r], dim=1))))
        return g * r + (1.0 - g) * d


class ResidualRefine(nn.Module):
    """Single residual 3x3 conv block: ``U = F + SiLU(BN(Conv3x3(F)))``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = ConvBNAct(channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DecoderStage(nn.Module):
    """One decoder stage: project, CARAFE-upsample, cross-attn, gate, refine."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        window_size: int = 8,
        num_heads: int = 2,
        carafe_kernel: int = 5,
        carafe_compressed: int = 16,
    ) -> None:
        super().__init__()
        # Map deep feature to the desired output channel count before upsampling.
        self.in_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.upsample = CARAFEUpsample(
            channels=out_channels,
            scale=2,
            k_up=carafe_kernel,
            compressed=carafe_compressed,
        )
        self.cross_attn = DecoderWindowCrossAttention(
            d_channels=out_channels,
            s_channels=skip_channels,
            window_size=window_size,
            num_heads=num_heads,
        )
        self.gate = AdaptiveGate(out_channels)
        self.refine = ResidualRefine(out_channels)

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        d = self.upsample(self.in_proj(deep))
        r = self.cross_attn(d, skip)
        f_prime = self.gate(d, r)
        return self.refine(f_prime)


class OutputHead(nn.Module):
    """Final 2x upsampling + residual conv block producing the fused image."""

    def __init__(self, in_channels: int, out_channels: int = 1,
                  carafe_kernel: int = 5, carafe_compressed: int = 16) -> None:
        super().__init__()
        self.upsample = CARAFEUpsample(
            channels=in_channels,
            scale=2,
            k_up=carafe_kernel,
            compressed=carafe_compressed,
        )
        self.conv1 = ConvBNAct(in_channels, in_channels, kernel_size=3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )
        self.out_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, u0: torch.Tensor) -> torch.Tensor:
        t0 = self.upsample(u0)
        h2 = self.conv2(self.conv1(t0))
        h_res = t0 + h2
        y = self.out_conv(h_res)
        return torch.sigmoid(y)
