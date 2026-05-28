"""Hierarchical fusion modules: simple, SE, window cross-attn, full cross-attn."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention, window_merge, window_partition


class ConvBNAct(nn.Module):
    """Conv -> BN -> SiLU helper used throughout the fusion modules (`Phi`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int | None = None,
        act: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# Stage 0: Simple Fusion
# ---------------------------------------------------------------------------
class SimpleFusion(nn.Module):
    """``F0 = SiLU(BN(Conv1x1(Concat(A0, B0))))``."""

    def __init__(self, in_a: int, in_b: int, out_channels: int) -> None:
        super().__init__()
        self.proj = ConvBNAct(in_a + in_b, out_channels, kernel_size=1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([a, b], dim=1))


# ---------------------------------------------------------------------------
# Stage 1: SE Fusion
# ---------------------------------------------------------------------------
class SEFusion(nn.Module):
    """Squeeze-and-Excitation channel-attention fusion."""

    def __init__(self, in_a: int, in_b: int, out_channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.project = ConvBNAct(in_a + in_b, out_channels, kernel_size=1)
        hidden = max(out_channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(out_channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        u = self.project(torch.cat([a, b], dim=1))                       # (B, C, H, W)
        s = F.adaptive_avg_pool2d(u, 1).flatten(1)                        # (B, C)
        e = self.fc(s).view(s.size(0), s.size(1), 1, 1)                   # (B, C, 1, 1)
        u_hat = u * e
        return u + u_hat


# ---------------------------------------------------------------------------
# Stage 2 & 3 share a bidirectional cross-attention pattern.
# ---------------------------------------------------------------------------
class _BiCrossAttentionBase(nn.Module):
    """Shared infrastructure for the bidirectional cross-attention fusions."""

    def __init__(self, in_a: int, in_b: int, out_channels: int, num_heads: int) -> None:
        super().__init__()
        self.attn_dim = out_channels
        # Linear projections (1x1 convs) for MRI and PET streams.
        self.qa = nn.Conv2d(in_a, out_channels, 1)
        self.ka = nn.Conv2d(in_a, out_channels, 1)
        self.va = nn.Conv2d(in_a, out_channels, 1)
        self.qb = nn.Conv2d(in_b, out_channels, 1)
        self.kb = nn.Conv2d(in_b, out_channels, 1)
        self.vb = nn.Conv2d(in_b, out_channels, 1)

        self.attn = MultiHeadAttention(out_channels, num_heads=num_heads)
        self.merge = ConvBNAct(out_channels * 2, out_channels, kernel_size=1)
        self.residual = nn.Conv2d(in_a + in_b, out_channels, kernel_size=1)


class WindowCrossAttentionFusion(_BiCrossAttentionBase):
    """Stage-2 fusion: bidirectional cross-attention inside ``MxM`` windows."""

    def __init__(
        self,
        in_a: int,
        in_b: int,
        out_channels: int,
        window_size: int = 8,
        num_heads: int = 2,
    ) -> None:
        super().__init__(in_a, in_b, out_channels, num_heads)
        self.window_size = window_size

    @staticmethod
    def _to_tokens(x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        return x.flatten(2).transpose(1, 2)  # (B, H*W, C)

    @staticmethod
    def _to_map(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        B, _, C = x.shape
        return x.transpose(1, 2).reshape(B, C, h, w)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        B = a.size(0)
        qa, ka, va = self.qa(a), self.ka(a), self.va(a)
        qb, kb, vb = self.qb(b), self.kb(b), self.vb(b)

        # Partition all six projections with the same padding.
        qaw, pad_a = window_partition(qa, self.window_size)
        kaw, _ = window_partition(ka, self.window_size)
        vaw, _ = window_partition(va, self.window_size)
        qbw, pad_b = window_partition(qb, self.window_size)
        kbw, _ = window_partition(kb, self.window_size)
        vbw, _ = window_partition(vb, self.window_size)

        # Cross-attention inside each window.
        oaw = self.attn(self._to_tokens(qaw), self._to_tokens(kbw), self._to_tokens(vbw))
        obw = self.attn(self._to_tokens(qbw), self._to_tokens(kaw), self._to_tokens(vaw))

        oaw_map = self._to_map(oaw, self.window_size, self.window_size)
        obw_map = self._to_map(obw, self.window_size, self.window_size)

        H, W = a.shape[-2:]
        h_padded = H + pad_a[0]
        w_padded = W + pad_a[1]
        oa = window_merge(oaw_map, self.window_size, B, h_padded, w_padded, pad_a)
        ob = window_merge(obw_map, self.window_size, B, h_padded, w_padded, pad_b)

        p = self.merge(torch.cat([oa, ob], dim=1))
        residual = self.residual(torch.cat([a, b], dim=1))
        return residual + p


class FullCrossAttentionFusion(_BiCrossAttentionBase):
    """Stage-3 fusion: bidirectional global cross-attention over all tokens."""

    def __init__(self, in_a: int, in_b: int, out_channels: int, num_heads: int = 4) -> None:
        super().__init__(in_a, in_b, out_channels, num_heads)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        B, _, H, W = a.shape
        qa = self.qa(a).flatten(2).transpose(1, 2)
        ka = self.ka(a).flatten(2).transpose(1, 2)
        va = self.va(a).flatten(2).transpose(1, 2)
        qb = self.qb(b).flatten(2).transpose(1, 2)
        kb = self.kb(b).flatten(2).transpose(1, 2)
        vb = self.vb(b).flatten(2).transpose(1, 2)

        oa = self.attn(qa, kb, vb)
        ob = self.attn(qb, ka, va)

        oa_map = oa.transpose(1, 2).reshape(B, self.attn_dim, H, W)
        ob_map = ob.transpose(1, 2).reshape(B, self.attn_dim, H, W)

        p = self.merge(torch.cat([oa_map, ob_map], dim=1))
        residual = self.residual(torch.cat([a, b], dim=1))
        return residual + p
