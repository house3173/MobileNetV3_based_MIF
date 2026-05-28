"""Window partition / merge utilities and a small multi-head cross-attention block.

These helpers implement the local-window operations used in both the Stage-2
fusion module and the decoder cross-attention block.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def window_partition(x: torch.Tensor, window: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Split a feature map ``(B, C, H, W)`` into windows ``(B*nW, C, M, M)``.

    Returns the windowed tensor and the pad amount ``(pad_h, pad_w)`` so the
    inverse operation can recover the original shape.
    """
    B, C, H, W = x.shape
    pad_h = (window - H % window) % window
    pad_w = (window - W % window) % window
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, C, Hp // window, window, Wp // window, window)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()  # (B, nH, nW, C, M, M)
    x = x.view(-1, C, window, window)
    return x, (pad_h, pad_w)


def window_merge(
    x: torch.Tensor,
    window: int,
    batch_size: int,
    h_padded: int,
    w_padded: int,
    pad: Tuple[int, int],
) -> torch.Tensor:
    """Inverse of :func:`window_partition`."""
    C = x.shape[1]
    nH = h_padded // window
    nW = w_padded // window
    x = x.view(batch_size, nH, nW, C, window, window)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    x = x.view(batch_size, C, h_padded, w_padded)
    pad_h, pad_w = pad
    if pad_h or pad_w:
        x = x[:, :, : h_padded - pad_h, : w_padded - pad_w]
    return x


class MultiHeadAttention(nn.Module):
    """Lightweight multi-head attention operating on flat token sequences.

    Inputs are expected as ``(B, N, C)`` for queries and keys/values, where
    ``C`` is divisible by ``num_heads``.
    """

    def __init__(self, dim: int, num_heads: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, Nq, _ = q.shape
        Nk = k.shape[1]
        q = q.view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, Nq, self.dim)
        return out
