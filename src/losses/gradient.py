"""Gradient/edge-preservation losses using Sobel operators."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_kernels(device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype)
    ky = kx.t().contiguous()
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)


def image_gradient(x: torch.Tensor) -> torch.Tensor:
    """Return the Sobel gradient magnitude of a ``(B, 1, H, W)`` image."""
    if x.shape[1] != 1:
        raise ValueError("image_gradient expects single-channel inputs.")
    kx, ky = _sobel_kernels(x.device, x.dtype)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


class GradientLoss(nn.Module):
    """L1 loss between the fused image's gradient magnitude and ``max(g(A), g(B))``."""

    def forward(self, fused: torch.Tensor, mri: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        g_fused = image_gradient(fused)
        g_target = torch.maximum(image_gradient(mri), image_gradient(pet))
        return F.l1_loss(g_fused, g_target)


class EdgePreservationLoss(nn.Module):
    """Penalises the fused image for losing edges present in either source."""

    def forward(self, fused: torch.Tensor, mri: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        g_fused = image_gradient(fused)
        g_target = torch.maximum(image_gradient(mri), image_gradient(pet))
        # Mean squared error captures stronger penalisation than L1 for edges.
        return F.mse_loss(g_fused, g_target)
