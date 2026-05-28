"""Shared MobileNetV3-Small encoder producing a 4-scale feature pyramid.

The encoder is applied with shared weights to both MRI and PET inputs. The
single-channel input is expanded to 3 channels so that ImageNet-pretrained
weights remain usable.

Taps follow the pseudocode:
    features.0 -> E0  H/2  x W/2  x 16
    features.1 -> E1  H/4  x W/4  x 16
    features.3 -> E2  H/8  x W/8  x 24
    features.6 -> E3  H/16 x W/16 x 40
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# Indices of MobileNetV3-Small ``features`` blocks where we tap intermediate
# activations.
TAP_INDICES: Tuple[int, int, int, int] = (0, 1, 3, 6)
TAP_CHANNELS: Tuple[int, int, int, int] = (16, 16, 24, 40)


class SharedMobileNetV3Encoder(nn.Module):
    """MobileNetV3-Small feature extractor with weights shared between modalities."""

    def __init__(self, pretrained: bool = True, in_channels: int = 1) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        # Keep only the feature extractor up to (and including) tap 3 = index 6.
        max_idx = max(TAP_INDICES)
        self.features = nn.Sequential(*list(backbone.features.children())[: max_idx + 1])
        self.in_channels = in_channels
        # Cache as buffer-free tuple for forward-time lookup.
        self.tap_indices = TAP_INDICES
        self.tap_channels = TAP_CHANNELS

    def _to_three_channels(self, x: torch.Tensor) -> torch.Tensor:
        """Expand a single-channel input to three channels by replication."""
        if x.shape[1] == 3:
            return x
        if x.shape[1] == 1:
            return x.repeat(1, 3, 1, 1)
        raise ValueError(f"Unexpected channel count {x.shape[1]} for encoder input.")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return [E0, E1, E2, E3] feature maps for a single modality."""
        x = self._to_three_channels(x)
        outputs: List[torch.Tensor] = []
        tap_set = set(self.tap_indices)
        for i, block in enumerate(self.features):
            x = block(x)
            if i in tap_set:
                outputs.append(x)
            if i == max(self.tap_indices):
                break
        return outputs
