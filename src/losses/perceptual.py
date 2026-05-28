"""VGG16-based perceptual loss for grayscale images."""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

# Map readable names to the indices of conv outputs in torchvision's VGG16.
_LAYER_INDEX: Dict[str, int] = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
}


class VGGPerceptual(nn.Module):
    """Pretrained VGG16 feature extractor with a configurable set of taps."""

    def __init__(self, layers: List[str]) -> None:
        super().__init__()
        unknown = [name for name in layers if name not in _LAYER_INDEX]
        if unknown:
            raise ValueError(f"Unknown VGG layers requested: {unknown}")
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        last_idx = max(_LAYER_INDEX[name] for name in layers)
        self.vgg = nn.Sequential(*list(vgg.children())[: last_idx + 1])
        self.taps = {name: _LAYER_INDEX[name] for name in layers}
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

        # ImageNet normalisation constants.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True) -> "VGGPerceptual":  # noqa: D401
        # Always keep VGG in eval mode (no BN here, but defensive).
        return super().train(False)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std

    def features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self._prepare(x)
        wanted = set(self.taps.values())
        feats: Dict[str, torch.Tensor] = {}
        # Reverse lookup: index -> name
        inv = {v: k for k, v in self.taps.items()}
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in wanted:
                feats[inv[i]] = x
        return feats


class PerceptualLoss(nn.Module):
    """Average L1 distance between VGG features of fused image and the source pair.

    The target features are the maximum (per-channel, per-pixel) of the two
    source images' VGG features, encouraging the fused image to keep the
    stronger response from either modality at every position.
    """

    def __init__(self, layers: List[str]) -> None:
        super().__init__()
        self.extractor = VGGPerceptual(layers)
        self.layer_names = list(layers)

    def forward(self, fused: torch.Tensor, mri: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        f_feats = self.extractor.features(fused)
        with torch.no_grad():
            m_feats = self.extractor.features(mri)
            p_feats = self.extractor.features(pet)
        total = fused.new_zeros(())
        for name in self.layer_names:
            target = torch.maximum(m_feats[name], p_feats[name])
            total = total + F.l1_loss(f_feats[name], target)
        return total / len(self.layer_names)
