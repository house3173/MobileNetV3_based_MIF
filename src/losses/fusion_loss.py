"""Composite unsupervised fusion loss.

Loss components (all use the source pair, no ground truth required):

* **Reconstruction / intensity** -- L1 between the fused image and a pixel-wise
  reference image (default: ``max(MRI, PET)``), preserving both bright PET
  metabolic activity and structural MRI intensity.
* **SSIM** -- structural similarity to *both* sources; we take the better of
  the two so the network keeps whichever source is more structurally relevant
  at each location.
* **Gradient** -- L1 between the fused image's gradient magnitude and the
  element-wise maximum gradient of the two sources.
* **Edge preservation** -- MSE on the same gradient quantity (stronger
  weighting on missed edges).
* **Perceptual** -- VGG16 feature distance to ``max(M, P)`` at multiple layers.
"""
from __future__ import annotations

from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gradient import EdgePreservationLoss, GradientLoss
from .perceptual import PerceptualLoss
from .ssim import ssim, SSIMLoss


class FusionLoss(nn.Module):
    """Weighted sum of the unsupervised fusion losses.

    The ``forward`` method returns a tuple ``(total_loss, components_dict)``
    where ``components_dict`` contains scalar tensors for each component.
    """

    def __init__(
        self,
        weights: Mapping[str, float],
        ssim_window: int = 11,
        perceptual_layers: list[str] | None = None,
        intensity_mode: str = "max",
    ) -> None:
        super().__init__()
        self.weights = dict(weights)
        self.intensity_mode = intensity_mode

        self.ssim_loss = SSIMLoss(window_size=ssim_window)
        self.gradient_loss = GradientLoss()
        self.edge_loss = EdgePreservationLoss()
        self.perceptual_loss = (
            PerceptualLoss(perceptual_layers) if perceptual_layers else None
        )

    # ------------------------------------------------------------------ utils
    def _intensity_target(self, mri: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        if self.intensity_mode == "max":
            return torch.maximum(mri, pet)
        if self.intensity_mode == "mean":
            return 0.5 * (mri + pet)
        raise ValueError(f"Unknown intensity_mode: {self.intensity_mode!r}")

    # ------------------------------------------------------------------ API
    def forward(
        self,
        fused: torch.Tensor,
        mri: torch.Tensor,
        pet: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        components: Dict[str, torch.Tensor] = {}

        # Intensity / reconstruction.
        target = self._intensity_target(mri, pet)
        components["intensity"] = F.l1_loss(fused, target)

        # SSIM: take the better SSIM between fused and each source, mean over batch.
        ssim_m = ssim(fused, mri, window_size=self.ssim_loss.window_size)
        ssim_p = ssim(fused, pet, window_size=self.ssim_loss.window_size)
        ssim_best = torch.maximum(ssim_m, ssim_p)
        components["ssim"] = (1.0 - ssim_best).mean()

        # Gradient + edge preservation.
        components["gradient"] = self.gradient_loss(fused, mri, pet)
        components["edge"] = self.edge_loss(fused, mri, pet)

        # Perceptual loss (optional).
        if self.perceptual_loss is not None:
            components["perceptual"] = self.perceptual_loss(fused, mri, pet)

        # Weighted sum.
        total = fused.new_zeros(())
        for name, value in components.items():
            w = float(self.weights.get(name, 0.0))
            if w != 0.0:
                total = total + w * value
        return total, components


def build_loss(cfg) -> FusionLoss:
    """Construct :class:`FusionLoss` from a config block."""
    lcfg = cfg.loss
    return FusionLoss(
        weights=lcfg.weights,
        ssim_window=lcfg.ssim_window,
        perceptual_layers=lcfg.perceptual_layers,
        intensity_mode=lcfg.intensity_mode,
    )
