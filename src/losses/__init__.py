"""Loss functions for unsupervised MRI-PET fusion."""

from .fusion_loss import FusionLoss, build_loss

__all__ = ["FusionLoss", "build_loss"]
