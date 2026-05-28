"""Paired augmentation/transform pipelines for MRI and PET images.

We apply identical geometric transforms to both modalities so that the spatial
alignment guaranteed by the dataset is preserved.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class AugmentationConfig:
    """Geometric and photometric augmentation hyper-parameters."""

    image_size: int = 256
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    rot90_prob: float = 0.5
    brightness: float = 0.0
    contrast: float = 0.0
    enabled: bool = True


def _resize_to(t: torch.Tensor, size: int) -> torch.Tensor:
    """Resize a (1, H, W) tensor to (1, size, size) with bilinear interpolation."""
    if t.shape[-1] == size and t.shape[-2] == size:
        return t
    return F.interpolate(t.unsqueeze(0), size=(size, size), mode="bilinear",
                          align_corners=False, antialias=True).squeeze(0)


class PairedTransform:
    """Apply the same geometric ops to (MRI, PET); photometric ops separately."""

    def __init__(self, cfg: AugmentationConfig, train: bool) -> None:
        self.cfg = cfg
        self.train = train

    def __call__(self, mri: np.ndarray, pet: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        # numpy float32 (H, W) -> tensor (1, H, W)
        mri_t = torch.from_numpy(mri).unsqueeze(0).float()
        pet_t = torch.from_numpy(pet).unsqueeze(0).float()

        mri_t = _resize_to(mri_t, self.cfg.image_size)
        pet_t = _resize_to(pet_t, self.cfg.image_size)

        if not (self.train and self.cfg.enabled):
            return mri_t.clamp_(0.0, 1.0), pet_t.clamp_(0.0, 1.0)

        if random.random() < self.cfg.hflip_prob:
            mri_t = torch.flip(mri_t, dims=[-1])
            pet_t = torch.flip(pet_t, dims=[-1])

        if random.random() < self.cfg.vflip_prob:
            mri_t = torch.flip(mri_t, dims=[-2])
            pet_t = torch.flip(pet_t, dims=[-2])

        if random.random() < self.cfg.rot90_prob:
            k = random.randint(1, 3)
            mri_t = torch.rot90(mri_t, k=k, dims=[-2, -1])
            pet_t = torch.rot90(pet_t, k=k, dims=[-2, -1])

        if self.cfg.brightness > 0:
            mri_t = mri_t + random.uniform(-self.cfg.brightness, self.cfg.brightness)
            pet_t = pet_t + random.uniform(-self.cfg.brightness, self.cfg.brightness)

        if self.cfg.contrast > 0:
            mri_t = (mri_t - 0.5) * (1.0 + random.uniform(-self.cfg.contrast, self.cfg.contrast)) + 0.5
            pet_t = (pet_t - 0.5) * (1.0 + random.uniform(-self.cfg.contrast, self.cfg.contrast)) + 0.5

        return mri_t.clamp_(0.0, 1.0), pet_t.clamp_(0.0, 1.0)


def build_train_transform(aug_cfg: dict, image_size: int) -> PairedTransform:
    """Construct a training transform from a YAML augmentation block."""
    cfg = AugmentationConfig(
        image_size=image_size,
        hflip_prob=aug_cfg.get("hflip_prob", 0.0),
        vflip_prob=aug_cfg.get("vflip_prob", 0.0),
        rot90_prob=aug_cfg.get("rot90_prob", 0.0),
        brightness=aug_cfg.get("brightness", 0.0),
        contrast=aug_cfg.get("contrast", 0.0),
        enabled=aug_cfg.get("enabled", True),
    )
    return PairedTransform(cfg, train=True)


def build_eval_transform(image_size: int) -> PairedTransform:
    """Construct an evaluation transform (only resize + normalize)."""
    return PairedTransform(AugmentationConfig(image_size=image_size), train=False)
