"""Evaluator: runs fusion on a dataloader and reports image-fusion metrics."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..metrics import compute_metrics
from ..utils.image_io import save_grayscale


class Evaluator:
    """Evaluate a trained fusion model and (optionally) dump fused images."""

    def __init__(
        self,
        model: torch.nn.Module,
        loader: DataLoader,
        device: torch.device,
        metric_names: Sequence[str],
        logger: logging.Logger,
        save_dir: Optional[Path] = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.loader = loader
        self.device = device
        self.metric_names = list(metric_names)
        self.logger = logger
        self.save_dir = Path(save_dir) if save_dir is not None else None

    @torch.no_grad()
    def run(self) -> dict[str, float]:
        """Return the average of each metric over the dataset."""
        sums: dict[str, float] = {m: 0.0 for m in self.metric_names}
        counts: dict[str, int] = {m: 0 for m in self.metric_names}

        for batch in self.loader:
            mri = batch["mri"].to(self.device)
            pet = batch["pet"].to(self.device)
            names = batch["name"]

            fused = self.model(mri, pet).clamp(0.0, 1.0)
            fused_np = fused.cpu().numpy()
            mri_np = mri.cpu().numpy()
            pet_np = pet.cpu().numpy()

            for i in range(fused.size(0)):
                f_img = fused_np[i, 0]
                a_img = mri_np[i, 0]
                b_img = pet_np[i, 0]
                metrics = compute_metrics(f_img, a_img, b_img, self.metric_names)
                for k, v in metrics.items():
                    if np.isnan(v):
                        continue
                    sums[k] += v
                    counts[k] += 1

                if self.save_dir is not None:
                    save_grayscale(self.save_dir / names[i], f_img)

        averages = {k: (sums[k] / counts[k] if counts[k] > 0 else float("nan")) for k in sums}
        for k, v in averages.items():
            self.logger.info(f"metric {k:>6s} = {v:.4f}")
        return averages
