"""Optimizer and learning-rate scheduler factories."""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    ReduceLROnPlateau,
    StepLR,
    _LRScheduler,
)


def build_optimizer(params: Iterable[torch.nn.Parameter], cfg) -> Optimizer:
    """Build an optimizer from the ``optimizer`` config block."""
    name = cfg.optimizer.name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            betas=tuple(cfg.optimizer.betas),
        )
    if name == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            betas=tuple(cfg.optimizer.betas),
        )
    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.optimizer.lr,
            momentum=0.9,
            weight_decay=cfg.optimizer.weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {name!r}")


def build_scheduler(optimizer: Optimizer, cfg):
    """Build a scheduler from the ``scheduler`` config block.

    Cosine scheduler includes a linear warmup of ``warmup_epochs``.
    Returns ``(scheduler, is_per_step_metric)`` where the latter signals that
    the scheduler expects to be stepped with a validation metric (Plateau).
    """
    name = cfg.scheduler.name.lower()
    epochs = cfg.train.epochs
    warmup = max(0, int(cfg.scheduler.warmup_epochs))

    if name == "none":
        return None, False

    if name == "cosine":
        min_lr = cfg.scheduler.min_lr
        base_lr = cfg.optimizer.lr

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup)
            progress = (epoch - warmup) / max(1, epochs - warmup)
            cos = 0.5 * (1.0 + math.cos(math.pi * progress))
            return max(min_lr / base_lr, cos)

        return LambdaLR(optimizer, lr_lambda), False

    if name == "step":
        return StepLR(optimizer, step_size=cfg.scheduler.step_size, gamma=cfg.scheduler.gamma), False

    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.scheduler.factor,
            patience=cfg.scheduler.patience,
            min_lr=cfg.scheduler.min_lr,
        ), True

    raise ValueError(f"Unknown scheduler: {name!r}")
