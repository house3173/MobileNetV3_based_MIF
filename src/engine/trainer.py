"""Trainer for the MRI-PET fusion model.

Includes mixed-precision training, gradient clipping, LR scheduling, early
stopping, checkpointing (resume) and TensorBoard logging.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from ..losses import FusionLoss
from ..utils.checkpoint import CheckpointManager, load_checkpoint
from ..utils.logger import TensorboardLogger
from .optim import build_optimizer, build_scheduler


@dataclass
class TrainState:
    """Mutable training state persisted in checkpoints."""

    epoch: int = 0
    global_step: int = 0
    best_metric: Optional[float] = None
    patience_counter: int = 0


class Trainer:
    """High-level training loop."""

    def __init__(
        self,
        cfg,
        model: torch.nn.Module,
        loss_fn: FusionLoss,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        device: torch.device,
        logger: logging.Logger,
        output_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.logger = logger
        self.output_dir = output_dir

        self.optimizer = build_optimizer(self.model.parameters(), cfg)
        self.scheduler, self.scheduler_uses_metric = build_scheduler(self.optimizer, cfg)
        self.scaler = GradScaler(enabled=cfg.train.amp and device.type == "cuda")
        self.tb = TensorboardLogger(output_dir / "tb")
        self.ckpt = CheckpointManager(
            ckpt_dir=output_dir / "checkpoints",
            monitor=cfg.train.early_stopping.monitor,
            mode=cfg.train.early_stopping.mode,
            save_top_k=cfg.train.checkpoint.save_top_k,
            save_last=cfg.train.checkpoint.save_last,
        )
        self.state = TrainState()

        if cfg.train.resume:
            self._resume(cfg.train.resume)

    # ------------------------------------------------------------------ I/O
    def _resume(self, ckpt_path: str | Path) -> None:
        self.logger.info(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = load_checkpoint(ckpt_path, map_location=self.device.type)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") is not None:
            self.scaler.load_state_dict(ckpt["scaler"])
        state = ckpt.get("state", {})
        self.state.epoch = int(state.get("epoch", 0))
        self.state.global_step = int(state.get("global_step", 0))
        self.state.best_metric = state.get("best_metric")
        self.state.patience_counter = int(state.get("patience_counter", 0))

    def _make_checkpoint(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.scaler.state_dict(),
            "state": vars(self.state),
            "cfg": dict(self.cfg),
        }

    # ------------------------------------------------------------------ steps
    def _run_train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        running = {"loss": 0.0}
        running_components: dict[str, float] = {}
        n_batches = len(self.train_loader)
        epoch_start = time.time()

        for it, batch in enumerate(self.train_loader):
            mri = batch["mri"].to(self.device, non_blocking=True)
            pet = batch["pet"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.cfg.train.amp and self.device.type == "cuda"):
                fused = self.model(mri, pet)
                loss, components = self.loss_fn(fused, mri, pet)

            self.scaler.scale(loss).backward()
            if self.cfg.train.grad_clip_norm and self.cfg.train.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.train.grad_clip_norm
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Logging.
            loss_val = float(loss.detach().cpu())
            running["loss"] += loss_val
            for k, v in components.items():
                running_components[k] = running_components.get(k, 0.0) + float(v.detach().cpu())

            self.state.global_step += 1
            if (it + 1) % self.cfg.train.log_interval == 0:
                self.tb.add_scalar("train/loss", loss_val, self.state.global_step)
                for k, v in components.items():
                    self.tb.add_scalar(f"train/{k}", float(v.detach().cpu()), self.state.global_step)
                self.tb.add_scalar(
                    "train/lr", self.optimizer.param_groups[0]["lr"], self.state.global_step,
                )
                self.logger.info(
                    f"epoch {epoch} [{it+1}/{n_batches}] "
                    f"loss={loss_val:.4f} lr={self.optimizer.param_groups[0]['lr']:.2e}"
                )

        avg_loss = running["loss"] / max(1, n_batches)
        avg_components = {k: v / max(1, n_batches) for k, v in running_components.items()}
        self.logger.info(
            f"epoch {epoch} done in {time.time() - epoch_start:.1f}s; train_loss={avg_loss:.4f}"
        )
        return {"loss": avg_loss, **{f"comp_{k}": v for k, v in avg_components.items()}}

    @torch.no_grad()
    def _run_validation(self, epoch: int) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        n = 0
        sample_to_log = None
        for batch in self.val_loader:
            mri = batch["mri"].to(self.device, non_blocking=True)
            pet = batch["pet"].to(self.device, non_blocking=True)
            fused = self.model(mri, pet)
            loss, _ = self.loss_fn(fused, mri, pet)
            total_loss += float(loss.cpu()) * mri.size(0)
            n += mri.size(0)
            if sample_to_log is None:
                sample_to_log = (mri[:4].cpu(), pet[:4].cpu(), fused[:4].cpu())

        avg_loss = total_loss / max(1, n)
        self.tb.add_scalar("val/loss", avg_loss, epoch)
        if sample_to_log is not None:
            mri_b, pet_b, fused_b = sample_to_log
            grid = torch.cat([mri_b, pet_b, fused_b], dim=-1)  # side-by-side
            self.tb.add_images("val/samples", grid, epoch)
        self.logger.info(f"epoch {epoch} val_loss={avg_loss:.4f}")
        return {"loss": avg_loss}

    # ------------------------------------------------------------------ loop
    def fit(self) -> None:
        cfg = self.cfg
        start_epoch = self.state.epoch + 1 if self.state.epoch > 0 else 0
        for epoch in range(start_epoch, cfg.train.epochs):
            self.state.epoch = epoch
            self._run_train_epoch(epoch)

            val_metrics: dict[str, float] = {}
            if self.val_loader is not None and (epoch % cfg.train.val_interval == 0):
                val_metrics = self._run_validation(epoch)

            # LR scheduler step.
            if self.scheduler is not None:
                if self.scheduler_uses_metric:
                    monitor_value = val_metrics.get("loss", float("inf"))
                    self.scheduler.step(monitor_value)
                else:
                    self.scheduler.step()

            # Checkpointing + early stopping based on val/loss.
            monitor_value = val_metrics.get("loss")
            if monitor_value is not None:
                improved = self.ckpt.is_better(monitor_value, self.state.best_metric)
                if improved:
                    self.state.best_metric = monitor_value
                    self.state.patience_counter = 0
                else:
                    self.state.patience_counter += 1

                if epoch % cfg.train.save_interval == 0 or improved:
                    self.ckpt.save(self._make_checkpoint(), epoch=epoch, score=monitor_value)

                if cfg.train.early_stopping.enabled and (
                    self.state.patience_counter >= cfg.train.early_stopping.patience
                ):
                    self.logger.info(
                        f"Early stopping at epoch {epoch}: no improvement for "
                        f"{self.state.patience_counter} epochs."
                    )
                    break
            else:
                # No validation: save periodically using training-step counter as score.
                if epoch % cfg.train.save_interval == 0:
                    self.ckpt.save(
                        self._make_checkpoint(), epoch=epoch, score=float(self.state.global_step),
                    )

        self.tb.close()
