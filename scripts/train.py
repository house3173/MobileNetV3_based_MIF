"""Train the MRI-PET fusion model.

Usage::

    python scripts/train.py --config configs/default.yaml \
        --opts train.epochs=100 optimizer.lr=2e-4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

# Make ``src`` importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_dataloaders                                  # noqa: E402
from src.engine import Trainer                                          # noqa: E402
from src.losses import build_loss                                       # noqa: E402
from src.models import build_model                                      # noqa: E402
from src.utils.config import load_config, merge_overrides, save_config  # noqa: E402
from src.utils.logger import get_logger                                 # noqa: E402
from src.utils.seed import set_seed                                     # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MRI-PET fusion model.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--opts", nargs="*", default=[],
        help="Override config values, e.g. train.epochs=100 optimizer.lr=2e-4",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = merge_overrides(cfg, args.opts)

    run_name = f"{cfg.experiment.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = Path(cfg.experiment.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger("train", log_file=output_dir / "train.log")
    logger.info(f"Output directory: {output_dir}")
    save_config(cfg, output_dir / "config.yaml")

    set_seed(cfg.experiment.seed, deterministic=cfg.experiment.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Dataloaders.
    loaders = build_dataloaders(cfg)
    logger.info(
        f"train={len(loaders['train'].dataset)}, "
        f"val={len(loaders['val'].dataset) if loaders['val'] else 0}, "
        f"test={len(loaders['test'].dataset) if loaders['test'] else 0}"
    )

    # Model + loss.
    model = build_model(cfg)
    loss_fn = build_loss(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: total={n_params/1e6:.2f}M trainable={n_train/1e6:.2f}M")

    trainer = Trainer(
        cfg=cfg,
        model=model,
        loss_fn=loss_fn,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        device=device,
        logger=logger,
        output_dir=output_dir,
    )
    trainer.fit()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
