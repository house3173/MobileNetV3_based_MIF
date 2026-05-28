"""Evaluate a trained fusion model on the test split.

Usage::

    python scripts/test.py --config configs/default.yaml \
        --checkpoint outputs/<run>/checkpoints/best.pt \
        --save-dir outputs/<run>/test_fused
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_dataloaders                                  # noqa: E402
from src.engine import Evaluator                                        # noqa: E402
from src.models import build_model                                      # noqa: E402
from src.utils.checkpoint import load_checkpoint                        # noqa: E402
from src.utils.config import load_config, merge_overrides               # noqa: E402
from src.utils.logger import get_logger                                 # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fusion model on test set.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default=None,
                        help="If provided, fused images will be saved here.")
    parser.add_argument("--opts", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = merge_overrides(load_config(args.config), args.opts)
    logger = get_logger("test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    loaders = build_dataloaders(cfg)
    if loaders["test"] is None:
        raise RuntimeError("No test loader configured (missing test/MRI and test/PET).")

    model = build_model(cfg).to(device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device.type)
    model.load_state_dict(ckpt["model"])
    logger.info(f"Loaded checkpoint: {args.checkpoint}")

    save_dir = Path(args.save_dir) if args.save_dir else None
    evaluator = Evaluator(
        model=model,
        loader=loaders["test"],
        device=device,
        metric_names=cfg.evaluation.metrics,
        logger=logger,
        save_dir=save_dir,
    )
    results = evaluator.run()
    logger.info("=== Test metrics ===")
    for k, v in results.items():
        logger.info(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
