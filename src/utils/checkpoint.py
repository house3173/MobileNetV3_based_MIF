"""Checkpoint saving / loading utilities."""
from __future__ import annotations

import heapq
from pathlib import Path
from typing import Any, Optional

import torch


class CheckpointManager:
    """Save the top-K checkpoints by a monitored metric, plus optional ``last``."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        monitor: str = "val/loss",
        mode: str = "min",
        save_top_k: int = 3,
        save_last: bool = True,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        assert mode in {"min", "max"}, f"Unknown mode {mode!r}"
        self.mode = mode
        self.save_top_k = save_top_k
        self.save_last = save_last
        # Heap entries: (score_sign_adjusted, epoch, path)
        self._heap: list[tuple[float, int, str]] = []

    # ------------------------------------------------------------------ API
    def is_better(self, current: float, best: Optional[float]) -> bool:
        if best is None:
            return True
        return current < best if self.mode == "min" else current > best

    def save(self, state: dict[str, Any], epoch: int, score: float) -> Path:
        """Save the checkpoint and prune older ones beyond ``save_top_k``."""
        path = self.ckpt_dir / f"epoch_{epoch:04d}.pt"
        torch.save(state, path)

        if self.save_last:
            torch.save(state, self.ckpt_dir / "last.pt")

        # Heap stores a value where smaller = worse (so we can heappop worst).
        heap_value = score if self.mode == "max" else -score
        heapq.heappush(self._heap, (heap_value, epoch, str(path)))
        while len(self._heap) > self.save_top_k:
            _, _, worst_path = heapq.heappop(self._heap)
            wp = Path(worst_path)
            if wp.exists() and wp.name != "last.pt":
                wp.unlink(missing_ok=True)

        # Maintain a ``best.pt`` symlink-style copy as well.
        if self._heap:
            best_path = max(self._heap)[2]  # max score (after sign flip)
            torch.save(torch.load(best_path, map_location="cpu"), self.ckpt_dir / "best.pt")
        return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load a checkpoint dict from disk."""
    return torch.load(str(path), map_location=map_location)
