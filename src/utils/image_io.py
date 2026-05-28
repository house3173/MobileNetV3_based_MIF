"""Image read/write helpers supporting common formats (PNG/JPG/TIF/BMP)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def list_images(folder: str | Path, extensions: Iterable[str]) -> list[Path]:
    """Return a sorted list of image files in ``folder`` matching ``extensions``."""
    folder = Path(folder)
    exts = {e.lower() for e in extensions}
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def read_grayscale(path: str | Path) -> np.ndarray:
    """Read an image from disk and return a normalized float32 array in [0, 1].

    Handles 8-bit and 16-bit PNG/TIF inputs and any channel count (averaged).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        try:
            import tifffile

            arr = tifffile.imread(str(path))
        except ImportError:  # pragma: no cover
            arr = np.array(Image.open(path))
    else:
        arr = np.array(Image.open(path))

    if arr.ndim == 3:
        # Average channels -> grayscale.
        arr = arr.mean(axis=-1)

    arr = arr.astype(np.float32)
    max_val = float(np.iinfo(np.uint16).max) if arr.max() > 255 else 255.0
    arr = arr / max_val
    return np.clip(arr, 0.0, 1.0)


def save_grayscale(path: str | Path, image: np.ndarray) -> None:
    """Save a float32 image in [0, 1] as an 8-bit grayscale PNG (or matching format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(image, 0.0, 1.0)
    img8 = (img * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(img8, mode="L").save(path)
