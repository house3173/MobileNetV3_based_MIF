"""Run fusion on a single MRI/PET pair or a pair of folders.

Examples
--------

Single pair::

    python scripts/infer.py --config configs/default.yaml \
        --checkpoint outputs/<run>/checkpoints/best.pt \
        --mri path/to/mri.png --pet path/to/pet.png \
        --output outputs/fused.png

Batch::

    python scripts/infer.py --config configs/default.yaml \
        --checkpoint outputs/<run>/checkpoints/best.pt \
        --mri data_MRI_PET/test/MRI --pet data_MRI_PET/test/PET \
        --output outputs/inference
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import build_model                                      # noqa: E402
from src.utils.checkpoint import load_checkpoint                        # noqa: E402
from src.utils.config import load_config, merge_overrides               # noqa: E402
from src.utils.image_io import list_images, read_grayscale, save_grayscale  # noqa: E402
from src.utils.logger import get_logger                                 # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MRI-PET fusion inference.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--mri", type=str, required=True,
                        help="Path to MRI file or folder of MRI files.")
    parser.add_argument("--pet", type=str, required=True,
                        help="Path to PET file or folder of PET files.")
    parser.add_argument("--output", type=str, required=True,
                        help="Output file (if --mri is a file) or folder.")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--opts", nargs="*", default=[])
    return parser.parse_args()


def _select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _pad_to_multiple(t: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    H, W = t.shape[-2:]
    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    return t, (pad_h, pad_w)


def _load_pair(mri_path: Path, pet_path: Path, device: torch.device, multiple: int):
    mri = torch.from_numpy(read_grayscale(mri_path)).float().unsqueeze(0).unsqueeze(0)
    pet = torch.from_numpy(read_grayscale(pet_path)).float().unsqueeze(0).unsqueeze(0)
    if mri.shape != pet.shape:
        raise ValueError(f"Shape mismatch: MRI {mri.shape} vs PET {pet.shape}")
    mri, pad = _pad_to_multiple(mri.to(device), multiple)
    pet, _ = _pad_to_multiple(pet.to(device), multiple)
    return mri, pet, pad


@torch.no_grad()
def fuse_one(model: torch.nn.Module, mri_path: Path, pet_path: Path,
              out_path: Path, device: torch.device, multiple: int) -> None:
    mri, pet, pad = _load_pair(mri_path, pet_path, device, multiple)
    fused = model(mri, pet).clamp(0.0, 1.0)
    H, W = fused.shape[-2:]
    fused = fused[..., : H - pad[0], : W - pad[1]]
    save_grayscale(out_path, fused.squeeze().cpu().numpy())


def _iter_pairs(mri: Path, pet: Path, exts: Iterable[str]) -> Iterable[tuple[Path, Path, str]]:
    if mri.is_file() and pet.is_file():
        yield mri, pet, mri.name
        return
    if not (mri.is_dir() and pet.is_dir()):
        raise ValueError("--mri and --pet must both be files or both be folders.")
    mri_files = {p.name: p for p in list_images(mri, exts)}
    pet_files = {p.name: p for p in list_images(pet, exts)}
    common = sorted(set(mri_files) & set(pet_files))
    if not common:
        raise FileNotFoundError("No filename matches between MRI and PET folders.")
    for name in common:
        yield mri_files[name], pet_files[name], name


def main() -> None:
    args = parse_args()
    cfg = merge_overrides(load_config(args.config), args.opts)
    logger = get_logger("infer")

    device = _select_device(args.device)
    multiple = int(cfg.inference.pad_to_multiple)

    model = build_model(cfg).to(device).eval()
    ckpt = load_checkpoint(args.checkpoint, map_location=device.type)
    model.load_state_dict(ckpt["model"])
    logger.info(f"Loaded checkpoint: {args.checkpoint} -> device {device}")

    mri = Path(args.mri)
    pet = Path(args.pet)
    out = Path(args.output)

    pairs = list(_iter_pairs(mri, pet, cfg.data.extensions))
    if mri.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        out_paths = [out]
    else:
        out.mkdir(parents=True, exist_ok=True)
        out_paths = [out / name for _, _, name in pairs]

    for (mri_p, pet_p, name), out_p in zip(pairs, out_paths):
        fuse_one(model, mri_p, pet_p, out_p, device, multiple)
        logger.info(f"fused {name} -> {out_p}")

    logger.info(f"Done. {len(pairs)} image(s) fused.")


if __name__ == "__main__":
    main()
