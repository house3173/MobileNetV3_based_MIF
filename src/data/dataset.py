"""Paired MRI/PET dataset and train/val/test dataloader factory."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..utils.image_io import list_images, read_grayscale
from .transforms import PairedTransform, build_eval_transform, build_train_transform


class MRIPETDataset(Dataset):
    """Paired MRI/PET dataset.

    The dataset expects two parallel folders (``MRI/`` and ``PET/``) where
    matching pairs share the same filename. Mismatched files are skipped with
    a warning.
    """

    def __init__(
        self,
        mri_dir: str | Path,
        pet_dir: str | Path,
        transform: PairedTransform,
        extensions: Sequence[str] = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"),
    ) -> None:
        super().__init__()
        self.mri_dir = Path(mri_dir)
        self.pet_dir = Path(pet_dir)
        self.transform = transform

        mri_files = {p.name: p for p in list_images(self.mri_dir, extensions)}
        pet_files = {p.name: p for p in list_images(self.pet_dir, extensions)}
        common = sorted(set(mri_files.keys()) & set(pet_files.keys()))
        if not common:
            raise FileNotFoundError(
                f"No matching MRI/PET pairs in {self.mri_dir} and {self.pet_dir}"
            )
        self.pairs: list[Tuple[Path, Path, str]] = [
            (mri_files[name], pet_files[name], name) for name in common
        ]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        mri_path, pet_path, name = self.pairs[idx]
        mri = read_grayscale(mri_path)
        pet = read_grayscale(pet_path)
        mri_t, pet_t = self.transform(mri, pet)
        return {"mri": mri_t, "pet": pet_t, "name": name}


def _split_indices(n: int, val_ratio: float, seed: int) -> Tuple[list[int], list[int]]:
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    return idx[n_val:], idx[:n_val]


def build_dataloaders(cfg) -> dict[str, DataLoader]:
    """Build train, val, test dataloaders from the data config block.

    Returns a dict with keys ``train``, ``val`` and ``test`` (val/test may be
    ``None`` if not configured).
    """
    data_cfg = cfg.data
    root = Path(data_cfg.root)
    train_mri = root / data_cfg.train_subdir / data_cfg.mri_subdir
    train_pet = root / data_cfg.train_subdir / data_cfg.pet_subdir
    test_mri = root / data_cfg.test_subdir / data_cfg.mri_subdir
    test_pet = root / data_cfg.test_subdir / data_cfg.pet_subdir

    train_tf = build_train_transform(data_cfg.augmentation, data_cfg.image_size)
    eval_tf = build_eval_transform(data_cfg.image_size)

    full_train = MRIPETDataset(train_mri, train_pet, train_tf, data_cfg.extensions)
    train_idx, val_idx = _split_indices(len(full_train), data_cfg.val_split, cfg.experiment.seed)

    # Validation must not see augmentations -> rebuild with eval transform.
    train_subset = Subset(full_train, train_idx)
    val_dataset = MRIPETDataset(train_mri, train_pet, eval_tf, data_cfg.extensions)
    val_subset = Subset(val_dataset, val_idx) if val_idx else None

    test_dataset = None
    if test_mri.exists() and test_pet.exists():
        test_dataset = MRIPETDataset(test_mri, test_pet, eval_tf, data_cfg.extensions)

    common_kwargs = dict(
        num_workers=data_cfg.num_workers,
        pin_memory=data_cfg.pin_memory,
    )

    loaders: dict[str, DataLoader | None] = {}
    loaders["train"] = DataLoader(
        train_subset, batch_size=cfg.train.batch_size, shuffle=True,
        drop_last=True, **common_kwargs,
    )
    loaders["val"] = (
        DataLoader(val_subset, batch_size=cfg.train.batch_size, shuffle=False, **common_kwargs)
        if val_subset is not None else None
    )
    loaders["test"] = (
        DataLoader(test_dataset, batch_size=1, shuffle=False, **common_kwargs)
        if test_dataset is not None else None
    )
    return loaders
