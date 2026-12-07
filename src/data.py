"""Intel Image Classification dataset discovery and reproducible splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: int


def _find_split_dir(root: Path, split: str) -> Path:
    """Find a split folder in Kaggle's nested or a flattened extraction."""
    candidates = [root / split / split, root / split, root]
    for candidate in candidates:
        if all((candidate / name).is_dir() for name in CLASS_NAMES):
            return candidate
    raise FileNotFoundError(
        f"Could not find all six class folders for {split!r} under {root}. "
        f"Expected e.g. {root / split / split / CLASS_NAMES[0]}"
    )


def collect_records(root: str | Path, split: str) -> list[ImageRecord]:
    """Collect labeled image paths, preserving a fixed class-index mapping."""
    root = Path(root).expanduser().resolve()
    split_dir = _find_split_dir(root, split)
    records: list[ImageRecord] = []
    for label, class_name in enumerate(CLASS_NAMES):
        files = sorted(
            path for path in (split_dir / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        records.extend(ImageRecord(path, label) for path in files)
    if not records:
        raise ValueError(f"No supported image files found under {split_dir}")
    return records


def stratified_split(
    records: list[ImageRecord], validation_fraction: float = 0.15, seed: int = 42
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Split each class independently for reproducible stratified sampling."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train: list[ImageRecord] = []
    validation: list[ImageRecord] = []
    for label in range(len(CLASS_NAMES)):
        group = [record for record in records if record.label == label]
        if len(group) < 2:
            raise ValueError(f"Class {CLASS_NAMES[label]} needs at least two images")
        indices = rng.permutation(len(group))
        n_validation = min(len(group) - 1, max(1, round(len(group) * validation_fraction)))
        validation.extend(group[i] for i in indices[:n_validation])
        train.extend(group[i] for i in indices[n_validation:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def limit_per_class(records: list[ImageRecord], count: int, seed: int = 42) -> list[ImageRecord]:
    """Return a reproducible balanced subset for small compute pilots."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    subset: list[ImageRecord] = []
    for label in range(len(CLASS_NAMES)):
        group = [record for record in records if record.label == label]
        indices = rng.permutation(len(group))[:count]
        subset.extend(group[i] for i in indices)
    rng.shuffle(subset)
    return subset


class SceneDataset(Dataset):
    """Path-backed image dataset; does not load the full corpus into RAM."""

    def __init__(
        self,
        records: list[ImageRecord],
        transform: Callable | None = None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, record.label


def load_rgb(record: ImageRecord) -> np.ndarray:
    """Load one record as an RGB uint8 array for the crop environment."""
    with Image.open(record.path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
