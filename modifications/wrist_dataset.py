from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMG_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    meta: np.ndarray  # shape (2,) = [normalized_age, gender_binary]


def _parse_meta_from_filename(filename: str) -> np.ndarray:
    stem = Path(filename).stem
    suffix = stem.split("_")[-1]  # expects ..._<gender><age> or ..._<gender><age0>-<age1>
    if "-" in suffix:
        suffix = suffix.split("-")[0]
    gender_char = suffix[0].upper()
    age_str = suffix[1:]
    age = int(age_str)
    gender = 1.0 if gender_char == "M" else 0.0
    normalized_age = float(age) / 19.0
    return np.asarray([normalized_age, gender], dtype=np.float32)


def _discover_split(data_root: str, split: str) -> str:
    # Allow "val" to fall back to "test" if val doesn't exist.
    root = Path(data_root)
    candidate = root / split
    if candidate.exists():
        return split
    if split == "val" and (root / "test").exists():
        return "test"
    # Some datasets may be stored directly under root/<class>/*.png (no split folders).
    for p in root.iterdir():
        if not p.is_dir():
            continue
        for f in p.iterdir():
            if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS:
                return ""
    raise FileNotFoundError(f"Missing split folder: {candidate}")


class WristFractureFolderDataset(Dataset):
    def __init__(
        self,
        *,
        data_root: str,
        split: str,
        transform: Optional[Callable] = None,
    ) -> None:
        self.data_root = data_root
        self.split = _discover_split(data_root, split)
        self.transform = transform

        split_root = Path(data_root) / self.split if self.split else Path(data_root)
        class_dirs = [p for p in split_root.iterdir() if p.is_dir()]
        if not class_dirs:
            raise RuntimeError(f"No class folders found under: {split_root}")

        # Keep stable ordering.
        class_dirs = sorted(class_dirs, key=lambda p: p.name)
        all_numeric = all(p.name.isdigit() for p in class_dirs)
        if all_numeric:
            class_to_label = {p.name: int(p.name) for p in class_dirs}
            num_classes = max(class_to_label.values()) + 1
        else:
            class_to_label = {p.name: i for i, p in enumerate(class_dirs)}
            num_classes = len(class_to_label)

        samples: list[Sample] = []
        for class_dir in class_dirs:
            label = class_to_label[class_dir.name]
            for entry in sorted(class_dir.iterdir(), key=lambda p: p.name):
                if entry.suffix.lower() not in IMG_EXTENSIONS:
                    continue
                meta = _parse_meta_from_filename(entry.name)
                samples.append(Sample(path=str(entry), label=label, meta=meta))

        if not samples:
            raise RuntimeError(f"Found 0 images under: {split_root}")
        self.samples = samples
        self.class_to_label = class_to_label
        self.num_classes = int(num_classes)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.tensor(s.label, dtype=torch.long)
        meta = torch.from_numpy(s.meta).to(dtype=torch.float32)
        return img, target, meta, s.path


def class_counts(dataset: WristFractureFolderDataset) -> np.ndarray:
    labels = np.asarray([s.label for s in dataset.samples], dtype=np.int64)
    return np.bincount(labels, minlength=int(dataset.num_classes))
