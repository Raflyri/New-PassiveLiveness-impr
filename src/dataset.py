"""
Liveness Detection PyTorch Dataset
===================================
Loads preprocessed (MTCNN-cropped, 224 × 224) face images from the
directory structure produced by the preprocessing pipeline and applies
augmentation transforms.

Expected Layout
---------------
::

    root_dir/
    ├── live/   ← label 1 (genuine faces)
    │   ├── 000001.jpg
    │   └── ...
    └── spoof/  ← label 0 (spoofed / attacked faces)
        ├── 000001.jpg
        └── ...

Usage
-----
    from src.dataset import LivenessDataset, create_dataloader
    from src.augmentation import get_train_transforms

    ds   = LivenessDataset("dataset/processed/train", transform=get_train_transforms())
    loader = create_dataloader(ds, batch_size=32, shuffle=True)

    for images, labels in loader:
        print(images.shape, labels.shape)
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.augmentation import get_train_transforms, get_val_transforms

# ── Constants ─────────────────────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

CLASS_MAP = {
    "live":  1,   # genuine  (model predicts P(live))
    "spoof": 0,   # attack
}


class LivenessDataset(Dataset):
    """PyTorch ``Dataset`` for face liveness detection.

    Parameters
    ----------
    root_dir : str | Path
        Root directory containing ``live/`` and ``spoof/`` subfolders.
    transform : albumentations.Compose | None
        Albumentations augmentation pipeline.  If ``None``, the
        default validation transforms (resize + normalise) are applied.
    split : str
        Informational tag (``"train"`` / ``"val"`` / ``"test"``).  When
        ``"train"`` and *transform* is ``None``, training transforms
        are used automatically.
    """

    def __init__(
        self,
        root_dir: str | Path,
        transform=None,
        split: str = "train",
    ):
        self.root_dir  = Path(root_dir)
        self.split     = split
        self.transform = transform

        # Auto-select transforms when none provided
        if self.transform is None:
            self.transform = (
                get_train_transforms()
                if split == "train"
                else get_val_transforms()
            )

        # Collect image paths + labels
        self.samples: list[tuple[Path, int]] = []
        self._load_samples()

    # ── Internal ──────────────────────────────────────────────────
    def _load_samples(self) -> None:
        """Scan ``live/`` and ``spoof/`` directories for images."""
        for class_name, label in CLASS_MAP.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"  [WARN] Missing class directory: {class_dir}")
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((img_path, label))

        if not self.samples:
            raise FileNotFoundError(
                f"No images found in {self.root_dir}/{{live,spoof}}/. "
                f"Run preprocessing first."
            )

    # ── Dataset Protocol ──────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # Read image via OpenCV (BGR) → convert to RGB
        image = cv2.imread(str(img_path))
        if image is None:
            raise IOError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply albumentations transform
        transformed = self.transform(image=image)
        image_tensor = transformed["image"]

        # Ensure float tensor
        if not isinstance(image_tensor, torch.Tensor):
            image_tensor = torch.from_numpy(
                image_tensor.transpose(2, 0, 1)
            ).float()

        return image_tensor, label

    # ── Convenience ───────────────────────────────────────────────
    def class_distribution(self) -> dict[str, int]:
        """Return per-class sample counts."""
        dist: dict[str, int] = {}
        for _, label in self.samples:
            name = [k for k, v in CLASS_MAP.items() if v == label][0]
            dist[name] = dist.get(name, 0) + 1
        return dist

    def __repr__(self) -> str:
        dist = self.class_distribution()
        return (
            f"LivenessDataset(split={self.split!r}, "
            f"total={len(self)}, "
            f"live={dist.get('live', 0)}, "
            f"spoof={dist.get('spoof', 0)})"
        )


# ── Helper factory ────────────────────────────────────────────────────
def create_dataloader(
    dataset: LivenessDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a ``DataLoader`` with sensible defaults.

    Parameters
    ----------
    dataset : LivenessDataset
    batch_size : int
    shuffle : bool
    num_workers : int
        Set to 0 on Windows to avoid multiprocessing issues.
    pin_memory : bool
        Enable for CUDA transfers.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=False,
    )
