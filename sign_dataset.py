"""PyTorch datasets for fixed-length SignBridge features."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sign_models import CLASSES, FEATURES, FRAMES


COORDINATES = 147
POINTS = 49
SCALE_JITTER = 0.06
XY_JITTER = 0.03
AUGMENT_PROBABILITY = 0.75


def augment_clip(clip: torch.Tensor) -> torch.Tensor:
    """Apply the same small spatial transform to every measured point in a clip."""
    augmented = clip.clone()
    coordinates = augmented[:, :COORDINATES].reshape(FRAMES, POINTS, 3)
    measured = clip[:, COORDINATES:COORDINATES + POINTS].bool().unsqueeze(-1)
    scale = 1.0 + (torch.rand(()) * 2.0 - 1.0) * SCALE_JITTER
    shift = (torch.rand(2) * 2.0 - 1.0) * XY_JITTER
    coordinates.mul_(scale)
    coordinates[:, :, :2].add_(shift)
    coordinates.masked_fill_(~measured, 0)
    return augmented


class SignDataset(Dataset):
    def __init__(self, root: Path, split: str, *, augment: bool = False) -> None:
        if split not in ("train", "val"):
            raise ValueError("Phase 4 loads only train and val arrays.")
        if augment and split != "train":
            raise ValueError("Augmentation is for training only.")
        features = np.load(root / f"X_{split}.npy", allow_pickle=False)
        labels = np.load(root / f"y_{split}.npy", allow_pickle=False)
        if features.ndim != 3 or features.shape[1:] != (FRAMES, FEATURES) or features.dtype != np.float32:
            raise ValueError(f"Unexpected feature shape or dtype for {split}: {features.shape}, {features.dtype}")
        if labels.shape != (len(features),) or labels.dtype != np.int64 or not len(labels):
            raise ValueError(f"Unexpected label shape or dtype for {split}: {labels.shape}, {labels.dtype}")
        masks = features[:, :, COORDINATES:]
        if not np.isfinite(features).all() or not ((masks == 0) | (masks == 1)).all():
            raise ValueError(f"Non-finite features or invalid masks in {split}.")
        coordinates = features[:, :, :COORDINATES].reshape(len(features), FRAMES, POINTS, 3)
        if np.any(coordinates[masks[:, :, :POINTS] == 0]):
            raise ValueError(f"Missing landmarks must have zero coordinates in {split}.")
        if not ((labels >= 0) & (labels < CLASSES)).all():
            raise ValueError(f"Class IDs out of range in {split}.")
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clip = self.features[index]
        if self.augment and torch.rand(()) < AUGMENT_PROBABILITY:
            clip = augment_clip(clip)
        return clip, self.labels[index]


def make_loaders(root: Path, batch_size: int, seed: int, *, augment: bool = True) -> tuple[DataLoader, DataLoader]:
    train = SignDataset(root, "train", augment=augment)
    val = SignDataset(root, "val")
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val, batch_size=batch_size, shuffle=False, num_workers=0,
        generator=torch.Generator().manual_seed(seed + 1),
    )
    return train_loader, val_loader
