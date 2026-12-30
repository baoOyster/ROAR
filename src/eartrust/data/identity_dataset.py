"""Identity-labelled dataset for fine-tuning the ear verifier."""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms  # type: ignore[import-untyped]

from .manifest import ImageEntry, SplitManifest, resolve_image
from .transforms import load_rgb, preprocess_pil

ImageTransform = Callable[[Image.Image], Image.Image]


def default_train_transform() -> ImageTransform:
    """Mild geometric and photometric augmentation; never horizontal flip."""
    return transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=7,
                translate=(0.04, 0.04),
                scale=(0.90, 1.10),
                fill=0,
            ),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.10,
                hue=0.02,
            ),
        ]
    )


def flip_train_transform() -> ImageTransform:
    """``default_train_transform`` plus a random horizontal flip (p=0.5).

    A horizontal flip mirrors the ear: a left ear becomes a right ear. Only
    use it when the verifier should treat both sides as the same identity.
    """
    return transforms.Compose([transforms.RandomHorizontalFlip(p=0.5), default_train_transform()])


TRAIN_TRANSFORMS: dict[str, Callable[[], ImageTransform]] = {
    "default": default_train_transform,
    "flip": flip_train_transform,
}


def train_transform_by_name(name: str | None) -> ImageTransform:
    """Build a train transform by name; ``None`` and ``"default"`` keep the original behaviour."""
    if name is None:
        return default_train_transform()
    try:
        builder = TRAIN_TRANSFORMS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown train transform {name!r}; expected one of {sorted(TRAIN_TRANSFORMS)}"
        ) from exc
    return builder()


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert uint8 HxWx3 to float32 CHW in [0, 1]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {image.shape}")
    array = image if image.flags.writeable else image.copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


class EarIdentityDataset(Dataset[tuple[torch.Tensor, int]]):
    """Train-split images with a stable identity-to-index mapping."""

    def __init__(
        self,
        manifest: SplitManifest,
        data_root: str | Path,
        *,
        split: str = "train",
        image_size: int = 112,
        transform: ImageTransform | None = None,
        limit: int | None = None,
        seed: int = 42,
        train_transform: str | None = None,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")
        if transform is not None and train_transform is not None:
            raise ValueError("pass either transform or train_transform, not both")

        entries = list(manifest.entries(split))
        if limit is not None:
            if limit > len(entries):
                raise ValueError(f"limit={limit} exceeds split size {len(entries)}")
            entries = random.Random(seed).sample(entries, limit)
        if not entries:
            raise ValueError(f"no images in split {split!r}")

        self.entries: tuple[ImageEntry, ...] = tuple(entries)
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.transform = (
            transform if transform is not None else train_transform_by_name(train_transform)
        )

        identities = sorted({entry.identity for entry in self.entries})
        if len(identities) < 2:
            raise ValueError("identity dataset requires at least two identities")
        self.identity_to_index = {identity: index for index, identity in enumerate(identities)}

    @property
    def num_identities(self) -> int:
        return len(self.identity_to_index)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        entry = self.entries[index]
        image = load_rgb(resolve_image(self.data_root, entry.image))
        image = self.transform(image)
        tensor = image_to_tensor(preprocess_pil(image, size=self.image_size))
        return tensor, self.identity_to_index[entry.identity]
