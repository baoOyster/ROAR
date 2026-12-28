"""Paired clean/occluded ear dataset for ROAR restoration training."""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from .manifest import SplitManifest, resolve_image
from .occlusion import MaskSpec, compose, occlusion_mask, telea_prefill
from .transforms import load_rgb, pad_to_square

ImageTransform = Callable[[Image.Image], Image.Image]

_AUG_SHIFT_PIXELS = 3


def train_augment(image: Image.Image, rng: random.Random) -> Image.Image:
    """Protocol section 5 training augmentation.

    Brightness/contrast jitter and a small translation with edge
    replication. No horizontal flip (ears are asymmetric).
    """
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
    dx = rng.randint(-_AUG_SHIFT_PIXELS, _AUG_SHIFT_PIXELS)
    dy = rng.randint(-_AUG_SHIFT_PIXELS, _AUG_SHIFT_PIXELS)
    if dx or dy:
        array = np.asarray(image, dtype=np.uint8)
        shifted = np.roll(array, (dy, dx), axis=(0, 1))
        if dy > 0:
            shifted[:dy] = shifted[dy : dy + 1]
        elif dy < 0:
            shifted[dy:] = shifted[dy - 1 : dy]
        if dx > 0:
            shifted[:, :dx] = shifted[:, dx : dx + 1]
        elif dx < 0:
            shifted[:, dx:] = shifted[:, dx - 1 : dx]
        image = Image.fromarray(shifted)
    return image


class RestorationPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Yields (occluded, clean, mask) uint8-based float tensors for one spec.

    Both tensors are CHW in [0, 1] at ``image_size``. The mask is deterministic
    per (image path, spec) via ``docs/protocol.md`` section 6, so the same probe
    image always carries the same occlusion for a given cell.

    Pass either ``spec`` (fixed cell) or ``spec_pool`` (a cell is drawn per
    sample from the pool with a per-item seeded RNG). ``augment`` applies the
    protocol's train-only augmentation; it does not change the mask, which is
    generated from the (path, spec) pair.
    """

    def __init__(
        self,
        manifest: SplitManifest,
        data_root: str,
        spec: MaskSpec | None = None,
        *,
        spec_pool: tuple[MaskSpec, ...] | None = None,
        spec_weights: tuple[float, ...] | None = None,
        image_size: int = 112,
        transform: ImageTransform | None = None,
        limit: int | None = None,
        seed: int = 123,
        prefill: str = "black",
        augment: bool = False,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")
        if spec is None and spec_pool is None:
            raise ValueError("spec or spec_pool is required")
        if spec_pool is not None and not spec_pool:
            raise ValueError("spec_pool must not be empty")
        if spec_weights is not None and spec_pool is None:
            raise ValueError("spec_weights requires spec_pool")
        if spec_weights is not None and len(spec_weights) != len(spec_pool or ()):
            raise ValueError("spec_weights must match spec_pool length")
        if spec_weights is not None and any(weight < 0 for weight in spec_weights):
            raise ValueError("spec_weights must be non-negative")

        entries = list(manifest.entries("train"))
        if limit is not None:
            if limit > len(entries):
                raise ValueError(f"limit={limit} exceeds split size {len(entries)}")
            entries = random.Random(seed).sample(entries, limit)
        if not entries:
            raise ValueError("no train entries for restoration pairs")

        self.entries: tuple = tuple(entries)
        self.data_root = data_root
        self.spec = spec
        self.spec_pool = spec_pool
        self.spec_weights = spec_weights
        self.seed = seed
        self.image_size = image_size
        self.transform = transform
        if prefill not in ("black", "telea"):
            raise ValueError("prefill must be 'black' or 'telea'")
        self.prefill = prefill
        self.augment = augment

    def __len__(self) -> int:
        return len(self.entries)

    def _prepare(self, entry, rng: random.Random) -> np.ndarray:
        image = load_rgb(resolve_image(self.data_root, entry.image))
        square = pad_to_square(image)
        if self.augment:
            square = train_augment(square, rng)
        if self.transform is not None:
            square = self.transform(square)
        resized = square.resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        # Pillow >= 10 hands out a read-only buffer; torch refuses
        # non-writable arrays, so make an explicit copy.
        return np.asarray(resized, dtype=np.uint8).copy()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed + index)
        entry = self.entries[index]
        image = self._prepare(entry, rng)
        if self.spec_pool is None:
            spec = self.spec
        elif self.spec_weights is None:
            spec = self.spec_pool[rng.randrange(len(self.spec_pool))]
        else:
            spec = rng.choices(self.spec_pool, weights=self.spec_weights, k=1)[0]
        height, width = image.shape[:2]
        mask = occlusion_mask(
            entry.image,
            spec.occlusion_type,
            spec.severity,
            height,
            width,
        )
        if self.prefill == "telea":
            occluded = telea_prefill(image, mask)
        else:
            occluded = compose(image, mask, fill_value=0.0)
        return (
            torch.from_numpy(occluded).permute(2, 0, 1).float().div_(255.0),
            torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0),
            torch.from_numpy(mask).unsqueeze(0),
        )
