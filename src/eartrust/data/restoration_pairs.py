"""Paired clean/occluded ear dataset for ROAR restoration training."""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import SplitManifest, resolve_image
from .occlusion import MaskSpec, compose, occlusion_mask, telea_prefill
from .transforms import load_rgb, pad_to_square

ImageTransform = Callable[[Image.Image], Image.Image]


class RestorationPairDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Yields (occluded, clean, mask) uint8-based float tensors for one spec.

    Both tensors are CHW in [0, 1] at ``image_size``. The mask is deterministic
    per (image path, spec) via ``docs/protocol.md`` section 6, so the same probe
    image always carries the same occlusion for a given cell.
    """

    def __init__(
        self,
        manifest: SplitManifest,
        data_root: str,
        spec: MaskSpec,
        *,
        image_size: int = 112,
        transform: ImageTransform | None = None,
        limit: int | None = None,
        seed: int = 123,
        prefill: str = "black",
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")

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
        self.image_size = image_size
        self.transform = transform
        if prefill not in ("black", "telea"):
            raise ValueError("prefill must be 'black' or 'telea'")
        self.prefill = prefill

    def __len__(self) -> int:
        return len(self.entries)

    def _prepare(self, entry) -> np.ndarray:
        image = load_rgb(resolve_image(self.data_root, entry.image))
        square = pad_to_square(image)
        if self.transform is not None:
            square = self.transform(square)
        resized = square.resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        return np.asarray(resized, dtype=np.uint8)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = self.entries[index]
        image = self._prepare(entry)
        height, width = image.shape[:2]
        mask = occlusion_mask(
            entry.image,
            self.spec.occlusion_type,
            self.spec.severity,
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
