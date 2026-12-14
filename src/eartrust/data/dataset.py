"""Datasets backed by the frozen manifests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .manifest import PairManifest, SplitManifest, resolve_image
from .transforms import preprocess_image

Transform = Callable[[Path], np.ndarray]


class ImageDataset(Sequence[dict[str, Any]]):
    """Images of one split, preprocessed on access."""

    def __init__(
        self,
        manifest: SplitManifest,
        split: str,
        data_root: str | Path,
        transform: Transform = preprocess_image,
    ) -> None:
        self.entries = manifest.entries(split)
        self.split = split
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        entry = self.entries[index]
        image = self.transform(resolve_image(self.data_root, entry.image))
        return {
            "image": image,
            "identity": entry.identity,
            "path": entry.image,
            "split": entry.split,
        }


class PairDataset(Sequence[dict[str, Any]]):
    """Verification pairs of one split, preprocessed on access."""

    def __init__(
        self,
        manifest: PairManifest,
        data_root: str | Path,
        transform: Transform = preprocess_image,
    ) -> None:
        self.manifest = manifest
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest.pairs)

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        pair = self.manifest.pairs[index]
        return {
            "pair_id": pair.pair_id,
            "label": pair.label,
            "identity_a": pair.identity_a,
            "identity_b": pair.identity_b,
            "path_a": pair.path_a,
            "path_b": pair.path_b,
            "image_a": self.transform(resolve_image(self.data_root, pair.path_a)),
            "image_b": self.transform(resolve_image(self.data_root, pair.path_b)),
        }
