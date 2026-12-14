"""Deterministic preprocessing for ear images (docs/protocol.md section 5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 112


def load_rgb(path: str | Path) -> Image.Image:
    """Decode an image, honour EXIF orientation, and return an RGB copy."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB").copy()


def pad_to_square(image: Image.Image) -> Image.Image:
    """Pad to a square with edge replication; never stretch the image."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got shape {array.shape}")
    height, width = array.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("empty image")
    if height == width:
        return image.copy()

    target = max(height, width)
    top = (target - height) // 2
    bottom = target - height - top
    left = (target - width) // 2
    right = target - width - left
    padded = np.pad(array, ((top, bottom), (left, right), (0, 0)), mode="edge")
    return Image.fromarray(padded)


def preprocess_pil(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Pad to a square, resize bilinearly, and return uint8 HxWx3."""
    if size <= 0:
        raise ValueError("size must be positive")
    square = pad_to_square(image)
    resized = square.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def preprocess_image(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load one image with the evaluation-time preprocessing."""
    return preprocess_pil(load_rgb(path), size=size)
