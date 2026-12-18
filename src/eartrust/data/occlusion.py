"""Deterministic synthetic occlusion masks (docs/protocol.md section 6).

Masks are float arrays in [0, 1] with shape (H, W): 1 marks an occluded pixel.
Generation is deterministic per (image path, type, severity) via
``default_rng(42 + stable_hash(image_path, type, severity))`` so E1-E4 always
see the same occlusion. Fill value is 0 (black) at compositing time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np

OCCLUSION_TYPES: tuple[str, ...] = ("rect", "blob", "band", "multi")
SEVERITY_LEVELS: tuple[float, ...] = (0.10, 0.30, 0.50)
SEED_BASE = 42


def stable_hash(image_path: str, occlusion_type: str, severity: float) -> int:
    """Stable, order-independent 64-bit hash for the RNG seed."""
    payload = f"{image_path}|{occlusion_type}|{severity:.2f}".encode()
    digest = blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _validate(type_name: str, severity: float) -> None:
    if type_name not in OCCLUSION_TYPES:
        raise ValueError(
            f"unknown occlusion type {type_name!r}; expected one of {OCCLUSION_TYPES}"
        )
    if not 0.0 < severity < 1.0:
        raise ValueError(f"severity must be in (0, 1), got {severity}")


def _rect_mask(rng: np.random.Generator, height: int, width: int, area: int) -> np.ndarray:
    aspect = rng.uniform(0.5, 2.0)
    mask_height = max(1, int(np.sqrt(area * aspect)))
    mask_width = max(1, int(area / mask_height))
    mask_height = min(mask_height, height)
    mask_width = min(mask_width, width)
    top = rng.integers(0, height - mask_height + 1)
    left = rng.integers(0, width - mask_width + 1)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top : top + mask_height, left : left + mask_width] = 1.0
    return mask


def _blob_mask(rng: np.random.Generator, height: int, width: int, area: int) -> np.ndarray:
    """Random ellipse clipped to the target pixel budget."""
    yy, xx = np.mgrid[0:height, 0:width]
    radius = float(np.sqrt(area / np.pi))
    center_y = rng.uniform(0.0, height - 1.0)
    center_x = rng.uniform(0.0, width - 1.0)
    distortion_x = rng.uniform(0.7, 1.3)
    distortion_y = rng.uniform(0.7, 1.3)
    angle = rng.uniform(0.0, np.pi)
    dx = (xx - center_x) / max(distortion_x * radius, 1e-6)
    dy = (yy - center_y) / max(distortion_y * radius, 1e-6)
    rotated = np.cos(angle) * dx + np.sin(angle) * dy
    vertical = -np.sin(angle) * dx + np.cos(angle) * dy
    distance = np.sqrt(rotated**2 + vertical**2)
    flat = distance.reshape(-1)
    # Pick exactly `area` pixels: if the ellipse covers fewer, extend to the
    # next-nearest pixels; if it covers more, clip to the nearest ones. This
    # keeps severity honest even when the ellipse falls partly outside the image.
    inside = flat <= 1.0
    inside_count = int(inside.sum())
    if inside_count < area:
        order = np.argsort(flat)
        flat = np.zeros(flat.shape, dtype=np.float32)
        flat[order[:area]] = 1.0
    elif inside_count > area:
        threshold = np.partition(distance.reshape(-1), area - 1)[area - 1]
        flat = (distance.reshape(-1) <= threshold).astype(np.float32)
    else:
        flat = inside.astype(np.float32)
    return flat.reshape(height, width)


def _band_mask(rng: np.random.Generator, height: int, width: int, area: int) -> np.ndarray:
    """A band across the image (scarf/collar-like diagonal stripe)."""
    mask = np.zeros((height, width), dtype=np.float32)
    band_thickness = max(1.0, area / max(height, width))
    offset = rng.uniform(-1.0, 1.0)
    slope = rng.uniform(0.2, 1.0) * rng.choice((-1.0, 1.0))
    vertical = rng.random() < 0.5
    if vertical:
        center = width / 2.0 + offset * width / 2.0
        band = np.abs(np.arange(width) - center) <= band_thickness / 2.0
        mask[:, band] = 1.0
    else:
        center = height / 2.0 + offset * height / 2.0
        band = np.abs(np.arange(height) - center) <= band_thickness / 2.0
        mask[band, :] = 1.0
    # Add a tilt for a more collar-like diagonal.
    if not vertical:
        yy, xx = np.mgrid[0:height, 0:width]
        tilt = slope * (xx - width / 2.0) * 0.5
        band = np.abs((yy - center) - tilt) <= band_thickness / 2.0
        mask = band.astype(np.float32)
    return mask


def _multi_mask(
    rng: np.random.Generator,
    height: int,
    width: int,
    area: int,
    pieces: Iterable[tuple[str, float]],
) -> np.ndarray:
    """Random erasing: 2-3 occluders of the given sub-types and fractions."""
    mask = np.zeros((height, width), dtype=np.float32)
    for subtype, fraction in pieces:
        sub_area = int(area * fraction)
        if subtype == "rect":
            piece = _rect_mask(rng, height, width, sub_area)
        elif subtype == "blob":
            piece = _blob_mask(rng, height, width, sub_area)
        else:
            raise ValueError(f"unknown erasing subtype {subtype!r}")
        mask = np.maximum(mask, piece)
    actual = int(mask.sum())
    if actual == area:
        return mask
    flat = mask.reshape(-1)
    if actual > area:
        # Too many overlaps: randomly thin the occluded pixels to the budget.
        indices = np.flatnonzero(flat > 0)
        rng.shuffle(indices)
        keep = indices[:area]
        flat[:] = 0.0
        flat[keep] = 1.0
    else:
        # Too few visible pixels after clipping: extend with random pixels.
        free = np.flatnonzero(flat == 0)
        rng.shuffle(free)
        flat[free[: area - actual]] = 1.0
    return flat.reshape(height, width)


def _subpieces(severity: float, rng: np.random.Generator) -> list[tuple[str, float]]:
    fractions = rng.dirichlet([1.0] * rng.integers(2, 4))
    fractions = [max(0.15, min(0.6, float(f))) for f in fractions]
    total = sum(fractions)
    fractions = [f / total for f in fractions]
    subtypes = ["rect", "blob"]
    rng.shuffle(subtypes)
    pieces = []
    for fraction in fractions:
        subtype = subtypes[len(pieces) % len(subtypes)]
        pieces.append((subtype, fraction))
    return pieces


def occlusion_mask(
    image_path: str,
    occlusion_type: str,
    severity: float,
    height: int,
    width: int,
    *,
    seed_base: int = SEED_BASE,
) -> np.ndarray:
    """Return the deterministic (H, W) float32 mask for one image/type/severity."""
    _validate(occlusion_type, severity)
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    rng = np.random.default_rng(
        seed_base + stable_hash(image_path, occlusion_type, severity)
    )
    total_area = height * width
    area = int(total_area * severity)

    if occlusion_type == "rect":
        return _rect_mask(rng, height, width, area)
    if occlusion_type == "blob":
        return _blob_mask(rng, height, width, area)
    if occlusion_type == "band":
        return _band_mask(rng, height, width, area)
    pieces = _subpieces(severity, rng)
    return _multi_mask(rng, height, width, area, pieces)


def telea_prefill(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
) -> np.ndarray:
    """Fill occluded pixels with OpenCV Telea inpainting.

    Training-side twin of the E2-Inpaint baseline so the restorer sees the same
    prefilled input distribution at train and eval time. ``image`` is uint8
    HxWx3; ``mask`` is float (H, W), 1 = occluded.
    """
    import cv2  # deferred: opencv-python is heavy; the core package stays lean.

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} does not match image shape {image.shape[:2]}"
        )
    occluded = mask > 0.5
    if not occluded.any():
        return image.copy()
    mask_u8 = (occluded * 255).astype(np.uint8)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    restored_bgr = cv2.inpaint(bgr, mask_u8, radius, cv2.INPAINT_TELEA)
    restored = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    return np.clip(restored, 0, 255).astype(np.uint8)


def compose(
    image: np.ndarray,
    mask: np.ndarray,
    fill_value: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Black out the occluded pixels; visible pixels stay untouched."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} does not match image shape {image.shape[:2]}"
        )
    occluded = mask[..., None] > 0.5
    composed = image.astype(np.float32).copy()
    composed[occluded[..., 0]] = fill_value
    return np.clip(composed, 0, 255).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class MaskSpec:
    """One (type, severity) condition of the protocol grid."""

    occlusion_type: str
    severity: float

    @property
    def label(self) -> str:
        return f"{self.occlusion_type}_{self.severity * 100:.0f}"


def full_grid(
    types: Iterable[str] = OCCLUSION_TYPES,
    severities: Iterable[float] = SEVERITY_LEVELS,
) -> tuple[MaskSpec, ...]:
    """The 12 (type, severity) cells of the protocol grid."""
    specs: list[MaskSpec] = []
    for occlusion_type in types:
        for severity in severities:
            specs.append(MaskSpec(occlusion_type=occlusion_type, severity=severity))
    return tuple(specs)
