"""Readers and validators for the frozen split and pair manifests.

The schemas are defined in docs/protocol.md sections 3 and 4. Manifest paths are
POSIX and relative to EARTRUST_DATA so the same files work on Windows, Linux,
and the Raspberry Pi.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SPLITS = ("train", "val", "test")
SPLIT_VALUES = frozenset(SPLITS)
SPLIT_HEADER = ("image", "identity", "split")
PAIR_HEADER = ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label")


class ManifestError(ValueError):
    """A manifest violates docs/protocol.md."""


@dataclass(frozen=True, slots=True)
class ImageEntry:
    image: str
    identity: str
    split: str


@dataclass(frozen=True, slots=True)
class PairEntry:
    pair_id: str
    path_a: str
    identity_a: str
    path_b: str
    identity_b: str
    label: int


@dataclass(frozen=True)
class SplitManifest:
    images: tuple[ImageEntry, ...]
    by_image: Mapping[str, ImageEntry]
    by_split: Mapping[str, tuple[ImageEntry, ...]]
    identities: Mapping[str, frozenset[str]]

    def __len__(self) -> int:
        return len(self.images)

    def entries(self, split: str) -> tuple[ImageEntry, ...]:
        try:
            return self.by_split[split]
        except KeyError as exc:
            raise ManifestError(f"unknown split {split!r}") from exc

    def identity_set(self, split: str) -> frozenset[str]:
        try:
            return self.identities[split]
        except KeyError as exc:
            raise ManifestError(f"unknown split {split!r}") from exc


@dataclass(frozen=True)
class PairManifest:
    split: str
    pairs: tuple[PairEntry, ...]

    def __len__(self) -> int:
        return len(self.pairs)


def _iter_rows(path: Path, expected: tuple[str, ...]) -> Iterator[dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        if header != expected:
            raise ManifestError(f"{path}: expected header {expected}, got {header}")
        yield from reader


def _check_rel_path(value: str, what: str) -> None:
    if not value:
        raise ManifestError(f"{what}: empty path")
    if "\\" in value:
        raise ManifestError(f"{what}: expected a POSIX path without backslashes: {value!r}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts:
        raise ManifestError(f"{what}: path must stay inside the data root: {value!r}")


def _check_identity(value: str, what: str) -> None:
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ManifestError(f"{what}: invalid identity {value!r}")


def resolve_image(data_root: Path, rel: str) -> Path:
    """Resolve a manifest path against the data root."""
    _check_rel_path(rel, "image")
    return Path(data_root).joinpath(*PurePosixPath(rel).parts)


def load_split_manifest(
    path: Path,
    data_root: Path | None = None,
    check_files: bool = False,
    require_all_splits: bool = True,
) -> SplitManifest:
    """Load and validate a split manifest.

    ``require_all_splits=False`` allows train-only manifests (external
    datasets used solely as extra fine-tuning identities).
    """
    if check_files and data_root is None:
        raise ValueError("data_root is required when check_files=True")

    images: list[ImageEntry] = []
    by_image: dict[str, ImageEntry] = {}
    by_split: dict[str, list[ImageEntry]] = {split: [] for split in SPLITS}
    identities: dict[str, set[str]] = {split: set() for split in SPLITS}

    for row in _iter_rows(Path(path), SPLIT_HEADER):
        image = row["image"]
        identity = row["identity"]
        split = row["split"]
        _check_rel_path(image, "image")
        _check_identity(identity, "identity")
        if split not in SPLIT_VALUES:
            raise ManifestError(f"{path}: unknown split {split!r} for {image!r}")
        if image in by_image:
            raise ManifestError(f"{path}: duplicate image path {image!r}")
        entry = ImageEntry(image, identity, split)
        images.append(entry)
        by_image[image] = entry
        by_split[split].append(entry)
        identities[split].add(identity)

    if not images:
        raise ManifestError(f"{path}: empty manifest")
    if require_all_splits:
        for split in SPLITS:
            if not by_split[split]:
                raise ManifestError(f"{path}: split {split!r} is empty")
    for index, first in enumerate(SPLITS):
        for second in SPLITS[index + 1:]:
            overlap = identities[first] & identities[second]
            if overlap:
                sample = sorted(overlap)[:3]
                raise ManifestError(
                    f"{path}: identity overlap between {first} and {second}: {sample}"
                )

    if check_files:
        assert data_root is not None
        missing = [rel for rel in by_image if not resolve_image(data_root, rel).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} manifest paths do not exist; first: {missing[:3]}"
            )

    return SplitManifest(
        tuple(images),
        by_image,
        {split: tuple(items) for split, items in by_split.items()},
        {split: frozenset(items) for split, items in identities.items()},
    )


def load_pair_manifest(
    path: Path,
    split_manifest: SplitManifest,
    split: str,
    data_root: Path | None = None,
    check_files: bool = False,
) -> PairManifest:
    """Load and validate a pair manifest for one split."""
    if split not in SPLIT_VALUES:
        raise ManifestError(f"unknown split {split!r}")
    if check_files and data_root is None:
        raise ValueError("data_root is required when check_files=True")

    pairs: list[PairEntry] = []
    pair_ids: set[str] = set()
    seen: set[tuple[str, str]] = set()

    for row in _iter_rows(Path(path), PAIR_HEADER):
        pair_id = row["pair_id"]
        path_a = row["path_a"]
        path_b = row["path_b"]
        identity_a = row["identity_a"]
        identity_b = row["identity_b"]

        if not pair_id:
            raise ManifestError(f"{path}: empty pair_id")
        if pair_id in pair_ids:
            raise ManifestError(f"{path}: duplicate pair_id {pair_id!r}")
        _check_rel_path(path_a, "path_a")
        _check_rel_path(path_b, "path_b")
        _check_identity(identity_a, "identity_a")
        _check_identity(identity_b, "identity_b")
        if path_a >= path_b:
            raise ManifestError(f"{path}: {pair_id}: paths are not in canonical order")

        entry_a = split_manifest.by_image.get(path_a)
        entry_b = split_manifest.by_image.get(path_b)
        if entry_a is None or entry_a.split != split:
            raise ManifestError(f"{path}: {pair_id}: path_a is not in split {split!r}")
        if entry_b is None or entry_b.split != split:
            raise ManifestError(f"{path}: {pair_id}: path_b is not in split {split!r}")
        if entry_a.identity != identity_a:
            raise ManifestError(f"{path}: {pair_id}: identity_a does not match the split manifest")
        if entry_b.identity != identity_b:
            raise ManifestError(f"{path}: {pair_id}: identity_b does not match the split manifest")

        try:
            label = int(row["label"])
        except ValueError as exc:
            raise ManifestError(f"{path}: {pair_id}: label is not an integer") from exc
        if label not in (0, 1):
            raise ManifestError(f"{path}: {pair_id}: label must be 0 or 1")
        if label == 1 and identity_a != identity_b:
            raise ManifestError(f"{path}: {pair_id}: genuine pair with different identities")
        if label == 0 and identity_a == identity_b:
            raise ManifestError(f"{path}: {pair_id}: impostor pair with the same identity")

        key = (path_a, path_b)
        if key in seen:
            raise ManifestError(f"{path}: {pair_id}: duplicate unordered pair")
        seen.add(key)
        pair_ids.add(pair_id)
        pairs.append(PairEntry(pair_id, path_a, identity_a, path_b, identity_b, label))

    if not pairs:
        raise ManifestError(f"{path}: empty manifest")

    if check_files:
        assert data_root is not None
        missing = sorted(
            {
                rel
                for pair in pairs
                for rel in (pair.path_a, pair.path_b)
                if not resolve_image(data_root, rel).is_file()
            }
        )
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} pair paths do not exist; first: {missing[:3]}"
            )

    return PairManifest(split, tuple(pairs))
