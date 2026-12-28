import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from eartrust.data import (
    ImageDataset,
    PairDataset,
    load_pair_manifest,
    load_split_manifest,
)

SPLIT_ROWS = [
    ("raw/ear vn/a/001 (1).jpg", "idA", "train"),
    ("raw/ear vn/a/001 (2).jpg", "idA", "train"),
    ("raw/ear vn/b/001 (1).jpg", "idB", "val"),
    ("raw/ear vn/b/001 (2).jpg", "idB", "val"),
    ("raw/ear vn/c/001 (1).jpg", "idC", "test"),
    ("raw/ear vn/c/001 (2).jpg", "idC", "test"),
    ("raw/ear vn/d/001 (1).jpg", "idD", "test"),
    ("raw/ear vn/d/001 (2).jpg", "idD", "test"),
]

PAIR_ROWS = [
    ("p1", "raw/ear vn/c/001 (1).jpg", "idC", "raw/ear vn/c/001 (2).jpg", "idC", 1),
    ("p2", "raw/ear vn/c/001 (1).jpg", "idC", "raw/ear vn/d/001 (1).jpg", "idD", 0),
]


def write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def build(tmp_path: Path):
    for image, _, _ in SPLIT_ROWS:
        target = tmp_path / image
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (9, 14), (4, 5, 6)).save(target)
    split_path = tmp_path / "split.csv"
    write_csv(split_path, ("image", "identity", "split"), SPLIT_ROWS)
    pair_path = tmp_path / "pairs.csv"
    write_csv(
        pair_path,
        ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"),
        PAIR_ROWS,
    )
    manifest = load_split_manifest(split_path, data_root=tmp_path, check_files=True)
    pairs = load_pair_manifest(
        pair_path, manifest, "test", data_root=tmp_path, check_files=True
    )
    return manifest, pairs


def test_image_dataset(tmp_path: Path) -> None:
    manifest, _ = build(tmp_path)
    dataset = ImageDataset(manifest, "test", tmp_path)
    assert len(dataset) == 4
    item = dataset[0]
    assert item["identity"] == "idC"
    assert item["split"] == "test"
    assert item["image"].shape == (112, 112, 3)
    assert [entry["identity"] for entry in dataset[0:2]] == ["idC", "idC"]


def test_pair_dataset(tmp_path: Path) -> None:
    _manifest, pairs = build(tmp_path)
    dataset = PairDataset(pairs, tmp_path)
    assert len(dataset) == 2
    genuine = dataset[0]
    impostor = dataset[1]
    assert genuine["label"] == 1
    assert genuine["identity_a"] == genuine["identity_b"]
    assert genuine["image_a"].shape == (112, 112, 3)
    assert impostor["label"] == 0
    assert impostor["identity_a"] != impostor["identity_b"]
    assert impostor["image_b"].shape == (112, 112, 3)
    assert [pair["pair_id"] for pair in dataset[0:2]] == ["p1", "p2"]


def test_custom_transform_is_used(tmp_path: Path) -> None:
    _, pairs = build(tmp_path)
    dataset = PairDataset(
        pairs,
        tmp_path,
        transform=lambda path: np.zeros((4, 5, 3), dtype=np.uint8),
    )
    item = dataset[0]
    assert item["image_a"].shape == (4, 5, 3)
    assert item["image_b"].shape == (4, 5, 3)


def test_restoration_pair_spec_weights(tmp_path: Path) -> None:
    from eartrust.data.occlusion import full_grid
    from eartrust.data.restoration_pairs import RestorationPairDataset

    manifest, _ = build(tmp_path)
    with pytest.raises(ValueError):
        RestorationPairDataset(
            manifest, str(tmp_path), spec=full_grid()[0], spec_weights=(1.0,)
        )
    with pytest.raises(ValueError):
        RestorationPairDataset(
            manifest, str(tmp_path), spec_pool=full_grid(), spec_weights=(1.0,)
        )
    dataset = RestorationPairDataset(
        manifest,
        str(tmp_path),
        spec_pool=full_grid(),
        spec_weights=(0.0,) * 11 + (1.0,),
    )
    occluded, clean, mask = dataset[0]
    assert occluded.shape == (3, 112, 112)
    assert clean.shape == (3, 112, 112)
    assert mask.shape == (1, 112, 112)


def test_restoration_pair_spec_pool_and_augment(tmp_path: Path) -> None:
    from eartrust.data.occlusion import full_grid
    from eartrust.data.restoration_pairs import RestorationPairDataset

    manifest, _ = build(tmp_path)
    dataset = RestorationPairDataset(
        manifest, str(tmp_path), spec_pool=full_grid(), seed=123, augment=True
    )
    occluded, clean, mask = dataset[0]
    assert occluded.shape == (3, 112, 112)
    assert clean.shape == (3, 112, 112)
    assert mask.shape == (1, 112, 112)
    assert float(mask.max()) <= 1.0
    # same seed -> same mask choice and augmentation (deterministic)
    other = RestorationPairDataset(
        manifest, str(tmp_path), spec_pool=full_grid(), seed=123, augment=True
    )
    assert np.allclose(other[0][2], mask)
