import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image

from eartrust.data.identity_dataset import EarIdentityDataset
from eartrust.data.manifest import load_split_manifest


def _write_split(path: Path) -> None:
    rows = [
        ("train/a.jpg", "idA", "train"),
        ("train/b.jpg", "idA", "train"),
        ("train/c.jpg", "idB", "train"),
        ("train/d.jpg", "idB", "train"),
        ("val/a.jpg", "idV", "val"),
        ("val/b.jpg", "idV", "val"),
        ("test/a.jpg", "idT", "test"),
        ("test/b.jpg", "idT", "test"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("image", "identity", "split"))
        writer.writerows(rows)


def test_identity_dataset_maps_labels_and_images(tmp_path: Path) -> None:
    _write_split(tmp_path / "split.csv")
    for name in ("train/a.jpg", "train/b.jpg", "train/c.jpg", "train/d.jpg"):
        image_path = tmp_path / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 24), (100, 50, 25)).save(image_path, format="JPEG")
    manifest = load_split_manifest(tmp_path / "split.csv")
    dataset = EarIdentityDataset(
        manifest,
        tmp_path,
        image_size=16,
        transform=lambda image: image,
    )

    image, label = dataset[0]

    assert image.shape == (3, 16, 16)
    assert image.dtype == torch.float32
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0
    assert dataset.num_identities == 2
    assert label in dataset.identity_to_index.values()


def test_identity_dataset_limit_is_seeded(tmp_path: Path) -> None:
    _write_split(tmp_path / "split.csv")
    for name in ("train/a.jpg", "train/b.jpg", "train/c.jpg", "train/d.jpg"):
        image_path = tmp_path / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), (20, 20, 20)).save(image_path, format="JPEG")
    manifest = load_split_manifest(tmp_path / "split.csv")

    first = EarIdentityDataset(
        manifest,
        tmp_path,
        image_size=16,
        transform=lambda image: image,
        limit=3,
        seed=7,
    )
    second = EarIdentityDataset(
        manifest,
        tmp_path,
        image_size=16,
        transform=lambda image: image,
        limit=3,
        seed=7,
    )

    assert [entry.image for entry in first.entries] == [
        entry.image for entry in second.entries
    ]
