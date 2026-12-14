import csv
from pathlib import Path

import pytest

from eartrust.data import ManifestError, load_pair_manifest, load_split_manifest

SPLIT_HEADER = ("image", "identity", "split")
PAIR_HEADER = ("pair_id", "path_a", "identity_a", "path_b", "identity_b", "label")

SPLIT_ROWS = [
    ("a/1.jpg", "idA", "train"),
    ("a/2.jpg", "idA", "train"),
    ("b/1.jpg", "idB", "val"),
    ("b/2.jpg", "idB", "val"),
    ("c/1.jpg", "idC", "test"),
    ("c/2.jpg", "idC", "test"),
    ("d/1.jpg", "idD", "test"),
    ("d/2.jpg", "idD", "test"),
]

PAIR_ROWS = [
    ("p1", "c/1.jpg", "idC", "c/2.jpg", "idC", 1),
    ("p2", "c/1.jpg", "idC", "d/1.jpg", "idD", 0),
]


def write_csv(path: Path, header: tuple[str, ...], rows: list[tuple[object, ...]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def make_split(tmp_path: Path, rows: list[tuple[object, ...]] = SPLIT_ROWS) -> Path:
    return write_csv(tmp_path / "split.csv", SPLIT_HEADER, rows)


def make_pairs(tmp_path: Path, rows: list[tuple[object, ...]] = PAIR_ROWS) -> Path:
    return write_csv(tmp_path / "pairs.csv", PAIR_HEADER, rows)


def test_load_split_manifest(tmp_path: Path) -> None:
    manifest = load_split_manifest(make_split(tmp_path))
    assert len(manifest) == 8
    assert manifest.identity_set("train") == frozenset({"idA"})
    assert manifest.identity_set("val") == frozenset({"idB"})
    assert manifest.identity_set("test") == frozenset({"idC", "idD"})
    assert [entry.image for entry in manifest.entries("test")] == [
        "c/1.jpg",
        "c/2.jpg",
        "d/1.jpg",
        "d/2.jpg",
    ]


def test_check_files_and_paths_with_spaces(tmp_path: Path) -> None:
    rows = [
        ("a/one (1).jpg", "idA", "train"),
        ("a/one (2).jpg", "idA", "train"),
        ("b/one (1).jpg", "idB", "val"),
        ("b/one (2).jpg", "idB", "val"),
        ("c/one (1).jpg", "idC", "test"),
        ("c/one (2).jpg", "idC", "test"),
        ("d/one (1).jpg", "idD", "test"),
        ("d/one (2).jpg", "idD", "test"),
    ]
    path = make_split(tmp_path, rows)
    for image, _, _ in rows:
        target = tmp_path / image
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    manifest = load_split_manifest(path, data_root=tmp_path, check_files=True)
    assert len(manifest) == 8

    (tmp_path / rows[0][0]).unlink()
    with pytest.raises(FileNotFoundError, match="manifest paths do not exist"):
        load_split_manifest(path, data_root=tmp_path, check_files=True)


def test_identity_overlap_is_rejected(tmp_path: Path) -> None:
    rows = list(SPLIT_ROWS)
    rows[2] = ("b/1.jpg", "idA", "val")
    with pytest.raises(ManifestError, match="identity overlap"):
        load_split_manifest(make_split(tmp_path, rows))


def test_duplicate_image_is_rejected(tmp_path: Path) -> None:
    rows = list(SPLIT_ROWS) + [("a/1.jpg", "idA", "train")]
    with pytest.raises(ManifestError, match="duplicate image path"):
        load_split_manifest(make_split(tmp_path, rows))


def test_unknown_split_is_rejected(tmp_path: Path) -> None:
    rows = list(SPLIT_ROWS)
    rows[0] = ("a/1.jpg", "idA", "holdout")
    with pytest.raises(ManifestError, match="unknown split"):
        load_split_manifest(make_split(tmp_path, rows))


@pytest.mark.parametrize(
    "image",
    ["/absolute/1.jpg", "a/../1.jpg", "a\\1.jpg"],
)
def test_unsafe_paths_are_rejected(tmp_path: Path, image: str) -> None:
    rows = list(SPLIT_ROWS)
    rows[0] = (image, "idA", "train")
    with pytest.raises(ManifestError):
        load_split_manifest(make_split(tmp_path, rows))


def test_empty_split_manifest_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="empty manifest"):
        load_split_manifest(make_split(tmp_path, []))


def test_load_pair_manifest(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    pairs = load_pair_manifest(make_pairs(tmp_path), split, "test")
    assert len(pairs) == 2
    assert [pair.label for pair in pairs.pairs] == [1, 0]
    assert pairs.pairs[0].identity_a == pairs.pairs[0].identity_b
    assert pairs.pairs[1].identity_a != pairs.pairs[1].identity_b


def test_pair_path_must_be_in_the_named_split(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "a/1.jpg", "idA", "c/1.jpg", "idC", 0)]
    with pytest.raises(ManifestError, match="path_a is not in split"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_pair_identity_must_match_the_split_manifest(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "c/1.jpg", "idD", "c/2.jpg", "idC", 0)]
    with pytest.raises(ManifestError, match="identity_a does not match"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_genuine_pair_needs_one_identity(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "c/1.jpg", "idC", "d/1.jpg", "idD", 1)]
    with pytest.raises(ManifestError, match="genuine pair with different identities"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_impostor_pair_needs_two_identities(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "c/1.jpg", "idC", "c/2.jpg", "idC", 0)]
    with pytest.raises(ManifestError, match="impostor pair with the same identity"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_pair_order_must_be_canonical(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "c/2.jpg", "idC", "c/1.jpg", "idC", 1)]
    with pytest.raises(ManifestError, match="canonical order"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_duplicate_pair_is_rejected(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [
        ("p1", "c/1.jpg", "idC", "c/2.jpg", "idC", 1),
        ("p2", "c/1.jpg", "idC", "c/2.jpg", "idC", 1),
    ]
    with pytest.raises(ManifestError, match="duplicate unordered pair"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_duplicate_pair_id_is_rejected(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [
        ("p1", "c/1.jpg", "idC", "c/2.jpg", "idC", 1),
        ("p1", "c/1.jpg", "idC", "d/1.jpg", "idD", 0),
    ]
    with pytest.raises(ManifestError, match="duplicate pair_id"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_invalid_label_is_rejected(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    rows = [("p1", "c/1.jpg", "idC", "c/2.jpg", "idC", 2)]
    with pytest.raises(ManifestError, match="label must be 0 or 1"):
        load_pair_manifest(make_pairs(tmp_path, rows), split, "test")


def test_pair_check_files(tmp_path: Path) -> None:
    split = load_split_manifest(make_split(tmp_path))
    for image in ("c/1.jpg", "c/2.jpg", "d/1.jpg"):
        target = tmp_path / image
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    load_pair_manifest(
        make_pairs(tmp_path),
        split,
        "test",
        data_root=tmp_path,
        check_files=True,
    )
    (tmp_path / "d/1.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="pair paths do not exist"):
        load_pair_manifest(
            make_pairs(tmp_path),
            split,
            "test",
            data_root=tmp_path,
            check_files=True,
        )
