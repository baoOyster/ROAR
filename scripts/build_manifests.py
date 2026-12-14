#!/usr/bin/env python3
"""Build the frozen split and verification-pair manifests.

Implements docs/protocol.md v1.3:

- VGGFace-Ear: published 600/60 split; 90 validation identities carved from the
  600 train identities with seed 42.
- EarVN1.0: 164 identities, 70/15/15 identity-disjoint split with seed 42.
- Resolution floor: shorter side >= 24 px for pair generation.
- Genuine pairs: at most 50 per identity; impostor pairs 1:1, balanced
  round-robin over identities, seed 42.

Outputs (under manifests/):

    split_vggface_ear.csv
    split_earvn1.csv
    pairs_vggface_ear_{train,val,test}.csv
    pairs_earvn1_{train,val,test}.csv
    manifest_report.md

The script refuses to overwrite existing manifests unless --force is passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SEED = 42
MIN_SIDE = 24
GENUINE_CAP = 50
SPLITS = ("train", "val", "test")
SPLIT_RANK = {name: i for i, name in enumerate(SPLITS)}

VGG_TRAIN = "raw/vggface_ear/VGGFace-Ear Dataset Annotations/CroppedEars/train600c"
VGG_TEST = "raw/vggface_ear/VGGFace-Ear Dataset Annotations/CroppedEars/2"
VGG_TRAIN_CSV = "raw/vggface_ear/VGGFace-Ear Dataset Annotations/detection_annotations_train_filtered.csv"
VGG_TEST_CSV = "raw/vggface_ear/VGGFace-Ear Dataset Annotations/detection_annotations_test_filtered.csv"
EARVN1 = "raw/earvn1/EarVN1.0 dataset/Images"

JPEG_SUFFIXES = {".jpg", ".jpeg"}


@dataclass(slots=True)
class ImageRecord:
    rel: str
    identity: str
    split: str
    usable: bool


@dataclass(slots=True)
class PairRecord:
    path_a: str
    identity_a: str
    path_b: str
    identity_b: str
    label: int


@dataclass
class Dataset:
    name: str
    split_ids: dict[str, list[str]]
    images: list[ImageRecord]
    unreadable: list[str]


def discover_identities(root: Path, pattern: str | None = None) -> dict[str, Path]:
    if not root.is_dir():
        raise SystemExit(f"Missing directory: {root}")
    identities: dict[str, Path] = {}
    for entry in os.scandir(root):
        if not entry.is_dir(follow_symlinks=False):
            continue
        if pattern and not re.fullmatch(pattern, entry.name):
            raise SystemExit(f"Unexpected identity directory {entry.name!r} in {root}")
        identities[entry.name] = Path(entry.path)
    if not identities:
        raise SystemExit(f"No identity directories under {root}")
    return dict(sorted(identities.items()))


def check_split_sizes(splits: dict[str, list[str]]) -> None:
    seen: set[str] = set()
    for name in SPLITS:
        ids = splits[name]
        if len(ids) < 10:
            raise SystemExit(f"Split {name!r} has {len(ids)} identities; protocol minimum is 10")
        if len(set(ids)) != len(ids):
            raise SystemExit(f"Duplicate identities in split {name!r}")
        overlap = seen & set(ids)
        if overlap:
            raise SystemExit(f"Identity overlap across splits: {sorted(overlap)[:3]}")
        seen |= set(ids)


def split_vggface(train_ids: list[str], test_ids: list[str]) -> dict[str, list[str]]:
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(train_ids))
    val_count = round(0.15 * len(train_ids))
    val = sorted(train_ids[int(i)] for i in perm[:val_count])
    train = sorted(train_ids[int(i)] for i in perm[val_count:])
    test = sorted(test_ids)
    overlap = set(train) & set(test)
    if overlap:
        raise SystemExit(f"VGGFace-Ear train/test identity overlap: {sorted(overlap)[:3]}")
    splits = {"train": train, "val": val, "test": test}
    check_split_sizes(splits)
    return splits


def split_earvn1(ids: list[str]) -> dict[str, list[str]]:
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(ids))
    n = len(ids)
    n_train = int(0.70 * n)
    n_val = int(0.85 * n) - n_train
    train = sorted(ids[int(i)] for i in perm[:n_train])
    val = sorted(ids[int(i)] for i in perm[n_train:n_train + n_val])
    test = sorted(ids[int(i)] for i in perm[n_train + n_val:])
    splits = {"train": train, "val": val, "test": test}
    check_split_sizes(splits)
    return splits


def jpeg_size(path: Path) -> tuple[int, int]:
    """Return (width, height) from the JPEG SOF marker without decoding pixels."""
    with path.open("rb") as fh:
        if fh.read(2) != b"\xff\xd8":
            raise ValueError("not a JPEG")
        segments = 0
        while True:
            byte = fh.read(1)
            while byte and byte != b"\xff":
                byte = fh.read(1)
            if not byte:
                raise ValueError("EOF before SOF")
            marker = fh.read(1)
            while marker == b"\xff":
                marker = fh.read(1)
            if not marker:
                raise ValueError("EOF in marker")
            code = marker[0]
            if code in (0x01, 0xD8, 0xD9) or 0xD0 <= code <= 0xD7:
                continue
            raw = fh.read(2)
            if len(raw) != 2:
                raise ValueError("EOF in segment length")
            length = (raw[0] << 8) | raw[1]
            if length < 2:
                raise ValueError("invalid segment length")
            segments += 1
            if segments > 1000:
                raise ValueError("too many segments")
            if 0xC0 <= code <= 0xCF and code not in (0xC4, 0xC8, 0xCC):
                sof = fh.read(5)
                if len(sof) != 5:
                    raise ValueError("EOF in SOF")
                height = (sof[1] << 8) | sof[2]
                width = (sof[3] << 8) | sof[4]
                return width, height
            if code == 0xDA:
                raise ValueError("SOS before SOF")
            fh.seek(length - 2, os.SEEK_CUR)


def image_size(path: Path) -> tuple[int, int]:
    try:
        return jpeg_size(path)
    except (OSError, ValueError):
        with Image.open(path) as im:
            return im.size


def load_vgg_dims(
    path: Path, identities: set[str]
) -> dict[tuple[str, str, int], tuple[int, int]]:
    dims: dict[tuple[str, str, int], tuple[int, int]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["folder"] not in identities:
                continue
            key = (row["folder"], row["file_img"], int(row["num_object"]))
            dims[key] = (int(row["width"]), int(row["height"]))
    return dims


def vgg_key(rel: str) -> tuple[str, str, int]:
    path = Path(rel)
    file_img, num_object = path.stem.rsplit("_", 1)
    return path.parent.name, file_img + ".jpg", int(num_object)


def make_vgg_resolver(
    dims: dict[tuple[str, str, int], tuple[int, int]],
) -> Callable[[str, Path], bool]:
    def resolve(rel: str, path: Path) -> bool:
        # The released crops are the detected bbox plus a small border, so a
        # bbox whose shorter side already passes the floor implies a crop above
        # the floor. Everything else is measured from the JPEG header.
        bbox = dims.get(vgg_key(rel))
        if bbox is not None and min(bbox) >= MIN_SIDE:
            return True
        width, height = image_size(path)
        return min(width, height) >= MIN_SIDE

    return resolve


def make_plain_resolver() -> Callable[[str, Path], bool]:
    def resolve(rel: str, path: Path) -> bool:
        width, height = image_size(path)
        return min(width, height) >= MIN_SIDE

    return resolve


def scan(
    dataset_name: str,
    split_ids: dict[str, list[str]],
    roots: dict[str, Path],
    data_root_path: Path,
    resolver: Callable[[str, Path], bool],
) -> Dataset:
    images: list[ImageRecord] = []
    unreadable: list[str] = []
    scanned = 0
    for split in SPLITS:
        for identity in split_ids[split]:
            id_dir = roots[split] / identity
            for entry in os.scandir(id_dir):
                if not entry.is_file(follow_symlinks=False):
                    continue
                if Path(entry.name).suffix.lower() not in JPEG_SUFFIXES:
                    continue
                path = Path(entry.path)
                rel = path.relative_to(data_root_path).as_posix()
                try:
                    usable = resolver(rel, path)
                except (UnidentifiedImageError, OSError, ValueError, IndexError):
                    unreadable.append(rel)
                    continue
                images.append(ImageRecord(rel, identity, split, usable))
                scanned += 1
                if scanned % 20000 == 0:
                    print(f"[{dataset_name}] scanned {scanned:,} images", flush=True)
    images.sort(key=lambda r: (SPLIT_RANK[r.split], r.identity, r.rel))
    return Dataset(dataset_name, split_ids, images, unreadable)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_split_manifest(dataset: Dataset, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["image", "identity", "split"])
        for record in dataset.images:
            writer.writerow([record.rel, record.identity, record.split])


def combination_at(images: list[str], index: int) -> tuple[str, str]:
    for i in range(len(images) - 1):
        count = len(images) - 1 - i
        if index < count:
            return images[i], images[i + 1 + index]
        index -= count
    raise IndexError(index)


def generate_pairs(dataset: Dataset, split: str) -> tuple[list[PairRecord], list[str]]:
    usable_by_identity: dict[str, list[str]] = defaultdict(list)
    identity_by_rel: dict[str, str] = {}
    for record in dataset.images:
        if record.split != split:
            continue
        identity_by_rel[record.rel] = record.identity
        if record.usable:
            usable_by_identity[record.identity].append(record.rel)
    for images in usable_by_identity.values():
        images.sort()

    warnings: list[str] = []
    ids = sorted(usable_by_identity)
    rng = np.random.default_rng(SEED)
    genuine: list[tuple[str, str]] = []
    for identity in ids:
        images = usable_by_identity[identity]
        n = len(images)
        if n < 2:
            warnings.append(f"{dataset.name}/{split}: {identity} has <2 usable images")
            continue
        total = n * (n - 1) // 2
        if total <= GENUINE_CAP:
            genuine.extend(combinations(images, 2))
        else:
            selected = rng.permutation(total)[:GENUINE_CAP]
            selected.sort()
            genuine.extend(combination_at(images, int(i)) for i in selected)

    if not genuine:
        raise SystemExit(f"{dataset.name}/{split}: no genuine pairs")

    pool = [identity for identity in ids if usable_by_identity[identity]]
    if len(pool) < 2:
        raise SystemExit(f"{dataset.name}/{split}: fewer than 2 identities with usable images")

    a_order = [pool[int(i)] for i in rng.permutation(len(pool))]
    b_order = [pool[int(i)] for i in rng.permutation(len(pool))]
    seen: set[tuple[str, str]] = set()
    impostor: list[tuple[str, str]] = []
    ai = bi = attempts = 0
    attempt_limit = len(genuine) * 200 + 10000
    while len(impostor) < len(genuine):
        if attempts >= attempt_limit:
            raise SystemExit(f"{dataset.name}/{split}: could not sample enough impostor pairs")
        identity_a = a_order[ai % len(a_order)]
        ai += 1
        identity_b = None
        for _ in range(len(b_order)):
            candidate = b_order[bi % len(b_order)]
            bi += 1
            if candidate != identity_a:
                identity_b = candidate
                break
        if identity_b is None:
            raise SystemExit(f"{dataset.name}/{split}: no impostor identity available")
        path_a = usable_by_identity[identity_a][int(rng.integers(len(usable_by_identity[identity_a])))]
        path_b = usable_by_identity[identity_b][int(rng.integers(len(usable_by_identity[identity_b])))]
        key = (path_a, path_b) if path_a < path_b else (path_b, path_a)
        attempts += 1
        if key in seen:
            continue
        seen.add(key)
        impostor.append(key)

    pairs: list[PairRecord] = []
    for path_a, path_b in genuine:
        pairs.append(PairRecord(path_a, identity_by_rel[path_a], path_b, identity_by_rel[path_b], 1))
    for path_a, path_b in impostor:
        pairs.append(PairRecord(path_a, identity_by_rel[path_a], path_b, identity_by_rel[path_b], 0))
    pairs.sort(key=lambda p: (p.label, p.path_a, p.path_b))
    return pairs, warnings


def write_pairs(dataset: Dataset, split: str, pairs: list[PairRecord], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["pair_id", "path_a", "identity_a", "path_b", "identity_b", "label"])
        for index, pair in enumerate(pairs):
            pair_id = f"{dataset.name}-{split}-{pair.label}-{index:06d}"
            writer.writerow(
                [pair_id, pair.path_a, pair.identity_a, pair.path_b, pair.identity_b, pair.label]
            )


def validate(
    dataset: Dataset,
    pairs_by_split: dict[str, list[PairRecord]],
    data_root_path: Path,
) -> None:
    split_identity_sets = {split: set(dataset.split_ids[split]) for split in SPLITS}
    if set.intersection(*(split_identity_sets[s] for s in SPLITS)):
        raise SystemExit(f"{dataset.name}: identity overlap across splits")

    rel_by_split: dict[str, set[str]] = {split: set() for split in SPLITS}
    identity_by_rel: dict[str, str] = {}
    usable_by_rel: dict[str, bool] = {}
    for record in dataset.images:
        if record.rel in identity_by_rel:
            raise SystemExit(f"{dataset.name}: duplicate image path {record.rel}")
        if record.identity not in split_identity_sets[record.split]:
            raise SystemExit(f"{dataset.name}: {record.rel} has identity outside its split")
        rel_by_split[record.split].add(record.rel)
        identity_by_rel[record.rel] = record.identity
        usable_by_rel[record.rel] = record.usable

    for split in SPLITS:
        if not rel_by_split[split]:
            raise SystemExit(f"{dataset.name}/{split}: empty split")

    for split, pairs in pairs_by_split.items():
        seen: set[tuple[str, str]] = set()
        genuine = impostor = 0
        per_identity: dict[str, int] = defaultdict(int)
        for pair in pairs:
            if pair.path_a >= pair.path_b:
                raise SystemExit(f"{dataset.name}/{split}: pair not in canonical order")
            for path, identity in ((pair.path_a, pair.identity_a), (pair.path_b, pair.identity_b)):
                if path not in identity_by_rel:
                    raise SystemExit(f"{dataset.name}/{split}: pair path not in manifest: {path}")
                if identity_by_rel[path] != identity:
                    raise SystemExit(f"{dataset.name}/{split}: identity mismatch for {path}")
                if not usable_by_rel[path]:
                    raise SystemExit(f"{dataset.name}/{split}: pair uses an image below the floor: {path}")
            key = (pair.path_a, pair.path_b)
            if key in seen:
                raise SystemExit(f"{dataset.name}/{split}: duplicate pair {key}")
            seen.add(key)
            if pair.label == 1:
                if pair.identity_a != pair.identity_b:
                    raise SystemExit(f"{dataset.name}/{split}: genuine pair with different identities")
                per_identity[pair.identity_a] += 1
                genuine += 1
            elif pair.label == 0:
                if pair.identity_a == pair.identity_b:
                    raise SystemExit(f"{dataset.name}/{split}: impostor pair with the same identity")
                impostor += 1
            else:
                raise SystemExit(f"{dataset.name}/{split}: invalid label {pair.label}")
        if genuine != impostor:
            raise SystemExit(f"{dataset.name}/{split}: genuine/impostor counts differ")
        if max(per_identity.values(), default=0) > GENUINE_CAP:
            raise SystemExit(f"{dataset.name}/{split}: genuine cap exceeded")

    missing = sum(1 for record in dataset.images if not (data_root_path / record.rel).is_file())
    if missing:
        raise SystemExit(f"{dataset.name}: {missing} manifest paths do not exist")


def build_report(
    datasets: list[Dataset],
    pairs_by_split: dict[str, dict[str, list[PairRecord]]],
    hashes: dict[str, str],
    warnings: list[str],
    path: Path,
) -> None:
    lines = [
        "# Manifest build report",
        "",
        "Generated by `scripts/build_manifests.py`.",
        "Protocol: `docs/protocol.md` v1.3.",
        f"Seed: {SEED}. Resolution floor: {MIN_SIDE} px. Genuine cap: {GENUINE_CAP} per identity.",
        "",
        "Split manifests contain every readable image. Pair manifests only use images",
        f"with a shorter side >= {MIN_SIDE} px.",
        "",
        "VGGFace-Ear: a crop whose annotation bbox shorter side is already >= 24 px",
        "is accepted without opening the JPEG; all other crops are measured from the",
        "file. This is safe because the released crops are the bbox plus a border.",
        "",
        "| Dataset | Split | Identities | Images | Usable | Excluded | Genuine pairs | Impostor pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        for split in SPLITS:
            records = [r for r in dataset.images if r.split == split]
            usable = sum(r.usable for r in records)
            pairs = pairs_by_split[dataset.name][split]
            genuine = sum(p.label == 1 for p in pairs)
            impostor = sum(p.label == 0 for p in pairs)
            lines.append(
                f"| {dataset.name} | {split} | {len(dataset.split_ids[split])} | "
                f"{len(records)} | {usable} | {len(records) - usable} | "
                f"{genuine} | {impostor} |"
            )

    lines.extend(["", "## Manifest hashes", "", "| File | SHA-256 |", "|---|---|"])
    for name in sorted(hashes):
        lines.append(f"| `{name}` | `{hashes[name]}` |")

    lines.extend(["", "## Warnings", ""])
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- None.")

    unreadable = {ds.name: ds.unreadable for ds in datasets if ds.unreadable}
    lines.extend(["", "## Unreadable images", ""])
    if unreadable:
        for name, paths in unreadable.items():
            lines.append(f"- {name}: {len(paths)} unreadable (excluded from the manifests)")
    else:
        lines.append("- None.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset root (default: EARTRUST_DATA or <repo>/data)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "manifests",
        help="Output directory (default: manifests/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing manifests (only for a deliberate protocol change)",
    )
    return parser.parse_args()


def main() -> int:
    from eartrust.paths import data_root

    args = parse_args()
    root = args.data_root.expanduser().resolve() if args.data_root else data_root()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        out_dir / "split_vggface_ear.csv",
        out_dir / "split_earvn1.csv",
    ]
    for dataset_name in ("vggface_ear", "earvn1"):
        for split in SPLITS:
            outputs.append(out_dir / f"pairs_{dataset_name}_{split}.csv")
    existing = [path for path in outputs if path.exists()]
    if existing and not args.force:
        listing = "\n".join(f"  {path}" for path in existing)
        raise SystemExit(
            "Refusing to overwrite frozen manifests (use --force only for a new "
            f"protocol version):\n{listing}"
        )

    print(f"Data root: {root}")
    print(f"Output:    {out_dir}")

    vgg_train_root = root / VGG_TRAIN
    vgg_test_root = root / VGG_TEST
    vgg_train_ids = list(discover_identities(vgg_train_root, r"n\d{6}"))
    vgg_test_ids = list(discover_identities(vgg_test_root, r"n\d{6}"))
    print(f"VGGFace-Ear identities: {len(vgg_train_ids)} train pool, {len(vgg_test_ids)} test")
    vgg_splits = split_vggface(vgg_train_ids, vgg_test_ids)
    vgg_dims = load_vgg_dims(root / VGG_TRAIN_CSV, set(vgg_train_ids))
    vgg_dims.update(load_vgg_dims(root / VGG_TEST_CSV, set(vgg_test_ids)))
    vgg = scan(
        "vggface_ear",
        vgg_splits,
        {"train": vgg_train_root, "val": vgg_train_root, "test": vgg_test_root},
        root,
        make_vgg_resolver(vgg_dims),
    )

    earvn1_root = root / EARVN1
    earvn1_ids = list(discover_identities(earvn1_root))
    print(f"EarVN1.0 identities: {len(earvn1_ids)}")
    earvn1_splits = split_earvn1(earvn1_ids)
    earvn1 = scan(
        "earvn1",
        earvn1_splits,
        {split: earvn1_root for split in SPLITS},
        root,
        make_plain_resolver(),
    )

    datasets = [vgg, earvn1]
    warnings: list[str] = []
    expected = {
        "vggface_ear": {"images": 234651, "train_ids": 510, "val_ids": 90, "test_ids": 60},
        "earvn1": {"images": 28412, "train_ids": 114, "val_ids": 25, "test_ids": 25},
    }
    for dataset in datasets:
        counts = expected[dataset.name]
        if len(dataset.images) != counts["images"]:
            warnings.append(
                f"{dataset.name}: {len(dataset.images):,} readable images "
                f"(expected {counts['images']:,})"
            )
        for split in SPLITS:
            key = f"{split}_ids"
            if key in counts and len(dataset.split_ids[split]) != counts[key]:
                warnings.append(
                    f"{dataset.name}/{split}: {len(dataset.split_ids[split])} identities "
                    f"(expected {counts[key]})"
                )

    pairs_by_split: dict[str, dict[str, list[PairRecord]]] = {}
    for dataset in datasets:
        split_path = out_dir / f"split_{dataset.name}.csv"
        write_split_manifest(dataset, split_path)
        pairs_by_split[dataset.name] = {}
        for split in SPLITS:
            pairs, split_warnings = generate_pairs(dataset, split)
            warnings.extend(split_warnings)
            pairs_by_split[dataset.name][split] = pairs
            write_pairs(dataset, split, pairs, out_dir / f"pairs_{dataset.name}_{split}.csv")
            print(
                f"[{dataset.name}/{split}] {len(dataset.split_ids[split])} identities, "
                f"{sum(1 for r in dataset.images if r.split == split):,} images, "
                f"{sum(p.label == 1 for p in pairs):,} genuine + "
                f"{sum(p.label == 0 for p in pairs):,} impostor pairs"
            )

    for dataset in datasets:
        validate(dataset, pairs_by_split[dataset.name], root)
        print(f"[{dataset.name}] validation: ok")

    hashes = {path.name: sha256(path) for path in outputs}
    build_report(datasets, pairs_by_split, hashes, warnings, out_dir / "manifest_report.md")

    print("\nWrote:")
    for path in outputs:
        print(f"  {path}")
    print(f"  {out_dir / 'manifest_report.md'}")
    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
