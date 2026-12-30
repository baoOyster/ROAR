#!/usr/bin/env python3
"""Audit the UERC 2023 training archive and emit a train-only manifest.

The UERC 2023 training archive bundles two corpora:

* UERC 2017/2019 web images: ~14,004 images, ~650 identities
* VGGFace-Ear: 234,651 images, all 660 identities -- including the 60 test
  identities this project must never see in training.

Only the first corpus may join fine-tuning. This script:

1. walks the UERC root for images (identity = parent directory name, or from
   an optional --identity-map CSV with columns image,identity),
2. computes the SHA-256 of every image,
3. excludes every image whose hash matches any image in the reference
   manifests (VGGFace-Ear and EarVN1.0, any split),
4. drops identities left with fewer than --min-images-per-identity images,
5. writes manifests/split_uerc2023.csv (columns image,identity,split, all
   rows split=train) with `image` a POSIX path relative to EARTRUST_DATA.

The UERC 2023 public corpus is separated by file extension: the 234,651
VGGFace-Ear-derived images are .jpg, the 14,004 UERC web images (650
identities) are .png. Pass --include-exts .png to keep only the web corpus;
the SHA-256 check below then guards the remainder on machines where the
reference images are present.

Reference hashes are cached in <uerc-root>/.uerc2023_hash_cache.json keyed by
absolute path with size+mtime, so re-runs only hash new or changed files.

Usage (local or Colab):

    EARTRUST_DATA=/content/data python scripts/audit_uerc2023.py \
        --uerc-root raw/uerc2023

Optional:
    --identity-map path/to/mapping.csv   # columns image,identity; image is
                                          # relative to --uerc-root
    --skip-substring vggface             # exclude paths containing substring
                                          # (repeatable, case-insensitive)
    --min-images-per-identity 2          # default 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VGGFACE_ID = re.compile(r"^n\d{6}$")
CACHE_NAME = ".uerc2023_hash_cache.json"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_many(paths: list[Path], workers: int) -> dict[str, str]:
    if not paths:
        return {}
    if workers <= 1:
        return {str(p): sha256_of(p) for p in paths}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(sha256_of, paths, chunksize=64)
    return {str(p): sha for p, sha in zip(paths, results, strict=True)}


def load_cache(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def cached_sha256(
    path: Path,
    cache: dict[str, dict[str, object]],
    workers: int,
) -> str:
    entry = cache.get(str(path))
    try:
        stat = path.stat()
    except OSError:
        return ""
    if (
        isinstance(entry, dict)
        and entry.get("size") == stat.st_size
        and entry.get("mtime_ns") == stat.st_mtime_ns
        and isinstance(entry.get("sha256"), str)
    ):
        return str(entry["sha256"])
    sha = sha256_of(path)
    cache[str(path)] = {
        "sha256": sha,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    return sha


def read_image_column(manifest: Path) -> list[str]:
    images: list[str] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image = row.get("image", "").strip()
            if image:
                images.append(image)
    return images


def read_identity_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image = row.get("image", "").strip()
            identity = row.get("identity", "").strip()
            if image and identity:
                mapping[image] = identity
    return mapping


def iter_images(
    root: Path,
    skips: list[str],
    include_exts: list[str] | None = None,
) -> Iterable[Path]:
    for entry in sorted(root.rglob("*")):
        if not entry.is_file():
            continue
        if entry.name == CACHE_NAME or entry.name.startswith("."):
            continue
        if entry.suffix.lower() not in IMAGE_EXTS:
            continue
        if include_exts and entry.suffix.lower() not in include_exts:
            continue
        rel = entry.relative_to(root).as_posix().lower()
        if any(skip.lower() in rel for skip in skips):
            continue
        yield entry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit UERC 2023 archive and emit a train-only manifest."
    )
    parser.add_argument(
        "--uerc-root",
        required=True,
        help="UERC 2023 root, relative to --data-root (e.g. raw/uerc2023)",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("EARTRUST_DATA"),
        help="data root (default: $EARTRUST_DATA)",
    )
    parser.add_argument(
        "--out",
        default="manifests/split_uerc2023.csv",
        help="output manifest (default: manifests/split_uerc2023.csv)",
    )
    parser.add_argument(
        "--reference-manifests",
        nargs="+",
        default=[
            "manifests/split_vggface_ear.csv",
            "manifests/split_earvn1.csv",
        ],
        help="split manifests whose images are excluded by SHA-256",
    )
    parser.add_argument(
        "--identity-map",
        help="optional CSV with columns image,identity (image relative to --uerc-root)",
    )
    parser.add_argument(
        "--skip-substring",
        action="append",
        default=[],
        help="exclude paths containing this substring (repeatable, case-insensitive)",
    )
    parser.add_argument(
        "--include-exts",
        nargs="+",
        default=None,
        help="only scan these extensions (e.g. --include-exts .png)",
    )
    parser.add_argument("--min-images-per-identity", type=int, default=2)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.data_root:
        print("error: set EARTRUST_DATA or pass --data-root", file=sys.stderr)
        return 2
    data_root = Path(args.data_root).expanduser()
    uerc_root = (data_root / args.uerc_root).expanduser()
    if not uerc_root.is_dir():
        print(f"error: --uerc-root does not exist: {uerc_root}", file=sys.stderr)
        return 2
    out_path = Path(args.out).expanduser()

    # 1. Reference hashes (VGGFace-Ear + EarVN1.0, all splits).
    cache_path = uerc_root / CACHE_NAME
    cache = load_cache(cache_path)
    reference: dict[str, str] = {}  # sha256 -> dataset stem
    for manifest_path in args.reference_manifests:
        manifest = Path(manifest_path)
        if not manifest.is_file():
            print(f"error: reference manifest missing: {manifest}", file=sys.stderr)
            return 2
        stem = manifest.stem.removeprefix("split_")
        images = [data_root / rel for rel in read_image_column(manifest)]
        missing = [p for p in images if not p.is_file()]
        if missing:
            print(f"warn: {len(missing)}/{len(images)} reference images missing "
                  f"for {stem} (first: {missing[0]})")
        present = [p for p in images if p.is_file()]
        hashes = {
            str(p): cached_sha256(p, cache, args.workers)
            for p in present
        }
        for sha in hashes.values():
            if sha:
                reference.setdefault(sha, stem)

    # 2. Walk UERC root.
    identity_map = read_identity_map(Path(args.identity_map)) if args.identity_map else {}
    include_exts = (
        [ext.lower() if ext.startswith(".") else f".{ext}".lower() for ext in args.include_exts]
        if args.include_exts
        else None
    )
    candidates: list[tuple[str, Path]] = []  # (image_rel, abs_path)
    for abs_path in iter_images(uerc_root, args.skip_substring, include_exts):
        rel = abs_path.relative_to(uerc_root).as_posix()
        candidates.append((rel, abs_path))

    # 3. Hash UERC images and exclude matches.
    hashes = {
        str(p): cached_sha256(p, cache, args.workers)
        for _, p in candidates
    }
    if cache_path.parent.is_dir() and hashes:
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    excluded_by: dict[str, int] = {}
    kept: list[tuple[str, str, str]] = []  # (image_rel, identity, sha)
    seen_in_uerc: set[str] = set()
    suspicious_ids: set[str] = set()
    for rel, abs_path in candidates:
        sha = hashes.get(str(abs_path), "")
        if not sha:
            print(f"warn: could not hash {rel}", file=sys.stderr)
            continue
        if sha in reference:
            excluded_by[reference[sha]] = excluded_by.get(reference[sha], 0) + 1
            continue
        identity = identity_map.get(rel) or abs_path.parent.name
        if not identity:
            print(f"warn: no identity for {rel}", file=sys.stderr)
            continue
        if VGGFACE_ID.match(identity):
            suspicious_ids.add(identity)
        if sha in seen_in_uerc:
            print(f"warn: duplicate image inside UERC (first kept): {rel}")
            continue
        seen_in_uerc.add(sha)
        kept.append((rel, identity, sha))

    # 4. Drop identities below the minimum image count.
    by_identity: dict[str, list[tuple[str, str]]] = {}
    for rel, identity, _ in kept:
        by_identity.setdefault(identity, []).append((rel, identity))
    dropped = {
        identity: rows
        for identity, rows in by_identity.items()
        if len(rows) < args.min_images_per_identity
    }
    final: list[tuple[str, str]] = [
        (rel, identity)
        for identity, rows in by_identity.items()
        if len(rows) >= args.min_images_per_identity
        for rel, identity in rows
    ]
    final.sort()

    # 5. Write the manifest.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image", "identity", "split"])
        for rel, identity in final:
            writer.writerow(
                [f"{args.uerc_root.rstrip('/')}/{rel}", identity, "train"]
            )

    # 6. Report.
    counts = sorted((len(rows) for rows in by_identity.values()), reverse=True)
    print(f"uerc root            : {uerc_root}")
    print(f"images scanned       : {len(candidates)}")
    for stem, count in sorted(excluded_by.items()):
        print(f"excluded by hash     : {count} ({stem})")
    print(f"kept images          : {len(kept)}")
    print(f"dropped identities   : {len(dropped)} "
          f"({sum(len(r) for r in dropped.values())} images, "
          f"< {args.min_images_per_identity} images each)")
    print(f"kept identities      : {len(by_identity) - len(dropped)}")
    if counts:
        p50 = counts[len(counts) // 2]
        p95 = counts[min(len(counts) - 1, int(len(counts) * 0.95))]
        print(f"images/identity      : min {counts[-1]} / p50 {p50} "
              f"/ p95 {p95} / max {counts[0]}")
    if suspicious_ids:
        print(f"suspicious VGGFace-style ids: {sorted(suspicious_ids)}")
    manifest_sha = sha256_of(out_path)
    print(f"manifest             : {out_path}")
    print(f"manifest sha256      : {manifest_sha}")
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
