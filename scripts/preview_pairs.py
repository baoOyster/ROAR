#!/usr/bin/env python3
"""Render a small verification-pair grid for a visual sanity check.

Writes artifacts/pair_preview.png by default.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

THUMB = 112
MARGIN = 8
LABEL_HEIGHT = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("vggface_ear", "earvn1"), default="earvn1")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--manifest-dir", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "pair_preview.png",
    )
    return parser.parse_args()


def main() -> int:
    from eartrust.data import (
        load_pair_manifest,
        load_split_manifest,
        preprocess_image,
        resolve_image,
    )
    from eartrust.paths import data_root

    args = parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    root = args.data_root.expanduser().resolve() if args.data_root else data_root()
    manifest_dir = args.manifest_dir.expanduser().resolve()

    split_manifest = load_split_manifest(
        manifest_dir / f"split_{args.dataset}.csv",
        data_root=root,
        check_files=True,
    )
    pair_manifest = load_pair_manifest(
        manifest_dir / f"pairs_{args.dataset}_{args.split}.csv",
        split_manifest,
        args.split,
        data_root=root,
        check_files=True,
    )

    genuine = [pair for pair in pair_manifest.pairs if pair.label == 1][: args.count // 2]
    impostor = [pair for pair in pair_manifest.pairs if pair.label == 0][
        : args.count - len(genuine)
    ]
    selected = genuine + impostor
    if not selected:
        raise SystemExit("no pairs selected")

    width = 2 * THUMB + 3 * MARGIN
    height = MARGIN + len(selected) * (THUMB + LABEL_HEIGHT + MARGIN)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for row, pair in enumerate(selected):
        y = MARGIN + row * (THUMB + LABEL_HEIGHT + MARGIN)
        image_a = Image.fromarray(preprocess_image(resolve_image(root, pair.path_a)))
        image_b = Image.fromarray(preprocess_image(resolve_image(root, pair.path_b)))
        canvas.paste(image_a, (MARGIN, y))
        canvas.paste(image_b, (2 * MARGIN + THUMB, y))
        label = "genuine" if pair.label == 1 else "impostor"
        text = f"{label} | {pair.pair_id}"[:44]
        draw.text((MARGIN, y + THUMB + 4), text, fill="black")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"Wrote {args.out} ({len(selected)} pairs, {args.dataset}/{args.split})")
    for pair in selected:
        label = "genuine" if pair.label == 1 else "impostor"
        print(f"  {label:8s} {pair.pair_id}: {pair.path_a} <> {pair.path_b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
