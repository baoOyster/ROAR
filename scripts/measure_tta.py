#!/usr/bin/env python3
"""Measure the effect of horizontal-flip TTA on the frozen verifier (val pairs).

No retraining; the test set is never read. Plain cosine is compared with
flip-TTA (average of the L2-normalized original and flipped embeddings). If
the val EER improves enough, adopt TTA in the E0 config (protocol bump) and
rerun E0.

Usage (Colab or anywhere with EARTRUST_DATA and HF access):

    python scripts/measure_tta.py \\
        --repo baoOyster/eartrust-edgeface-s-ear \\
        --filename edgeface_s_gamma_05_ear_v13.pt \\
        --revision v1.3-ear \\
        --batch-size 64 --device auto
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from eartrust.data.manifest import (
    PairEntry,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.transforms import preprocess_image
from eartrust.eval.metrics import compute_metrics
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.paths import PROJECT_ROOT
from eartrust.paths import data_root as default_data_root


def embed_images(
    verifier: EdgeFaceVerifier,
    paths: list[Path],
    batch_size: int,
    device: torch.device,
    flip: bool,
) -> dict[str, torch.Tensor]:
    """Embed each unique path once; ``flip`` mirrors the width dimension."""
    embeddings: dict[str, torch.Tensor] = {}
    buffer: list[torch.Tensor] = []
    buffer_paths: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        batch = torch.stack(buffer).to(device)
        with torch.no_grad():
            out = verifier(batch).cpu()
        for path, emb in zip(buffer_paths, out, strict=True):
            embeddings[path] = emb
        buffer.clear()
        buffer_paths.clear()

    for path in paths:
        image = preprocess_image(path)
        if flip:
            image = image[:, ::-1, :]
        # np.array copies: PIL-backed arrays are read-only and views may be
        # non-contiguous after the flip. preprocess_image returns [0, 255];
        # the verifier expects [0, 1] (same as run_e0).
        tensor = (
            torch.from_numpy(np.array(image, dtype=np.float32))
            .permute(2, 0, 1)
            .div_(255.0)
        )
        buffer.append(tensor)
        buffer_paths.append(str(path))
        if len(buffer) >= batch_size:
            flush()
    flush()
    return embeddings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--variant", default="edgeface_s_gamma_05")
    parser.add_argument(
        "--val-pairs",
        default="manifests/pairs_vggface_ear_val.csv",
    )
    parser.add_argument("--split-manifest", default="manifests/split_vggface_ear.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    data_root = default_data_root()
    split_manifest = load_split_manifest(PROJECT_ROOT / args.split_manifest)
    pairs = load_pair_manifest(
        PROJECT_ROOT / args.val_pairs,
        split_manifest,
        "val",
        data_root=data_root,
    )
    paths = sorted(
        {resolve_image(data_root, entry.path_a) for entry in pairs.pairs}
        | {resolve_image(data_root, entry.path_b) for entry in pairs.pairs}
    )
    print(f"pairs: {len(pairs)}  unique images: {len(paths)}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    verifier = EdgeFaceVerifier.from_pretrained(
        variant=args.variant,
        repo_id=args.repo,
        filename=args.filename,
        revision=args.revision,
    ).to(device)
    verifier.eval()

    plain = embed_images(verifier, paths, args.batch_size, device, flip=False)
    flipped = embed_images(verifier, paths, args.batch_size, device, flip=True)
    tta = {
        path: torch.nn.functional.normalize(plain[path] + flipped[path], dim=0)
        for path in plain
    }

    def score_pair(entry: PairEntry, table: dict[str, torch.Tensor]) -> float:
        key_a = str(resolve_image(data_root, entry.path_a))
        key_b = str(resolve_image(data_root, entry.path_b))
        return float(table[key_a] @ table[key_b])

    labels = np.asarray([1.0 if entry.label else 0.0 for entry in pairs.pairs])
    scores_plain = np.asarray([score_pair(e, plain) for e in pairs.pairs])
    scores_tta = np.asarray([score_pair(e, tta) for e in pairs.pairs])

    plain_metrics = compute_metrics(scores_plain, labels, far_targets=(1e-2, 1e-3))
    tta_metrics = compute_metrics(scores_tta, labels, far_targets=(1e-2, 1e-3))

    print()
    print(f"{'metric':<18} {'plain':>10} {'TTA':>10} {'delta':>10}")
    for key in ("eer", "roc_auc", "tar_at_far_0.01", "tar_at_far_0.001"):
        plain_value = float(plain_metrics[key])
        tta_value = float(tta_metrics[key])
        delta = tta_value - plain_value
        better = "better" if (key == "eer" and delta < 0) or (
            key != "eer" and delta > 0
        ) else ""
        print(f"{key:<18} {plain_value:>10.4f} {tta_value:>10.4f} {delta:>+10.4f}  {better}")
    print()
    print("eer threshold plain:", plain_metrics["eer_threshold"])
    print("eer threshold TTA  :", tta_metrics["eer_threshold"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
