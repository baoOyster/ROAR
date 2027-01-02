#!/usr/bin/env python3
"""Evaluate the ROAR restoration stacks on clean (unoccluded) probes.

The ROAR pipeline was only evaluated on occluded probes (E1-E4). This runner
measures the clean-input control (protocol v1.16): enrollment clean, probe
clean, no occlusion, no prefill. For each ``roar_*`` eval config it reuses the
pinned verifier and ROAR checkpoint and reports four score modes:

- ``original``: frozen verifier on the clean probe (sanity: equals E0);
- ``restored_predmask``: the mask predictor runs on the clean probe and the
  restorer reconstructs the image with the predicted mask;
- ``restored_zeromask``: the restorer receives an all-zero mask ("no
  occlusion" condition);
- ``fused_predmask``: reliability-head fusion of the original and
  restored_predmask scores (only meaningful for a trained head, e.g. v4).

No threshold is selected and no gate is applied. The test split is read once
for measurement only; nothing here feeds back into selection.

Usage (Colab or locally with EARTRUST_DATA):

    python scripts/eval_roar_clean.py \\
        --config configs/exp/roar_v1_test_v13.yaml \\
        --config configs/exp/roar_v2_hybrid_telea_v13.yaml \\
        --config configs/exp/roar_v3_hybrid_telea_v13.yaml \\
        --config configs/exp/roar_v4_hybrid_telea_v13.yaml \\
        --run-dir results/runs/roar_clean_v13 \\
        --table results/tables/roar_clean_v13.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eartrust.data.manifest import (
    PairManifest,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.transforms import preprocess_image
from eartrust.eval.metrics import compute_metrics
from eartrust.eval.run_e0 import (
    _bootstrap_metrics,
    _cluster,
    _embed_paths,
    _git_commit,
    _resolve_device,
)
from eartrust.eval.run_roar import (
    ROAREvalConfig,
    _load_roar_pipeline,
    apply_coverage_gate,
)
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.models.roar import ROARPipeline
from eartrust.paths import PROJECT_ROOT
from eartrust.paths import data_root as default_data_root


def _clean_restore_embeddings(
    pipeline: ROARPipeline,
    probe_paths: list[str],
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
    mode: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float], float]:
    """Embed restored probes for ``mode`` in {predmask, zeromask}.

    Returns (embeddings, per-probe predicted mask coverage, mean predicted
    severity). Coverage/severity are empty / NaN when the mask predictor did
    not run (zeromask).
    """
    unique = sorted(set(probe_paths))
    embeddings: dict[str, torch.Tensor] = {}
    coverage_by_path: dict[str, float] = {}
    coverage_weighted = 0.0
    severity_weighted = 0.0
    stat_count = 0
    for start in range(0, len(unique), batch_size):
        paths = unique[start : start + batch_size]
        arrays = [
            preprocess_image(resolve_image(data_root, path), size=input_size)
            for path in paths
        ]
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        batch = batch.to(device=device, dtype=torch.float32).div_(255.0)
        mask_arg: torch.Tensor | None = None
        if mode == "zeromask":
            mask_arg = torch.zeros(
                (batch.shape[0], 1, input_size, input_size), device=device
            )
        with torch.inference_mode():
            output = pipeline.restore(batch, mask_arg)
            batch_embeddings = pipeline.verifier(output.restored).detach().cpu()
        if output.severity is not None:
            batch_coverage = (output.mask > 0.5).float().mean(dim=(1, 2, 3)).cpu().tolist()
            coverage_weighted += float(sum(batch_coverage))
            severity_weighted += float(output.severity.mean().item()) * len(paths)
            stat_count += len(paths)
            for path, coverage in zip(paths, batch_coverage, strict=True):
                coverage_by_path[path] = float(coverage)
        for path, embedding in zip(paths, batch_embeddings, strict=True):
            embeddings[path] = embedding
    if stat_count:
        return embeddings, coverage_by_path, severity_weighted / stat_count
    return embeddings, {}, float("nan")


def _fused_predmask_scores(
    pipeline: ROARPipeline,
    manifest: PairManifest,
    enrollment: dict[str, torch.Tensor],
    original: dict[str, torch.Tensor],
    restored: dict[str, torch.Tensor],
) -> np.ndarray:
    """Reliability-head fusion of the original and restored_predmask scores."""
    device = next(pipeline.reliability_head.parameters()).device
    fused: list[float] = []
    for pair in manifest.pairs:
        emb_a = enrollment[pair.path_a].to(device)
        emb_orig = original[pair.path_b].to(device)
        emb_rest = restored[pair.path_b].to(device)
        score_orig = (emb_a * emb_orig).sum()
        score_rest = (emb_a * emb_rest).sum()
        with torch.inference_mode():
            weights, _gate = pipeline.reliability_head(
                emb_a.unsqueeze(0),
                emb_orig.unsqueeze(0),
                emb_a.unsqueeze(0),
                emb_rest.unsqueeze(0),
                score_orig.unsqueeze(0),
                score_rest.unsqueeze(0),
            )
        fused.append(
            float(
                weights[0, 0] * score_orig.detach() + weights[0, 1] * score_rest.detach()
            )
        )
    return np.asarray(fused, dtype=np.float64)


def _pair_scores(
    manifest: PairManifest,
    enrollment: dict[str, torch.Tensor],
    probe: dict[str, torch.Tensor],
) -> np.ndarray:
    return np.asarray(
        [float((enrollment[p.path_a] * probe[p.path_b]).sum()) for p in manifest.pairs],
        dtype=np.float64,
    )


def _score_block(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: list[str],
    far_targets: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float]:
    metrics: dict[str, float] = dict(compute_metrics(scores, labels, far_targets))
    metrics.update(
        _bootstrap_metrics(scores, labels, clusters, far_targets, bootstrap_samples, seed)
    )
    return metrics


def evaluate_config(
    config: ROAREvalConfig,
    verifier_embeddings_cache: dict[str, dict[str, dict[str, torch.Tensor]]],
    data_root: Path,
    device: torch.device,
    split_manifest,
    test_manifest,
    far_targets: tuple[float, ...],
    bootstrap_samples: int,
    seed: int,
    verifier: EdgeFaceVerifier | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one ROAR checkpoint on the clean test pairs."""
    pipeline = _load_roar_pipeline(config, device, verifier=verifier)
    verifier = pipeline.verifier
    verifier_key = f"{config.verifier_repo}|{config.verifier_file}|{config.verifier_revision}"
    enrollment_paths = sorted({pair.path_a for pair in test_manifest.pairs})
    probe_paths = sorted({pair.path_b for pair in test_manifest.pairs})

    if verifier_key not in verifier_embeddings_cache:
        enrollment = _embed_paths(
            enrollment_paths, verifier, data_root, config.input_size, config.batch_size, device
        )
        probe = _embed_paths(
            probe_paths, verifier, data_root, config.input_size, config.batch_size, device
        )
        verifier_embeddings_cache[verifier_key] = {
            "enrollment": enrollment,
            "probe": probe,
        }
    cached = verifier_embeddings_cache[verifier_key]
    enrollment = cached["enrollment"]
    probe_original = cached["probe"]

    labels = np.asarray([pair.label for pair in test_manifest.pairs], dtype=np.int64)
    clusters = [_cluster(pair) for pair in test_manifest.pairs]

    original_scores = _pair_scores(test_manifest, enrollment, probe_original)
    blocks: dict[str, tuple[np.ndarray, float, float]] = {
        "original": (original_scores, float("nan"), float("nan")),
    }

    restored_pred, coverage_pred, sev_pred = _clean_restore_embeddings(
        pipeline, probe_paths, data_root, config.input_size, config.batch_size, device, "predmask"
    )
    restored_zero, _, _ = _clean_restore_embeddings(
        pipeline, probe_paths, data_root, config.input_size, config.batch_size, device, "zeromask"
    )
    restored_pred_scores = _pair_scores(test_manifest, enrollment, restored_pred)
    blocks["restored_predmask"] = (
        restored_pred_scores,
        float(np.mean(list(coverage_pred.values()))) if coverage_pred else float("nan"),
        sev_pred,
    )
    blocks["restored_zeromask"] = (
        _pair_scores(test_manifest, enrollment, restored_zero),
        float("nan"),
        float("nan"),
    )
    blocks["fused_predmask"] = (
        _fused_predmask_scores(
            pipeline, test_manifest, enrollment, probe_original, restored_pred
        ),
        float("nan"),
        float("nan"),
    )
    pair_coverages = np.asarray(
        [coverage_pred.get(pair.path_b, 0.0) for pair in test_manifest.pairs],
        dtype=np.float64,
    )
    gated_scores = apply_coverage_gate(
        original_scores,
        restored_pred_scores,
        pair_coverages,
        config.gate_coverage_tau,
    )
    bypass_fraction = (
        float(np.mean([coverage < config.gate_coverage_tau for coverage in coverage_pred.values()]))
        if coverage_pred
        else float("nan")
    )
    blocks["gated_predmask"] = (
        gated_scores,
        float(np.mean(list(coverage_pred.values()))) if coverage_pred else float("nan"),
        sev_pred,
    )

    rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": _git_commit(),
        "roar_file": config.roar_file,
        "roar_revision": config.roar_revision,
        "verifier": {
            "repo": config.verifier_repo,
            "file": config.verifier_file,
            "revision": config.verifier_revision,
        },
        "counts": {"test_pairs": len(test_manifest), "unique_probes": len(probe_paths)},
        "gate": {
            "coverage_tau": config.gate_coverage_tau,
            "bypass_fraction": None if np.isnan(bypass_fraction) else bypass_fraction,
        },
        "modes": {},
    }
    for mode, (scores, coverage, severity) in blocks.items():
        metrics = _score_block(
            scores, labels, clusters, far_targets, bootstrap_samples, seed
        )
        payload["modes"][mode] = {
            "metrics": metrics,
            "pred_mask_coverage": None if np.isnan(coverage) else coverage,
            "pred_severity": None if np.isnan(severity) else severity,
        }
        row: dict[str, Any] = {
            "experiment": config.experiment,
            "git_commit": payload["git_commit"] or "",
            "roar_file": config.roar_file or "",
            "roar_revision": config.roar_revision or "",
            "mode": mode,
            "pred_mask_coverage": "" if np.isnan(coverage) else coverage,
            "pred_severity": "" if np.isnan(severity) else severity,
            "gate_coverage_tau": config.gate_coverage_tau,
            "gate_bypass_fraction": ""
            if np.isnan(bypass_fraction)
            else bypass_fraction,
        }
        for key in (
            "eer",
            "eer_ci_low",
            "eer_ci_high",
            "roc_auc",
            "roc_auc_ci_low",
            "roc_auc_ci_high",
            "tar_at_far_0.01",
            "tar_at_far_0.001",
        ):
            row[key] = metrics.get(key, "")
        rows.append(row)
    return rows, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="ROAR eval config YAML (repeatable); verifier + ROAR checkpoint are reused",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "results/runs/roar_clean_v13",
    )
    parser.add_argument(
        "--table",
        type=Path,
        default=PROJECT_ROOT / "results/tables/roar_clean_v13.csv",
    )
    args = parser.parse_args(argv)

    configs = [ROAREvalConfig.from_yaml(path) for path in args.config]
    if not configs:
        raise SystemExit("no --config given")
    first = configs[0]
    data_root = (
        first.data_root if first.data_root is not None else default_data_root()
    ).expanduser().resolve()
    device = _resolve_device(first.device)
    split_manifest = load_split_manifest(first.split_manifest)
    test_manifest = load_pair_manifest(
        first.test_pairs, split_manifest, "test", data_root=data_root, check_files=True
    )
    print(f"data_root={data_root} device={device} test_pairs={len(test_manifest)}")

    verifier_embeddings_cache: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    all_rows: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    for config in configs:
        print(f"\n=== {config.experiment} ({config.roar_file} @ {config.roar_revision})")
        rows, payload = evaluate_config(
            config,
            verifier_embeddings_cache,
            data_root,
            device,
            split_manifest,
            test_manifest,
            config.far_targets,
            config.bootstrap_samples,
            config.seed,
        )
        for row in rows:
            print(
                f"  {row['mode']:18s} er={float(row['eer']):.4f} "
                f"ci=[{float(row['eer_ci_low']):.4f}, {float(row['eer_ci_high']):.4f}]"
            )
        all_rows.extend(rows)
        payloads.append(payload)

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump({"experiments": payloads}, handle, indent=2, default=str)
        handle.write("\n")

    table_path: Path = args.table
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nwrote {metrics_path} and {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
