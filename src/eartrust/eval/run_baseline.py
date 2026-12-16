"""Evaluate the reproduced VGG16 baseline under the frozen protocol.

Two modes in one runner:

- ``clean``: cosine verification on the untouched test pairs (comparable with
  the EdgeFace-S E0 number);
- per-occlusion-cell: verifier embeddings of occluded probes from the shared
  mask bank, giving the E1-style baseline for the published recipe.

The runner reports EER/TAR/AUC per cell plus a macro average, so the
reproduced baseline can be compared with E1 and with ROAR on identical probes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from eartrust.data.manifest import (
    load_pair_manifest,
    load_split_manifest,
)
from eartrust.data.occlusion import MaskSpec, compose, full_grid
from eartrust.data.transforms import preprocess_image
from eartrust.eval.run_e0 import (
    _bootstrap_metrics,
    _git_commit,
    _resolve_data_root,
    _resolve_device,
    _sha256,
    _write_scores,
    _write_table,
)
from eartrust.eval.run_e1 import _mask_for
from eartrust.eval.run_roar import _cluster
from eartrust.paths import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class BaselineEvalConfig:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    test_pairs: Path
    data_root: Path | None
    backbone: str
    checkpoint: Path | None
    checkpoint_repo: str | None
    checkpoint_file: str | None
    checkpoint_revision: str | None
    embedding_dim: int
    input_size: int
    batch_size: int
    device: str
    types: tuple[str, ...]
    severities: tuple[float, ...]
    far_targets: tuple[float, ...]
    bootstrap_samples: int
    seed: int
    run_dir: Path
    table_path: Path
    mask_bank: Path | None

    @classmethod
    def from_yaml(cls, path: str | Path) -> BaselineEvalConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            metrics = data["metrics"]
            output = data["output"]
            occlusion = data.get("occlusion", {})
            config = cls(
                experiment=str(data["experiment"]),
                split_manifest=_resolve(data["split_manifest"]),
                val_pairs=_resolve(data["val_pairs"]),
                test_pairs=_resolve(data["test_pairs"]),
                data_root=_resolve_optional(data.get("data_root")),
                backbone=str(model["backbone"]),
                checkpoint=_resolve_optional(model.get("checkpoint")),
                checkpoint_repo=model.get("checkpoint_repo"),
                checkpoint_file=model.get("checkpoint_file"),
                checkpoint_revision=model.get("checkpoint_revision"),
                embedding_dim=int(model.get("embedding_dim", 512)),
                input_size=int(model.get("input_size", 112)),
                batch_size=int(model.get("batch_size", 32)),
                device=str(model.get("device", "auto")),
                types=tuple(
                    str(item)
                    for item in occlusion.get(
                        "types", ["rect", "blob", "band", "multi"]
                    )
                ),
                severities=tuple(
                    float(item) for item in occlusion.get("severities", [0.1, 0.3, 0.5])
                ),
                far_targets=tuple(float(item) for item in metrics["far_targets"]),
                bootstrap_samples=int(metrics.get("bootstrap_samples", 1000)),
                seed=int(metrics.get("seed", 42)),
                run_dir=_resolve(output["run_dir"]),
                table_path=_resolve(output["table"]),
                mask_bank=_resolve_optional(output.get("mask_bank")),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if config.input_size <= 0 or config.batch_size <= 0:
            raise ValueError("input_size and batch_size must be positive")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _load_model(
    config: BaselineEvalConfig, device: torch.device
) -> torch.nn.Module:
    from eartrust.train.baseline_vgg16 import VGG16Ear

    model = VGG16Ear(
        embedding_dim=config.embedding_dim,
        dropout=0.5,
        input_size=config.input_size,
    )
    checkpoint = config.checkpoint
    if checkpoint is None:
        if config.checkpoint_repo is None:
            raise ValueError("checkpoint or checkpoint_repo must be set")
        from huggingface_hub import hf_hub_download

        checkpoint = Path(
            hf_hub_download(
                repo_id=config.checkpoint_repo,
                filename=config.checkpoint_file or "vgg16_bn_ear.pt",
                revision=config.checkpoint_revision,
            )
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def _embed_paths(
    paths: list[str],
    model: torch.nn.Module,
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    from eartrust.data.manifest import resolve_image

    unique = sorted(set(paths))
    embeddings: dict[str, torch.Tensor] = {}
    for start in range(0, len(unique), batch_size):
        batch_paths = unique[start : start + batch_size]
        arrays = [
            preprocess_image(resolve_image(data_root, path), size=input_size)
            for path in batch_paths
        ]
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        batch = batch.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = model.embed(batch).detach().cpu()
        for path, embedding in zip(batch_paths, batch_embeddings, strict=True):
            embeddings[path] = embedding
    return embeddings


def _embed_occluded(
    model: torch.nn.Module,
    probe_paths: list[str],
    specs: tuple[MaskSpec, ...],
    data_root: Path,
    bank: Path | None,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    from eartrust.data.manifest import resolve_image

    embeddings: dict[str, torch.Tensor] = {}
    jobs: list[tuple[MaskSpec, str]] = [
        (spec, path) for spec in specs for path in sorted(set(probe_paths))
    ]
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        arrays: list[np.ndarray] = []
        for spec, path in batch:
            image = preprocess_image(resolve_image(data_root, path), size=input_size)
            mask = _mask_for(
                bank,
                data_root,
                path,
                spec,
                image.shape[0],
                image.shape[1],
                save=False,
            )
            arrays.append(compose(image, mask, fill_value=0.0))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = model.embed(tensor).detach().cpu()
        for (spec, path), embedding in zip(batch, batch_embeddings, strict=True):
            embeddings[f"{spec.label}|{path}"] = embedding
    return embeddings


def run_baseline_eval(config: BaselineEvalConfig) -> dict[str, Any]:
    """Evaluate clean and occluded verification for the baseline model."""
    from eartrust.eval.metrics import compute_metrics

    e0_like = {
        "split_manifest": config.split_manifest,
        "val_pairs": config.val_pairs,
        "test_pairs": config.test_pairs,
        "data_root": config.data_root,
        "model_variant": "baseline_vgg16",
        "input_size": config.input_size,
        "batch_size": config.batch_size,
        "device": config.device,
        "far_targets": config.far_targets,
        "bootstrap_samples": config.bootstrap_samples,
        "seed": config.seed,
        "run_dir": config.run_dir,
        "table_path": config.table_path,
    }
    data_root = _resolve_data_root(_Unused(**e0_like))  # type: ignore[arg-type]
    device = _resolve_device(config.device)
    split_manifest = load_split_manifest(config.split_manifest)
    test_manifest = load_pair_manifest(
        config.test_pairs,
        split_manifest,
        "test",
        data_root=data_root,
        check_files=True,
    )

    model = _load_model(config, device)
    specs = full_grid(config.types, config.severities)
    probe_paths = [pair.path_b for pair in test_manifest.pairs]
    enrollment_paths = [pair.path_a for pair in test_manifest.pairs]

    embeddings: dict[str, torch.Tensor] = _embed_paths(
        sorted(set(enrollment_paths) | set(probe_paths)),
        model,
        data_root,
        config.input_size,
        config.batch_size,
        device,
    )
    occluded = _embed_occluded(
        model,
        probe_paths,
        specs,
        data_root,
        config.mask_bank,
        config.input_size,
        config.batch_size,
        device,
    )

    clean_scores: list[float] = []
    clean_labels: list[int] = []
    clean_clusters: list[str] = []
    cell_scores: dict[str, tuple[list[float], list[int], list[str]]] = {
        spec.label: ([], [], []) for spec in specs
    }
    for pair in test_manifest.pairs:
        enrollment = embeddings[pair.path_a]
        clean_probe = embeddings[pair.path_b]
        score = (enrollment * clean_probe).sum()
        clean_scores.append(float(score))
        clean_labels.append(pair.label)
        clean_clusters.append(_cluster(pair))
        for spec in specs:
            occluded_probe = occluded[f"{spec.label}|{pair.path_b}"]
            cell_scores[spec.label][0].append(
                float((enrollment * occluded_probe).sum())
            )
            cell_scores[spec.label][1].append(pair.label)
            cell_scores[spec.label][2].append(_cluster(pair))

    clean_metrics = compute_metrics(
        np.asarray(clean_scores),
        np.asarray(clean_labels, dtype=np.int64),
        config.far_targets,
    )
    if config.bootstrap_samples:
        clean_metrics.update(
            _bootstrap_metrics(
                np.asarray(clean_scores),
                np.asarray(clean_labels, dtype=np.int64),
                clean_clusters,
                config.far_targets,
                config.bootstrap_samples,
                config.seed,
            )
        )

    cell_results: dict[str, dict[str, float]] = {}
    for spec in specs:
        scores, labels, clusters = cell_scores[spec.label]
        metrics = compute_metrics(
            np.asarray(scores),
            np.asarray(labels, dtype=np.int64),
            config.far_targets,
        )
        if config.bootstrap_samples:
            metrics.update(
                _bootstrap_metrics(
                    np.asarray(scores),
                    np.asarray(labels, dtype=np.int64),
                    clusters,
                    config.far_targets,
                    config.bootstrap_samples,
                    config.seed,
                )
            )
        cell_results[spec.label] = metrics

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_scores(run_dir / "scores_clean.csv", test_manifest, np.asarray(clean_scores))
    payload: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": _git_commit(),
        "data_root": str(data_root),
        "model": {
            "backbone": config.backbone,
            "checkpoint": asdict(config).get("checkpoint"),
            "repo": config.checkpoint_repo,
            "file": config.checkpoint_file,
            "revision": config.checkpoint_revision,
            "embedding_dim": config.embedding_dim,
            "device": str(device),
        },
        "manifests": {
            "split": _sha256(config.split_manifest),
            "test_pairs": _sha256(config.test_pairs),
        },
        "counts": {"test_pairs": len(test_manifest), "cells": len(specs)},
        "clean": clean_metrics,
        "cells": cell_results,
        "macro_occluded_eer": float(
            np.mean([cell_results[spec.label]["eer"] for spec in specs])
        ),
        "config": asdict(config),
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    table_row: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": payload["git_commit"] or "",
        "clean_eer": clean_metrics["eer"],
        "clean_eer_ci_low": clean_metrics.get("eer_ci_low", ""),
        "clean_eer_ci_high": clean_metrics.get("eer_ci_high", ""),
        "clean_roc_auc": clean_metrics["roc_auc"],
    }
    for spec in specs:
        for key, value in cell_results[spec.label].items():
            table_row[f"{spec.label}_{key}"] = value
    table_row["macro_occluded_eer"] = payload["macro_occluded_eer"]
    _write_table(config.table_path, table_row)
    return payload


class _Unused:
    """Adapter so run_e0 helpers can resolve the data root."""

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/baseline_vgg16_test.yaml",
    )
    args = parser.parse_args(argv)
    config = BaselineEvalConfig.from_yaml(args.config)
    payload = run_baseline_eval(config)
    print(
        json.dumps(
            {
                "clean": payload["clean"],
                "macro_occluded_eer": payload["macro_occluded_eer"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
