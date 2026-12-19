"""Run ROAR on the E1 occluded test probes and compare with E1 directly.

Uses the same mask bank and pair manifest as E1 so every cell is a paired
comparison. For each cell the runner reports three variants:

- ``original``: verifier on the occluded probe (equals E1);
- ``restored``: verifier on the ROAR-restored probe;
- ``fused``: reliability-head weighted score.

Gain claims require the paired bootstrap interval of the EER difference to
exclude zero (protocol v1.6).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from eartrust.data.manifest import (
    PairManifest,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.occlusion import MaskSpec, compose, full_grid
from eartrust.data.transforms import preprocess_image
from eartrust.eval.run_e0 import (
    E0Config,
    _git_commit,
    _resolve_data_root,
    _resolve_device,
    _sha256,
    _write_table,
)
from eartrust.eval.run_e1 import _embed_occluded, _embed_paths, _mask_for
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.models.roar import ROARConfig, ROARPipeline
from eartrust.paths import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class ROAREvalConfig:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    test_pairs: Path
    data_root: Path | None
    model_variant: str
    embedding_dim: int
    input_size: int
    batch_size: int
    device: str
    far_targets: tuple[float, ...]
    bootstrap_samples: int
    seed: int
    run_dir: Path
    table_path: Path
    mask_bank: Path | None
    prefill: str
    types: tuple[str, ...]
    severities: tuple[float, ...]
    roar_checkpoint: Path | None
    roar_repo: str | None
    roar_file: str | None
    roar_revision: str | None
    verifier_repo: str | None
    verifier_file: str | None
    verifier_revision: str | None

    @classmethod
    def from_yaml(cls, path: str | Path) -> ROAREvalConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            metrics = data["metrics"]
            output = data["output"]
            occlusion = data.get("occlusion", {})
            roar = data.get("roar", {})
            verifier = data.get("verifier", {})
            config = cls(
                experiment=str(data["experiment"]),
                split_manifest=_resolve(data["split_manifest"]),
                val_pairs=_resolve(data["val_pairs"]),
                test_pairs=_resolve(data["test_pairs"]),
                data_root=_resolve_optional(data.get("data_root")),
                model_variant=str(model["variant"]),
                embedding_dim=int(model.get("embedding_dim", 512)),
                input_size=int(model.get("input_size", 112)),
                batch_size=int(model.get("batch_size", 32)),
                device=str(model.get("device", "auto")),
                far_targets=tuple(float(item) for item in metrics["far_targets"]),
                bootstrap_samples=int(metrics.get("bootstrap_samples", 1000)),
                seed=int(metrics.get("seed", 42)),
                run_dir=_resolve(output["run_dir"]),
                table_path=_resolve(output["table"]),
                mask_bank=_resolve_optional(output.get("mask_bank")),
                prefill=str(data.get("prefill", "black")),
                types=tuple(str(item) for item in occlusion.get("types", ["rect", "blob", "band", "multi"])),
                severities=tuple(float(item) for item in occlusion.get("severities", [0.1, 0.3, 0.5])),
                roar_checkpoint=_resolve_optional(roar.get("checkpoint")),
                roar_repo=roar.get("repo"),
                roar_file=roar.get("file"),
                roar_revision=roar.get("revision"),
                verifier_repo=verifier.get("repo"),
                verifier_file=verifier.get("file"),
                verifier_revision=verifier.get("revision"),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if not config.experiment:
            raise ValueError("experiment must not be empty")
        if config.input_size <= 0 or config.batch_size <= 0:
            raise ValueError("input_size and batch_size must be positive")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _strip_module_prefix(state_dict: dict) -> dict:
    """Remap checkpoint keys saved with a deeper wrapper nesting.

    Colab checkpoints store every submodule under ``verifier.<...>`` (the
    pipeline there wrapped the frozen verifier); the local pipeline holds
    ``mask_predictor``/``restorer``/``reliability_head``/``verifier`` at the
    top level with the backbone inside the verifier at
    ``verifier.backbone.<...>``. Key names are already correct for both shapes:
    mask/restore keys arrive as ``verifier.<submodule>`` and the backbone keys
    arrive as ``verifier.backbone.<...>``; the mapping keeps them as-is so the
    wrapped verifier (rescaling plus L2-normalization) is preserved.
    """
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith("verifier.backbone."):
            # Colab pipeline held the raw backbone: map to verifier.backbone.
            new_key = "verifier.backbone." + key.removeprefix("verifier.backbone.")
        elif key.startswith("verifier."):
            new_key = key
        else:
            new_key = key
        remapped[new_key] = value
    return remapped


def _load_roar_pipeline(
    config: ROAREvalConfig,
    device: torch.device,
    verifier: EdgeFaceVerifier | None = None,
) -> ROARPipeline:
    """Load the frozen verifier plus the trained ROAR stack from HF/local."""
    if verifier is None:
        verifier = EdgeFaceVerifier.from_pretrained(
            config.model_variant,
            repo_id=config.verifier_repo,
            filename=config.verifier_file,
            revision=config.verifier_revision,
        )
    architecture = ROARConfig(input_size=config.input_size)
    pipeline = ROARPipeline.from_config(architecture, verifier)
    if config.roar_checkpoint is None:
        if config.roar_repo is None:
            raise ValueError("roar checkpoint or repo must be set")
        from huggingface_hub import hf_hub_download

        checkpoint = Path(
            hf_hub_download(
                repo_id=config.roar_repo,
                filename=config.roar_file or "roar_v1.pt",
                revision=config.roar_revision,
            )
        )
    else:
        checkpoint = config.roar_checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = state.get("pipeline", state)
    pipeline.load_state_dict(_strip_module_prefix(state_dict))
    pipeline.eval()
    for parameter in pipeline.parameters():
        parameter.requires_grad_(False)
    return pipeline.to(device)


def _restore_probes(
    pipeline: ROARPipeline,
    probe_paths: list[str],
    specs: tuple[MaskSpec, ...],
    data_root: Path,
    bank: Path | None,
    input_size: int,
    batch_size: int,
    device: torch.device,
    prefill: str = "black",
) -> dict[str, torch.Tensor]:
    """Embed restored probes for every (spec, path); keys 'spec.label|path'."""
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
            if prefill == "black":
                composed = compose(image, mask, fill_value=0.0)
            elif prefill == "telea":
                from eartrust.eval.run_inpaint import inpaint_image

                composed = inpaint_image(image, mask, "telea", radius=3)
            else:
                raise ValueError(f"unknown prefill {prefill!r}; expected black or telea")
            arrays.append(composed)
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        restored = pipeline.restore(tensor).restored
        with torch.inference_mode():
            embeddings_batch = pipeline.verifier(restored).detach().cpu()
        for (spec, path), embedding in zip(batch, embeddings_batch, strict=True):
            embeddings[f"{spec.label}|{path}"] = embedding
    return embeddings


def _fused_scores(
    pipeline: ROARPipeline,
    manifest: PairManifest,
    original_embeddings: dict[str, torch.Tensor],
    restored_embeddings: dict[str, torch.Tensor],
    specs: tuple[MaskSpec, ...],
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray, list[str]]]]:
    """Compute original/restored/fused scores per spec with the reliability head."""
    result: dict[str, dict[str, tuple[np.ndarray, np.ndarray, list[str]]]] = {}
    for spec in specs:
        originals: list[torch.Tensor] = []
        restored_scores: list[torch.Tensor] = []
        labels: list[int] = []
        clusters: list[str] = []
        for pair in manifest.pairs:
            enrollment = original_embeddings[pair.path_a]
            probe_original = original_embeddings[f"{spec.label}|{pair.path_b}"]
            probe_restored = restored_embeddings[f"{spec.label}|{pair.path_b}"]
            originals.append((enrollment * probe_original).sum())
            restored_scores.append((enrollment * probe_restored).sum())
            labels.append(pair.label)
            clusters.append(_cluster(pair))
        original_arr = torch.stack(originals).numpy().astype(np.float64)
        restored_arr = torch.stack(restored_scores).numpy().astype(np.float64)
        weights = _pair_weights(
            pipeline,
            original_arr,
            restored_arr,
            original_embeddings,
            restored_embeddings,
            spec,
            manifest,
        )
        fused = weights[:, 0] * original_arr + weights[:, 1] * restored_arr
        result[spec.label] = {
            "original": (original_arr, np.asarray(labels, dtype=np.int64), clusters),
            "restored": (restored_arr, np.asarray(labels, dtype=np.int64), clusters),
            "fused": (
                fused.astype(np.float64),
                np.asarray(labels, dtype=np.int64),
                clusters,
            ),
        }
    return result


def _cluster(pair) -> str:
    if pair.label == 1:
        return pair.identity_a
    return "|".join(sorted((pair.identity_a, pair.identity_b)))


def _pair_weights(
    pipeline: ROARPipeline,
    original_scores: np.ndarray,
    restored_scores: np.ndarray,
    original_embeddings: dict[str, torch.Tensor],
    restored_embeddings: dict[str, torch.Tensor],
    spec: MaskSpec,
    manifest: PairManifest,
) -> np.ndarray:
    """Reliability-head fusion weights per pair (softmax over original/restored)."""
    device = next(pipeline.reliability_head.parameters()).device
    weights: list[list[float]] = []
    for index, pair in enumerate(manifest.pairs):
        enrollment = original_embeddings[pair.path_a].to(device)
        probe_original = original_embeddings[f"{spec.label}|{pair.path_b}"].to(device)
        probe_restored = restored_embeddings[f"{spec.label}|{pair.path_b}"].to(device)
        original_score = torch.tensor(
            [original_scores[index]], dtype=torch.float32, device=device
        )
        restored_score = torch.tensor(
            [restored_scores[index]], dtype=torch.float32, device=device
        )
        with torch.inference_mode():
            weight, _gate = pipeline.reliability_head(
                enrollment.unsqueeze(0),
                probe_original.unsqueeze(0),
                enrollment.unsqueeze(0),
                probe_restored.unsqueeze(0),
                original_score,
                restored_score,
            )
        weights.append(weight[0].tolist())
    return np.asarray(weights, dtype=np.float64)


def run_roar_eval(
    config: ROAREvalConfig,
    verifier: EdgeFaceVerifier | None = None,
    verifier_adapter: str | None = None,
) -> dict[str, Any]:
    """Run ROAR eval on the test split and return the full payload."""
    from eartrust.eval.metrics import compute_metrics
    from eartrust.eval.metrics import eer as eer_metric

    data_root = _resolve_data_root(
        E0Config(
            experiment="unused",
            split_manifest=config.split_manifest,
            val_pairs=config.val_pairs,
            test_pairs=config.test_pairs,
            data_root=config.data_root,
            model_variant=config.model_variant,
            input_size=config.input_size,
            batch_size=config.batch_size,
            device=config.device,
            far_targets=config.far_targets,
            bootstrap_samples=config.bootstrap_samples,
            seed=config.seed,
            run_dir=config.run_dir,
            table_path=config.table_path,
        )
    )
    device = _resolve_device(config.device)
    split_manifest = load_split_manifest(config.split_manifest)
    test_manifest = load_pair_manifest(
        config.test_pairs,
        split_manifest,
        "test",
        data_root=data_root,
        check_files=True,
    )

    if verifier_adapter == "vgg16":
        from .vgg16_transfer import load_roar_pipeline_with_vgg16

        pipeline, verifier = load_roar_pipeline_with_vgg16(config, device)
    else:
        pipeline = _load_roar_pipeline(config, device, verifier=verifier)
        verifier = pipeline.verifier

    specs = full_grid(config.types, config.severities)
    probe_paths = [pair.path_b for pair in test_manifest.pairs]
    enrollment_paths = [pair.path_a for pair in test_manifest.pairs]

    clean_embeddings = _embed_paths(
        sorted(set(enrollment_paths)),
        verifier,
        data_root,
        config.input_size,
        config.batch_size,
        device,
    )
    original_embeddings = {
        **clean_embeddings,
        **_embed_paths(
            sorted(set(probe_paths)),
            verifier,
            data_root,
            config.input_size,
            config.batch_size,
            device,
        ),
    }
    # occluded original embeddings come from the E1-style mask compositing

    occluded_originals = _embed_occluded_originals(
        pipeline,
        probe_paths,
        specs,
        data_root,
        config.mask_bank,
        config.input_size,
        config.batch_size,
        device,
    )
    original_embeddings.update(occluded_originals)

    restored_embeddings = _restore_probes(
        pipeline,
        probe_paths,
        specs,
        data_root,
        config.mask_bank,
        config.input_size,
        config.batch_size,
        device,
        prefill=config.prefill,
    )

    variants = _fused_scores(
        pipeline,
        test_manifest,
        original_embeddings,
        restored_embeddings,
        specs,
    )

    cell_results: dict[str, dict[str, dict[str, float]]] = {}
    for spec in specs:
        cell_results[spec.label] = {}
        for variant, (scores, labels, clusters) in variants[spec.label].items():
            cell_results[spec.label][variant] = compute_metrics(
                scores, labels, config.far_targets
            )
            cell_results[spec.label][variant].update(
                _bootstrap_metrics(
                    scores,
                    labels,
                    clusters,
                    config.far_targets,
                    config.bootstrap_samples,
                    config.seed,
                )
            )

    paired = _paired_bootstrap(
        variants,
        specs,
        config.bootstrap_samples,
        config.seed,
        eer_metric,
    )

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        for variant, (scores, _labels, _clusters) in variants[spec.label].items():
            _write_scores(run_dir / f"scores_{spec.label}_{variant}.csv", test_manifest, scores)

    payload: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": _git_commit(),
        "data_root": str(data_root),
        "model": {
            "variant": config.model_variant,
            "input_size": config.input_size,
            "device": str(device),
        },
        "roar_checkpoint": {
            "repo": config.roar_repo,
            "file": config.roar_file,
            "revision": config.roar_revision,
            "local": str(config.roar_checkpoint) if config.roar_checkpoint else None,
        },
        "manifests": {
            "split": _sha256(config.split_manifest),
            "test_pairs": _sha256(config.test_pairs),
        },
        "counts": {
            "test_pairs": len(test_manifest),
            "cells": len(specs),
        },
        "cells": cell_results,
        "paired_eer_delta_restored_minus_original": paired["restored_minus_original"],
        "paired_eer_delta_fused_minus_original": paired["fused_minus_original"],
        "macro": _macro(cell_results, specs),
        "config": asdict(config),
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    table_row: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": payload["git_commit"] or "",
    }
    for spec in specs:
        for variant in ("original", "restored", "fused"):
            table_row[f"eer_{spec.label}_{variant}"] = cell_results[spec.label][variant]["eer"]
    for key, value in paired.items():
        table_row[key] = value
    _write_table(config.table_path, table_row)
    return payload


def _macro(
    cell_results: dict[str, dict[str, dict[str, float]]],
    specs: tuple[MaskSpec, ...],
) -> dict[str, float]:
    macro: dict[str, float] = {}
    for variant in ("original", "restored", "fused"):
        macro[f"{variant}_eer"] = float(
            np.mean([cell_results[spec.label][variant]["eer"] for spec in specs])
        )
        macro[f"{variant}_roc_auc"] = float(
            np.mean([cell_results[spec.label][variant]["roc_auc"] for spec in specs])
        )
    return macro


def _paired_bootstrap(
    variants: dict[str, dict[str, tuple[np.ndarray, np.ndarray, list[str]]]],
    specs: tuple[MaskSpec, ...],
    samples: int,
    seed: int,
    eer_metric,
) -> dict[str, Any]:
    """Cluster-bootstrap CI of the EER difference (restored/fused vs original)."""
    result: dict[str, Any] = {}
    for name, key in (
        ("restored_minus_original", "restored"),
        ("fused_minus_original", "fused"),
    ):
        per_cell: dict[str, list[float]] = {"low": [], "high": []}
        for spec in specs:
            original_scores, labels, clusters = variants[spec.label]["original"]
            variant_scores = variants[spec.label][key][0]
            low, high = _paired_eer_ci(
                original_scores,
                variant_scores,
                labels,
                clusters,
                samples,
                seed,
                eer_metric,
            )
            per_cell["low"].append(low)
            per_cell["high"].append(high)
        result[name] = {
            "ci_low_per_cell": per_cell["low"],
            "ci_high_per_cell": per_cell["high"],
        }
    return result


def _paired_eer_ci(
    original_scores: np.ndarray,
    variant_scores: np.ndarray,
    labels: np.ndarray,
    clusters: list[str],
    samples: int,
    seed: int,
    eer_metric,
) -> tuple[float, float]:
    """Bootstrap CI for the per-cluster EER difference of two score vectors."""
    if samples <= 0:
        return (float("nan"), float("nan"))
    unique = np.unique(np.asarray(clusters, dtype=object))
    indices_by_cluster = {
        cluster: np.flatnonzero(np.asarray(clusters) == cluster) for cluster in unique
    }
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(samples):
        chosen = rng.choice(unique, size=unique.size, replace=True)
        indices = np.concatenate([indices_by_cluster[cluster] for cluster in chosen])
        sampled_labels = labels[indices]
        if sampled_labels.min() == sampled_labels.max():
            continue
        original_eer = eer_metric(original_scores[indices], sampled_labels)[0]
        variant_eer = eer_metric(variant_scores[indices], sampled_labels)[0]
        deltas.append(variant_eer - original_eer)
    if not deltas:
        return (float("nan"), float("nan"))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(low), float(high)


def _bootstrap_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: list[str],
    far_targets: tuple[float, ...],
    samples: int,
    seed: int,
) -> dict[str, float]:
    if samples == 0:
        return {}
    from eartrust.eval.run_e0 import _bootstrap_metrics as e0_bootstrap

    return e0_bootstrap(scores, labels, clusters, far_targets, samples, seed)


def _embed_occluded_originals(
    pipeline: ROARPipeline,
    probe_paths: list[str],
    specs: tuple[MaskSpec, ...],
    data_root: Path,
    bank: Path | None,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Embed occluded originals (equal to E1 probes) for the fused variant."""
    verifier = pipeline.verifier
    return _embed_occluded(
        probe_paths,
        verifier,
        data_root,
        specs,
        bank,
        input_size,
        batch_size,
        device,
        save_masks=False,
    )


def _write_scores(path: Path, manifest: PairManifest, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["pair_id", "label", "identity_a", "identity_b", "score"])
        for pair, score in zip(manifest.pairs, scores, strict=True):
            writer.writerow(
                [pair.pair_id, pair.label, pair.identity_a, pair.identity_b, float(score)]
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verifier-adapter",
        type=str,
        default=None,
        choices=[None, "vgg16"],
        help="Optional verifier adapter: vgg16 swaps the frozen VGG16 baseline in.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/roar_v1_test.yaml",
    )
    args = parser.parse_args(argv)
    if getattr(args, "verifier_adapter", None):
        os.environ["EARTRUST_ROAR_ADAPTER"] = args.verifier_adapter
    config = ROAREvalConfig.from_yaml(args.config)
    payload = run_roar_eval(
        config,
        verifier_adapter=os.environ.get("EARTRUST_ROAR_ADAPTER"),
    )
    print(
        json.dumps(
            {
                "macro": payload["macro"],
                "paired": {
                    key: payload[key]
                    for key in (
                        "paired_eer_delta_restored_minus_original",
                        "paired_eer_delta_fused_minus_original",
                    )
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
