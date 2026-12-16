"""Run E1: frozen verifier on occluded probes without restoration."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

from eartrust.data.manifest import (
    PairManifest,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.occlusion import (
    OCCLUSION_TYPES,
    SEVERITY_LEVELS,
    MaskSpec,
    compose,
    full_grid,
    occlusion_mask,
)
from eartrust.data.transforms import preprocess_image
from eartrust.eval.run_e0 import (
    E0Config,
    _bootstrap_metrics,
    _cluster,
    _embed_paths,
    _git_commit,
    _resolve_data_root,
    _resolve_device,
    _sha256,
    _write_table,
)
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.paths import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class E1Config:
    experiment: str
    split_manifest: Path
    val_pairs: Path
    test_pairs: Path
    data_root: Path | None
    model_variant: str
    input_size: int
    batch_size: int
    device: str
    far_targets: tuple[float, ...]
    bootstrap_samples: int
    seed: int
    run_dir: Path
    table_path: Path
    mask_bank: Path | None
    checkpoint: Path | None
    checkpoint_repo: str | None
    checkpoint_file: str | None
    checkpoint_revision: str | None
    types: tuple[str, ...]
    severities: tuple[float, ...]
    save_masks: bool

    @classmethod
    def from_yaml(cls, path: str | Path) -> E1Config:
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
                model_variant=str(model["variant"]),
                input_size=int(model.get("input_size", 112)),
                batch_size=int(model.get("batch_size", 32)),
                device=str(model.get("device", "auto")),
                far_targets=tuple(float(item) for item in metrics["far_targets"]),
                bootstrap_samples=int(metrics.get("bootstrap_samples", 1000)),
                seed=int(metrics.get("seed", 42)),
                run_dir=_resolve(output["run_dir"]),
                table_path=_resolve(output["table"]),
                mask_bank=_resolve_optional(output.get("mask_bank")),
                checkpoint=_resolve_optional(model.get("checkpoint")),
                checkpoint_repo=model.get("checkpoint_repo"),
                checkpoint_file=model.get("checkpoint_file"),
                checkpoint_revision=model.get("checkpoint_revision"),
                types=tuple(str(item) for item in occlusion.get("types", OCCLUSION_TYPES)),
                severities=tuple(
                    float(item) for item in occlusion.get("severities", SEVERITY_LEVELS)
                ),
                save_masks=bool(occlusion.get("save_masks", True)),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if not config.experiment:
            raise ValueError("experiment must not be empty")
        if config.input_size <= 0 or config.batch_size <= 0:
            raise ValueError("input_size and batch_size must be positive")
        if not config.types or set(config.types) - set(OCCLUSION_TYPES):
            raise ValueError("unknown occlusion types")
        if not config.severities or not all(0.0 < s < 1.0 for s in config.severities):
            raise ValueError("severities must be in (0, 1)")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _mask_path(bank: Path, image_path: str, spec: MaskSpec) -> Path:
    relative = image_path.replace("\\", "/")
    stem = relative.replace("/", "_").replace(" ", "_")
    return bank / spec.label / f"{stem}.png"


def _mask_for(
    bank: Path | None,
    data_root: Path,
    image_path: str,
    spec: MaskSpec,
    height: int,
    width: int,
    save: bool,
) -> np.ndarray:
    if bank is not None:
        path = _mask_path(bank, image_path, spec)
        if path.is_file():
            with Image.open(path) as handle:
                mask = np.asarray(handle.convert("L"), dtype=np.float32) / 255.0
            if mask.shape != (height, width):
                raise ValueError(f"mask {path} has shape {mask.shape}, expected {(height, width)}")
            return mask
    mask = occlusion_mask(image_path, spec.occlusion_type, spec.severity, height, width)
    if bank is not None and save:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(path, format="PNG")
    return mask


def _embed_occluded(
    paths: list[str],
    verifier: torch.nn.Module,
    data_root: Path,
    specs: tuple[MaskSpec, ...],
    bank: Path | None,
    input_size: int,
    batch_size: int,
    device: torch.device,
    save_masks: bool,
) -> dict[str, torch.Tensor]:
    """Embed every (path, spec) combination; keys are 'spec.label|path'."""
    embeddings: dict[str, torch.Tensor] = {}
    jobs: list[tuple[MaskSpec, str]] = [
        (spec, path) for spec in specs for path in sorted(set(paths))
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
                save_masks,
            )
            arrays.append(compose(image, mask, fill_value=0.0))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = verifier(tensor).detach().cpu()
        for (spec, path), embedding in zip(batch, batch_embeddings, strict=True):
            embeddings[f"{spec.label}|{path}"] = embedding
    return embeddings


def _occluded_pair_scores(
    manifest: PairManifest,
    specs: tuple[MaskSpec, ...],
    embeddings: dict[str, torch.Tensor],
) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
    result: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for spec in specs:
        scores: list[torch.Tensor] = []
        labels: list[int] = []
        clusters: list[str] = []
        for pair in manifest.pairs:
            probe_key = f"{spec.label}|{pair.path_b}"
            enrollment_key = pair.path_a
            score = (embeddings[enrollment_key] * embeddings[probe_key]).sum()
            scores.append(score)
            labels.append(pair.label)
            clusters.append(_cluster(pair))
        result[spec.label] = (
            torch.stack(scores).numpy().astype(np.float64),
            np.asarray(labels, dtype=np.int64),
            clusters,
        )
    return result


def run_e1(config: E1Config, verifier: torch.nn.Module | None = None) -> dict[str, Any]:
    """Run E1 and return the serialized per-cell metrics payload."""
    from eartrust.eval.metrics import compute_metrics  # local import to avoid cycle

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

    if verifier is None:
        verifier = EdgeFaceVerifier.from_pretrained(
            config.model_variant,
            checkpoint=config.checkpoint,
            repo_id=config.checkpoint_repo,
            filename=config.checkpoint_file,
            revision=config.checkpoint_revision,
        )
    verifier = verifier.to(device)
    verifier.eval()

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
    occluded_embeddings = _embed_occluded(
        probe_paths,
        verifier,
        data_root,
        specs,
        config.mask_bank,
        config.input_size,
        config.batch_size,
        device,
        config.save_masks,
    )
    embeddings = {**clean_embeddings, **occluded_embeddings}

    per_cell = _occluded_pair_scores(test_manifest, specs, embeddings)
    cell_results: dict[str, dict[str, float]] = {}
    for spec in specs:
        scores, labels, clusters = per_cell[spec.label]
        cell_results[spec.label] = compute_metrics(
            scores, labels, config.far_targets
        )
        cell_results[spec.label].update(
            _bootstrap_metrics(
                scores,
                labels,
                clusters,
                config.far_targets,
                config.bootstrap_samples,
                config.seed,
            )
        )

    macro_eer = float(np.mean([result["eer"] for result in cell_results.values()]))
    macro_auc = float(np.mean([result["roc_auc"] for result in cell_results.values()]))

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        scores, labels, _clusters = per_cell[spec.label]
        _write_scores(run_dir / f"scores_{spec.label}.csv", test_manifest, scores)

    payload: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": _git_commit(),
        "data_root": str(data_root),
        "model": {
            "variant": config.model_variant,
            "input_size": config.input_size,
            "device": str(device),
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
        "macro": {
            "eer": macro_eer,
            "roc_auc": macro_auc,
        },
        "config": asdict(config),
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    table_row: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": payload["git_commit"] or "",
        "macro_eer": macro_eer,
        "macro_roc_auc": macro_auc,
    }
    for spec in specs:
        table_row[f"eer_{spec.label}"] = cell_results[spec.label]["eer"]
    _write_table(config.table_path, table_row)
    return payload


def _write_scores(path: Path, manifest: PairManifest, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["pair_id", "label", "score"])
        for pair, score in zip(manifest.pairs, scores, strict=True):
            writer.writerow([pair.pair_id, pair.label, float(score)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/e1_masked.yaml",
    )
    args = parser.parse_args(argv)
    config = E1Config.from_yaml(args.config)
    payload = run_e1(config)
    print(
        json.dumps(
            {"macro": payload["macro"], "cells": payload["cells"]},
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
