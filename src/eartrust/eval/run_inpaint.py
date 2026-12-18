"""Run E2-Inpaint: generic OpenCV inpainting baseline before verification.

Same occluded probes as E1 (identical mask bank), but occluded pixels are
filled with ``cv2.inpaint`` instead of black. This is the fair "restoration is
generic, not identity-aware" control: if ROAR cannot beat this, its
identity-guided machinery adds nothing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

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
    full_grid,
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
from eartrust.eval.run_e1 import _mask_for
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.paths import PROJECT_ROOT

INPAINT_METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


@dataclass(frozen=True, slots=True)
class InpaintConfig:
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
    method: str
    radius: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> InpaintConfig:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            metrics = data["metrics"]
            output = data["output"]
            occlusion = data.get("occlusion", {})
            inpaint = data.get("inpaint", {})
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
                method=str(inpaint.get("method", "telea")),
                radius=int(inpaint.get("radius", 3)),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if not config.experiment:
            raise ValueError("experiment must not be empty")
        if config.input_size <= 0 or config.batch_size <= 0:
            raise ValueError("input_size and batch_size must be positive")
        if config.radius <= 0:
            raise ValueError("inpaint radius must be positive")
        if config.method not in INPAINT_METHODS:
            raise ValueError(
                f"unknown inpaint method {config.method!r}; expected {sorted(INPAINT_METHODS)}"
            )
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


def inpaint_image(
    image: np.ndarray,
    mask: np.ndarray,
    method: str,
    radius: int,
) -> np.ndarray:
    """Fill occluded pixels with OpenCV inpainting.

    ``image`` is uint8 HxWx3; ``mask`` is float (H, W), 1 = occluded.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 image, got shape {image.shape}")
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} does not match image shape {image.shape[:2]}"
        )
    occluded = mask > 0.5
    if not occluded.any():
        return image.copy()
    mask_u8 = (occluded * 255).astype(np.uint8)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    restored_bgr = cv2.inpaint(bgr, mask_u8, radius, INPAINT_METHODS[method])
    restored = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    return np.clip(restored, 0, 255).astype(np.uint8)


def _embed_inpainted(
    paths: list[str],
    verifier: torch.nn.Module,
    data_root: Path,
    specs: tuple[MaskSpec, ...],
    bank: Path | None,
    input_size: int,
    batch_size: int,
    device: torch.device,
    save_masks: bool,
    method: str,
    radius: int,
) -> dict[str, torch.Tensor]:
    """Embed every (path, spec) combination after inpainting."""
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
            arrays.append(inpaint_image(image, mask, method, radius))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = verifier(tensor).detach().cpu()
        for (spec, path), embedding in zip(batch, batch_embeddings, strict=True):
            embeddings[f"{spec.label}|{path}"] = embedding
    return embeddings


def _inpaint_pair_scores(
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


def run_inpaint(config: InpaintConfig, verifier: torch.nn.Module | None = None) -> dict[str, Any]:
    """Run the generic inpainting baseline and return per-cell metrics."""
    from eartrust.eval.metrics import compute_metrics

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
    inpainted_embeddings = _embed_inpainted(
        probe_paths,
        verifier,
        data_root,
        specs,
        config.mask_bank,
        config.input_size,
        config.batch_size,
        device,
        config.save_masks,
        config.method,
        config.radius,
    )
    embeddings = {**clean_embeddings, **inpainted_embeddings}

    per_cell = _inpaint_pair_scores(test_manifest, specs, embeddings)
    cell_results: dict[str, dict[str, float]] = {}
    for spec in specs:
        scores, labels, clusters = per_cell[spec.label]
        cell_results[spec.label] = compute_metrics(scores, labels, config.far_targets)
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
        "inpaint": {"method": config.method, "radius": config.radius},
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
    import csv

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
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/e2_inpaint.yaml",
    )
    args = parser.parse_args(argv)
    config = InpaintConfig.from_yaml(args.config)
    payload = run_inpaint(config)
    print(
        json.dumps(
            {
                "macro": payload["macro"],
                "counts": payload["counts"],
                "inpaint": payload["inpaint"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
