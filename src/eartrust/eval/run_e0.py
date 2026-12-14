"""Run E0: frozen EdgeFace verification on clean VGGFace-Ear pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from eartrust.data.manifest import (
    PairEntry,
    PairManifest,
    load_pair_manifest,
    load_split_manifest,
    resolve_image,
)
from eartrust.data.transforms import preprocess_image
from eartrust.eval.metrics import (
    bootstrap_ci,
    compute_metrics,
    eer,
    operating_point,
    roc_auc,
    tar_at_far,
)
from eartrust.models.edgeface import EdgeFaceVerifier
from eartrust.paths import PROJECT_ROOT
from eartrust.paths import data_root as default_data_root


@dataclass(frozen=True, slots=True)
class E0Config:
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
    checkpoint: Path | None = None
    checkpoint_repo: str | None = None
    checkpoint_file: str | None = None
    checkpoint_revision: str | None = None
    sanity_max_eer: float = 0.30
    sanity_max_eer_ci_high: float = 0.40

    @classmethod
    def from_yaml(cls, path: str | Path) -> E0Config:
        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        try:
            model = data["model"]
            metrics = data["metrics"]
            output = data["output"]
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
                checkpoint=_resolve_optional(model.get("checkpoint")),
                checkpoint_repo=model.get("checkpoint_repo"),
                checkpoint_file=model.get("checkpoint_file"),
                checkpoint_revision=model.get("checkpoint_revision"),
                sanity_max_eer=float(metrics.get("sanity_max_eer", 0.30)),
                sanity_max_eer_ci_high=float(
                    metrics.get("sanity_max_eer_ci_high", 0.40)
                ),
            )
        except KeyError as exc:
            raise ValueError(f"missing config key: {exc}") from exc
        if not config.experiment:
            raise ValueError("experiment must not be empty")
        if config.input_size <= 0 or config.batch_size <= 0:
            raise ValueError("input_size and batch_size must be positive")
        if config.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be non-negative")
        if not 0.0 <= config.sanity_max_eer <= 1.0:
            raise ValueError("sanity_max_eer must be in [0, 1]")
        if not 0.0 <= config.sanity_max_eer_ci_high <= 1.0:
            raise ValueError("sanity_max_eer_ci_high must be in [0, 1]")
        return config


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _resolve_optional(path: Any) -> Path | None:
    return None if path is None else _resolve(path)


def _resolve_data_root(config: E0Config) -> Path:
    root = config.data_root if config.data_root is not None else default_data_root()
    return root.expanduser().resolve()


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _embed_paths(
    paths: list[str],
    verifier: nn.Module,
    data_root: Path,
    input_size: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    unique = sorted(set(paths))
    embeddings: dict[str, torch.Tensor] = {}
    verifier.eval()
    for start in range(0, len(unique), batch_size):
        batch_paths = unique[start : start + batch_size]
        arrays = [
            preprocess_image(resolve_image(data_root, path), size=input_size)
            for path in batch_paths
        ]
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        batch = batch.to(device=device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            batch_embeddings = verifier(batch).detach().cpu()
        for path, embedding in zip(batch_paths, batch_embeddings, strict=True):
            embeddings[path] = embedding
    return embeddings


def _pair_scores(
    manifest: PairManifest,
    embeddings: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    scores: list[torch.Tensor] = []
    labels: list[int] = []
    clusters: list[str] = []
    for pair in manifest.pairs:
        score = (embeddings[pair.path_a] * embeddings[pair.path_b]).sum()
        scores.append(score)
        labels.append(pair.label)
        clusters.append(_cluster(pair))
    return (
        torch.stack(scores).numpy().astype(np.float64),
        np.asarray(labels, dtype=np.int64),
        clusters,
    )


def _cluster(pair: PairEntry) -> str:
    if pair.label == 1:
        return pair.identity_a
    return "|".join(sorted((pair.identity_a, pair.identity_b)))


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
    result: dict[str, float] = {}
    eer_low, eer_high = bootstrap_ci(
        scores,
        labels,
        clusters,
        lambda s, y: eer(s, y)[0],
        samples=samples,
        seed=seed,
    )
    result["eer_ci_low"] = eer_low
    result["eer_ci_high"] = eer_high
    auc_low, auc_high = bootstrap_ci(
        scores,
        labels,
        clusters,
        roc_auc,
        samples=samples,
        seed=seed,
    )
    result["roc_auc_ci_low"] = auc_low
    result["roc_auc_ci_high"] = auc_high
    for target in far_targets:
        low, high = bootstrap_ci(
            scores,
            labels,
            clusters,
            partial(tar_at_far, target_far=target),
            samples=samples,
            seed=seed,
        )
        key = f"tar_at_far_{target:g}"
        result[f"{key}_ci_low"] = low
        result[f"{key}_ci_high"] = high
    return result


def _write_scores(path: Path, manifest: PairManifest, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["pair_id", "label", "identity_a", "identity_b", "score"])
        for pair, score in zip(manifest.pairs, scores, strict=True):
            writer.writerow(
                [pair.pair_id, pair.label, pair.identity_a, pair.identity_b, float(score)]
            )


def _write_table(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def run_e0(config: E0Config, verifier: nn.Module | None = None) -> dict[str, Any]:
    """Run E0 and return the serialized metrics payload."""
    data_root = _resolve_data_root(config)
    device = _resolve_device(config.device)
    split_manifest = load_split_manifest(config.split_manifest)
    val_manifest = load_pair_manifest(
        config.val_pairs,
        split_manifest,
        "val",
        data_root=data_root,
        check_files=True,
    )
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

    val_paths = [path for pair in val_manifest.pairs for path in (pair.path_a, pair.path_b)]
    test_paths = [path for pair in test_manifest.pairs for path in (pair.path_a, pair.path_b)]
    all_paths = sorted(set(val_paths) | set(test_paths))
    embeddings = _embed_paths(
        all_paths,
        verifier,
        data_root,
        config.input_size,
        config.batch_size,
        device,
    )

    val_scores, val_labels, _val_clusters = _pair_scores(val_manifest, embeddings)
    test_scores, test_labels, test_clusters = _pair_scores(test_manifest, embeddings)

    val_metrics = compute_metrics(val_scores, val_labels, config.far_targets)
    threshold = val_metrics["eer_threshold"]
    test_metrics = compute_metrics(test_scores, test_labels, config.far_targets)
    test_metrics.update(
        _bootstrap_metrics(
            test_scores,
            test_labels,
            test_clusters,
            config.far_targets,
            config.bootstrap_samples,
            config.seed,
        )
    )
    gate_upper = float(test_metrics.get("eer_ci_high", test_metrics["eer"]))
    gate_pass = (
        test_metrics["eer"] <= config.sanity_max_eer
        and gate_upper <= config.sanity_max_eer_ci_high
    )

    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_scores(run_dir / f"scores_{config.experiment}.csv", test_manifest, test_scores)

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
            "val_pairs": _sha256(config.val_pairs),
            "test_pairs": _sha256(config.test_pairs),
        },
        "counts": {
            "val_pairs": len(val_manifest),
            "test_pairs": len(test_manifest),
            "val_genuine": int(val_labels.sum()),
            "val_impostor": int((val_labels == 0).sum()),
            "test_genuine": int(test_labels.sum()),
            "test_impostor": int((test_labels == 0).sum()),
        },
        "val": val_metrics,
        "test": test_metrics,
        "gate_pass": gate_pass,
        "gate_rule": (
            f"test EER <= {config.sanity_max_eer:.2f} and "
            f"95% CI upper <= {config.sanity_max_eer_ci_high:.2f}"
        ),
        "test_at_val_threshold": operating_point(test_scores, test_labels, threshold),
        "config": asdict(config),
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    table_row: dict[str, Any] = {
        "experiment": config.experiment,
        "git_commit": payload["git_commit"] or "",
        "model_variant": config.model_variant,
        "test_eer": test_metrics["eer"],
        "test_eer_ci_low": test_metrics.get("eer_ci_low", ""),
        "test_eer_ci_high": test_metrics.get("eer_ci_high", ""),
        "gate_pass": gate_pass,
        "test_roc_auc": test_metrics["roc_auc"],
        "test_tar_at_val_threshold": payload["test_at_val_threshold"]["tar"],
        "test_far_at_val_threshold": payload["test_at_val_threshold"]["far"],
    }
    for target in config.far_targets:
        key = f"tar_at_far_{target:g}"
        table_row[f"test_{key}"] = test_metrics[key]
        table_row[f"test_{key}_ci_low"] = test_metrics.get(f"{key}_ci_low", "")
        table_row[f"test_{key}_ci_high"] = test_metrics.get(f"{key}_ci_high", "")
    _write_table(config.table_path, table_row)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/e0_clean.yaml",
    )
    args = parser.parse_args(argv)
    config = E0Config.from_yaml(args.config)
    payload = run_e0(config)
    print(
        json.dumps(
            {"gate_pass": payload["gate_pass"], "test": payload["test"]},
            indent=2,
        )
    )
    return 0 if payload["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
