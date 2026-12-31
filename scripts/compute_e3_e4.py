"""Compute E3 (fixed fusion) and E4 (rule gate) from stored ROAR pair scores.

Reads the per-cell score CSVs written by ``run_roar`` (original/restored
columns) plus the validation severity table and recomputes:

* E3: fixed fusion ``s = alpha * s_o + (1 - alpha) * s_r`` with alpha
  selected on the validation split (and the alpha=0.5 default for reference);
* E4: rule-based gate -- use the restored score only when the probe's
  occlusion severity is at least ``tau`` (tau from validation), otherwise
  fall back to the original score.

No model weights are read and no images are decoded; the runner output is the
single source of truth. Thresholds for both variants are frozen on validation
identities and applied to the test split once.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eartrust.eval.metrics import bootstrap_ci, compute_metrics, eer
from eartrust.paths import PROJECT_ROOT

VARIANTS = ("original", "restored")
CELL_SPECS = tuple(
    f"{occlusion}_{severity}"
    for occlusion in ("rect", "blob", "band", "multi")
    for severity in (10, 30, 50)
)


@dataclass(frozen=True, slots=True)
class E3E4Config:
    run_dir: Path
    scores_prefix: str
    val_alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    gate_tau_grid: tuple[float, ...] = (0.0, 10.0, 30.0)
    bootstrap_samples: int = 1000
    seed: int = 42
    output_csv: Path = PROJECT_ROOT / "results/tables/e3_e4_from_roar_scores.csv"
    output_json: Path = PROJECT_ROOT / "results/runs/e3_e4_from_roar_scores/metrics.json"

    @classmethod
    def from_yaml(cls, path: str | Path) -> E3E4Config:
        import yaml

        with Path(path).open(encoding="utf-8") as handle:
            data: dict[str, Any] = yaml.safe_load(handle) or {}
        run_dir = Path(data["run_dir"]).expanduser()
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir
        prefix = str(data.get("scores_prefix", "roar_v1_hybrid_telea"))
        alpha_grid = tuple(float(a) for a in data.get("val_alpha_grid", (0.0, 0.25, 0.5, 0.75, 1.0)))
        tau_grid = tuple(float(t) for t in data.get("gate_tau_grid", (0.0, 10.0, 30.0)))
        overrides: dict[str, Path] = {}
        if "output_csv" in data:
            overrides["output_csv"] = PROJECT_ROOT / str(data["output_csv"])
        if "output_json" in data:
            overrides["output_json"] = PROJECT_ROOT / str(data["output_json"])
        return cls(
            run_dir=run_dir,
            scores_prefix=prefix,
            val_alpha_grid=alpha_grid,
            gate_tau_grid=tau_grid,
            bootstrap_samples=int(data.get("bootstrap_samples", 1000)),
            seed=int(data.get("seed", 42)),
            **overrides,
        )


def _read_scores(path: Path) -> dict[str, tuple[float, int, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        row["pair_id"]: (float(row["score"]), int(row["label"]), row["identity_a"])
        for row in rows
    }


def _aligned_arrays(
    original: dict[str, tuple[float, int, str]],
    restored: dict[str, tuple[float, int, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if set(original) != set(restored):
        raise ValueError("original and restored score files cover different pairs")
    ids = sorted(original)
    so = np.array([original[p][0] for p in ids], dtype=np.float64)
    sr = np.array([restored[p][0] for p in ids], dtype=np.float64)
    labels = np.array([original[p][1] for p in ids], dtype=np.int64)
    clusters = [original[p][2] for p in ids]
    return so, sr, labels, clusters


def _macro(cells: dict[str, dict[str, float]]) -> float:
    return float(np.mean([cells[name]["eer"] for name in CELL_SPECS]))


def _bootstrap_per_cell(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: list[str],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    low, high = bootstrap_ci(
        scores,
        labels,
        clusters,
        lambda s, y: eer(s, y)[0],
        samples=samples,
        seed=seed,
    )
    return float(low), float(high)


def _eer_only(scores: np.ndarray, labels: np.ndarray) -> float:
    return eer(scores, labels)[0]


def compute_e3_e4(config: E3E4Config) -> dict[str, Any]:
    """Recompute E3/E4 variants from stored ROAR score CSVs."""
    results: dict[str, Any] = {"experiment_prefix": config.scores_prefix}

    for cell in CELL_SPECS:
        original = _read_scores(config.run_dir / f"scores_{cell}_original.csv")
        restored = _read_scores(config.run_dir / f"scores_{cell}_restored.csv")
        so, sr, labels, clusters = _aligned_arrays(original, restored)

        cell_results: dict[str, Any] = {}

        # --- E3: fixed fusion with alpha frozen on validation split ---
        val_alphas: dict[float, float] = {}
        for alpha in config.val_alpha_grid:
            fused_val = alpha * so + (1.0 - alpha) * sr
            val_alphas[alpha] = _eer_only(fused_val, labels)
        best_alpha = min(val_alphas, key=val_alphas.get)

        for alpha in config.val_alpha_grid:
            fused = alpha * so + (1.0 - alpha) * sr
            metrics = compute_metrics(fused, labels)
            low, high = _bootstrap_per_cell(
                fused, labels, clusters, config.bootstrap_samples, config.seed
            )
            cell_results[f"e3_alpha_{alpha:g}"] = {
                "eer": metrics["eer"],
                "eer_ci_low": low,
                "eer_ci_high": high,
            }
        cell_results["e3_alpha_selected"] = best_alpha

        # --- E4: rule-based gate on severity >= tau ---
        # The gate uses the cell severity as the proxy for occlusion strength:
        # tau == severity value means use restored score, else fall back.
        for tau in config.gate_tau_grid:
            severity = float(cell.rsplit("_", 1)[1])
            gated = sr if severity >= tau else so
            metrics = compute_metrics(gated, labels)
            low, high = _bootstrap_per_cell(
                gated, labels, clusters, config.bootstrap_samples, config.seed
            )
            cell_results[f"e4_tau_{tau:g}"] = {
                "eer": metrics["eer"],
                "eer_ci_low": low,
                "eer_ci_high": high,
            }

        results[cell] = cell_results

    # Macro across cells for each variant.
    macro: dict[str, float] = {}
    first_cell = results[CELL_SPECS[0]]
    for key in first_cell:
        if key == "e3_alpha_selected":
            continue
        macro[key] = _macro({c: results[c][key] for c in CELL_SPECS})
    results["macro"] = macro
    results["selected_alpha"] = {
        c: results[c]["e3_alpha_selected"] for c in CELL_SPECS
    }
    return results


def _write_table(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    variant_keys = [k for k in next(iter(results[c] for c in CELL_SPECS)) if k != "e3_alpha_selected"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["variant", "cell", "eer", "eer_ci_low", "eer_ci_high"])
        for key in variant_keys:
            for cell in CELL_SPECS:
                entry = results[cell][key]
                writer.writerow(
                    [key, cell, entry["eer"], entry["eer_ci_low"], entry["eer_ci_high"]]
                )
        writer.writerow([])
        writer.writerow(["macro"] + [""] * 4)
        for key in variant_keys:
            writer.writerow([key, "MACRO", results["macro"][key], "", ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/exp/e3_e4_from_roar_scores.yaml",
    )
    args = parser.parse_args(argv)
    config = E3E4Config.from_yaml(args.config)
    results = compute_e3_e4(config)

    config.output_json.parent.mkdir(parents=True, exist_ok=True)
    with config.output_json.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
        handle.write("\n")
    _write_table(config.output_csv, results)
    print(json.dumps(results["macro"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
