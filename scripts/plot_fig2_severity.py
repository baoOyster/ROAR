#!/usr/bin/env python3
"""Regenerate paper/figures/fig2_severity.png from the committed v1.3-ear tables.

X: occlusion severity (10/30/50 % of image area); Y: macro EER averaged over the
four mask types (rect, blob, band, multi) at each severity. Series: E1 (occluded
baseline, no restoration), E2 (generic Telea inpaint), ROAR v2 restored
(Telea-prefilled stack) and the reliability-head fused score of v4 (the only
checkpoint with a trained head, protocol v1.14).

Usage:  python scripts/plot_fig2_severity.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
TYPES = ("rect", "blob", "band", "multi")
SEVS = ("10", "30", "50")
OUT = ROOT / "paper" / "figures" / "fig2_severity.png"


def load_eer(path: Path, suffix: str = "") -> dict[tuple[str, str], float]:
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    key_suffix = f"_{suffix}" if suffix else ""
    return {
        (typ, s): float(row[f"eer_{typ}_{s}{key_suffix}"])
        for typ in TYPES
        for s in SEVS
    }


def macro_by_severity(eer: dict[tuple[str, str], float]) -> list[float]:
    return [100.0 * sum(eer[(typ, s)] for typ in TYPES) / len(TYPES) for s in SEVS]


def main() -> int:
    series = [
        ("E1 (occluded, no restoration)", "o-", load_eer(TABLES / "e1_masked_v13.csv")),
        ("E2 (Telea inpaint)", "s-", load_eer(TABLES / "e2_inpaint_telea_v13.csv")),
        (
            "ROAR restored (v2)",
            "^-",
            load_eer(TABLES / "roar_v2_hybrid_telea_v13.csv", "restored"),
        ),
        (
            "ROAR fused (v4 head)",
            "D--",
            load_eer(TABLES / "roar_v4_hybrid_telea_v13.csv", "fused"),
        ),
    ]

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)
    for label, style, eer in series:
        ax.plot([10, 30, 50], macro_by_severity(eer), style, label=label, linewidth=2, markersize=7)
    ax.set_xlabel("Occlusion severity (% of image area)")
    ax.set_ylabel("Macro EER (%)")
    ax.set_xticks([10, 30, 50])
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
