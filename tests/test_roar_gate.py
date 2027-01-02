"""Unit tests for the ROAR coverage gate (protocol v1.17)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eartrust.eval.run_roar import apply_coverage_gate
from eartrust.models.roar import mask_coverage


def test_apply_coverage_gate_uses_restored_only_above_tau() -> None:
    original = np.array([0.10, 0.20, 0.30, 0.40])
    restored = np.array([0.11, 0.21, 0.31, 0.41])
    coverages = np.array([0.0, 0.005, 0.01, 0.30])
    gated = apply_coverage_gate(original, restored, coverages, tau=0.01)
    # Below tau -> original; at/above tau -> restored.
    assert gated.tolist() == pytest.approx([0.10, 0.20, 0.31, 0.41])


def test_apply_coverage_gate_bypasses_all_when_tau_above_every_coverage() -> None:
    original = np.array([0.10, 0.20])
    restored = np.array([0.11, 0.21])
    gated = apply_coverage_gate(original, restored, np.array([0.001, 0.002]), tau=0.01)
    assert gated.tolist() == pytest.approx([0.10, 0.20])


def test_mask_coverage_counts_pixels_above_half() -> None:
    mask = torch.zeros((2, 1, 10, 10))
    mask[0, :, :5, :] = 1.0  # 50% covered
    mask[1, :, :1, :] = 0.9  # 10% covered
    coverage = mask_coverage(mask)
    assert coverage.shape == (2,)
    assert coverage[0].item() == pytest.approx(0.5)
    assert coverage[1].item() == pytest.approx(0.1)
