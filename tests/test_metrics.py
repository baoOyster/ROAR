import numpy as np
import pytest

pytest.importorskip("sklearn")

from eartrust.eval.metrics import (
    bootstrap_ci,
    compute_metrics,
    eer,
    operating_point,
    roc_auc,
    tar_at_far,
)


def test_perfect_separation() -> None:
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]

    value, threshold = eer(scores, labels)
    metrics = compute_metrics(scores, labels, far_targets=(0.1,))

    assert value == pytest.approx(0.0)
    assert np.isfinite(threshold)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["tar_at_far_0.1"] == pytest.approx(1.0)
    point = operating_point(scores, labels, threshold)
    assert point["tar"] == pytest.approx(1.0)
    assert point["far"] == pytest.approx(0.0)


def test_chance_scores() -> None:
    scores = [0.5, 0.5]
    labels = [1, 0]

    value, _ = eer(scores, labels)

    assert value == pytest.approx(0.5)
    assert roc_auc(scores, labels) == pytest.approx(0.5)
    assert tar_at_far(scores, labels, 0.0) == pytest.approx(0.0)
    assert tar_at_far(scores, labels, 1.0) == pytest.approx(1.0)


def test_bootstrap_perfect_scores() -> None:
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    clusters = ["idA", "idA", "idB", "idB"]

    low, high = bootstrap_ci(
        scores,
        labels,
        clusters,
        lambda s, y: eer(s, y)[0],
        samples=20,
        seed=7,
    )

    assert low == pytest.approx(0.0)
    assert high == pytest.approx(0.0)


def test_metric_validation_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="both genuine and impostor"):
        compute_metrics([0.5, 0.6], [1, 1])
