"""Verification metrics for E0 and the ROAR evaluation.

Scores are cosine similarities: larger values indicate a genuine pair. Labels
are 1 for genuine and 0 for impostor. Thresholds are selected on validation and
applied to the test split only once.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve  # type: ignore[import-untyped]

ArrayLike = Sequence[float] | np.ndarray
LabelArray = Sequence[int] | np.ndarray


def _validate(scores: ArrayLike, labels: LabelArray) -> tuple[np.ndarray, np.ndarray]:
    scores_array = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    if scores_array.shape != labels_array.shape:
        raise ValueError("scores and labels must have the same length")
    if scores_array.size == 0:
        raise ValueError("scores and labels must not be empty")
    if not np.isfinite(scores_array).all():
        raise ValueError("scores contain NaN or infinity")
    if not np.isin(labels_array, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if labels_array.min() == labels_array.max():
        raise ValueError("both genuine and impostor pairs are required")
    return scores_array, labels_array


def roc_auc(scores: ArrayLike, labels: LabelArray) -> float:
    scores_array, labels_array = _validate(scores, labels)
    return float(roc_auc_score(labels_array, scores_array))


def tar_at_far(
    scores: ArrayLike,
    labels: LabelArray,
    target_far: float,
) -> float:
    """Return the largest TAR with FAR at or below ``target_far``."""
    if not 0.0 <= target_far <= 1.0:
        raise ValueError("target_far must be in [0, 1]")
    scores_array, labels_array = _validate(scores, labels)
    fpr, tpr, _ = roc_curve(labels_array, scores_array, pos_label=1)
    valid = fpr <= target_far + 1e-12
    if not valid.any():
        return 0.0
    return float(tpr[valid].max())


def operating_point(
    scores: ArrayLike,
    labels: LabelArray,
    threshold: float,
) -> dict[str, float]:
    """Report FAR, TAR, and accuracy at a frozen threshold."""
    scores_array, labels_array = _validate(scores, labels)
    predictions = scores_array >= threshold
    positives = labels_array == 1
    negatives = ~positives
    tar = float(predictions[positives].mean())
    far = float(predictions[negatives].mean())
    accuracy = float((predictions == positives).mean())
    return {
        "threshold": float(threshold),
        "tar": tar,
        "far": far,
        "accuracy": accuracy,
    }


def eer(scores: ArrayLike, labels: LabelArray) -> tuple[float, float]:
    """Return equal error rate and the threshold that attains it."""
    scores_array, labels_array = _validate(scores, labels)
    fpr, tpr, thresholds = roc_curve(labels_array, scores_array, pos_label=1)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fnr - fpr)))
    value = float((fpr[index] + fnr[index]) / 2.0)
    threshold = float(thresholds[index])
    if not np.isfinite(threshold):
        # Perfect separation can put the first ROC point at +inf.
        finite = np.isfinite(thresholds)
        threshold = float(thresholds[finite][-1]) if finite.any() else 0.0
    return value, threshold


def compute_metrics(
    scores: ArrayLike,
    labels: LabelArray,
    far_targets: Sequence[float] = (1e-2, 1e-3),
) -> dict[str, float]:
    """Compute EER, EER threshold, ROC-AUC, and TAR at each target FAR."""
    scores_array, labels_array = _validate(scores, labels)
    eer_value, eer_threshold = eer(scores_array, labels_array)
    result: dict[str, float] = {
        "eer": eer_value,
        "eer_threshold": eer_threshold,
        "roc_auc": roc_auc(scores_array, labels_array),
        "n_pairs": float(scores_array.size),
        "n_genuine": float(labels_array.sum()),
        "n_impostor": float((labels_array == 0).sum()),
    }
    for target in far_targets:
        key = f"tar_at_far_{target:g}"
        result[key] = tar_at_far(scores_array, labels_array, target)
    return result


def bootstrap_ci(
    scores: ArrayLike,
    labels: LabelArray,
    clusters: Sequence[str] | np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    samples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Identity-cluster bootstrap confidence interval for one metric.

    Resampling whole clusters preserves repeated identities instead of treating
    every pair as independent. The caller supplies one cluster key per pair.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    scores_array, labels_array = _validate(scores, labels)
    cluster_array = np.asarray(clusters, dtype=object).reshape(-1)
    if cluster_array.shape[0] != scores_array.shape[0]:
        raise ValueError("clusters must have one entry per pair")

    unique = np.unique(cluster_array)
    indices_by_cluster = {
        cluster: np.flatnonzero(cluster_array == cluster) for cluster in unique
    }
    rng = np.random.default_rng(seed)
    statistics: list[float] = []
    for _ in range(samples):
        chosen = rng.choice(unique, size=unique.size, replace=True)
        indices = np.concatenate([indices_by_cluster[cluster] for cluster in chosen])
        sampled_labels = labels_array[indices]
        if sampled_labels.min() == sampled_labels.max():
            continue
        statistics.append(float(metric(scores_array[indices], sampled_labels)))

    if not statistics:
        raise ValueError("bootstrap produced no valid resamples")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.percentile(statistics, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(lower), float(upper)
