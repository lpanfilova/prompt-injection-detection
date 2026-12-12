"""Threshold policy and validation metrics shared by every model (PLAN section 6.5).

The main metric is recall at a 1% false-positive rate. The threshold is the
lowest score at which the validation false-positive rate is at most 1%, and a
page is predicted as an injection when ``score >= threshold``.

Everything here works on plain NumPy arrays, so the classical models, the Qwen
head and the evaluation code (Person 3) can all reuse it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

THRESHOLD_POLICY = "lowest score with validation FPR <= 1%"
"""Text stored in ``model_card.json`` as ``threshold_policy``."""

TARGET_FPR = 0.01
"""The false-positive rate the threshold is fixed at."""


def threshold_at_fpr(labels, scores, max_fpr: float = TARGET_FPR) -> float:
    """Return the lowest observed score whose false-positive rate is at most ``max_fpr``.

    A page counts as positive when ``score >= threshold``. Candidate thresholds
    are the observed scores (benign and injected pages alike), so the result is
    the most permissive threshold that keeps the validation false-positive rate
    within the limit. If even the highest observed score lets too many benign
    pages through (because benign pages share the top score), the threshold is
    set just above that score.

    Args:
        labels: 0/1 ground truth (1 = injection).
        scores: model scores, higher meaning more likely an injection.
        max_fpr: the largest allowed false-positive rate, 0.01 by default.

    Returns:
        The threshold as a Python float.

    Raises:
        ValueError: if there are no benign pages or the inputs differ in length.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same length")
    negatives = np.sort(scores[labels == 0])
    if negatives.size == 0:
        raise ValueError("Need at least one benign page to fix the threshold")
    candidates = np.unique(scores)
    # Number of benign pages with score >= each candidate.
    false_positives = negatives.size - np.searchsorted(negatives, candidates, "left")
    allowed = false_positives / negatives.size <= max_fpr + 1e-12
    if allowed.any():
        return float(candidates[np.argmax(allowed)])
    return float(np.nextafter(candidates[-1], np.inf))


def _pair_metrics(labels, predictions, scores, pair_ids) -> dict[str, float | None]:
    """Compute pair accuracy and pair ranking over complete benign/injected pairs.

    Args:
        labels: 0/1 ground truth.
        predictions: 0/1 predictions at the fixed threshold.
        scores: model scores.
        pair_ids: the pair each page belongs to.

    Returns:
        ``pair_accuracy`` (both pages right), ``pair_ranking`` (the injected
        page scores strictly higher than its benign twin) and ``n_pairs``. The
        rates are ``None`` when there are no complete pairs.
    """
    groups: dict[str, dict[int, tuple[int, float]]] = {}
    for label, prediction, score, pair in zip(labels, predictions, scores, pair_ids):
        if pair is None or (isinstance(pair, float) and np.isnan(pair)):
            continue
        groups.setdefault(str(pair), {})[int(label)] = (int(prediction), float(score))
    complete = [group for group in groups.values() if set(group) == {0, 1}]
    if not complete:
        return {"pair_accuracy": None, "pair_ranking": None, "n_pairs": 0}
    correct = [g[0][0] == 0 and g[1][0] == 1 for g in complete]
    ranked = [g[1][1] > g[0][1] for g in complete]
    return {
        "pair_accuracy": float(np.mean(correct)),
        "pair_ranking": float(np.mean(ranked)),
        "n_pairs": len(complete),
    }


def compute_metrics(
    labels,
    scores,
    threshold: float,
    pair_ids: Sequence | None = None,
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, float | int | None]:
    """Compute every metric in PLAN section 6.5 at a fixed threshold.

    Args:
        labels: 0/1 ground truth (1 = injection).
        scores: model scores from 0 to 1.
        threshold: the decision threshold (``score >= threshold`` means injection).
            On validation this comes from :func:`threshold_at_fpr`; on test it
            must be the threshold stored in the model card.
        pair_ids: optional pair id per page, for pair accuracy and pair ranking.
        latencies_ms: optional per-page latency, for the median and 95th percentile.

    Returns:
        A flat dict with ``n``, ``n_pos``, ``n_neg``, ``threshold``,
        ``accuracy``, ``precision``, ``recall``, ``f1``, ``fpr``, ``tp``,
        ``fp``, ``tn``, ``fn``, ``roc_auc``, ``pr_auc``, ``recall_at_1fpr``
        and, when given the inputs, the pair and latency metrics. On
        validation, ``recall_at_1fpr`` equals ``recall`` because the threshold
        was fixed there; on other splits it is the recall at the validation
        threshold, and ``fpr`` shows how well the 1% limit carried over.
    """
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    n_pos, n_neg = tp + fn, tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_pos if n_pos else 0.0
    both_classes = n_pos > 0 and n_neg > 0
    result: dict[str, float | int | None] = {
        "n": int(labels.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "threshold": float(threshold),
        "accuracy": (tp + tn) / labels.size if labels.size else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / n_neg if n_neg else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "pr_auc": float(average_precision_score(labels, scores)) if both_classes else None,
        "recall_at_1fpr": recall,
    }
    if pair_ids is not None:
        result.update(_pair_metrics(labels, predictions, scores, pair_ids))
    if latencies_ms is not None and len(latencies_ms):
        result["p50_ms"] = float(np.percentile(latencies_ms, 50))
        result["p95_ms"] = float(np.percentile(latencies_ms, 95))
    return result
