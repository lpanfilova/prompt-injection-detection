"""Tests for the threshold policy and metrics in ``training.metrics``."""

import numpy as np
import pytest

from training.metrics import compute_metrics, threshold_at_fpr


def test_threshold_keeps_fpr_at_most_one_percent():
    """The threshold lets at most 1% of benign pages through and is the lowest such score."""
    rng = np.random.default_rng(42)
    labels = np.r_[np.zeros(500, int), np.ones(500, int)]
    scores = np.r_[rng.uniform(0, 0.8, 500), rng.uniform(0.3, 1.0, 500)]
    threshold = threshold_at_fpr(labels, scores)
    fpr = np.mean(scores[labels == 0] >= threshold)
    assert fpr <= 0.01
    lower = scores[scores < threshold]
    if lower.size:  # the next lower observed score would exceed 1% FPR
        assert np.mean(scores[labels == 0] >= lower.max()) > 0.01


def test_threshold_above_ties_when_benign_holds_top_score():
    """If benign pages share the highest score, the threshold goes just above it."""
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.9, 0.9, 0.1])
    threshold = threshold_at_fpr(labels, scores)
    assert threshold > 0.9
    assert compute_metrics(labels, scores, threshold)["fp"] == 0


def test_threshold_needs_benign_pages():
    """Without benign pages the false-positive rate is undefined."""
    with pytest.raises(ValueError):
        threshold_at_fpr([1, 1], [0.2, 0.3])


def test_compute_metrics_values_and_pairs():
    """Confusion counts, rates and pair metrics on a hand-checked example."""
    labels = [0, 1, 0, 1]
    scores = [0.1, 0.9, 0.6, 0.5]
    result = compute_metrics(labels, scores, 0.55, pair_ids=["a", "a", "b", "b"], latencies_ms=[1, 2, 3, 4])
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 1)
    assert result["recall"] == 0.5 and result["fpr"] == 0.5
    assert result["pair_accuracy"] == 0.5  # pair a right, pair b wrong
    assert result["pair_ranking"] == 0.5  # in pair b the benign page scores higher
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["p50_ms"] == pytest.approx(2.5)
