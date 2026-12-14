"""Percentile intervals from a shared bootstrap of whole benign/injected pairs."""

from itertools import combinations

import numpy as np

from .metrics import VALIDATION_FPR_POLICY, binary_metrics, pair_positions

CONFIDENCE_LEVEL = 0.95
RESAMPLES = 1000
METRICS = ("accuracy", "precision", "recall", "f1", "false_positive_rate", "false_negative_rate",
           "roc_auc", "pr_auc")


def complete_pairs(frame):
    """Return benign and injected row positions for every pair in fixed ID order."""
    pairs = pair_positions(frame)
    if not len(pairs) or 2 * len(pairs) != len(frame):
        raise ValueError("Paired bootstrap requires exactly one benign and one injected page per pair_id.")
    return pairs


def intervals(samples):
    """Report the central percentile interval and its defined resample count."""
    results = {}
    for metric, values in samples.items():
        valid = values[np.isfinite(values)]
        tail = (1 - CONFIDENCE_LEVEL) * 50
        bounds = np.percentile(valid, [tail, 100 - tail]).tolist() if len(valid) else (None, None)
        results[metric] = {"lower": bounds[0], "upper": bounds[1], "n_resamples": len(valid)}
    return results


def pair_bootstrap(frame, predictions, threshold_policies, *, seed=42, n_resamples=RESAMPLES):
    """Reuse the same sampled pair positions for every model and each metric delta."""
    pairs = complete_pairs(frame)
    if n_resamples < 1:
        raise ValueError("The bootstrap needs at least one resample.")
    draws = np.random.default_rng(seed).integers(len(pairs), size=(n_resamples, len(pairs)))
    # Positional indexing keeps repeated draws of a pair in every sampled dataset.
    sampled_rows = pairs[draws].reshape(n_resamples, -1)
    actual = frame["label"].to_numpy()
    labels = actual[sampled_rows]
    samples = {}
    for name, prediction in predictions.items():
        paired_labels = prediction.labels[pairs]
        correct = np.all(paired_labels == actual[pairs], axis=1)
        scores = prediction.scores
        metrics = {key: np.full(n_resamples, np.nan) for key in (*METRICS, "pair_accuracy", "pair_ranking")}
        metrics["pair_accuracy"] = correct[draws].mean(axis=1)
        if scores is not None:
            pair_scores = scores[pairs]
            valid = np.isfinite(pair_scores).all(axis=1)
            ranked = valid & (pair_scores[:, 1] > pair_scores[:, 0])
            ranked_counts = ranked[draws].sum(axis=1)
            denominators = valid[draws].sum(axis=1)
            np.divide(ranked_counts, denominators, out=metrics["pair_ranking"], where=denominators > 0)
        for index, (y, positions) in enumerate(zip(labels, sampled_rows)):
            values = None if scores is None else scores[positions]
            stats = binary_metrics(y, prediction.labels[positions], values)
            for key in METRICS:
                if stats[key] is not None:
                    metrics[key][index] = stats[key]
        if threshold_policies[name] == VALIDATION_FPR_POLICY:
            metrics["recall_at_1fpr"] = metrics["recall"]
        samples[name] = metrics

    comparisons = []
    for left, right in combinations(samples, 2):
        deltas = {key: samples[right][key] - values for key, values in samples[left].items() if key in samples[right]}
        comparisons.append({"left_model": left, "right_model": right, "right_minus_left": intervals(deltas)})
    return {name: intervals(values) for name, values in samples.items()}, {
        "method": "paired_percentile", "confidence_level": CONFIDENCE_LEVEL,
        "seed": seed, "n_pairs": len(pairs), "n_resamples": n_resamples, "comparisons": comparisons,
    }
