"""Binary metrics with explicit handling for undefined denominators."""

import numpy as np
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score

VALIDATION_FPR_POLICY = "lowest score with validation FPR <= 1%"
TARGET_FPR = 0.01
TARGET_RECALL = 0.90
LENGTH_BINS = ((0, 4096), (4097, 16384), (16385, 65536), (65537, None))


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def score_availability(n, positives, negatives, scores):
    reasons = []
    if not n:
        reasons.append("The subset has no examples.")
    elif not positives or not negatives:
        reasons.append("Ranking metrics require both benign and malicious examples.")
    if scores is None:
        reasons.append("The model has no configured continuous scores.")
        missing = n
    else:
        missing = int((~np.isfinite(scores)).sum())
        if missing:
            reasons.append(f"Continuous scores are missing for {missing} of {n} examples.")
    return {"available": not reasons, "missing_scores": missing, "reasons": reasons}


def binary_metrics(actual, predicted, scores=None):
    """Compute binary rates and ranking metrics on the same rows, with explicit missing values."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if (actual.ndim != 1 or actual.shape != predicted.shape
            or not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all()):
        raise ValueError("Labels and predictions must be aligned one-dimensional binary arrays.")
    if scores is not None:
        scores = np.asarray(scores, dtype=float)
        if scores.shape != actual.shape:
            raise ValueError("Scores must have one value per label.")
    tn = fp = fn = tp = 0
    if len(actual):
        tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    n = tn + fp + fn + tp
    positives = tp + fn
    negatives = tn + fp
    availability = score_availability(n, positives, negatives, scores)
    ap = float(average_precision_score(actual, scores)) if availability["available"] else None
    return {
        "n_samples": n, "positives": positives, "negatives": negatives,
        "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
        "accuracy": divide(tp + tn, n),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, positives),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(actual, scores)) if availability["available"] else None,
        "average_precision": ap,
        "pr_auc": ap,  # Person 2's training.metrics uses average precision.
        "false_positive_rate": divide(fp, negatives),
        "false_negative_rate": divide(fn, positives),
        "specificity": divide(tn, negatives),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "score_availability": availability,
    }


def pair_positions(frame):
    """Return the row positions of complete pairs in benign, injected order."""
    actual = frame["label"].to_numpy()
    pairs = [positions[np.argsort(actual[positions])]
             for positions in frame.groupby("pair_id", sort=True).indices.values()
             if len(positions) == 2 and set(actual[positions]) == {0, 1}]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def operating_metrics(frame, prediction, stats, *, threshold_policy=None):
    """Score complete pairs and report the observed operating point without changing its cutoff."""
    pairs = pair_positions(frame)
    actual = frame["label"].to_numpy()
    correct_pairs = int(np.all(actual[pairs] == np.asarray(prediction.labels)[pairs], axis=1).sum())
    scored_pairs = ranked_pairs = 0
    if prediction.scores is not None:
        scores = np.asarray(prediction.scores)[pairs]
        complete_scores = scores[np.isfinite(scores).all(axis=1)]
        scored_pairs = len(complete_scores)
        ranked_pairs = int((complete_scores[:, 1] > complete_scores[:, 0]).sum())
    fpr, recall = stats["false_positive_rate"], stats["recall"]
    meets_budget = fpr <= TARGET_FPR if fpr is not None else None
    uses_policy = threshold_policy == VALIDATION_FPR_POLICY
    target_met = None
    if uses_policy and meets_budget is not None and recall is not None:
        target_met = meets_budget and recall >= TARGET_RECALL
    latency = measured_latency(prediction.page_details)
    return {
        "target_fpr": TARGET_FPR, "target_recall": TARGET_RECALL, "meets_target_fpr": meets_budget,
        "recall_at_1fpr": recall if uses_policy else None,
        "recall_within_fpr_budget": recall if meets_budget else None,
        "meets_team_target": target_met,
        "n_complete_pairs": len(pairs), "pair_accuracy": divide(correct_pairs, len(pairs)),
        "n_scored_pairs": scored_pairs, "pair_ranking": divide(ranked_pairs, scored_pairs),
        **latency_percentiles(latency[np.isfinite(latency)]),
    }


def measured_latency(details):
    """Use only finite, nonnegative per-page timings."""
    values = np.asarray(details.get("latency_ms", []), dtype=float)
    return np.where(np.isfinite(values) & (values >= 0), values, np.nan)


def latency_percentiles(timings):
    """Summarize the timing sample with its actual denominator."""
    p50, p95 = np.percentile(timings, [50, 95]).tolist() if len(timings) else (None, None)
    return {"n_timed_pages": len(timings), "p50_latency_ms": p50, "p95_latency_ms": p95}


def latency_by_length(prediction):
    """Report timing coverage and percentiles in fixed raw-character bins."""
    chars = np.asarray(prediction.page_details.get("n_chars", []), dtype=float)
    latency = measured_latency(prediction.page_details)
    if not len(chars):
        return []
    if not len(latency):
        latency = np.full(len(chars), np.nan)
    rows = []
    for minimum, maximum in LENGTH_BINS:
        subset = (chars >= minimum) & (chars <= (maximum if maximum is not None else np.inf)) & np.isfinite(chars)
        rows.append({
            "min_chars": minimum, "max_chars": maximum, "n_pages": int(subset.sum()),
            **latency_percentiles(latency[subset & np.isfinite(latency)]),
        })
    return rows


def performance_by_length(actual, prediction):
    """Measure recall and false-positive rate in the same character bins as latency."""
    chars = np.asarray(prediction.page_details.get("n_chars", []), dtype=float)
    if not len(chars):
        return []
    results = []
    for minimum, maximum in LENGTH_BINS:
        selected = np.isfinite(chars) & (chars >= minimum) & (chars <= (np.inf if maximum is None else maximum))
        stats = binary_metrics(actual[selected], prediction.labels[selected])
        results.append({"min_chars": minimum, "max_chars": maximum, **{
            name: stats[name] for name in ("n_samples", "positives", "negatives", "recall", "false_positive_rate")
        }})
    return results


def report_by_label(actual, predicted):
    report = classification_report(
        actual, predicted, labels=[0, 1], target_names=["benign", "malicious"],
        zero_division=np.nan, output_dict=True,
    )
    return {
        row: {
            field: int(value) if field == "support" else float(value) if np.isfinite(value) else None
            for field, value in metrics.items()
        } if isinstance(metrics, dict) else float(metrics)
        for row, metrics in report.items()
    }
