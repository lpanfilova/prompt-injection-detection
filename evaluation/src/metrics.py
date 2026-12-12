"""Binary metrics with explicit handling for undefined denominators."""

import numpy as np
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score

VALIDATION_FPR_POLICY = "lowest score with validation FPR <= 1%"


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


def operating_metrics(frame, prediction, stats, *, threshold_policy=None):
    """Score complete pairs and report the observed operating point without changing its cutoff."""
    actual = frame["label"].to_numpy()
    complete_pairs = 0
    correct_pairs = 0
    scored_pairs = 0
    ranked_pairs = 0
    for positions in frame.groupby("pair_id", sort=False).indices.values():
        if len(positions) != 2 or set(actual[positions]) != {0, 1}:
            continue
        complete_pairs += 1
        correct_pairs += int(np.array_equal(actual[positions], prediction.labels[positions]))
        if prediction.scores is not None and np.isfinite(prediction.scores[positions]).all():
            positive, negative = positions[np.argsort(-actual[positions])]
            scored_pairs += 1
            ranked_pairs += int(prediction.scores[positive] > prediction.scores[negative])
    fpr = stats["false_positive_rate"]
    meets_budget = fpr <= 0.01 if fpr is not None else None
    latency = prediction.page_details.get("latency_ms")
    return {
        "target_fpr": 0.01, "meets_target_fpr": meets_budget,
        "recall_at_1fpr": stats["recall"] if threshold_policy == VALIDATION_FPR_POLICY else None,
        "recall_within_fpr_budget": stats["recall"] if meets_budget else None,
        "n_complete_pairs": complete_pairs, "pair_accuracy": divide(correct_pairs, complete_pairs),
        "n_scored_pairs": scored_pairs, "pair_ranking": divide(ranked_pairs, scored_pairs),
        "p50_latency_ms": float(np.percentile(latency, 50)) if latency is not None and len(latency) else None,
        "p95_latency_ms": float(np.percentile(latency, 95)) if latency is not None and len(latency) else None,
    }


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
