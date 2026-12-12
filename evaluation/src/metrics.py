"""Binary metrics with explicit handling for undefined denominators."""

import numpy as np
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score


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
    return {
        "n_samples": n, "positives": positives, "negatives": negatives,
        "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
        "accuracy": divide(tp + tn, n),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, positives),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(actual, scores)) if availability["available"] else None,
        "average_precision": float(average_precision_score(actual, scores)) if availability["available"] else None,
        "false_positive_rate": divide(fp, negatives),
        "false_negative_rate": divide(fn, positives),
        "specificity": divide(tn, negatives),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "score_availability": availability,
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
