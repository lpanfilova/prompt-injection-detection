"""Summarize held-out mistakes using metadata and model scores."""

import numpy as np
import pandas as pd

from .metrics import divide

ERROR_FIELDS = (
    "entry_id", "pair_id", "domain", "attack_type", "actual_label", "predicted_label",
    "prediction_score", "model_name", "error_type",
)
GROUP_ERROR_FIELDS = (
    "model_name", "scope", "group", "n_samples", "positives", "negatives",
    "false_positives", "false_negatives", "error_count", "error_rate", "recall",
    "false_positive_rate", "false_negative_rate",
)
CONFIDENCE_CUTOFF = 0.90


def model_errors(spec, test, prediction):
    wrong = prediction.labels != test["label"].to_numpy()
    rows = test.loc[wrong, ["entry_id", "pair_id", "domain", "attack_type", "label"]].copy()
    rows = rows.rename(columns={"label": "actual_label"})
    rows["predicted_label"] = prediction.labels[wrong]
    rows["prediction_score"] = prediction.scores[wrong] if prediction.scores is not None else np.nan
    rows["model_name"] = spec.model_name
    rows["error_type"] = np.where(rows["actual_label"].eq(1), "false_negative", "false_positive")
    return rows.loc[:, list(ERROR_FIELDS)]


def group_error_summary(domain_rows, attack_rows):
    output = []
    for scope, rows in (("domain", domain_rows), ("attack_type", attack_rows)):
        for row in rows:
            false_positives, false_negatives = row.get("false_positives", 0), row["false_negatives"]
            errors = false_positives + false_negatives
            output.append({
                "scope": scope, **row, "false_positives": false_positives,
                "error_count": errors, "error_rate": divide(errors, row["n_samples"]),
            })
    return pd.DataFrame(output, columns=GROUP_ERROR_FIELDS)


def score_extremes(specs, frame, predictions):
    """Select the ten highest benign and lowest injected scores per model for private review."""
    columns = ["entry_id", "pair_id", "label", "domain", "attack_type", "model_name", "score", "prediction"]
    selected = []
    for spec in specs:
        prediction = predictions[spec.model_name]
        if prediction.scores is None:
            continue
        scores = frame.assign(model_name=spec.model_name, score=prediction.scores, prediction=prediction.labels)
        for label in (0, 1):
            rows = scores[scores["label"].eq(label) & scores["score"].notna()]
            selected.append(rows.sort_values(["score", "entry_id"], ascending=[label == 1, True]).head(10)[columns])
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame(columns=columns)


def analyze_errors(specs, test, predictions, domain_rows, attack_rows, output):
    """Export errors and use declared probability scores for confidence analysis."""
    errors = pd.concat(
        [model_errors(spec, test, predictions[spec.model_name]) for spec in specs],
        ignore_index=True,
    )
    probabilities = {
        spec.model_name for spec in specs if spec.reported_score_type == "probability"
    }
    high_confidence = errors[
        errors["model_name"].isin(probabilities)
        & (
            (errors["predicted_label"].eq(1) & errors["prediction_score"].ge(CONFIDENCE_CUTOFF))
            | (errors["predicted_label"].eq(0) & errors["prediction_score"].le(round(1 - CONFIDENCE_CUTOFF, 2)))
        )
    ]
    times_wrong = errors.groupby("entry_id")["model_name"].transform("nunique")
    repeated = errors[times_wrong.ge(2)].copy()
    repeated["models_misclassifying"] = times_wrong[times_wrong.ge(2)]
    repeated["models_evaluated"] = len(specs)
    summary = group_error_summary(domain_rows, attack_rows)
    tables = {
        "false_positives": errors[errors["error_type"].eq("false_positive")],
        "false_negatives": errors[errors["error_type"].eq("false_negative")],
        "high_confidence_errors": high_confidence,
        "repeated_errors": repeated,
        "error_summary": summary,
        "score_extremes": score_extremes(specs, test, predictions),
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    return tables
