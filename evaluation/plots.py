"""Plot aligned PLAN §6.4 prediction DataFrames without running inference."""

from pathlib import Path

import numpy as np
import pandas as pd

from .src.artifacts import write_json
from .src.data_loader import require_columns
from .src.metrics import binary_metrics
from .src.model_loader import Prediction, artifact_id_for
from .src.pilot import read_pilot_results
from .src.visualizations import (
    Charts, SCOPE_LABELS, plot_calibration_curves, plot_comparison, plot_confusion, plot_curves, plot_latency_by_length,
    plot_score_views,
)

ARTIFACTS = (
    "roc_curves.png", "precision_recall_curves.png", "confusion_matrices", "threshold_operating_points.png",
    "score_histograms.png", "calibration_curves.png", "latency_by_page_length.png", "model_comparison.png",
)


def adapt_pilot_predictions(directory):
    """Read the pilot CSVs and config, and return PLAN-format rows plus model metadata."""
    pilot = read_pilot_results(Path(directory))
    frames, model_info = [], {}
    for spec in pilot.specs:
        prediction = pilot.predictions[spec.model_name]
        frames.append(pilot.frame[["entry_id", "pair_id", "label"]].assign(
            run_id=spec.model_name, split="pilot", score=prediction.scores, prediction=prediction.labels,
            **prediction.page_details,
        ))
        model_info[spec.model_name] = spec.as_dict()
    return pd.concat(frames, ignore_index=True), model_info


def _numeric(column):
    """Keep absent observations as NaN and reject malformed or infinite numbers."""
    present = column.notna() & column.ne("")
    values = pd.to_numeric(column.where(present), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values[present.to_numpy()]).all():
        raise ValueError(f"{column.name} must contain finite numbers or blanks.")
    return values


def _constant(group, column):
    """Read optional metadata that must be constant across the model's rows."""
    if column not in group:
        return None
    values = group[column].dropna().unique()
    if len(values) > 1:
        raise ValueError(f"{column} must be constant within each run.")
    return values[0] if len(values) else None


def _prepare(frame, model_info):
    """Validate and align each model by entry ID before computing comparison metrics."""
    require_columns(frame, ("run_id", "entry_id", "split", "label", "prediction", "score"), "chart predictions")
    frame = frame.copy()
    if frame.empty or frame[["run_id", "entry_id", "split"]].isna().any().any():
        raise ValueError("Charts require nonempty predictions with run IDs, entry IDs and a split.")
    for column in ("run_id", "entry_id", "split"):
        frame[column] = frame[column].astype(str).str.strip()
    if (frame[["run_id", "entry_id", "split"]].eq("").any().any()
            or frame.duplicated(["run_id", "entry_id"]).any() or frame["split"].nunique() != 1):
        raise ValueError("Charts require a single split and unique nonblank entry IDs per run.")
    for column in ("label", "prediction"):
        values = _numeric(frame[column])
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f"{column} must be binary.")
        frame[column] = values.astype("int8")

    results, predictions = [], {}
    index = actual = None
    for name, group in frame.groupby("run_id", sort=False):
        group = group.set_index("entry_id")
        if index is None:
            index, actual = group.index, group["label"].to_numpy()
        if len(group) != len(index) or not index.isin(group.index).all():
            raise ValueError(f"Run {name!r} scored a different set of entry IDs.")
        group = group.loc[index]
        if not np.array_equal(group["label"], actual):
            raise ValueError(f"Run {name!r} has inconsistent labels for the same entry IDs.")
        info = model_info.get(name, {})
        scores = _numeric(group["score"])
        if not np.isfinite(scores).any():
            scores = None
        cutoff = info.get("threshold", _constant(group, "threshold"))
        if cutoff is not None:
            cutoff = float(cutoff)
            if not np.isfinite(cutoff):
                raise ValueError(f"Run {name!r} has a non-finite threshold.")
        predicted = group["prediction"].to_numpy()
        if cutoff is not None and scores is not None:
            # Older trainer CSVs printed rounded scores after assigning the binary decisions.
            differs = np.isfinite(scores) & (predicted != (scores >= cutoff))
            if not np.isclose(scores[differs], cutoff, rtol=6e-8, atol=0).all():
                raise ValueError(f"Run {name!r} decisions disagree with the frozen threshold.")
        details = {key: _numeric(group[key]) for key in ("n_chars", "latency_ms") if key in group}
        predictions[name] = Prediction(predicted, scores, None, details)
        results.append({
            "model_name": name, "artifact_id": artifact_id_for(name), "threshold": cutoff,
            "model_family": info.get("model_family", _constant(group, "model_family")),
            "score_type": info.get("score_type", _constant(group, "score_type")),
            **binary_metrics(actual, predicted, scores),
        })
    return results, actual, predictions


def _render(frame, output, model_info, scope, selected):
    """Render the requested figures using the same functions as the evaluation CLI."""
    results, actual, predictions = _prepare(frame, model_info or {})
    split = str(frame["split"].iloc[0]).strip()
    source = _constant(frame, "data_source")
    final_status = _constant(frame, "is_final_test")
    if scope is None:
        provenance = _constant(frame, "dataset_scope")
        if provenance == "full":
            provenance = "full-validation" if split == "val" else "test"
        scope = provenance or ("fixture" if source == "synthetic" else {"val": "validation"}.get(split, split))
        if isinstance(final_status, (bool, np.bool_)) and final_status:
            scope = "final-test"
    if scope not in SCOPE_LABELS:
        raise ValueError(f"Unknown chart scope {scope!r}. Choose from {', '.join(SCOPE_LABELS)}.")
    if (source == "synthetic" and scope not in ("fixture", "demo")) or (
        scope == "final-test" and (split != "test" or final_status is not None and not final_status)
    ):
        raise ValueError("Chart scope disagrees with prediction provenance.")
    charts = Charts(Path(output), False, False, predictions,
                    families={row["model_name"]: row["model_family"] for row in results}, scope_label=SCOPE_LABELS[scope])
    for name in selected:
        if name in ARTIFACTS[:2]:
            plot_curves(charts, results, actual, predictions, only=name)
        elif name == "confusion_matrices":
            plot_confusion(charts, results)
        elif name in ARTIFACTS[3:5]:
            plot_score_views(charts, results, actual, predictions, only=name)
        elif name == "calibration_curves.png":
            plot_calibration_curves(charts, results, actual, predictions)
        elif name == "latency_by_page_length.png":
            plot_latency_by_length(charts, predictions)
        elif name == "model_comparison.png":
            plot_comparison(charts, results)
    return charts.status


def generate_plots(predictions, output, *, model_info=None, scope=None):
    """Render all eight chart types and a status JSON under ``output/charts``."""
    status = _render(predictions, output, model_info, scope, ARTIFACTS)
    root = Path(output) / "charts"
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "chart_status.json", {"charts": status})
    return status


def plot_roc_curves(predictions, output, *, model_info=None, scope=None):
    """Draw ROC curves for runs with scores and both labels."""
    return _render(predictions, output, model_info, scope, ("roc_curves.png",))


def plot_precision_recall_curves(predictions, output, *, model_info=None, scope=None):
    """Draw precision–recall curves and display average precision."""
    return _render(predictions, output, model_info, scope, ("precision_recall_curves.png",))


def plot_confusion_matrices(predictions, output, *, model_info=None, scope=None):
    """Draw one confusion matrix per run using the recorded class decisions."""
    return _render(predictions, output, model_info, scope, ("confusion_matrices",))


def plot_threshold_metrics(predictions, output, *, model_info=None, scope=None):
    """Draw recall, precision and FPR across score cutoffs and mark the supplied cutoff."""
    return _render(predictions, output, model_info, scope, ("threshold_operating_points.png",))


def plot_score_histograms(predictions, output, *, model_info=None, scope=None):
    """Show score distributions for benign and malicious pages."""
    return _render(predictions, output, model_info, scope, ("score_histograms.png",))


def plot_calibration(predictions, output, *, model_info=None, scope=None):
    """Draw reliability curves for runs explicitly marked ``score_type='probability'``."""
    return _render(predictions, output, model_info, scope, ("calibration_curves.png",))


def plot_latency_vs_length(predictions, output, *, model_info=None, scope=None):
    """Draw page latency against the recorded character length where both exist."""
    return _render(predictions, output, model_info, scope, ("latency_by_page_length.png",))


def plot_model_comparison(predictions, output, *, model_info=None, scope=None):
    """Compare accuracy, precision, recall and F1 from the recorded predictions."""
    return _render(predictions, output, model_info, scope, ("model_comparison.png",))
