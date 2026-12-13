"""Exercise the public chart API on the shared schema and recorded inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from evaluation import plots
from evaluation.src.visualizations import Charts, threshold_rates

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def predictions():
    """Yield two comparable validation runs with a different row order."""
    frame = pd.DataFrame({
        "run_id": "word", "entry_id": list("abcd"), "split": "val", "label": [0, 1, 0, 1],
        "score": [0.1, 0.8, 0.65, 0.9], "prediction": [0, 1, 1, 1], "threshold": 0.6,
        "n_chars": [100, 4000, 17000, 60000], "latency_ms": [0.0, 0.5, None, 13],
        "score_type": "probability", "model_family": "logreg",
    })
    return pd.concat([frame, frame.iloc[::-1].assign(run_id="char")], ignore_index=True)


@pytest.mark.parametrize("plot,filename,count", [
    (plots.plot_roc_curves, "roc_curves.png", 1),
    (plots.plot_precision_recall_curves, "precision_recall_curves.png", 1),
    (plots.plot_confusion_matrices, "confusion_matrices/", 2),
    (plots.plot_threshold_metrics, "threshold_operating_points.png", 1),
    (plots.plot_score_histograms, "score_histograms.png", 1),
    (plots.plot_calibration, "calibration_curves.png", 1),
    (plots.plot_latency_vs_length, "latency_by_page_length.png", 1),
    (plots.plot_model_comparison, "model_comparison.png", 1),
])
def test_plan_prediction_chart_api(tmp_path, predictions, plot, filename, count):
    """Every required plot exports a readable 150 DPI PNG."""
    statuses = plot(predictions, tmp_path)
    assert len(statuses) == count
    for name, status in statuses.items():
        assert name.startswith(filename) and status["status"] == "written"
        with Image.open(tmp_path / status["path"]) as png:
            assert png.format == "PNG" and png.info["dpi"][0] == pytest.approx(150, abs=0.02)
            png.verify()


def test_recorded_pilot_adapter_preserves_rule_scores_and_missing_pairs(tmp_path):
    """Use actual Person 2 rows without filling blanks or treating rules as probabilities."""
    frame, models = plots.adapt_pilot_predictions(REPO / "training/results/pilot")
    assert frame["split"].eq("pilot").all() and frame["pair_id"].isna().all()
    assert "timestamp" not in frame
    assert models["A_keyword"]["score_type"] == "rule_score"
    assert models["B_qwen_zero_shot"]["model_family"] == models["C_qwen_frozen_head"]["model_family"]
    results = plots.generate_plots(frame, tmp_path, model_info=models)
    assert len(results) == 11 and all(item["status"] == "written" for item in results.values())
    assert "A_keyword" in results["calibration_curves.png"]["reason"]


def test_native_v0_predictions_need_probability_metadata_for_calibration(tmp_path):
    """A native unit-interval score alone is insufficient evidence for calibration."""
    frame = pd.read_csv(REPO / "training/results/v0/predictions.csv")
    missing = plots.plot_calibration(frame, tmp_path, scope="placeholder-validation")
    assert missing["calibration_curves.png"]["status"] == "skipped"
    model_info = {"v0": {"score_type": "probability", "model_family": "logreg"}}
    present = plots.plot_calibration(frame, tmp_path, model_info=model_info, scope="placeholder-validation")
    assert present["calibration_curves.png"]["status"] == "written"


def test_family_styles_and_missing_curves(tmp_path, predictions):
    """Family colors stay consistent and unavailable ranking metrics have explicit status."""
    charts = Charts(tmp_path, False, False, ["A", "B"], families={"A": "logreg", "B": "logreg"})
    assert charts.colors["A"] == charts.colors["B"] and charts.styles["A"] != charts.styles["B"]
    same_label = predictions.loc[predictions["label"].eq(0)]
    result = plots.plot_roc_curves(same_label, tmp_path)
    assert result["roc_curves.png"]["status"] == "skipped"


@pytest.mark.parametrize("cutoff", [0.0, 0.4, 0.6, 1.1])
def test_threshold_rates_include_the_frozen_cutoff_and_its_ties(cutoff):
    """Include the stored cutoff even when the observed scores don't bracket it."""
    labels, scores = np.array([0, 1, 1, 0]), np.array([0.4, 0.4, 0.7, 0.9])
    cutoffs, recall, fpr, precision = threshold_rates(labels, scores, cutoff)
    index, = np.flatnonzero(cutoffs == cutoff)
    flagged = scores >= cutoff
    tp, fp = flagged[labels == 1].sum(), flagged[labels == 0].sum()
    assert recall[index] == tp / 2 and fpr[index] == fp / 2
    if tp + fp:
        assert precision[index] == tp / (tp + fp)
    else:
        assert np.isnan(precision[index])


@pytest.mark.parametrize(("field", "value", "error"), [
    ("entry_id", "unmatched", "different set of entry IDs"),
    ("label", 0, "inconsistent labels"),
    ("score", "inf", "finite numbers"),
    ("prediction", 0, "disagree with the frozen threshold"),
])
def test_invalid_prediction_alignment_and_decisions_fail(tmp_path, predictions, field, value, error):
    """Reject wrong rows, labels, scores, and class decisions before making charts."""
    predictions[field] = predictions[field].astype(object)
    predictions.loc[4, field] = value
    with pytest.raises(ValueError, match=error):
        plots.plot_confusion_matrices(predictions, tmp_path)
