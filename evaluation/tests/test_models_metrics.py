import json
import sys
from types import ModuleType

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn.base
from sklearn.dummy import DummyClassifier

from evaluation.src.metrics import binary_metrics, report_by_label
from evaluation.src.model_loader import (
    extract_scores, load_model, parse_spec, predict_in_batches, read_detector_spec, read_manifest,
)


class ScoredModel:
    classes_ = np.array([1, 0])

    def predict(self, batch):
        return np.array([int("marker" in value) for value in batch])

    def predict_proba(self, batch):
        probabilities = np.array([0.8 if "marker" in value else 0.2 for value in batch])
        return np.column_stack((probabilities, 1 - probabilities))

    def decision_function(self, batch):
        return np.array([-2.0 if "marker" in value else 2.0 for value in batch])


class MissingScores(ScoredModel):
    def predict_proba(self, batch):
        return np.column_stack((np.array([np.nan] * len(batch)), np.zeros(len(batch))))


@pytest.fixture
def model_config():
    return {
        "model_name": "Scored demo", "model_path": "model.joblib", "input_column": "markdown",
        "feature_type": "word_tfidf", "augmentation": "original", "score_method": "predict_proba",
    }


@pytest.mark.parametrize(
    ("column", "method", "threshold", "expected_labels", "expected_scores"),
    [
        ("markdown", "predict_proba", None, [1, 0, 1], [0.8, 0.2, 0.8]),
        ("html", "predict_proba", 0.75, [0, 1, 0], [0.2, 0.8, 0.2]),
        ("markdown", "predict_proba", 0.85, [0, 0, 0], [0.8, 0.2, 0.8]),
        ("html", "decision_function", 0.0, [0, 1, 0], [-2.0, 2.0, -2.0]),
        ("html", "none", None, [0, 1, 0], None),
    ],
)
def test_manifest_joblib_batching_text_routing_and_scores(
    tmp_path, model_config, column, method, threshold, expected_labels, expected_scores,
):
    joblib.dump(ScoredModel(), tmp_path / "model.joblib")
    path = tmp_path / "manifest.json"
    config = dict(model_config, input_column=column, score_method=method, threshold=threshold)
    path.write_text(json.dumps({"schema_version": 1, "models": [config]}), encoding="utf-8")
    spec, = read_manifest(path)
    data = pd.DataFrame({"markdown": ["marker", "plain", "marker"], "html": ["plain", "marker", "plain"]})
    output = predict_in_batches(load_model(spec), spec, data, batch_size=2)
    assert output.labels.tolist() == expected_labels
    assert output.inference_time_seconds >= 0
    if expected_scores is None:
        assert output.scores is None
    else:
        np.testing.assert_allclose(output.scores, expected_scores)


def test_two_column_decision_scores_and_shape_validation():
    values = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(extract_scores(values, "decision_function", 0, 2), [1, 2])
    np.testing.assert_array_equal(extract_scores(values, "decision_function", 1, 2), [3, 4])
    with pytest.raises(ValueError, match="returned shape"):
        extract_scores([0.8, 0.2], "predict_proba", 0, 2)


def test_frozen_cutoff_cannot_be_silently_ignored_or_overwritten(tmp_path, model_config):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"models": [dict(model_config, classification_threshold=0.8)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown model fields classification_threshold"):
        read_manifest(path)
    encoded = json.dumps(model_config)
    path.write_text('{"models": [' + encoded[:-1] + ', "threshold": 0.8, "threshold": 0.5}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key 'threshold'"):
        read_manifest(path)


@pytest.mark.parametrize("values", [[[0.9, 0.9]], [[0.95, -0.05]]])
def test_rejects_invalid_probability_distributions(values):
    with pytest.raises(ValueError, match="sum to 1"):
        extract_scores(values, "predict_proba", 0, 1)


def test_incomplete_probability_rows_do_not_produce_confidence_scores():
    values = [[0.95, np.nan], [0.2, 0.8]]
    np.testing.assert_allclose(extract_scores(values, "predict_proba", 0, 2), [np.nan, 0.2])


def test_boolean_estimator_outputs_still_map_to_binary_labels(tmp_path, model_config):
    class BooleanModel(ScoredModel):
        classes_ = np.array([True, False])

        def predict(self, batch):
            return super().predict(batch).astype(bool)

    spec = parse_spec(model_config, tmp_path)
    data = pd.DataFrame({"markdown": ["marker", "plain"]})
    output = predict_in_batches(BooleanModel(), spec, data, 1)
    assert output.labels.tolist() == [1, 0]
    np.testing.assert_allclose(output.scores, [0.8, 0.2])


def test_model_loading_fails_on_sklearn_version_mismatch(tmp_path, model_config, monkeypatch):
    spec = parse_spec(dict(model_config, score_method="none"), tmp_path)
    model = DummyClassifier().fit([[0], [1]], [0, 1])
    with monkeypatch.context() as patch:
        patch.setattr(sklearn.base, "__version__", "0.0.1")
        joblib.dump(model, spec.model_path)
    with pytest.raises(ValueError, match="requires the scikit-learn version used by Person 2"):
        load_model(spec)


def test_model_loading_rejects_unavailable_untrusted_or_incompatible_inputs(tmp_path, model_config):
    with pytest.raises(ValueError, match="trusted local"):
        parse_spec(dict(model_config, model_path="https://example.test/model.joblib"), tmp_path)
    spec = parse_spec(model_config, tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        load_model(spec)
    joblib.dump(object(), spec.model_path)
    with pytest.raises(ValueError, match=r"must implement predict\(\)"):
        load_model(spec)
    model = ScoredModel()
    model.classes_ = [0, 2]
    joblib.dump(model, spec.model_path)
    with pytest.raises(ValueError, match="binary classes_"):
        load_model(spec)


def test_missing_scores_preserve_prediction_based_metrics_but_cannot_drive_threshold(tmp_path, model_config):
    frame = pd.DataFrame({"markdown": ["plain", "marker"]})
    spec = parse_spec(model_config, tmp_path)
    prediction = predict_in_batches(MissingScores(), spec, frame, 2)
    stats = binary_metrics([0, 1], prediction.labels, prediction.scores)
    assert stats["accuracy"] == 1.0
    assert stats["score_availability"]["missing_scores"] == 2
    assert stats["roc_auc"] is None and stats["average_precision"] is None
    threshold = parse_spec(dict(model_config, threshold=0.8), tmp_path)
    with pytest.raises(ValueError, match="requires finite scores"):
        predict_in_batches(MissingScores(), threshold, frame, 2)


def test_known_metrics():
    actual = [0, 0, 0, 1, 1]
    predicted = [0, 0, 1, 0, 1]
    metrics = binary_metrics(actual, predicted, [0.1, 0.2, 0.8, 0.4, 0.9])
    expected = {
        "n_samples": 5, "positives": 2, "negatives": 3, "accuracy": 0.6,
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "roc_auc": 5 / 6,
        "average_precision": 5 / 6, "false_positive_rate": 1 / 3, "false_negative_rate": 0.5,
        "specificity": 2 / 3, "true_positives": 1, "true_negatives": 2,
        "false_positives": 1, "false_negatives": 1,
    }
    assert {field: metrics[field] for field in expected} == pytest.approx(expected)
    assert metrics["confusion_matrix"] == [[2, 1], [1, 1]]
    assert report_by_label(actual, predicted)["malicious"]["support"] == 2


def test_single_class_empty_and_predict_only_metrics():
    metrics = binary_metrics([1, 1], [1, 0], [0.9, 0.1])
    assert metrics["confusion_matrix"] == [[0, 0], [1, 1]]
    assert metrics["false_positive_rate"] is None and metrics["specificity"] is None
    assert metrics["recall"] == 0.5 and metrics["false_negative_rate"] == 0.5
    assert metrics["roc_auc"] is None and metrics["average_precision"] is None
    empty = binary_metrics([], [])
    assert empty["accuracy"] is None and empty["f1"] is None
    correct_benign = binary_metrics([0, 0], [0, 0])
    assert correct_benign["precision"] is None and correct_benign["recall"] is None
    baseline = binary_metrics([0, 1], [0, 1])
    assert baseline["accuracy"] == 1 and baseline["roc_auc"] is None
    assert "no configured continuous" in baseline["score_availability"]["reasons"][0]


def test_documented_detector_loader_uses_card_view_and_score_units(tmp_path, monkeypatch):
    class Detector:
        threshold = 0.75

        def score(self, texts):
            return np.array([0.8 if text.startswith("<") else 0.2 for text in texts])

        def predict(self, texts):
            return self.score(texts) >= self.threshold

    module = ModuleType("training.detector")
    expected = Detector()
    module.load_detector = lambda path: expected
    monkeypatch.setitem(sys.modules, "training.detector", module)
    card = {"name": "Fixture detector", "version": "v1", "view": "html", "family": "fixture",
            "threshold": expected.threshold, "params": {}}
    expected.card = card
    (tmp_path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    spec = read_detector_spec(tmp_path)
    frame = pd.DataFrame({"markdown": ["different", "<different>"], "html": ["<fixture>", "plain"]})
    prediction = predict_in_batches(load_model(spec), spec, frame, 1)
    assert spec.augmentation == "unknown"
    np.testing.assert_allclose(prediction.scores, [0.8, 0.2])
    np.testing.assert_array_equal(prediction.labels, [1, 0])
