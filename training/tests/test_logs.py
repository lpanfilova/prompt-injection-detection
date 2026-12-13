"""Tests for the PLAN 6.4 log writers in ``training.logs``."""

import csv

import pytest

from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS, append_experiment, write_predictions


def test_predictions_csv_columns_and_threshold(tmp_path):
    """predictions.csv has the contract columns, and prediction follows the threshold."""
    path = write_predictions(
        tmp_path / "predictions.csv", run_id="r", split="val", entry_ids=["a", "b"],
        labels=[0, 1], scores=[0.50000000001, 0.5000000001], threshold=0.5000000001,
        texts=["xx", "yyy"], pair_ids=["p", "p"],
    )
    rows = list(csv.DictReader(path.open()))
    assert tuple(rows[0]) == PREDICTION_COLUMNS
    assert [r["prediction"] for r in rows] == ["0", "1"]
    assert [float(r["score"]) for r in rows] == [0.50000000001, 0.5000000001]
    assert [r["n_chars"] for r in rows] == ["2", "3"]


def test_append_experiment(tmp_path):
    """Rows append under one header; unknown columns are refused."""
    path = tmp_path / "experiments.csv"
    append_experiment(path, {"run_id": "a", "val_pr_auc": 0.9})
    append_experiment(path, {"run_id": "b"})
    rows = list(csv.DictReader(path.open()))
    assert tuple(rows[0]) == EXPERIMENT_COLUMNS and [r["run_id"] for r in rows] == ["a", "b"]
    with pytest.raises(ValueError):
        append_experiment(path, {"bogus": 1})
