"""Check line-detector training, scoring and artifact output on synthetic pages."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy.special import expit

from training.data_sources import REPO_ROOT, load_splits, sample_pairs
from training.detector import load_detector
from training.line_model import LineMaxClassifier, pair_diff_lines, split_lines, train_line_model
from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS
from training.metrics import threshold_at_fpr

TRAIN_OPTIONS = {
    "holdout_pairs": 3, "random_neg_pages": 4, "rounds": 2,
    "mine_pages": 4, "mine_top": 8, "mine_min": -10, "n_jobs": 1,
}


@pytest.fixture(scope="module")
def splits():
    """Read the shared synthetic Markdown fixture."""
    return load_splits("fixture", markdown_only=True)


@pytest.fixture(scope="module")
def line_detector(splits):
    """Fit a small line detector with two rounds of mining."""
    return train_line_model(splits.train, **TRAIN_OPTIONS)


def test_split_and_pair_diff():
    """Strip, filter and clip lines before matching the benign twin."""
    shared = "this line is shared on both pages"
    added = "this line appears only on the injected page"
    long = "x" * 1505
    benign = f" {shared}\n{long}"
    injected = f"short\n{shared}  \n{added}\n\n{long} extra\n{added}"
    assert split_lines(f"  short  \n {'x' * 14} \n {'x' * 15} \n{long}") == [
        "x" * 15, "x" * 1500,
    ]
    assert pair_diff_lines(benign, injected) == [added, added]


def test_fit_and_score_shapes(splits, line_detector):
    """Fit labeled lines and return valid scores for pages including empty inputs."""
    pair_id = splits.train["pair_id"].iloc[0]
    pair = splits.train[splits.train["pair_id"] == pair_id]
    injected = pair.loc[pair["label"] == 1, "markdown"].iloc[0]
    paired_benign = pair.loc[pair["label"] == 0, "markdown"].iloc[0]
    positives = pair_diff_lines(paired_benign, injected)
    negatives = split_lines(paired_benign)
    estimator = LineMaxClassifier(n_jobs=1).fit(
        positives + negatives, [1] * len(positives) + [0] * len(negatives),
    )
    np.testing.assert_array_equal(estimator.classes_, [0, 1])
    assert estimator.line_scores(positives).shape == (len(positives),)

    pages = [*splits.val["markdown"], "short"]
    margins = line_detector.decision_function(pages)
    probabilities = line_detector.predict_proba(pages)
    assert margins.shape == (len(pages),)
    assert margins[-1] == -50
    assert probabilities.shape == (len(pages), 2)
    np.testing.assert_allclose(probabilities[:, 1], expit(margins))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert line_detector.predict_proba([]).shape == (0, 2)


def test_validation_threshold(splits, line_detector):
    """Apply the shared threshold to the model's validation probabilities."""
    labels = splits.val["label"].to_numpy()
    scores = line_detector.predict_proba(splits.val["markdown"])[:, 1]
    threshold = threshold_at_fpr(labels, scores)
    assert np.mean(scores[labels == 0] >= threshold) <= 0.01


def test_training_is_deterministic(splits, line_detector):
    """Repeating the full recipe, including mining, reproduces page scores."""
    repeated = train_line_model(splits.train, **TRAIN_OPTIONS)
    np.testing.assert_array_equal(
        line_detector.decision_function(splits.val["markdown"]),
        repeated.decision_function(splits.val["markdown"]),
    )


def test_top_lines(splits, line_detector):
    """Return the highest raw margins, with line text and the page maximum."""
    page = "\n".join(splits.val["markdown"].iloc[:3])
    lines = split_lines(page)
    scores = line_detector.line_scores(lines)
    order = np.argsort(-scores, kind="stable")[:3]
    assert line_detector.top_lines(page) == [(lines[index], scores[index]) for index in order]
    assert line_detector.top_lines(page)[0][1] == line_detector.decision_function([page])[0]
    assert line_detector.top_lines(page, k=0) == []
    assert line_detector.top_lines("short") == []


def test_cli_artifacts_and_detector_round_trip(tmp_path, splits):
    """Run the CLI on a capped fixture and load its persisted sklearn detector."""
    source = tmp_path / "source"
    source.mkdir()
    splits.train.to_parquet(source / "train.parquet", row_group_size=5)
    splits.val.to_parquet(source / "val.parquet")
    (source / "train_augmented.parquet").write_text("unused")
    (source / "test.parquet").write_text("unused")
    out = tmp_path / "model"
    results = tmp_path / "results"
    experiments = tmp_path / "experiments.csv"
    shortlist = tmp_path / "shortlist.parquet"
    subprocess.run([
        sys.executable, "-m", "training.line_model", "--data", str(source), "--max-pairs", "12",
        "--holdout-pairs", "3", "--rounds", "0", "--n-jobs", "1", "--out", str(out),
        "--experiments", str(experiments), "--results", str(results),
        "--shortlist-out", str(shortlist), "--shortlist-k", "2",
    ], cwd=REPO_ROOT, check=True, capture_output=True, text=True, timeout=60)

    detector = load_detector(out)
    assert isinstance(detector.pipeline, LineMaxClassifier)
    assert detector.card["family"] == "sklearn"
    assert detector.card["params"]["seed"] == 42
    assert detector.card["train_manifest_sha"]
    assert detector.card["val_metrics"]["fpr"] <= 0.01

    predictions = pd.read_csv(results / "predictions.csv")
    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert set(predictions["split"]) == {"val"}
    texts = splits.val["markdown"]
    np.testing.assert_allclose(detector.score(texts), predictions["score"], rtol=1e-14, atol=0)
    np.testing.assert_array_equal(detector.predict(texts), predictions["prediction"])

    rows = pd.read_csv(experiments)
    assert tuple(rows.columns) == EXPERIMENT_COLUMNS
    assert len(rows) == 1
    row = rows.iloc[0]
    assert (row["family"], row["model"], row["features"], row["view"]) == (
        "line", "line-logreg", "word+char-lines", "markdown",
    )
    assert row["n_train"] == 18
    assert row["git_sha"] == detector.card["git_sha"]

    candidates = pd.read_parquet(shortlist)
    assert list(candidates.columns) == [
        "split", "entry_id", "pair_id", "label", "rank", "line", "s1", "line_label",
    ]
    assert set(candidates["split"]) == {"B", "val"}
    assert candidates["rank"].between(0, 1).all()
    assert (candidates.loc[candidates["label"] == 0, "line_label"] == 0).all()
    pairs = np.array(sorted(sample_pairs(splits.train, 12)["pair_id"].unique()))
    np.random.default_rng(42).shuffle(pairs)
    assert set(candidates.loc[candidates["split"] == "B", "pair_id"]) == set(pairs[:3])
    assert pq.read_metadata(shortlist).metadata[b"git_sha"].decode() == row["git_sha"]
