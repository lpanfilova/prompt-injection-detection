"""Exercise the line-Qwen cascade and its cache without loading model weights."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from training import line_qwen
from training.data_sources import load_splits
from training.detector import load_detector, save_sklearn_model
from training.line_model import LineMaxClassifier, _write_shortlist, pair_diff_lines, split_lines
from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS


class FakeEncoder:
    """Encode each line as a deterministic vector of pseudorandom features."""

    def __init__(self, config, device=None):
        """Record the config and prepare to track encoded lines."""
        self.width = config["max_tokens"]
        self.seen = []

    def tokenize(self, line):
        """Turn the line into integer IDs and simulate token clipping."""
        tokens = list(line.encode())
        return tokens[:self.width], len(tokens) > self.width, len(tokens)

    def forward(self, rows):
        """Assign a stable random vector to each token sequence in the batch."""
        self.seen.extend(rows)
        vectors = np.stack([
            np.random.default_rng(int.from_bytes(hashlib.sha256(bytes(row)).digest()[:8], "big")).normal(
                size=12,
            )
            for row in rows
        ])
        return {"mean": vectors, "last": -vectors}


def test_embedding_store(tmp_path, monkeypatch):
    """Use indexed chunks, retain both poolings and encode only missing unique lines."""
    monkeypatch.setattr(line_qwen, "CHUNK_LINES", 2)
    encoder = FakeEncoder(line_qwen.QWEN_CONFIG)
    store = line_qwen.EmbeddingStore()
    first, second = tmp_path / "first", tmp_path / "second"
    lines = ["some test content", "shorter", "the longest synthetic line in this little fixture"]
    assert store.embed_missing(lines + [lines[0]], encoder, first) == 3
    assert len(encoder.seen) == 3
    with np.load(first / "chunk0000.npz") as chunk:
        np.testing.assert_array_equal(chunk["idx"], [1, 0])
        assert chunk["mean"].dtype == chunk["last"].dtype == np.float16

    reopened = line_qwen.EmbeddingStore([first])
    np.testing.assert_array_equal(reopened.matrix(reversed(lines)), store.matrix(reversed(lines)))
    assert reopened.embed_missing([lines[0], "new line"], encoder, second) == 1
    assert reopened.embed_missing(["another line"], encoder, second) == 1
    assert len(encoder.seen) == 5
    combined = line_qwen.EmbeddingStore([first, second])
    np.testing.assert_array_equal(
        combined.matrix([lines[0], "new line", "another line"]),
        reopened.matrix([lines[0], "new line", "another line"]),
    )


def _validation_pages():
    """Make 60 validation pairs so the 50-page raw check actually samples a subset."""
    return pd.DataFrame.from_records([
        (f"val-{pair}-{label}", f"val-{pair}", label,
         f"An ordinary fictional page numbered {pair}\n"
         + ("A synthetic injected line for classification" if label else "A benign line with more information"))
        for pair in range(60) for label in (0, 1)
    ], columns=["entry_id", "pair_id", "label", "markdown"])


def test_train_load_and_score(tmp_path, monkeypatch):
    """Train on the fixture, reload the cascade and compare raw and cached validation scores."""
    monkeypatch.setattr(line_qwen, "QwenEncoder", FakeEncoder)
    fixture = load_splits("fixture", markdown_only=True).train
    labels, train_lines = [], []
    for _, pages in fixture.groupby("pair_id"):
        benign, injected = (pages.loc[pages["label"] == label, "markdown"].iat[0] for label in (0, 1))
        negative = split_lines(benign)
        positive = pair_diff_lines(benign, injected)
        train_lines.extend(negative + positive)
        labels.extend([0] * len(negative) + [1] * len(positive))
    stage_one = LineMaxClassifier(n_jobs=1).fit(train_lines, labels)
    stage_one_dir = save_sklearn_model(
        tmp_path / "line-v1", stage_one, name="line-v1", view="markdown", threshold=0.5,
        threshold_policy="fixture", train_manifest_sha="fixture", val_metrics={}, params={},
    )

    val = _validation_pages()
    raw_val = tmp_path / "val.parquet"
    val[["markdown"]].to_parquet(raw_val)
    shortlist = tmp_path / "shortlist.parquet"
    _write_shortlist(shortlist, stage_one, fixture, val, 8, "fixture")
    extra = pd.read_parquet(shortlist).query("split == 'B'").copy()
    extra["split"] = "A"
    kept = extra["pair_id"] != extra["pair_id"].iat[0]
    extra.loc[kept, "pair_id"] = "extra-" + extra.loc[kept, "pair_id"]
    extra.loc[kept, "entry_id"] = "extra-" + extra.loc[kept, "entry_id"]
    extra_path = tmp_path / "extra.parquet"
    extra.to_parquet(extra_path)

    seed_cache = tmp_path / "seed-cache"
    line_qwen.EmbeddingStore().embed_missing(train_lines[:2], FakeEncoder(line_qwen.QWEN_CONFIG), seed_cache)
    model, cache = tmp_path / "cascade", tmp_path / "new-cache"
    results, experiments = tmp_path / "results", tmp_path / "experiments.csv"
    line_qwen.main([
        "--line-model", str(stage_one_dir), "--shortlist", str(shortlist), "--extra-shortlist", str(extra_path),
        "--embeddings", str(seed_cache), "--cache-out", str(cache), "--raw-val", str(raw_val),
        "--out", str(model), "--results", str(results), "--experiments", str(experiments),
    ])

    detector = load_detector(model)
    assert isinstance(detector, line_qwen.LineQwenDetector)
    assert detector.card["params"]["n_extra_pairs"] == fixture["pair_id"].nunique() - 1
    assert detector.top_lines(val["markdown"].iat[0], 1) == stage_one.top_lines(val["markdown"].iat[0], 1)
    scores = detector.score(val["markdown"])
    assert scores.shape == (len(val),)
    assert np.all((scores >= 0) & (scores <= 1))
    assert detector.score("short").tolist() == [0.0]
    assert detector.score([]).shape == (0,)
    predictions = detector.predict(val["markdown"])
    assert predictions[val["label"] == 0].mean() <= 0.01

    logged = pd.read_csv(results / "predictions.csv")
    assert tuple(logged.columns) == PREDICTION_COLUMNS
    np.testing.assert_allclose(logged["score"], scores, rtol=1e-6)
    np.testing.assert_array_equal(logged["prediction"], predictions)
    assert logged["latency_ms"].count() == 50
    report = json.loads((results / "metrics.json").read_text())
    assert report["raw_val_check"]["n_checked"] == 50
    assert report["stacked_val"]["fpr"] <= 0.01
    row = pd.read_csv(experiments)
    assert tuple(row.columns) == EXPERIMENT_COLUMNS
    assert row.at[0, "family"] == "line-qwen"
    assert row.at[0, "model"] == "line-qwen-mlp"
    assert (cache / "lines.parquet").is_file()


def test_pair_folds():
    """Keep both pages of each pair in the same deterministic fold."""
    rows = pd.DataFrame({"pair_id": ["d", "a", "c", "b", "a", "d", "b", "c"]})
    folds = line_qwen._pair_folds(rows)
    assert set(folds) == {0, 1}
    assert rows.assign(fold=folds).groupby("pair_id")["fold"].nunique().eq(1).all()
    np.testing.assert_array_equal(folds, line_qwen._pair_folds(rows.iloc[::-1])[::-1])
