"""Tests for the Qwen classifier head trainer (``training.train_head``, task P2-07).

All features here are synthetic random vectors written in the real on-disk
format by :mod:`training.synthetic_features`; no Qwen model and no
BrowseSafe++ data are used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from training import train_head  # noqa: E402
from training.detector import QwenHeadDetector, load_detector  # noqa: E402
from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS  # noqa: E402
from training.qwen_features import load_feature_frame  # noqa: E402
from training.synthetic_features import write_synthetic_features  # noqa: E402

RUN = "clip4096-markdown"
QUICK = ["--max-epochs", "40"]


@pytest.fixture(scope="module")
def features_parent(tmp_path_factory) -> Path:
    """A parent folder holding ``synthetic/clip4096-markdown`` with train, val and test splits."""
    parent = tmp_path_factory.mktemp("qwen_features")
    write_synthetic_features(parent / "synthetic" / RUN, train_pairs=60, val_pairs=40, test_pairs=5,
                             hidden_size=16, signal=0.5, chunk=16)
    return parent


@pytest.fixture(scope="module")
def full_run(features_parent, tmp_path_factory) -> dict:
    """Run every configuration once (with TensorBoard) and return the result plus the output root."""
    out = tmp_path_factory.mktemp("out")
    result = train_head.main(["--features", str(features_parent), "--feature-tag", "synthetic",
                              "--output-root", str(out), *QUICK])
    return {"result": result, "out": out}


def test_end_to_end_writes_rows_predictions_and_tensorboard(full_run):
    """Main run + 4 ablation rows land in experiments.csv with the PLAN 6.4 columns, family qwen_head."""
    out = full_run["out"]
    frame = pd.read_csv(out / "experiments.csv")
    assert tuple(frame.columns) == EXPERIMENT_COLUMNS
    assert len(frame) == 5 and set(frame["family"]) == {"qwen_head"}
    assert set(frame["model"]) == {"mlp", "linear"}
    assert set(frame["features"]) == {"qwen-clip4096-last", "qwen-clip4096-mean"}
    ablations = sorted(json.loads(p)["ablation"] for p in frame["params_json"])
    assert ablations == ["head", "learning_curve", "learning_curve", "main", "pooling"]
    assert (frame["val_fpr"] <= 0.01 + 1e-12).all()
    assert (frame["n_val"] == 80).all() and frame["git_sha"].notna().all()
    for run_id in frame["run_id"]:
        predictions = pd.read_csv(out / "results" / "qwen_head" / run_id / "predictions.csv")
        assert tuple(predictions.columns) == PREDICTION_COLUMNS
        assert set(predictions["split"]) == {"val"} and len(predictions) == 80
        assert list((out / "runs" / run_id).glob("events.out.tfevents.*"))
    curve = pd.read_csv(out / "results" / "qwen_head" / "learning_curve.csv")
    assert curve["fraction"].tolist() == [0.25, 0.5, 1.0]
    assert curve["n_train_pairs"].tolist() == [15, 30, 60]
    assert list((out / "runs" / "qwen_head-learning_curve").glob("events.out.tfevents.*"))


def test_best_model_folder_loads_through_load_detector(full_run, features_parent):
    """The best head is saved as qwen-head/ and scores like predictions.csv through a mocked encoder."""
    model_dir = full_run["out"] / "models" / "qwen-head"
    assert {p.name for p in model_dir.iterdir()} == {"head.pt", "qwen.json", "model_card.json"}
    card = json.loads((model_dir / "model_card.json").read_text())
    qwen = json.loads((model_dir / "qwen.json").read_text())
    assert card["family"] == "qwen-head" and card["name"] == "qwen-head" and card["view"] == "markdown"
    assert qwen["policy"] == "clip" and qwen["max_tokens"] == 4096 and qwen["revision"]
    assert qwen["pooling"] == card["params"]["feature_kind"]

    meta, X = load_feature_frame(features_parent / "synthetic" / RUN, "val", qwen["pooling"])

    class FeatureEncoder:
        """Returns the stored validation features instead of running Qwen."""

        def encode(self, texts):
            """One stored vector per text, in order."""
            return X[: len(texts)]

    det = load_detector(model_dir, encoder=FeatureEncoder())
    assert isinstance(det, QwenHeadDetector)
    scores = det.score(["page"] * len(X))
    predictions = pd.read_csv(full_run["out"] / "results" / "qwen_head" / card["params"]["run_id"]
                              / "predictions.csv")
    np.testing.assert_allclose(scores, predictions["score"].to_numpy(), atol=1e-6)
    assert predictions["entry_id"].tolist() == meta["entry_id"].tolist()
    np.testing.assert_array_equal(det.predict(["page"] * len(X)), predictions["prediction"].to_numpy())


def test_saved_folder_loads_without_loading_qwen(full_run, monkeypatch):
    """Creating the detector from the saved folder never loads Qwen; only scoring would."""
    from training import qwen_encoder

    def refuse(self):
        raise RuntimeError("Qwen load attempted")

    monkeypatch.setattr(qwen_encoder.QwenEncoder, "_load", refuse)
    det = load_detector(full_run["out"] / "models" / "qwen-head", device="cpu")
    assert det.encoder.config["base_model"].startswith("Qwen/") and det.encoder._model is None


def test_rerun_skips_finished_and_force_replaces(full_run, features_parent):
    """A second run adds no rows; --force reruns a configuration and keeps one row per run id."""
    out = full_run["out"]
    args = ["--features", str(features_parent), "--feature-tag", "synthetic", "--output-root", str(out),
            "--no-tensorboard", *QUICK]
    assert train_head.main(args)["rows"] == []
    rerun = train_head.main(args + ["--force", "--only", "main"])["rows"]
    frame = pd.read_csv(out / "experiments.csv")
    assert len(rerun) == 1 and len(frame) == 5 and frame["run_id"].is_unique


def test_train_dispatches_qwen_head_config(features_parent, tmp_path):
    """python -m training.train --config qwen_head.yaml hands off to train_head."""
    from training import train

    result = train.main(["--config", str(train_head.DEFAULT_CONFIG), "--features", str(features_parent / "synthetic"
                         / RUN), "--output-root", str(tmp_path), "--no-tensorboard", "--no-ablations", *QUICK])
    assert len(result["rows"]) == 1 and result["rows"][0]["family"] == "qwen_head"


def test_never_reads_the_test_split(features_parent, tmp_path, monkeypatch):
    """Only train and val features are loaded, even though the folder has test features."""
    seen = []
    original = train_head.load_feature_frame

    def spy(run_dir, split, kind="last"):
        seen.append(split)
        return original(run_dir, split, kind)

    monkeypatch.setattr(train_head, "load_feature_frame", spy)
    train_head.main(["--features", str(features_parent / "synthetic" / RUN), "--output-root", str(tmp_path),
                     "--no-tensorboard", *QUICK])
    assert set(seen) == {"train", "val"}
    with pytest.raises(ValueError, match="test"):
        train_head.load_split(features_parent / "synthetic" / RUN, "test", "last")


def test_subsample_pairs_keeps_twins_together_and_nests():
    """Every kept pair keeps both pages; the 25% sample sits inside the 50% sample."""
    meta = pd.DataFrame({"pair_id": np.repeat([f"p{i:03d}" for i in range(100)], 2)})
    quarter = train_head.subsample_pairs(meta, 0.25, seed=42)
    half = train_head.subsample_pairs(meta, 0.5, seed=42)
    assert train_head.subsample_pairs(meta, 1.0).all()
    for mask, pairs in ((quarter, 25), (half, 50)):
        kept = meta[mask].groupby("pair_id").size()
        assert len(kept) == pairs and (kept == 2).all()
    assert set(meta[quarter]["pair_id"]) <= set(meta[half]["pair_id"])
    with pytest.raises(ValueError):
        train_head.subsample_pairs(meta, 0.0)


def _random_split(n_pairs: int, hidden: int, seed: int, signal: float) -> train_head.SplitFeatures:
    """Paired features with a label shift of size ``signal`` (0 = no signal)."""
    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], n_pairs)
    X = rng.standard_normal((2 * n_pairs, hidden)).astype(np.float32)
    X[:, 0] += signal * labels
    meta = pd.DataFrame({"entry_id": [f"e{i}" for i in range(2 * n_pairs)],
                         "pair_id": np.repeat([f"p{i}" for i in range(n_pairs)], 2), "label": labels})
    return train_head.SplitFeatures(meta, X)


SETTINGS = {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 64, "max_epochs": 200, "patience": 5}


def test_early_stopping_restores_best_epoch():
    """Without signal training stops 5 epochs after the best one, and the best weights are restored."""
    from sklearn.metrics import average_precision_score

    train, val = _random_split(40, 8, 1, 0.0), _random_split(40, 8, 2, 0.0)
    result = train_head.fit_head(train, val, {"kind": "mlp"}, SETTINGS, seed=42)
    best = max(h["val_pr_auc"] for h in result.history)
    assert result.epochs_run == result.best_epoch + 5 < SETTINGS["max_epochs"]
    assert result.history[result.best_epoch - 1]["val_pr_auc"] == best
    with torch.inference_mode():
        scores = torch.sigmoid(result.head(torch.from_numpy(val.X)).reshape(-1)).numpy()
    np.testing.assert_allclose(scores, result.val_scores, rtol=1e-6)
    assert average_precision_score(val.y, scores) == pytest.approx(best)


def test_training_is_deterministic_and_learns():
    """Two runs with seed 42 give identical scores, and a clear signal is learned."""
    train, val = _random_split(100, 8, 1, 3.0), _random_split(50, 8, 2, 3.0)
    first = train_head.fit_head(train, val, {"kind": "mlp"}, SETTINGS, seed=42)
    second = train_head.fit_head(train, val, {"kind": "mlp"}, SETTINGS, seed=42)
    np.testing.assert_array_equal(first.val_scores, second.val_scores)
    assert first.history[first.best_epoch - 1]["val_pr_auc"] > 0.9
    linear = train_head.fit_head(train, val, {"kind": "linear"}, SETTINGS, seed=42)
    assert linear.head_config["kind"] == "linear" and len(list(linear.head.parameters())) == 4


def test_windows_ablation_runs_only_when_features_exist(features_parent, tmp_path):
    """No windows folder: the run is skipped. With one: it is trained but never picked as qwen-head."""
    config = train_head.load_config(train_head.DEFAULT_CONFIG)
    clip_dir = features_parent / "synthetic" / RUN
    assert "windows" not in [r.ablation for r in train_head.plan_runs(config, clip_dir)]

    parent = tmp_path / "features"
    write_synthetic_features(parent / "synthetic" / RUN, train_pairs=30, val_pairs=20, hidden_size=8, chunk=64)
    write_synthetic_features(parent / "synthetic" / "windows512-markdown", train_pairs=30, val_pairs=20,
                             hidden_size=8, chunk=64, signal=5.0, policy="windows")
    result = train_head.main(["--features", str(parent), "--feature-tag", "synthetic", "--output-root",
                              str(tmp_path / "out"), "--no-tensorboard", "--only", "windows", *QUICK])
    assert [r["run_id"] for r in result["rows"]] == ["qwen_head-synthetic-windows512-markdown-last-mlp-p100"]
    assert result["best"] is None or "windows" not in result["best"]["run_id"]


def test_missing_features_explain_how_to_get_them(tmp_path):
    """Without features (and without --download) the error names the producer and the flag."""
    with pytest.raises(FileNotFoundError, match="--download"):
        train_head.resolve_features(tmp_path, "v1", RUN)


def test_config_rejects_other_families(tmp_path):
    """The classical config is not accepted by train_head."""
    path = tmp_path / "c.yaml"
    path.write_text("family: classical\n")
    with pytest.raises(ValueError, match="qwen_head"):
        train_head.load_config(path)
