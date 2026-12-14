"""Integration regressions for the schemas exported by Person 2's pilot."""

import json

import pandas as pd
import pytest

from evaluation.src.artifacts import METADATA, PRODUCER, SYNTHETIC, staged_run, write_json
from evaluation.src.metrics import VALIDATION_FPR_POLICY, binary_metrics, operating_metrics
from evaluation.src.pilot import align_recorded_validation, read_pilot_results, read_recorded_validation


@pytest.fixture
def recorded_pilot(tmp_path):
    config = {
        "dataset": "synthetic", "data_source": SYNTHETIC, "paired": False, "view": "html",
        "source_splits": ["train", "test"], "runs": ["A", "B", "C"], "max_chars": 32,
        "train_pages": 2, "validation_pages": 4, "train_ids": ["train-0", "train-1"],
    }
    names = ["A_keyword", "A_tfidf_logistic", "B_qwen_zero_shot", "C_qwen_frozen_head"]
    summaries, rows = [], []
    for index, name in enumerate(names):
        scores = [0, 2, 1, 2] if name == "A_keyword" else [0.2, 0.6, 0.33, 0.9]
        threshold = 1 if name == "A_keyword" else 0.5
        summaries.append({"run": name, "rows": 4, "threshold": threshold})
        run = [
            {"run": name, "entry_id": f"test-{i}", "pair_id": "", "label": i % 2, "score": score,
             "prediction": int(score >= threshold), "latency_ms": i + 1, "original_chars": 30 + i,
             "used_chars": min(30 + i, 32), "char_truncated": i == 3, "input_tokens": "", "token_truncated": ""}
            for i, score in enumerate(scores)
        ]
        rows.extend(run if index == 0 else reversed(run))
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(tmp_path / "metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(tmp_path / "predictions.csv", index=False)
    return tmp_path


def test_pilot_alignment_uses_ids_and_rule_counts(recorded_pilot):
    pilot = read_pilot_results(recorded_pilot, allow_synthetic=True)
    assert pilot.frame["entry_id"].tolist() == [f"test-{i}" for i in range(4)]
    assert pilot.frame["pair_id"].tolist() == [None] * 4
    assert pilot.frame["domain"].isna().all()
    assert len(pilot.predictions) == 4 and all(spec.model_path is None for spec in pilot.specs)
    rule = pilot.predictions["A_keyword"]
    assert rule.scores.tolist() == [0, 2, 1, 2]
    assert rule.labels.tolist() == [0, 1, 1, 1]
    assert pilot.predictions["C_qwen_frozen_head"].scores.tolist() == [0.2, 0.6, 0.33, 0.9]
    assert pilot.audit.has_leakage is False
    with pytest.raises(ValueError, match="synthetic evaluation fixture"):
        read_pilot_results(recorded_pilot)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("entry_id", "different-row", "different set of entry IDs"),
    ("label", 0, "disagrees on page labels"),
    ("prediction", 0, "disagree with its recorded cutoff"),
])
def test_malformed_pilot_results_fail_actionably(recorded_pilot, field, value, message):
    path = recorded_pilot / "predictions.csv"
    rows = pd.read_csv(path, keep_default_na=False)
    index = rows.index[rows["run"].eq("C_qwen_frozen_head") & rows["entry_id"].eq("test-3")][0]
    rows.loc[index, field] = value
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        read_pilot_results(recorded_pilot, allow_synthetic=True)


def test_fixed_operating_point_pair_accuracy_and_latency():
    from evaluation.src.model_loader import Prediction
    import numpy as np

    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.2, 1.0, 0.1])
    frame = pd.DataFrame({"label": labels, "pair_id": ["p", "p", "q", "q", None, "incomplete"]})
    prediction = Prediction(scores >= 0.5, scores, 0.0, {"latency_ms": [1] * 6})
    binary = binary_metrics(labels, prediction.labels, scores)
    stats = operating_metrics(frame, prediction, binary, threshold_policy=VALIDATION_FPR_POLICY)
    assert stats["pair_accuracy"] == stats["pair_ranking"] == 0.5
    assert stats["n_complete_pairs"] == stats["n_scored_pairs"] == 2
    assert stats["p95_latency_ms"] == 1
    assert stats["recall_at_1fpr"] == pytest.approx(1 / 3)
    assert stats["recall_within_fpr_budget"] is None and not stats["meets_target_fpr"]
    prediction.labels = scores > 1.0
    binary = binary_metrics(labels, prediction.labels, scores)
    assert operating_metrics(frame, prediction, binary)["recall_within_fpr_budget"] == 0.0


def test_team_recorded_validation_preserves_decisions_at_rounded_cutoff(tmp_path):
    card = {
        "name": "v0", "version": "v0", "family": "sklearn", "view": "html",
        "threshold": 0.5847420692443848, "threshold_policy": VALIDATION_FPR_POLICY,
        "params": {"model": "LogisticRegression", "placeholder": True}, "val_metrics": {"tp": 1, "fp": 0},
    }
    (tmp_path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    path = tmp_path / "predictions.csv"
    header = "run_id,entry_id,pair_id,split,label,score,prediction,latency_ms,n_chars,n_tokens,truncated\n"
    rows = "v0,row-0,,val,0,0.58474207,0,1.25,60,,False\nv0,row-1,,val,1,0.9,1,2.50,70,,False\n"
    path.write_text(header + rows, encoding="utf-8")
    result = read_recorded_validation(tmp_path)
    assert result.predictions["v0"].labels.tolist() == [0, 1]
    assert result.predictions["v0"].scores[0] >= card["threshold"]
    assert not result.audit.leakage_checks
    path.write_text(header + rows.replace(",,val", ",,test"), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain validation rows"):
        read_recorded_validation(tmp_path)


def test_recorded_validation_cannot_replace_live_validation(tmp_path):
    with staged_run(tmp_path, "real", evaluation_split="val") as stage:
        write_json(stage / METADATA, {"producer": PRODUCER, "data_source": "real",
                                     "evaluation_split": "val", "prediction_source": "live"})
    with pytest.raises(ValueError, match="matching evaluation marker"):
        with staged_run(tmp_path, "real", evaluation_split="val", prediction_source="recorded"):
            pytest.fail("recorded validation must publish in its own destination")


def test_line_qwen_validation_matches_the_card_commit(tmp_path):
    """Accept the line-Qwen producer's run ID only for the saved model version."""
    card = {
        "name": "line-qwen-v2", "family": "line-qwen", "view": "markdown",
        "threshold": 0.5, "threshold_policy": VALIDATION_FPR_POLICY,
        "git_sha": "a" * 40, "val_metrics": {"n": 2, "tp": 1, "fp": 0},
    }
    (tmp_path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    path = tmp_path / "predictions.csv"
    header = "run_id,entry_id,pair_id,split,label,score,prediction,latency_ms,n_chars,n_tokens,truncated\n"
    rows = "line-qwen-v2-aaaaaaa,p0,p,val,0,0.25,0,,,,\nline-qwen-v2-aaaaaaa,p1,p,val,1,0.75,1,,,,\n"
    path.write_text(header + rows, encoding="utf-8")
    result = read_recorded_validation(tmp_path)
    assert result.specs[0].threshold == card["threshold"]
    assert result.predictions["line-qwen-v2"].labels.tolist() == [0, 1]
    path.write_text(header + rows.replace("aaaaaaa", "bbbbbbb"), encoding="utf-8")
    with pytest.raises(ValueError, match="model named in model_card"):
        read_recorded_validation(tmp_path)


def test_recorded_refit_requires_the_matching_experiment_and_labels(tmp_path):
    """Bind a refit alias to its published run, and reject mismatched pair data."""
    revision = "c" * 40 + "-dirty"
    card_path = tmp_path / "frozen-card.json"
    card_path.write_text(json.dumps({
        "name": "v1", "family": "sklearn", "view": "markdown", "threshold": 0.6, "git_sha": revision,
        "params": {"source_run_id": "refit", "model": "logreg"}, "val_metrics": {"n_pairs": 1},
    }), encoding="utf-8")
    (tmp_path / "predictions.csv").write_text(
        "run_id,entry_id,pair_id,split,label,score,prediction,latency_ms,n_chars,n_tokens,truncated\n"
        "refit,p0,p,val,0,0.2,0,,,,\nrefit,p1,p,val,1,0.9,1,,,,\n", encoding="utf-8",
    )
    experiments = pd.DataFrame([{"run_id": "refit", "git_sha": revision, "view": "markdown",
                                 "threshold": "0.6", "n_val": "2.0"}])
    with pytest.raises(ValueError, match="model named in model_card"):
        read_recorded_validation(tmp_path, card_path=card_path)
    export = read_recorded_validation(tmp_path, card_path=card_path, experiments=experiments)
    reordered = export.frame.iloc[::-1]
    assert align_recorded_validation([export], reordered)["v1"].scores.tolist() == [0.9, 0.2]
    for field, value in (("entry_id", "another"), ("pair_id", "another"), ("label", 1)):
        invalid = export.frame.copy()
        invalid.at[0, field] = value
        with pytest.raises(ValueError, match="entry IDs, pair IDs or labels"):
            align_recorded_validation([export], invalid)
    for field, value in (("git_sha", "d" * 40), ("threshold", "0.61")):
        with pytest.raises(ValueError, match="revision, view, cutoff or validation count"):
            read_recorded_validation(tmp_path, card_path=card_path, experiments=experiments.assign(**{field: value}))


def test_native_validation_allows_a_timing_sample_instead_of_imputing_latencies(tmp_path):
    """Reconcile Person 2's rounded timing summary using only pages timed by the trainer."""
    card = {
        "name": "fixture-logreg", "family": "sklearn", "view": "markdown", "threshold": 0.5,
        "threshold_policy": VALIDATION_FPR_POLICY, "params": {"model": "logreg", "data_tag": "fixture-mp3"},
        "val_metrics": {"n": 4, "p50_ms": 2.222, "p95_ms": 3.222},
    }
    (tmp_path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    (tmp_path / "predictions.csv").write_text(
        "run_id,entry_id,pair_id,split,label,score,prediction,latency_ms,n_chars,n_tokens,truncated\n"
        "fixture-logreg,p0,p,val,0,0.2,0,1.1111,6,,False\n"
        "fixture-logreg,p1,p,val,1,0.9,1,,8,,False\n"
        "fixture-logreg,q0,q,val,0,0.1,0,,10,,False\n"
        "fixture-logreg,q1,q,val,1,0.8,1,3.3333,12,,False\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="synthetic evaluation fixture"):
        read_recorded_validation(tmp_path)
    result = read_recorded_validation(tmp_path, allow_synthetic=True)
    assert result.predictions["fixture-logreg"].inference_time_seconds is None
    assert result.metrics["fixture-logreg"]["n_timed_pages"] == 2
    assert result.metrics["fixture-logreg"]["p95_latency_ms"] == pytest.approx(3.22219)
