"""Verify team handoffs against the real detector, scoring and staging implementations."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboardX import SummaryWriter

from evaluation.src.artifacts import guard_final_test, read_json
from evaluation.src.bootstrap import pair_bootstrap
from evaluation.src.data_loader import dataset_scope, read_table
from evaluation.src.evaluate import main
from evaluation.src.metrics import VALIDATION_FPR_POLICY, binary_metrics, latency_by_length, operating_metrics
from evaluation.src.model_loader import Prediction, load_model, predict_in_batches, read_detector_spec
from infra.pipeline_artifacts import stage
from training.detector import save_sklearn_model
from training.metrics import compute_metrics

REPO = Path(__file__).resolve().parents[2]


def test_pair_bootstrap_uses_shared_draws_for_model_differences():
    """Use synthetic pairs to check the resampling unit and shared comparisons."""
    frame = pd.DataFrame({"pair_id": ["b", "a", "b", "a"], "label": [1, 0, 0, 1]})
    prediction = Prediction(np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.8, 0.3]), None, {})
    intervals, info = pair_bootstrap(frame, {"first": prediction, "second": prediction},
                                    {"first": VALIDATION_FPR_POLICY, "second": VALIDATION_FPR_POLICY}, n_resamples=12)
    assert info["n_pairs"] == 2 and info["n_resamples"] == 12
    assert intervals["first"] == intervals["second"]
    assert info["comparisons"][0]["right_minus_left"]["pair_ranking"] == {
        "lower": 0.0, "upper": 0.0, "n_resamples": 12,
    }


def test_final_test_reservation_uses_a_synthetic_receipt(tmp_path):
    """Confirm the ledger blocks a second attempt without accessing any split."""
    receipt = "f" * 64
    with guard_final_test(tmp_path, receipt, "preflight", tmp_path):
        assert not (tmp_path / f"{receipt}.json").exists()
    with guard_final_test(tmp_path, receipt, "started", tmp_path) as begin:
        begin()
    with pytest.raises(ValueError, match="already has a scoring attempt"):
        with guard_final_test(tmp_path, receipt, "second", tmp_path):
            pytest.fail("the recorded attempt must block scoring")


@pytest.fixture(scope="module")
def native_validation(tmp_path_factory):
    """Fit disposable native bundles on a tiny mock train split for a live val contract test."""
    root = tmp_path_factory.mktemp("p4-validation")
    data = root / "data/processed"
    models = root / "training/artifacts/models"
    data.mkdir(parents=True)
    for split in ("train", "val"):
        frame = pd.DataFrame({
            "entry_id": [f"{split}-{i}" for i in range(4)], "pair_id": [f"{split}-{i // 2}" for i in range(4)],
            "markdown": [f"M {split} engineering sample {i}" for i in range(4)],
            "html": [f"<main>H {split} engineering sample {i}</main>" for i in range(4)],
            "label": [0, 1, 0, 1], "domain": "docs.example.test", "attack_type": [None, "fixture"] * 2,
            "screenshot": b"opaque fixture", "expected_outcome": "metadata-only",
        })
        frame.loc[frame["label"].eq(1), ["markdown", "html"]] += " selectedflag"
        frame.to_parquet(data / f"{split}.parquet", index=False)
    train_sha = sha256((data / "train.parquet").read_bytes()).hexdigest()
    for name, view in (("contract-md", "markdown"), ("contract-html", "html")):
        pipeline = make_pipeline(CountVectorizer(), LogisticRegression(random_state=42))
        training = pd.read_parquet(data / "train.parquet", columns=[view, "label"])
        validation = pd.read_parquet(data / "val.parquet", columns=[view, "label"])
        pipeline.fit(training[view], training["label"])
        scores = pipeline.predict_proba(validation[view])[:, 1]
        save_sklearn_model(models / name, pipeline, name=name, view=view, threshold=0.5,
                           threshold_policy=VALIDATION_FPR_POLICY, train_manifest_sha=train_sha,
                           val_metrics=compute_metrics(validation["label"], scores, 0.5),
                           params={"model": "logreg", "augmentation": "none", "n_train_pairs": 2})
    out = root / "evaluation/results"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        assert main(["--models", "contract-md,contract-html", "--split", "val", "--out", "evaluation/results",
                     "--test-data", "unopened.parquet", "--batch-size", "1", "--seed", "42"]) == 0
    return root, out


def test_frozen_metrics_match_person_2_with_missing_latency_and_a_tied_pair():
    """Check both the published metric policy and strict paired/ranking denominators."""
    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.6, 0.6, 0.4, 0.8])
    decisions = scores >= 0.6
    pairs = ["one", "one", "two", "two", "partial", None]
    frame = pd.DataFrame({"label": labels, "pair_id": pairs})
    details = {"latency_ms": np.array([0, 2, 5, np.nan, 8, np.nan]),
               "n_chars": np.array([0, 4096, 4097, 10000, 65537, np.nan])}
    prediction = Prediction(decisions, scores, None, details)
    ours = binary_metrics(labels, decisions, scores)
    ours.update(operating_metrics(frame, prediction, ours, threshold_policy=VALIDATION_FPR_POLICY))
    theirs = compute_metrics(labels, scores, 0.6, pair_ids=pairs)
    for field in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "pair_accuracy", "pair_ranking",
                  "recall_at_1fpr"):
        assert ours[field] == pytest.approx(theirs[field])
    assert ours["false_positive_rate"] == theirs["fpr"] and ours["false_negative_rate"] == 0.0
    assert ours["target_fpr"] == 0.01 and ours["target_recall"] == 0.9 and ours["meets_team_target"] is False
    assert ours["recall_at_1fpr"] == 1.0 and ours["recall_within_fpr_budget"] is None
    assert ours["n_complete_pairs"] == ours["n_scored_pairs"] == 2
    assert ours["pair_ranking"] == 0.5 and ours["n_timed_pages"] == 4
    bins = latency_by_length(prediction)
    assert [(row["n_pages"], row["n_timed_pages"]) for row in bins] == [(2, 2), (2, 1), (0, 0), (1, 1)]
    assert bins[0]["p95_latency_ms"] == pytest.approx(1.9) and bins[2]["p50_latency_ms"] is None
    single_class = binary_metrics(labels[:1], decisions[:1], scores[:1])
    assert single_class["recall"] is None and single_class["pr_auc"] is None


def test_team_fixture_provenance_and_sample_scope(tmp_path):
    """Recognize upstream fixture tags and sample provenance from the producer schema."""
    tiny = REPO / "data/fixtures/tiny.parquet"
    assert len(read_table(tiny, allow_synthetic=True, columns=["entry_id", "pair_id", "label"])) == 40
    with pytest.raises(ValueError, match="synthetic evaluation fixture"):
        read_table(tiny, columns=["entry_id"])
    for name in ("train", "val"):
        table = pa.table({"entry_id": [name]}).replace_schema_metadata({
            b"source": b'{"selection":"seeded whole-group selection from first sufficient sorted training shards"}',
        })
        pq.write_table(table, tmp_path / f"{name}.parquet")
    paths = {name: tmp_path / f"{name}.parquet" for name in ("train", "val")}
    assert dataset_scope(paths, {}, tmp_path) == "sample"
    with pytest.raises(ValueError, match="cannot be mixed"):
        dataset_scope({**paths, "val": tiny}, {}, tmp_path)


@pytest.fixture(scope="module")
def staged_validation(tmp_path_factory, native_validation):
    """Run the same staging helper as CI with a local training event and experiment table."""
    scratch = tmp_path_factory.mktemp("p4-stage")
    _, source = native_validation
    with SummaryWriter(str(scratch / "training/runs/fitted")) as writer:
        writer.add_scalar("train/loss", 0.5, 1)
    experiments = scratch / "pipeline-experiments.csv"
    experiments.write_text("run_id,val_f1\nfixture,1.0\n", encoding="utf-8")
    published = scratch / "public-stage"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(scratch)
        patch.setenv("PIPELINE_EXPERIMENTS", str(experiments))
        patch.setenv("GITHUB_SHA", "workflow-sha")
        stage(source, published, "real")
    return published


def test_p4_stages_validation_and_leaves_private_outputs_local(native_validation, staged_validation):
    """Run P4's unmodified staging function against real evaluator output."""
    root, out = native_validation
    metadata = read_json(out / "run_metadata.json")
    assert metadata["evaluation_split"] == "val" and metadata["n_evaluated"] == 4
    assert metadata["has_leakage"] is False and metadata["is_final_test"] is False
    assert "test" not in metadata["input_paths"]
    assert (out / "val/metrics.json").read_bytes() == (out / "metrics/metrics.json").read_bytes()
    assert (out / "val/comparison.csv").read_bytes() == (out / "metrics/model_comparison.csv").read_bytes()
    assert (out / "val/charts/calibration_curves.png").read_bytes() == (out / "charts/calibration_curves.png").read_bytes()
    assert (out / "summary.md").read_bytes() == (out / "reports/evaluation_summary.md").read_bytes()
    rows = pd.read_csv(out / "metrics/predictions.csv")
    assert list(rows.groupby("run_id")["entry_id"].agg(tuple).unique()) == [("val-0", "val-1", "val-2", "val-3")]
    assert {"screenshot", "expected_outcome", "markdown", "html"}.isdisjoint(rows)

    events = root / "runs/eval-val" / metadata["run_id"]
    assert EventAccumulator(str(events / "comparison")).Reload().Images("charts/calibration_curves")
    public = staged_validation / "results/val"
    assert read_json(public / "run_metadata.json")["workflow_sha"] == "workflow-sha"
    for item in read_json(public / "charts/chart_status.json")["charts"].values():
        if item["status"] == "written":
            assert (public / item["path"]).is_file()
    assert not list(staged_validation.rglob("predictions.csv")) and not list(staged_validation.rglob("error_analysis.md"))
    event_root = staged_validation / "runs" / metadata["run_id"]
    assert len(list((event_root / "training").rglob("events.out.tfevents.*"))) == 1
    assert len(list((event_root / "evaluation").rglob("events.out.tfevents.*"))) == 3


def test_p4_dashboard_reads_validation_output(staged_validation, monkeypatch):
    """Use Streamlit's headless runner to exercise P4's actual performance view."""
    app_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("huggingface_hub")
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(staged_validation / "results/val"))
    monkeypatch.setenv("HF_MODEL_REPO", "")
    monkeypatch.setenv("ACTIONS_RUN_URL", "")
    monkeypatch.setenv("TENSORBOARD_URL", "")
    app = app_testing.AppTest.from_string("from app.reports import performance\nperformance()", default_timeout=15).run()
    assert not app.exception and not app.warning
    assert app.subheader[0].value == "Val results"
    assert set(app.dataframe[0].value["model_name"]) == {"contract-md", "contract-html"}
    assert app.get("image")


def test_qwen_detector_preserves_view_cutoff_and_token_metadata(tmp_path, monkeypatch):
    """Use the real Qwen head loader with a tiny offline encoder and saved head."""
    torch = pytest.importorskip("torch")
    from training import qwen_encoder
    from training.head import build_head, save_head
    from training.model_card import write_model_card

    class FixtureEncoder:
        """Return deterministic features and batch-local token observations."""

        def __init__(self, config, device):
            """Start with no recorded token observations."""
            self.last_n_tokens, self.last_truncated = [], []

        def encode(self, texts):
            """Encode input length and simulate a fixed token budget for each page."""
            lengths = [len(text) for text in texts]
            self.last_n_tokens = [min(length, 8) for length in lengths]
            self.last_truncated = [length > 8 for length in lengths]
            return np.repeat(np.array(lengths, dtype=np.float32)[:, None] / 10, 4, axis=1)

    torch.manual_seed(42)
    save_head(tmp_path, build_head(4), {"kind": "mlp", "hidden_size": 4})
    qwen_encoder.write_qwen_config(tmp_path, {"hidden_size": 4})
    write_model_card(tmp_path, name="qwen-head", family="qwen-head", view="html", threshold=0.5,
                     threshold_policy=VALIDATION_FPR_POLICY, train_manifest_sha="fixture",
                     val_metrics={}, params={"feature_kind": "final"})
    monkeypatch.setattr(qwen_encoder, "QwenEncoder", FixtureEncoder)
    monkeypatch.setattr(qwen_encoder, "default_device", lambda: "cpu")
    frame = pd.DataFrame({"markdown": ["other", "other", "other"], "html": ["<a>", "<p>long input</p>", "<b>"]})
    spec = read_detector_spec(tmp_path)
    detector = load_model(spec)
    prediction = predict_in_batches(detector, spec, frame, 2)
    np.testing.assert_array_equal(prediction.labels, detector.predict(frame["html"].tolist()))
    np.testing.assert_allclose(prediction.scores, detector.score(frame["html"].tolist()), atol=1e-6)
    assert prediction.page_details["n_tokens"].tolist() == [3, 8, 3]
    assert prediction.page_details["truncated"].tolist() == [False, True, False]
    assert spec.reported_score_type == "probability"
