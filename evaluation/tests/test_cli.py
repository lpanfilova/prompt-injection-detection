import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboardX import SummaryWriter

from evaluation.src.artifacts import read_json
from evaluation.src.data_loader import read_augmentation, read_table
from evaluation.src.error_analysis import ERROR_FIELDS
from evaluation.src.experiments import analyze_experiments
from evaluation.src.model_loader import load_model, parse_spec
from infra.pipeline_artifacts import stage

REPO = Path(__file__).resolve().parents[2]


def run_cli(*args, extra_env=None):
    environment = os.environ.copy()
    environment.pop("DISPLAY", None)
    environment.update(extra_env or {})
    return subprocess.run(
        [sys.executable, "-m", "evaluation.src.evaluate", *map(str, args)],
        cwd=REPO, env=environment, text=True, capture_output=True, timeout=90,
    )


def read_events(path):
    return EventAccumulator(str(path)).Reload()


@pytest.fixture(scope="module")
def demo_output(tmp_path_factory):
    directory = tmp_path_factory.mktemp("demo-output")
    process = run_cli("--demo", "--output-dir", directory, "--batch-size", 7, "--seed", 10)
    assert process.returncode == 0, process.stderr
    return directory / "demo"


def test_end_to_end_demo_output_contract(demo_output):
    output = demo_output
    metadata = read_json(output / "run_metadata.json")
    assert metadata["data_source"] == "synthetic" and metadata["run_id"].startswith("synthetic-")
    assert metadata["batch_size"] == 7 and metadata["seed"] == 10
    assert metadata["test_samples"] == 32 and not metadata["has_leakage"]
    for path in metadata["input_paths"].values():
        assert path is None or Path(path).is_file()
    for model in metadata["models_by_name"].values():
        assert Path(model["model_path"]).is_file()
    assert len(metadata["input_fingerprints"]) == 10
    for record in metadata["input_fingerprints"]:
        payload = Path(record["path"]).read_bytes()
        assert record["sha256"] == sha256(payload).hexdigest()
        assert record["size_bytes"] == len(payload)
    for file in output.rglob("*.json"):
        read_json(file)
    for file in output.rglob("*.csv"):
        with file.open(newline="", encoding="utf-8") as stream:
            header, *rows = csv.reader(stream)
        assert header and all(len(row) == len(header) for row in rows), file

    models = read_json(output / "metrics" / "metrics.json")["models"]
    assert len(models) == 4
    for row in models:
        assert sum(map(sum, row["confusion_matrix"])) == row["n_samples"] == 32
    baseline = models[0]
    assert baseline["score_method"] == "none" and baseline["roc_auc"] is None
    assert all(row["average_precision"] is not None for row in models[1:])
    comparison = pd.read_csv(output / "metrics" / "model_comparison.csv")
    assert comparison["data_source"].eq("synthetic").all()
    assert comparison["n_samples"].eq(32).all()
    assert pd.isna(comparison.iloc[0]["roc_auc"])
    reports = read_json(output / "metrics" / "classification_reports.json")["models"]
    assert all(row["malicious"]["support"] == 16 for row in reports.values())
    for csv_name in ("false_positives", "false_negatives", "high_confidence_errors", "repeated_errors"):
        table = pd.read_csv(output / "errors" / f"{csv_name}.csv")
        assert not table.empty and set(ERROR_FIELDS) <= set(table.columns)
        assert "markdown" not in table and "html" not in table
    for file in ("domain_analysis.csv", "attack_type_analysis.csv"):
        groups = pd.read_csv(output / "robustness" / file)
        assert set(groups["training_exposure"]) == {"seen", "unseen"}
        assert groups["seen_in_validation"].any()
    assert "Synthetic demo" in (output / "reports" / "evaluation_summary.md").read_text(encoding="utf-8")
    assert "Synthetic demo" in (output / "reports" / "error_analysis.md").read_text(encoding="utf-8")

    charts = read_json(output / "charts" / "chart_status.json")["charts"]
    assert {"pair_rankings.png", "domain_performance.png"} <= charts.keys()
    skipped = {"latency_percentiles.png", "latency_by_page_length.png",
               "ablation/learning_curve.png", "ablation/cost_vs_quality.png"}
    for name, row in charts.items():
        if name in skipped:
            assert row["status"] == "skipped" and row["path"] is None
            continue
        assert row["status"] == "written", row
        with Image.open(output / row["path"]) as picture:
            assert picture.format == "PNG" and min(picture.size) > 400
            picture.verify()
    assert "Keyword baseline" in charts["roc_curves.png"]["reason"]
    assert read_json(output / "metrics" / "experiment_analysis.json")["validation_rows"] == 24
    extremes = pd.read_csv(output / "errors" / "score_extremes.csv")
    assert extremes.groupby(["model_name", "label"]).size().max() <= 10
    length_rates = pd.read_csv(output / "metrics" / "performance_by_page_length.csv")
    assert length_rates.groupby("model_name")["n_samples"].sum().eq(metadata["n_evaluated"]).all()

    logs = output / "tensorboard" / metadata["run_id"]
    combined = read_events(logs / "comparison")
    assert {"charts/model_comparison", "charts/calibration_curves"} <= set(combined.Tags()["images"])
    for row in models:
        model_logs = read_events(logs / "models" / row["artifact_id"])
        assert {"test/accuracy", "test/f1", "test/inference_time_seconds",
                "robustness/domains/unseen/n_samples"} <= set(model_logs.Tags()["scalars"])
        assert "charts/confusion_matrix" in model_logs.Tags()["images"]
        assert "model/configuration/text_summary" in model_logs.Tags()["tensors"]
        assert ("test/roc_auc" in model_logs.Tags()["scalars"]) == (row["score_method"] != "none")
        curves = model_logs.PluginTagToContent("pr_curves") if row["score_method"] != "none" else {}
        assert ("test/precision_recall" in curves) == (row["score_method"] != "none")
        if curves:
            pr = model_logs.Tensors("test/precision_recall")[0].tensor_proto
            assert [dim.size for dim in pr.tensor_shape.dim] == [6, 127]


def test_demo_metrics_and_error_ids_match_an_independent_prediction_oracle(demo_output):
    test = pd.read_parquet(demo_output / "fixtures" / "test.parquet")
    actual = test["label"].to_numpy()
    results = read_json(demo_output / "metrics" / "metrics.json")["models"]
    fp = pd.read_csv(demo_output / "errors" / "false_positives.csv")
    fn = pd.read_csv(demo_output / "errors" / "false_negatives.csv")
    for row in results:
        estimator = joblib.load(row["model_path"])
        inputs = [[text] for text in test[row["input_column"]]]
        name = row["model_name"]
        if row["score_method"] == "predict_proba":
            positive = list(estimator.classes_).index(1)
            scores = [estimator.predict_proba(text)[0, positive] for text in inputs]
        elif row["score_method"] == "decision_function":
            # This fixture is an actual fitted LinearSVC with classes [0, 1].
            assert estimator.classes_.tolist() == [0, 1]
            scores = [estimator.decision_function(text)[0] for text in inputs]
        else:
            scores = None
        if scores is not None:
            assert row["roc_auc"] == pytest.approx(roc_auc_score(actual, scores))
            assert row["average_precision"] == pytest.approx(average_precision_score(actual, scores))
        if row["threshold"] is None:
            predicted = np.array([estimator.predict(text)[0] for text in inputs])
        else:
            predicted = np.array(scores) >= row["threshold"]
        assert confusion_matrix(actual, predicted, labels=[0, 1]).tolist() == row["confusion_matrix"]
        assert fp.loc[fp["model_name"].eq(name), "entry_id"].tolist() == (
            test.loc[(actual == 0) & (predicted == 1), "entry_id"].tolist()
        )
        assert fn.loc[fn["model_name"].eq(name), "entry_id"].tolist() == (
            test.loc[(actual == 1) & (predicted == 0), "entry_id"].tolist()
        )


def test_person_4_can_stage_the_fixture_demo(demo_output, tmp_path, monkeypatch):
    """Exercise the workflow's separate fixture artifact path and source marker."""
    with SummaryWriter(str(tmp_path / "training/runs/fixture")) as writer:
        writer.add_scalar("validation/pr_auc", 0.5, 0)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIPELINE_EXPERIMENTS", str(demo_output / "fixtures" / "experiment_results.csv"))
    monkeypatch.setenv("GITHUB_SHA", "fixture-workflow")
    public = tmp_path / "public"
    stage(demo_output, public, "fixture")
    metadata = read_json(public / "results/fixture/run_metadata.json")
    assert (metadata["data_source"], metadata["evaluation_split"]) == ("synthetic", "test")
    assert metadata["is_final_test"] is False
    assert "independently fitted demo models" in (public / "results/fixture/summary.md").read_text()
    assert not list(public.rglob("*.parquet")) and not list(public.rglob("*.joblib"))


def test_copied_synthetic_inputs_cannot_be_published_as_real(tmp_path, demo_output):
    fixtures = demo_output / "fixtures"
    manifest = read_json(fixtures / "model_manifest.json")
    baseline = manifest["models"][0]
    copied_model = tmp_path / "copied.joblib"
    copyfile(fixtures / baseline["model_path"], copied_model)
    raw_config = dict(baseline, model_path=copied_model.name)
    spec = parse_spec(raw_config, tmp_path)
    with pytest.raises(ValueError, match="synthetic evaluation fixture"):
        load_model(spec)
    assert load_model(spec, allow_synthetic=True).predict(["plain text"]).tolist() == [0]

    paths = []
    for split in ("train", "val", "test"):
        copied = tmp_path / f"{split}.parquet"
        copyfile(fixtures / f"{split}.parquet", copied)
        paths.extend((f"--{split}-data", copied))
        with pytest.raises(ValueError, match="synthetic evaluation fixture"):
            read_table(copied)
    copied_manifest = tmp_path / "manifest.json"
    copied_manifest.write_text(json.dumps({"models": [raw_config]}), encoding="utf-8")
    output = tmp_path / "results"
    failed = run_cli(*paths, "--model-manifest", copied_manifest, "--output-dir", output)
    assert failed.returncode != 0 and "synthetic evaluation fixture" in failed.stderr
    assert not (output / "run_metadata.json").exists()

    inventory = tmp_path / "copied_inventory.csv"
    copyfile(fixtures / "augmentation_inventory.csv", inventory)
    with pytest.raises(ValueError, match="synthetic evaluation fixture"):
        read_augmentation(inventory)
    experiments = tmp_path / "copied_experiments.csv"
    copyfile(fixtures / "experiment_results.csv", experiments)
    report, pairs, sweeps = analyze_experiments(experiments, tmp_path)
    assert report["status"] == "skipped" and "synthetic evaluation fixture" in report["reason"]
    assert pairs.empty and sweeps.empty


def test_augmented_overlap_blocks_cli_before_model_inference(tmp_path, split_frame):
    paths = []
    for split in ("train", "val", "test"):
        frame = split_frame(split)
        path = tmp_path / f"{split}.parquet"
        frame.to_parquet(path, index=False)
        paths.extend((f"--{split}-data", path))
    frame.iloc[[0]].to_csv(tmp_path / "inventory.csv", index=False)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [{
        "model_name": "Augmented predictor", "model_path": "not-needed.joblib", "input_column": "html",
        "feature_type": "word", "augmentation": "augmented", "score_method": "none",
        "augmentation_expected_rows": 1, "augmentation_metadata_path": "inventory.csv",
    }]}), encoding="utf-8")
    output = tmp_path / "results"
    failed = run_cli(*paths, "--model-manifest", manifest, "--output-dir", output,
                     "--split", "test", "--confirm-frozen")
    assert failed.returncode != 0
    assert "Potential data leakage for 'Augmented predictor' between augmentation and test" in failed.stderr
    assert "entry_id=1" in failed.stderr and "pair_id=1" in failed.stderr
    assert not (output / "run_metadata.json").exists()


def test_real_cli_with_single_class_and_missing_optional_experiments(tmp_path, split_frame):
    data = {}
    for split in ("train", "val", "test"):
        frame = split_frame(split, labels=(0, 0) if split == "test" else (0, 1, 0, 1))
        data[split] = tmp_path / f"{split}.parquet"
        frame.to_parquet(data[split], index=False)
    train = pd.read_parquet(data["train"])
    classifier = make_pipeline(CountVectorizer(), DummyClassifier(strategy="prior"))
    classifier.fit(train["html"], train["label"])
    joblib.dump(classifier, tmp_path / "model.joblib")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": [{
        "model_name": "Predictor", "model_path": "model.joblib", "input_column": "html",
        "feature_type": "word", "augmentation": "original", "score_method": "predict_proba",
    }]}), encoding="utf-8")
    output = tmp_path / "results"
    args = ("--train-data", data["train"], "--val-data", data["val"], "--test-data", data["test"],
            "--model-manifest", manifest, "--experiments", tmp_path / "missing.csv", "--output-dir", output,
            "--split", "test", "--confirm-frozen")
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    comparison = read_json(output / "metrics" / "metrics.json")
    assert comparison["data_source"] == "real"
    row, = comparison["models"]
    assert row["n_samples"] == 2 and row["positives"] == 0 and row["recall"] is None
    assert row["roc_auc"] is None and row["average_precision"] is None
    assert "single class" in result.stderr
    status = read_json(output / "charts" / "chart_status.json")["charts"]
    assert "Optional validation experiment" in status["ablation/ablation_study.png"]["reason"]
    for name in ("roc_curves.png", "precision_recall_curves.png", "attack_category_performance.png"):
        assert status[name]["status"] == "skipped" and not (output / "charts" / name).exists()

    contaminated = pd.read_parquet(data["test"])
    contaminated.loc[0, "pair_id"] = train.loc[0, "pair_id"]
    contaminated.to_parquet(data["test"], index=False)
    failed = run_cli(*args)
    assert failed.returncode != 0
    assert "Potential data leakage" in failed.stderr and "pair_id=1" in failed.stderr
    assert read_json(output / "run_metadata.json")["run_id"] == comparison["run_id"]

    diagnostic = run_cli(*args, "--allow-leakage")
    assert diagnostic.returncode == 0, diagnostic.stderr
    validation = read_json(output / "metrics" / "data_validation.json")
    assert validation["has_leakage"]
    assert "Leakage diagnostic" in (output / "reports" / "evaluation_summary.md").read_text(encoding="utf-8")
    changed = read_json(output / "run_metadata.json")
    assert changed["run_id"] != comparison["run_id"]
    fingerprint = next(row for row in changed["input_fingerprints"] if row["path"] == str(data["test"]))
    assert fingerprint["sha256"] == sha256(data["test"].read_bytes()).hexdigest()


def test_team_pilot_joblib_preserves_clip_and_validation_leaves_test_unopened(tmp_path, split_frame):
    source = tmp_path / "source"
    package = source / "training"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "pilot_data.py").write_text(
        "from evaluation.src.demo import clip_documents as fixture_clip\n"
        "def clip_documents(texts, limit):\n"
        "    return fixture_clip(texts, limit)\n", encoding="utf-8",
    )
    bundle = tmp_path / "pilot"
    bundle.mkdir()
    train = split_frame("train").loc[:, ["entry_id", "pair_id", "label", "markdown"]]
    train["markdown"] = ["blue reference notes", "amber marker", "blue entries", "amber category"]
    val = split_frame("val").loc[:, list(train.columns)]
    val["markdown"] = ["blue notes", "amber marker validation", "blue " + "x" * 90 + " amber middle " + "x" * 90
                       + " blue index", "amber category validation"]
    train.to_parquet(tmp_path / "train.parquet", index=False)
    val.to_parquet(tmp_path / "val.parquet", index=False)
    (tmp_path / "test.parquet").write_bytes(b"test should never be opened")
    (bundle / "config.json").write_text(json.dumps({
        "dataset": "team_parquet", "view": "markdown", "source_splits": ["train.parquet", "val.parquet"],
        "paired": True, "runs": ["A"], "train_pages": 2, "validation_pages": 4, "max_chars": 48,
        "train_ids": train["entry_id"].tolist()[:2],
    }), encoding="utf-8")
    (bundle / "metrics.csv").write_text(
        "run,rows,threshold\nA_keyword,4,1.0\nA_tfidf_logistic,4,0.5\n", encoding="utf-8",
    )
    env = {"PYTHONPATH": os.pathsep.join((str(source), str(REPO)))}
    fit = subprocess.run(
        [sys.executable, "-c", """
import joblib
import pandas as pd
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from training.pilot_data import clip_documents

train = pd.read_parquet(sys.argv[1]).iloc[:2]
model = Pipeline([
    ('clip', FunctionTransformer(clip_documents, kw_args={'limit': 48})),
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50_000)),
    ('classifier', LogisticRegression(max_iter=1000)),
]).fit(train['markdown'], train['label'])
joblib.dump(model, sys.argv[2])
val = pd.read_parquet(sys.argv[3])
print(*model.predict_proba(val['markdown'])[:, 1])
""", str(tmp_path / "train.parquet"), str(bundle / "tfidf_logistic.joblib"), str(tmp_path / "val.parquet")],
        env={**os.environ, **env}, cwd=REPO, capture_output=True, text=True, timeout=30,
    )
    assert fit.returncode == 0, fit.stderr
    output = tmp_path / "out"
    result = run_cli(
        "--train-data", tmp_path / "train.parquet", "--val-data", tmp_path / "val.parquet",
        "--test-data", tmp_path / "test.parquet", "--pilot-model-dir", bundle,
        "--output-dir", output, "--batch-size", 1, extra_env=env,
    )
    assert result.returncode == 0, result.stderr
    run = read_json(output / "run_metadata.json")
    assert run["evaluation_split"] == "val" and not run["is_final_test"] and run["test_samples"] is None
    assert "test" not in run["input_paths"]
    scores = pd.read_csv(output / "metrics" / "predictions.csv")
    assert scores["entry_id"].tolist() == val["entry_id"].tolist()
    np.testing.assert_allclose(scores["score"], [float(score) for score in fit.stdout.split()])
    assert scores["n_chars"].max() > 48 and scores["latency_ms"].gt(0).all()
    groups = read_json(output / "robustness" / "generalization_summary.json")["models"]["A_tfidf_logistic"]
    assert groups["domains"]["status"] == "unavailable"


def test_cli_demands_freeze_before_reading_final_test_paths():
    result = run_cli("--split", "test", "--test-data", "unavailable.parquet")
    assert result.returncode == 2 and "requires --confirm-frozen" in result.stderr
