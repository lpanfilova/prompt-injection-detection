"""End-to-end tests for ``python -m training.train`` on synthetic data (fixture mode).

They check the config loader, the grid order, the exact PLAN 6.4 columns of
``experiments.csv`` and ``predictions.csv``, resume behaviour, ``--force``,
loadable model folders, and that augmented runs are skipped cleanly when there
is no augmented training set.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import huggingface_hub
import pandas as pd
import pytest
import yaml

from training import train, train_head
from training.data_sources import _grouped_split, load_splits, sample_pairs, synthetic_frame
from training.detector import load_detector
from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS
from training.model_card import file_sha256


def write_config(tmp_path: Path, **overrides) -> Path:
    """Write a small grid config whose outputs all go under ``tmp_path``."""
    config = {
        "seed": 42, "n_jobs": 1, "data": "fixture", "latency_sample": 5, "top_ngrams": 5,
        "paths": {"experiments": str(tmp_path / "experiments.csv"), "results": str(tmp_path / "results"),
                  "models": str(tmp_path / "models"), "runs": str(tmp_path / "runs")},
        "grid": {"models": ["logreg", "nb"], "features": ["word"], "views": ["markdown"],
                 "augmentation": ["none", "augmented"]},
        "baselines": {"keyword": ["markdown"]},
        "features": {"word": {"min_df": 1}},
    }
    config.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_load_config_defaults_and_unknown_keys(tmp_path):
    """Missing keys get defaults; unknown top-level keys are rejected."""
    settings = train.load_config(write_config(tmp_path))
    assert settings["max_pairs"] == 0 and settings["paths"]["experiments"].name == "experiments.csv"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"grid": {"models": ["nb"]}, "learning_rate": 1}))
    with pytest.raises(ValueError):
        train.load_config(bad)


def test_default_config_has_24_configs_plus_baselines():
    """The committed config expands to the PLAN 7.1 grid: 24 configurations + 2 keyword baselines."""
    runs = train.expand_grid(train.load_config(train.DEFAULT_CONFIG))
    assert len(runs) == 26
    assert sum(r.model == "keyword" for r in runs) == 2
    # Non-augmented first, then augmented.
    flags = [r.augmentation == "augmented" for r in runs]
    assert flags == sorted(flags)
    assert len({r.run_id("x") for r in runs}) == 26


def test_end_to_end_writes_contract_files_and_resumes(tmp_path, capsys):
    """A tiny run writes the 6.4 columns, saves loadable models, then skips finished runs."""
    config = write_config(tmp_path)
    rows = train.main(["--config", str(config), "--no-tensorboard"])
    # keyword + 2 models; the 2 augmented runs exist only when the data has a train_augmented set
    assert len(rows) in (3, 5)
    experiments = pd.read_csv(tmp_path / "experiments.csv")
    assert tuple(experiments.columns) == EXPERIMENT_COLUMNS
    assert experiments["run_id"].is_unique
    assert experiments["val_fpr"].max() <= 0.01

    run_id = "fixture-logreg-word-markdown-none"
    predictions = pd.read_csv(tmp_path / "results" / run_id / "predictions.csv")
    assert tuple(predictions.columns) == PREDICTION_COLUMNS
    assert set(predictions["split"]) == {"val"}
    assert predictions["latency_ms"].notna().sum() == 5
    assert (tmp_path / "results" / run_id / "top_ngrams.csv").is_file()

    detector = load_detector(tmp_path / "models" / run_id)
    assert detector.view == "markdown" and 0 <= detector.threshold <= 1
    assert detector.card["train_manifest_sha"]
    row = experiments.set_index("run_id").loc[run_id]
    assert detector.threshold == pytest.approx(row["threshold"])

    # Second call: everything is already done.
    assert train.main(["--config", str(config), "--no-tensorboard"]) == []
    assert "0 to run" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "experiments.csv")) == len(rows)

    # --force with --only reruns one configuration without duplicating its row.
    rerun = train.main(["--config", str(config), "--no-tensorboard", "--force", "--only", "nb-word-markdown-none"])
    assert len(rerun) == 1
    after = pd.read_csv(tmp_path / "experiments.csv")
    assert len(after) == len(rows) and after["run_id"].is_unique


def test_resume_after_partial_run(tmp_path):
    """Rows already in experiments.csv are skipped; the rest run."""
    config = write_config(tmp_path)
    first = train.main(["--config", str(config), "--no-tensorboard", "--only", "keyword"])
    assert [r["run_id"] for r in first] == ["fixture-keyword-rules-markdown-none"]
    second = train.main(["--config", str(config), "--no-tensorboard"])
    assert "fixture-keyword-rules-markdown-none" not in {r["run_id"] for r in second}
    assert len(pd.read_csv(tmp_path / "experiments.csv")) == 1 + len(second)


def test_augmented_runs_skipped_without_augmented_data(tmp_path, monkeypatch, capsys):
    """When train_augmented is missing, augmented configurations are skipped with a log line."""
    real = load_splits

    def no_augmented(*args, **kwargs):
        """Load the fixture and drop its augmented set."""
        split = real(*args, **kwargs)
        split.train_augmented = None
        return split

    monkeypatch.setattr(train, "load_splits", no_augmented)
    rows = train.main(["--config", str(write_config(tmp_path)), "--no-tensorboard"])
    assert {r["augmentation"] for r in rows} == {"none"}
    assert "SKIP 2 augmented configurations" in capsys.readouterr().out


def test_tensorboard_logs_written(tmp_path):
    """TensorBoard event files land in runs/<run_id>/."""
    pytest.importorskip("torch.utils.tensorboard")
    train.main(["--config", str(write_config(tmp_path)), "--only", "logreg-word-markdown-none"])
    events = list((tmp_path / "runs" / "fixture-logreg-word-markdown-none").glob("events.out.tfevents.*"))
    assert events


def test_local_folder_source_and_max_pairs(tmp_path):
    """A local split folder loads without code changes, and --max-pairs keeps whole pairs."""
    train_df, val_df = _grouped_split(synthetic_frame(n_pairs=30), 0.3, 42)
    folder = tmp_path / "processed"
    folder.mkdir()
    train_df.to_parquet(folder / "train.parquet")
    val_df.to_parquet(folder / "val.parquet")
    split = load_splits(str(folder), max_pairs=5)
    assert split.train["pair_id"].nunique() == 5 and len(split.train) == 10
    assert split.train_augmented is None and split.tag == "processed-mp5"
    assert len(split.val) == len(val_df)
    assert not (folder / "test.parquet").exists()


def test_qwen_download_only_stages_training_and_validation_features(tmp_path, monkeypatch):
    """The pipeline's download skips held-out files and the shared index, even with a stale cache."""
    run = "clip4096-markdown"
    prefix = f"features/qwen/v1/{run}"
    allowed = {"qwen.json", "last/train.parquet", "last/val.parquet", "mean/train.parquet", "mean/val.parquet"}
    held_out = {"index.parquet", "last/test.parquet", "mean/test.parquet"}
    requested = set()
    monkeypatch.setenv("HF_DATA_REPO", "team/pid-data")

    def snapshot_download(*, allow_patterns, local_dir, **_):
        """Populate the staging folder with matched files and stale files from a previous download."""
        for relative in allowed | held_out:
            name = f"{prefix}/{relative}"
            if any(fnmatchcase(name, pattern) for pattern in allow_patterns):
                requested.add(relative)
            if relative in requested or relative in held_out:
                path = Path(local_dir) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}" if relative == "qwen.json" else relative)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    assert train.main(["--config", str(train_head.DEFAULT_CONFIG), "--features", str(tmp_path),
                       "--download", "--experiments", str(tmp_path / "experiments.csv"), "--list"]) == {"rows": []}
    assert requested == allowed
    folder = tmp_path / "v1" / run
    assert {file.relative_to(folder).as_posix() for file in folder.rglob("*") if file.is_file()} == allowed
    assert train_head.train_manifest_sha(folder, {}) == file_sha256(folder / "last/train.parquet")


def test_sample_pairs_is_deterministic():
    """Pair sampling uses seed 42 and keeps both pages of each pair."""
    frame = synthetic_frame(n_pairs=20)
    a, b = sample_pairs(frame, 7), sample_pairs(frame, 7)
    assert a["entry_id"].tolist() == b["entry_id"].tolist()
    assert (a.groupby("pair_id").size() == 2).all()
