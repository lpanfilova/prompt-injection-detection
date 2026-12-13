"""Run the classical comparison grid (PLAN section 7.1, task P2-04).

Usage::

    python -m training.train --config training/configs/classical.yaml               # Person 1's splits
    python -m training.train --config training/configs/classical.yaml --data dev    # BrowseSafe++ file 0
    python -m training.train --config training/configs/classical.yaml --data fixture  # CI, seconds

The grid is 3 models x 2 feature types x 2 text views x 2 training sets (24
configurations) plus the keyword baseline on each view. For every
configuration it:

1. fits on the training pages (full text, never cut),
2. scores the validation pages and fixes the threshold there (lowest score
   with validation FPR <= 1%),
3. writes ``<results>/classical/<run_id>/predictions.csv`` (PLAN 6.4 columns,
   ids and scores only) and ``top_ngrams.csv`` for Logistic Regression,
4. saves the model folder (``model.joblib`` + ``model_card.json``) under
   ``training/artifacts/models/classical/<run_id>/`` (git-ignored),
5. logs HParams, validation metrics and a PR curve to TensorBoard under
   ``training/runs/<run_id>/`` (git-ignored),
6. appends one row to ``training/results/experiments.csv`` (written last, so a
   row means the configuration finished).

Runs are **resumable**: a ``run_id`` that already has a row in
``experiments.csv`` is skipped unless ``--force`` is given. Configurations on
the original training set run first; augmented ones are skipped with a log line
while ``train_augmented`` does not exist. The models of one feature setting
share a single fitted vectorizer, so each text is vectorized once per feature
type. The test split is never read.

Nothing is uploaded unless ``--push`` is given (it then needs ``HF_TOKEN`` and
``HF_MODEL_REPO``; the repo must exist).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from training.classical import RunConfig, TrainResult, fit_features, for_inference, top_ngrams, train_one
from training.data_sources import REPO_ROOT, SplitData, describe, load_splits
from training.detector import save_sklearn_model
from training.logs import EXPERIMENT_COLUMNS, append_experiment, score_one_by_one, write_predictions
from training.metrics import THRESHOLD_POLICY
from training.model_card import git_sha

DEFAULT_CONFIG = REPO_ROOT / "training" / "configs" / "classical.yaml"
"""The comparison grid's config file."""


def log(message: str) -> None:
    """Print a progress line immediately (also when output goes to a file)."""
    print(message, flush=True)


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Read ``KEY=value`` lines from ``.env`` into the environment (existing values win)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the YAML config and fill in defaults.

    Keys: ``seed``, ``n_jobs``, ``data``, ``max_pairs``, ``latency_sample``,
    ``top_ngrams``, ``paths`` (``experiments``, ``results``, ``models``,
    ``runs``), ``grid`` (``models``, ``features``, ``views``,
    ``augmentation``), ``baselines`` (``keyword``: list of views),
    ``features`` and ``models`` (settings per name), and opt-in ``extras``.

    Raises:
        ValueError: if the config has no grid and no baselines, or an unknown key.
    """
    config = yaml.safe_load(Path(path).read_text()) or {}
    known = {"seed", "n_jobs", "data", "max_pairs", "max_val_pairs", "latency_sample", "top_ngrams",
             "paths", "grid", "baselines", "features", "models", "family", "extras"}
    unknown = set(config) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    config.setdefault("seed", 42)
    config.setdefault("n_jobs", 4)
    config.setdefault("data", "auto")
    config.setdefault("max_pairs", 0)
    config.setdefault("max_val_pairs", 0)
    config.setdefault("latency_sample", 200)
    config.setdefault("top_ngrams", 50)
    paths = {"experiments": "training/results/experiments.csv", "results": "training/results/classical",
             "models": "training/artifacts/models/classical", "runs": "training/runs"}
    paths.update(config.get("paths") or {})
    config["paths"] = {key: (REPO_ROOT / value if not Path(value).is_absolute() else Path(value))
                       for key, value in paths.items()}
    config.setdefault("grid", {})
    config.setdefault("baselines", {})
    config.setdefault("features", {})
    config.setdefault("models", {})
    config.setdefault("extras", [])
    if not (config["grid"] or config["baselines"] or config["extras"]):
        raise ValueError("The config needs a grid, baselines or extras")
    return config


def expand_grid(config: dict[str, Any]) -> list[RunConfig]:
    """List every configuration, in run order.

    Order: original training set before augmented; within each, the keyword
    baselines, then Markdown before HTML, word before character features, so
    the cheap, unblocked runs finish first. Models sharing a feature setting
    are adjacent so they can share one vectorizer.
    """
    grid, seed = config["grid"], config["seed"]
    runs = []
    augmentations = grid.get("augmentation", ["none", "augmented"])
    for augmentation in sorted(augmentations, key=lambda a: a != "none"):
        if augmentation == "none":
            for view in config["baselines"].get("keyword", []):
                runs.append(RunConfig.from_dict({"model": "keyword", "view": view, "seed": seed}))
        for view, features, model in itertools.product(
                grid.get("views", []), grid.get("features", []), grid.get("models", [])):
            runs.append(RunConfig.from_dict({
                "model": model, "features": features, "view": view, "augmentation": augmentation,
                "feature_params": config["features"].get(features), "model_params": config["models"].get(model),
                "seed": seed,
            }))
    return runs


def expand_extras(config: dict[str, Any]) -> list[RunConfig]:
    """List opt-in configurations with their per-run model overrides."""
    runs = []
    for extra in config.get("extras", []):
        model, features = extra["model"], extra["features"]
        runs.append(RunConfig.from_dict({
            **extra, "seed": config["seed"],
            "feature_params": config["features"].get(features),
            "model_params": {**config["models"].get(model, {}), **extra.get("model_params", {})},
        }))
    return runs


def finished_run_ids(path: Path) -> set[str]:
    """Run ids that already have a row in ``experiments.csv``."""
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    return set(pd.read_csv(path, usecols=["run_id"])["run_id"].astype(str))


def drop_runs(path: Path, run_ids: set[str]) -> None:
    """Remove rows of ``run_ids`` from ``experiments.csv`` (for ``--force``)."""
    if not path.is_file() or not run_ids:
        return
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame[~frame["run_id"].isin(run_ids)].to_csv(path, index=False, columns=list(EXPERIMENT_COLUMNS))


def peak_rss_mb() -> dict[str, float]:
    """Peak resident memory of this process and of finished worker processes, in MB."""
    scale = 1 / 2**20 if sys.platform == "darwin" else 1 / 2**10  # bytes on macOS, KB on Linux
    return {
        "self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
        "children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
    }


def measure_latency(pipeline, texts: list[str], sample: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Score ``sample`` validation pages one at a time, as the app would.

    Returns:
        ``(indexes, latencies_ms)`` of the timed pages.
    """
    if not sample or not texts:
        return np.array([], dtype=int), np.array([])
    rng = np.random.default_rng(seed)
    indexes = np.sort(rng.choice(len(texts), size=min(sample, len(texts)), replace=False))
    _, latencies = score_one_by_one(lambda batch: pipeline.predict_proba(batch)[:, 1],
                                    [texts[i] for i in indexes])
    return indexes, latencies


def log_tensorboard(run_dir: Path, run_id: str, config: RunConfig, result: TrainResult,
                    val_labels: np.ndarray, row: dict[str, Any]) -> bool:
    """Write HParams, validation metrics and a PR curve to ``run_dir`` for TensorBoard.

    Returns:
        ``False`` (and logs a line) when ``torch``'s TensorBoard writer is unavailable.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
        from torch.utils.tensorboard.summary import hparams
    except ImportError:
        log(f"  [{run_id}] TensorBoard logging skipped (torch/tensorboard not installed)")
        return False
    hparam_values = {"model": config.model, "features": config.features, "view": config.view,
                     "augmentation": config.augmentation}
    for key, value in {**config.model_params, **config.feature_params}.items():
        hparam_values[key] = value if isinstance(value, (int, float, str, bool)) else str(value)
    metrics = {f"hparam/{key}": float(row[key]) for key in
               ("val_recall_at_1fpr", "val_pr_auc", "val_roc_auc", "val_f1", "val_fpr", "fit_seconds")
               if row.get(key) not in (None, "")}
    domains = {"model": ["keyword", "logreg", "nb", "svm"],
               "view": ["markdown", "html"], "augmentation": ["none", "augmented"]}
    experiment, start, end = hparams(hparam_values, metrics, domains)
    run_dir.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(log_dir=str(run_dir)) as writer:
        for summary in (experiment, start, end):
            writer.file_writer.add_summary(summary)
        for key, value in metrics.items():
            writer.add_scalar(key, value)
        writer.add_pr_curve("val/pr_curve", val_labels, result.val_scores)
    return True


def run_one(config: RunConfig, split: SplitData, settings: dict[str, Any], features=None,
            force: bool = False) -> dict[str, Any]:
    """Train, evaluate, save and log one configuration; return its ``experiments.csv`` row."""
    paths, seed = settings["paths"], settings["seed"]
    run_id = config.run_id(split.tag)
    train_df = split.train_augmented if config.augmentation == "augmented" else split.train
    result = train_one(config, train_df, split.val, features=features, n_jobs=settings["n_jobs"])
    pipeline = for_inference(result.pipeline)

    val_texts = split.val[config.view].tolist()
    timed, latencies = measure_latency(pipeline, val_texts, settings["latency_sample"], seed)
    latency_column: list[float | None] = [None] * len(val_texts)
    for index, latency in zip(timed, latencies):
        latency_column[index] = float(latency)

    results_dir = paths["results"] / run_id
    write_predictions(
        results_dir / "predictions.csv", run_id=run_id, split="val",
        entry_ids=split.val["entry_id"].tolist(), labels=split.val["label"].tolist(),
        scores=result.val_scores, threshold=result.threshold, texts=val_texts,
        pair_ids=split.val["pair_id"].tolist(), latencies_ms=latency_column,
    )
    if config.model == "logreg" and settings["top_ngrams"]:
        top_ngrams(pipeline, k=settings["top_ngrams"],
                   sample_texts=train_df[config.view].tolist()).to_csv(results_dir / "top_ngrams.csv", index=False)

    metrics = result.val_metrics
    params = {**config.params(), "data": split.source, "data_tag": split.tag,
              "n_train_pairs": int(train_df["pair_id"].nunique()), "n_features": result.n_features}
    row = {
        "run_id": run_id, "family": "sklearn", "model": config.model, "view": config.view,
        "features": config.features, "augmentation": config.augmentation,
        "params_json": json.dumps(params, sort_keys=True), "cv_pr_auc": None,
        "val_roc_auc": metrics.get("roc_auc"), "val_pr_auc": metrics.get("pr_auc"),
        "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"],
        "val_recall_at_1fpr": metrics["recall_at_1fpr"], "val_fpr": metrics["fpr"],
        "threshold": result.threshold, "fit_seconds": round(result.fit_seconds, 3),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3) if len(latencies) else None,
        "p95_ms": round(float(np.percentile(latencies, 95)), 3) if len(latencies) else None,
        "n_train": result.n_train, "n_val": len(split.val), "git_sha": git_sha(),
    }
    val_metrics = {**metrics, "p50_ms": row["p50_ms"], "p95_ms": row["p95_ms"]}
    save_sklearn_model(
        paths["models"] / run_id, pipeline, name=run_id, view=config.view, threshold=result.threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=split.manifest_sha,
        val_metrics=val_metrics, params=params,
    )
    if settings.get("tensorboard", True):
        log_tensorboard(paths["runs"] / run_id, run_id, config, result,
                        split.val["label"].to_numpy(), row)
    info = {"run_id": run_id, "git_sha": row["git_sha"], "timings": result.timings, "fit_seconds": result.fit_seconds,
            "n_features": result.n_features, "peak_rss_mb": peak_rss_mb(), "data": split.source}
    (results_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    if force:
        drop_runs(paths["experiments"], {run_id})
    append_experiment(paths["experiments"], row)
    return row


def run_grid(settings: dict[str, Any], split: SplitData, force: bool = False,
             only: str | None = None, extras: bool = False) -> list[dict[str, Any]]:
    """Run every configuration that has not finished yet, sharing features between models.

    Args:
        settings: the loaded config (see :func:`load_config`).
        split: the data.
        force: rerun configurations that already have a row.
        only: run only configurations whose run id contains this text.
        extras: run the opt-in configurations instead of the comparison grid.

    Returns:
        The new ``experiments.csv`` rows.
    """
    done = finished_run_ids(settings["paths"]["experiments"])
    rows: list[dict[str, Any]] = []
    runs = expand_extras(settings) if extras else expand_grid(settings)
    skipped_aug = [r for r in runs if r.augmentation == "augmented" and split.train_augmented is None]
    if skipped_aug:
        log(f"SKIP {len(skipped_aug)} augmented configurations: train_augmented.parquet does not exist yet "
            f"(rerun the same command once Person 1 publishes it; finished runs are kept)")
    todo = [r for r in runs if r not in skipped_aug and (only is None or only in r.run_id(split.tag))
            and (force or r.run_id(split.tag) not in done)]
    log(f"{len(runs)} configurations, {len(runs) - len(todo) - len(skipped_aug)} already done, "
        f"{len(todo)} to run")
    for key, group in itertools.groupby(todo, key=lambda r: r.feature_key() if r.model != "keyword" else id(r)):
        group = list(group)
        features = None
        if group[0].model != "keyword":
            first = group[0]
            train_df = split.train_augmented if first.augmentation == "augmented" else split.train
            log(f"features {first.features} on {first.view} ({first.augmentation}): "
                f"{len(train_df)} train pages, settings {first.feature_params}")
            features = fit_features(first.feature_params, train_df[first.view].tolist(),
                                    split.val[first.view].tolist(), n_jobs=settings["n_jobs"])
            log(f"  {features.n_features} features in {features.fit_seconds:.1f}s "
                f"(+{features.val_seconds:.1f}s val), peak RSS {peak_rss_mb()['self']:.0f} MB")
        for config in group:
            start = perf_counter()
            row = run_one(config, split, settings, features=features, force=force)
            rows.append(row)
            log(f"  {row['run_id']}: recall@1%FPR={row['val_recall_at_1fpr']:.4f} "
                f"PR-AUC={row['val_pr_auc']:.4f} fit={row['fit_seconds']:.1f}s "
                f"p50={row['p50_ms']}ms total={perf_counter() - start:.1f}s "
                f"peak RSS {peak_rss_mb()['self']:.0f} MB")
        del features
        gc.collect()
    return rows


def push_outputs(settings: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Upload the new model folders, TensorBoard logs and ``experiments.csv`` to ``HF_MODEL_REPO``.

    The model repo must already exist; nothing is created. Model folders go to
    ``classical/<run_id>/``, TensorBoard logs to ``runs/<run_id>/``.
    """
    from huggingface_hub import HfApi

    repo = os.environ.get("HF_MODEL_REPO")
    if not repo:
        raise SystemExit("--push needs HF_MODEL_REPO (set it in .env)")
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    paths = settings["paths"]
    for row in rows:
        run_id = row["run_id"]
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["models"] / run_id),
                          path_in_repo=f"classical/{run_id}", commit_message=f"Add classical model {run_id}")
        if (paths["runs"] / run_id).is_dir():
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["runs"] / run_id),
                              path_in_repo=f"runs/{run_id}", commit_message=f"Add TensorBoard logs {run_id}")
    api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=str(paths["experiments"]),
                    path_in_repo="results/experiments.csv", commit_message="Update experiments.csv")
    log(f"Pushed {len(rows)} models to {repo}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.train",
        description="Run the classical comparison grid (LR / NB / calibrated SVM x word / char TF-IDF x "
        "Markdown / HTML x original / augmented, plus the keyword baseline). Each configuration is "
        "fitted on train, thresholded at 1%% validation FPR, logged to experiments.csv, predictions.csv "
        "and TensorBoard, and saved as a model folder. Finished run ids are skipped. The test split is "
        "never read. Nothing is uploaded without --push.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML config (default: training/configs/classical.yaml)")
    parser.add_argument("--data", help="auto (data/processed, else splits/v1 on HF_DATA_REPO), fixture, dev "
                        "(TEMPORARY: BrowseSafe++ file 0), a local folder, or splits/<name> "
                        "(default: the config's data, normally auto)")
    parser.add_argument("--max-pairs", type=int, help="cap the training pairs (0 = all; default from config)")
    parser.add_argument("--max-val-pairs", type=int, help="cap the validation pairs (quick checks only)")
    parser.add_argument("--n-jobs", type=int, help="worker processes (default from config)")
    parser.add_argument("--only", help="run only configurations whose run id contains this text, "
                        "such as 'logreg' or 'markdown-none'")
    parser.add_argument("--extras", action="store_true", help="run the optional extras block instead of the grid")
    parser.add_argument("--force", action="store_true", help="rerun configurations that already have a row")
    parser.add_argument("--no-tensorboard", action="store_true", help="skip TensorBoard logging")
    parser.add_argument("--experiments", type=Path, help="experiments.csv path (default from config)")
    parser.add_argument("--list", action="store_true", help="print the run ids and exit")
    parser.add_argument("--push", action="store_true",
                        help="upload model folders, TensorBoard logs and experiments.csv to HF_MODEL_REPO")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Command-line entry point: load the config and data, run the grid, optionally push.

    A config with ``family: qwen_head`` is handed to :func:`training.train_head.main`.
    """
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    if (yaml.safe_load(peek.parse_known_args(argv)[0].config.read_text()) or {}).get("family") == "qwen_head":
        from training.train_head import main as train_head_main
        return train_head_main(argv)
    args = parse_args(argv)
    load_dotenv()
    settings = load_config(args.config)
    for key, value in (("data", args.data), ("max_pairs", args.max_pairs),
                       ("max_val_pairs", args.max_val_pairs), ("n_jobs", args.n_jobs)):
        if value is not None:
            settings[key] = value
    if args.experiments:
        settings["paths"]["experiments"] = args.experiments
    settings["tensorboard"] = not args.no_tensorboard
    split = load_splits(settings["data"], settings["max_pairs"], settings["max_val_pairs"], settings["seed"])
    log(describe(split))
    if args.list:
        for config in (expand_extras(settings) if args.extras else expand_grid(settings)):
            log(config.run_id(split.tag))
        return []
    start = perf_counter()
    rows = run_grid(settings, split, force=args.force, only=args.only, extras=args.extras)
    log(f"Finished {len(rows)} configurations in {perf_counter() - start:.0f}s; "
        f"peak RSS {peak_rss_mb()} MB; results in {settings['paths']['experiments']}")
    if args.push:
        push_outputs(settings, rows)
    return rows


if __name__ == "__main__":
    main()
