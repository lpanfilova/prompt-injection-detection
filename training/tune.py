"""Tune the best classical configurations with pair-grouped cross-validation (PLAN 7.1, task P2-05).

Usage::

    python -m training.tune --config training/configs/tuning.yaml                    # Person 1's splits
    python -m training.tune --config training/configs/tuning.yaml --data dev --top-k 2 --folds 3
    python -m training.tune --config training/configs/tuning.yaml --data fixture       # CI, seconds

What it does:

1. **Picks the configurations.** It reads ``experiments.csv`` and takes the
   ``--top-k`` classical comparison rows of the same data (run ids
   ``<tag>-<model>-<features>-<view>-<augmentation>`` written by
   ``training.train``), ranked by validation recall at 1% FPR, then PR-AUC,
   then p95 latency (PLAN 7.4). ``--configs`` names them by hand instead.
2. **Cross-validates every grid point** of each configuration with
   ``GroupKFold`` and scores the folds by PR-AUC. The grid (PLAN 7.1) is the
   model's parameter (Logistic Regression ``C``, SVM ``C``, Naive Bayes
   ``alpha``) times ``max_features`` times ``min_df``; ``--max-trials`` samples
   a random subset per configuration (seed 42) when time is short.
   **Groups:** a pair's two pages, an augmented page and its source pair, and
   pairs that share a ``title``, ``benign_task`` or split group (when the split
   file carries those columns; see :func:`grouping_links`) always fall in the
   same fold. Those columns are only used to build the groups.
3. **Logs every trial** to ``experiments.csv`` (``cv_pr_auc`` filled, the
   validation columns empty, the trial's settings and per-fold scores in
   ``params_json``) and to TensorBoard HParams under
   ``training/runs/<tag>-tune/<trial_id>/``.
4. **Refits** each configuration's best trial on the whole training split,
   scores validation, fixes the threshold there (lowest score with FPR <= 1%),
   and writes an ``experiments.csv`` row (``<tag>-tuned-...``),
   ``predictions.csv``, a TensorBoard run and a loadable model folder under
   ``training/artifacts/models/tuning/``.
5. Writes the **top-weighted n-grams** of the best tuned Logistic Regression to
   ``training/results/top_ngrams_<run_id>.json``. That file is derived from
   gated data: git ignores it and it is flagged for review before any sharing.

**Efficiency without leakage.** Pages are tokenized (or hashed) once per view
and feature type; each fold then fits its own ``min_df``/``max_features``
column selection and IDF on its training rows only, which gives the same
matrices as fitting a ``TfidfVectorizer`` inside the fold
(:mod:`training.feature_selection` explains why). Classifier fits of all folds
and grid points run in parallel worker processes.

**Resumable:** a trial id that already has a row in ``experiments.csv`` is
skipped (``--force`` reruns), so a killed run continues where it stopped. The
test split is never read. Nothing is uploaded unless ``--push`` is given.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from training.classical import (
    FeatureMatrices,
    RunConfig,
    _positive_scores,
    build_classifier,
    for_inference,
    top_ngrams,
    train_one,
)
from training.data_sources import DEFAULT_LOCAL, REPO_ROOT, SplitData, describe, group_keys, load_splits
from training.detector import save_sklearn_model
from training.feature_selection import build_tuned_vectorizer, count_matrix, fold_matrices
from training.logs import append_experiment, write_predictions
from training.metrics import THRESHOLD_POLICY
from training.model_card import CARD_FILE, git_sha, read_model_card
from training.select_best import rank

DEFAULT_CONFIG = REPO_ROOT / "training" / "configs" / "tuning.yaml"
"""The tuning config file."""

CLASSICAL_MODELS = ("logreg", "nb", "svm")
"""Models that can be tuned (the keyword baseline has no parameters)."""

MODEL_PARAMETER = {"logreg": "C", "svm": "C", "nb": "alpha"}
"""The classifier parameter searched for each model."""

DEFAULT_SEARCH: dict[str, list] = {
    "logreg": [0.1, 1, 10, 100, 300, 1000],
    "svm": [0.01, 0.1, 1, 10, 30, 100],
    "nb": [0.01, 0.1, 0.5, 1],
    "max_features": [50_000, 200_000],
    "min_df": [2, 5],
}
"""The PLAN 7.1 search grid with wider C ranges for LR and SVM."""

GROUP_COLUMNS = ("group_id", "split_group", "group", "title", "benign_task")
"""Split-file columns that tie pairs together for grouping (never model inputs)."""


def log(message: str) -> None:
    """Print a progress line immediately (also when output goes to a file)."""
    print(message, flush=True)


# --------------------------------------------------------------------------- config


def load_tuning_config(path: str | Path) -> dict[str, Any]:
    """Read the tuning YAML and fill in defaults.

    Keys: ``base_config`` (the comparison config whose ``features``/``models``
    settings are reused), ``seed``, ``n_jobs``, ``data``, ``max_pairs``,
    ``folds``, ``top_k``, ``max_trials``, ``latency_sample``, ``top_ngrams``,
    ``configs`` (optional fixed list), ``search``, opt-in ``extras`` search overrides, and ``paths``
    (``experiments``, ``results``, ``models``, ``runs``, ``top_ngrams``).

    Raises:
        ValueError: on an unknown key or an unknown model in ``search``.
    """
    from training.train import expand_extras, load_config

    config = yaml.safe_load(Path(path).read_text()) or {}
    known = {"base_config", "family", "seed", "n_jobs", "data", "max_pairs", "cv_max_pairs", "folds", "top_k",
             "max_trials",
             "latency_sample", "top_ngrams", "configs", "search", "paths", "extras"}
    unknown = set(config) - known
    if unknown:
        raise ValueError(f"Unknown tuning config keys: {sorted(unknown)}")
    base_path = Path(config.get("base_config", "training/configs/classical.yaml"))
    base = load_config(base_path if base_path.is_absolute() else REPO_ROOT / base_path)
    settings: dict[str, Any] = {
        "seed": 42, "n_jobs": 8, "data": "auto", "max_pairs": 0, "folds": 5, "top_k": 3, "max_trials": 0,
        "latency_sample": 200, "top_ngrams": 50, "configs": [], "cv_max_pairs": 0,
    }
    settings.update({k: v for k, v in config.items() if k not in ("search", "paths", "base_config", "family")})
    search = {**DEFAULT_SEARCH, **(config.get("search") or {})}
    bad = set(search) - set(DEFAULT_SEARCH)
    if bad:
        raise ValueError(f"Unknown search keys: {sorted(bad)}")
    settings["search"] = search
    settings["features"] = base["features"]
    settings["models"] = base["models"]
    settings["extra_configs"] = {run.run_id(): run for run in expand_extras(base)}
    settings["extras"] = config.get("extras") or {}
    paths = {"experiments": "training/results/experiments.csv", "results": "training/results/tuning",
             "models": "training/artifacts/models/tuning", "runs": "training/runs",
             "top_ngrams": "training/results"}
    paths.update(config.get("paths") or {})
    settings["paths"] = {key: (Path(value) if Path(value).is_absolute() else REPO_ROOT / value)
                         for key, value in paths.items()}
    return settings


# --------------------------------------------------------------------------- trials


@dataclass(frozen=True)
class Trial:
    """One grid point of one configuration.

    Attributes:
        model: ``logreg``, ``nb`` or ``svm``.
        features: a name in the config's ``features``, such as ``char`` or ``htmlstruct``.
        view: ``markdown`` or ``html``.
        augmentation: ``none`` or ``augmented``.
        max_features: columns kept (``None`` keeps all).
        min_df: smallest document frequency kept.
        param: the classifier parameter's name (``C`` or ``alpha``).
        value: its value.
    """

    model: str
    features: str
    view: str
    augmentation: str
    max_features: int | None
    min_df: int
    param: str
    value: float

    @property
    def config_name(self) -> str:
        """The comparison configuration, such as ``logreg-char-html-none``."""
        return f"{self.model}-{self.features}-{self.view}-{self.augmentation}"

    def trial_id(self, tag: str) -> str:
        """Readable unique id, such as ``dev0-tune-logreg-char-html-none-mf200k-md2-C10``."""
        features = "all" if self.max_features is None else (
            f"{self.max_features // 1000}k" if self.max_features % 1000 == 0 else str(self.max_features))
        return f"{tag}-tune-{self.config_name}-mf{features}-md{self.min_df}-{self.param}{self.value:g}"

    @property
    def count_key(self) -> tuple[str, str, str]:
        """Trials with the same key share one count matrix."""
        return self.features, self.view, self.augmentation

    @property
    def feature_key(self) -> tuple[str, str, str, int | None, int]:
        """Trials with the same key share the fold matrices."""
        return self.features, self.view, self.augmentation, self.max_features, self.min_df


def parse_config_name(name: str) -> tuple[str, str, str, str]:
    """Split ``logreg-char-html-none`` (optionally prefixed by a data tag) into its four parts.

    Raises:
        ValueError: if the name has no known model.
    """
    match = re.search(r"(?:^|-)(logreg|nb|svm)-([^-]+)-(markdown|html)-(none|augmented)$", name)
    if not match:
        raise ValueError(f"Cannot read configuration {name!r}; expected <model>-<features>-<view>-<augmentation>")
    return match.group(1), match.group(2), match.group(3), match.group(4)


def comparison_rows(experiments: pd.DataFrame, tag: str) -> pd.DataFrame:
    """The classical comparison rows of one data tag (``<tag>-<model>-<features>-<view>-<aug>``)."""
    pattern = rf"^{re.escape(tag)}-(?:logreg|nb|svm)-[^-]+-(?:markdown|html)-(?:none|augmented)$"
    keep = experiments["run_id"].astype(str).str.match(pattern) & experiments["val_recall_at_1fpr"].notna()
    return experiments[keep]


def trial_tag(tag: str, cv_max_pairs: int = 0) -> str:
    """Prefix of trial ids: the data tag, plus ``-cv<N>`` when cross-validation uses ``N`` pairs.

    Trials run on a different number of pairs get different ids, so a resumed
    run never mixes them.
    """
    return f"{tag}-cv{cv_max_pairs}" if cv_max_pairs else tag


def cv_frames(split: SplitData, cv_max_pairs: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The training pages cross-validation uses: all, or ``cv_max_pairs`` random pairs (seeded).

    The augmented set keeps only rows of the chosen pairs (or made from their pages).
    The refit always uses every training page.
    """
    from training.data_sources import restrict_augmented, sample_pairs

    if not cv_max_pairs:
        return split.train, split.train_augmented
    train = sample_pairs(split.train, cv_max_pairs, seed)
    augmented = None if split.train_augmented is None else restrict_augmented(split.train_augmented, train)
    return train, augmented


def comparison_tag(tag: str) -> str:
    """The data tag without the ``-mp<N>``/``-vp<N>`` suffixes that ``--max-pairs`` adds."""
    return re.sub(r"(-(?:mp|vp)\d+)+$", "", tag)


def top_configs(experiments_path: Path, tag: str, k: int, *, exclude=()) -> list[str]:
    """Return the ``k`` best comparison configurations of ``tag`` (PLAN 7.4 order).

    Raises:
        SystemExit: when ``experiments.csv`` has no comparison rows for ``tag``.
    """
    from training.select_best import read_experiments

    if not experiments_path.is_file():
        raise SystemExit(f"{experiments_path} does not exist; run training.train first or pass --configs")
    rows = comparison_rows(read_experiments(experiments_path), tag)
    rows = rows[~rows["run_id"].isin(f"{tag}-{name}" for name in exclude)]
    if rows.empty:
        raise SystemExit(f"No comparison rows for data tag {tag!r} in {experiments_path}; run "
                         f"`python -m training.train --data ...` first, or pass --configs")
    ranked = rank(rows)
    return [str(run_id)[len(tag) + 1:] for run_id in ranked["run_id"].head(k)]


def expand_trials(config_names: list[str], search: dict[str, list], max_trials: int = 0,
                  seed: int = 42, *, extras: dict[str, dict] | None = None) -> list[Trial]:
    """List every trial of every configuration, in run order.

    Trials sharing count matrices are adjacent. With ``max_trials`` > 0, each
    configuration keeps a random subset of that size (seeded, so a rerun picks
    the same trials and resumes cleanly).
    """
    trials: list[Trial] = []
    for name in config_names:
        model, features, view, augmentation = parse_config_name(name)
        grid_search = {**search, **(extras or {}).get(features, {})}
        param = MODEL_PARAMETER[model]
        grid = [Trial(model, features, view, augmentation, None if mf in (None, 0) else int(mf), int(md),
                      param, float(value))
                for mf, md, value in itertools.product(
                    grid_search["max_features"], grid_search["min_df"], grid_search[model])]
        if max_trials and max_trials < len(grid):
            rng = np.random.default_rng(seed)
            chosen = sorted(rng.choice(len(grid), size=max_trials, replace=False))
            grid = [grid[i] for i in chosen]
        trials.extend(grid)
    order = {key: index for index, key in enumerate(dict.fromkeys(t.count_key for t in trials))}
    return sorted(trials, key=lambda t: (order[t.count_key], t.max_features or 0, t.min_df))


# --------------------------------------------------------------------------- groups and folds


def grouping_file(data: str) -> Path | None:
    """Return the training split file that may hold grouping columns, or ``None``.

    ``dev`` uses the BrowseSafe++ file 0 cache; ``auto``, a local folder and
    ``splits/<name>`` use their ``train.parquet`` (downloaded files come from
    the Hugging Face cache). The synthetic fixture has none.
    """
    if data == "fixture":
        return None
    if data == "dev":
        from training.dev_data import DEFAULT_CACHE

        return DEFAULT_CACHE if DEFAULT_CACHE.is_file() else None
    if data == "auto":
        local = DEFAULT_LOCAL / "train.parquet"
        if local.is_file():
            return local
        data = "splits/v1"
    if data.startswith("splits/"):
        repo = os.environ.get("HF_DATA_REPO")
        if not repo:
            return None
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo, f"{data}/train.parquet", repo_type="dataset",
                                    token=os.environ.get("HF_TOKEN") or None))
    path = Path(data) / "train.parquet"
    return path if path.is_file() else None


def grouping_links(path: Path | None) -> pd.DataFrame | None:
    """Read ``pair_id`` and the :data:`GROUP_COLUMNS` present in a split file (for grouping only).

    Returns:
        A frame with ``pair_id`` and those columns, or ``None`` when the file
        has none of them. ``pair_id`` is derived from ``entry_id`` when absent.
    """
    if path is None:
        return None
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    columns = [c for c in GROUP_COLUMNS if c in names]
    if not columns:
        return None
    ids = ["pair_id"] if "pair_id" in names else ["entry_id"]
    frame = pq.read_table(path, columns=ids + columns).to_pandas()
    if "pair_id" not in frame.columns:
        frame["pair_id"] = frame["entry_id"].astype(str).str.replace(r"_(malicious|benign)$", "", regex=True)
    return frame[["pair_id", *columns]].astype(str)


def cv_groups(train_df: pd.DataFrame, links: pd.DataFrame | None = None) -> np.ndarray:
    """Return a group number per training row for ``GroupKFold``.

    Rows of one pair share a group; an augmented row joins its source page's
    pair (:func:`training.data_sources.group_keys`); and pairs linked by any
    non-empty value in ``links`` (same ``title``, ``benign_task`` or split
    group) are merged with a small union-find.
    """
    pairs = group_keys(train_df)
    if links is None or links.empty:
        return pd.factorize(pd.Series(pairs))[0]
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        """Find a node's root, compressing the path."""
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    present = set(pairs)
    value_columns = [c for c in links.columns if c != "pair_id"]
    for record in links[links["pair_id"].isin(present)].itertuples(index=False):
        root = find(f"p:{record[0]}")
        for column, value in zip(value_columns, record[1:]):
            if value and value not in ("nan", "None"):
                parent[find(f"{column}:{value}")] = root
    return pd.factorize(pd.Series([find(f"p:{pair}") for pair in pairs]))[0]


def make_folds(groups: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split row indexes into ``n_folds`` ``GroupKFold`` folds (deterministic).

    Raises:
        ValueError: with fewer groups than folds.
    """
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise ValueError(f"{n_groups} groups cannot fill {n_folds} folds")
    splitter = GroupKFold(n_splits=n_folds)
    return list(splitter.split(np.zeros(len(groups)), groups=groups))


# --------------------------------------------------------------------------- cross-validation


def _fit_fold(trial: Trial, model_params: dict[str, Any], seed: int, fold: int, x_train, y_train,
              groups_train, x_held_out, y_held_out) -> dict[str, Any]:
    """Fit one trial on one fold and score the held-out part (runs in a worker process)."""
    config = RunConfig(trial.model, trial.features, trial.view, trial.augmentation, {},
                       {**model_params, trial.param: trial.value}, seed)
    classifier = build_classifier(config, groups_train, y_train, n_jobs=1)
    start = perf_counter()
    classifier.fit(x_train, y_train)
    scores = _positive_scores(classifier, x_held_out)
    seconds = perf_counter() - start
    return {"trial": trial, "fold": fold, "pr_auc": float(average_precision_score(y_held_out, scores)),
            "seconds": seconds}


def trial_model_params(trial: Trial, settings: dict[str, Any]) -> dict[str, Any]:
    """Return the model defaults and overrides for this tuning candidate."""
    extra = settings.get("extra_configs", {}).get(trial.config_name)
    return extra.model_params if extra is not None else settings["models"].get(trial.model, {})


def log_trial_tensorboard(run_dir: Path, trial: Trial, cv_pr_auc: float, fold_scores: list[float],
                          fit_seconds: float) -> bool:
    """Write one trial's HParams (and per-fold PR-AUC) for TensorBoard's HParams view.

    Returns:
        ``False`` when ``torch``'s TensorBoard writer is unavailable.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
        from torch.utils.tensorboard.summary import hparams
    except ImportError:
        return False
    values = {"model": trial.model, "features": trial.features, "view": trial.view,
              "augmentation": trial.augmentation, "max_features": int(trial.max_features or 0),
              "min_df": trial.min_df, trial.param: trial.value}
    metrics = {"hparam/cv_pr_auc": cv_pr_auc, "hparam/cv_pr_auc_std": float(np.std(fold_scores)),
               "hparam/fit_seconds": fit_seconds}
    domains = {"model": list(CLASSICAL_MODELS), "view": ["markdown", "html"],
               "augmentation": ["none", "augmented"]}
    experiment, start, end = hparams(values, metrics, domains)
    run_dir.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(log_dir=str(run_dir)) as writer:
        for summary in (experiment, start, end):
            writer.file_writer.add_summary(summary)
        for key, value in metrics.items():
            writer.add_scalar(key, value)
        for fold, score in enumerate(fold_scores):
            writer.add_scalar("cv/fold_pr_auc", score, fold)
    return True


def trial_row(trial: Trial, tag: str, split: SplitData, settings: dict[str, Any], fold_scores: list[float],
              fold_seconds: list[float], n_train: int, feature_seconds: float) -> dict[str, Any]:
    """Build the ``experiments.csv`` row of a finished trial (validation columns stay empty)."""
    params = {
        "stage": "cv", "config": trial.config_name, "trial": asdict(trial), "seed": settings["seed"],
        "model_params": {**trial_model_params(trial, settings), trial.param: trial.value},
        "feature_params": {**settings["features"].get(trial.features, {}), "min_df": trial.min_df,
                           "max_features": trial.max_features, "selection": "per-fold"},
        "folds": len(fold_scores), "fold_pr_auc": [round(s, 6) for s in fold_scores],
        "cv_pr_auc_std": round(float(np.std(fold_scores)), 6),
        "fold_fit_seconds": [round(s, 3) for s in fold_seconds],
        "feature_seconds_share": round(feature_seconds, 3),
        "data": split.source, "data_tag": split.tag, "grouping": settings.get("grouping", "pair_id"),
        "cv_max_pairs": settings.get("cv_max_pairs", 0),
    }
    return {
        "run_id": trial.trial_id(tag), "family": "sklearn", "model": trial.model, "view": trial.view,
        "features": trial.features, "augmentation": trial.augmentation,
        "params_json": json.dumps(params, sort_keys=True), "cv_pr_auc": round(float(np.mean(fold_scores)), 6),
        "fit_seconds": round(float(np.sum(fold_seconds)), 3), "n_train": n_train, "git_sha": git_sha(),
    }


def finished_ids(path: Path) -> set[str]:
    """Run ids that already have a row in ``experiments.csv``."""
    from training.train import finished_run_ids

    return finished_run_ids(path)


def run_cv(settings: dict[str, Any], split: SplitData, trials: list[Trial], links: pd.DataFrame | None,
           force: bool = False, tensorboard: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cross-validate every unfinished trial and append its row as soon as all its folds finish.

    Returns:
        ``(rows, timings)``: the new ``experiments.csv`` rows and a timing summary
        (count matrices, fold matrices, per-trial fold fits, wall time).
    """
    from joblib import Parallel, delayed

    from training.train import drop_runs

    paths, seed = settings["paths"], settings["seed"]
    tag = trial_tag(split.tag, settings["cv_max_pairs"])
    cv_train, cv_augmented = cv_frames(split, settings["cv_max_pairs"], seed)
    temp_folder = paths["models"].parent / "joblib_tmp"  # on disk, not /dev/shm (RAM) on Linux
    temp_folder.mkdir(parents=True, exist_ok=True)
    done = set() if force else finished_ids(paths["experiments"])
    todo = [t for t in trials if t.trial_id(tag) not in done]
    log(f"{len(trials)} trials, {len(trials) - len(todo)} already done, {len(todo)} to run "
        f"({settings['folds']} folds each, n_jobs={settings['n_jobs']})")
    timings: dict[str, Any] = {"counts": {}, "folds": {}, "trials": {}}
    rows: list[dict[str, Any]] = []
    start_all = perf_counter()
    min_df_floor = max(1, min((trial.min_df for trial in todo), default=1))
    counts, previous_key = None, None
    for count_key, count_group in itertools.groupby(todo, key=lambda t: t.count_key):
        count_group = list(count_group)
        features, view, augmentation = count_key
        train_df = cv_augmented if augmentation == "augmented" else cv_train
        if train_df is None:
            log(f"SKIP {len(count_group)} trials on {features}/{view}/augmented: train_augmented does not exist")
            continue
        labels = train_df["label"].to_numpy().astype(int)
        groups = cv_groups(train_df, links)
        folds = make_folds(groups, settings["folds"])
        params = settings["features"][features]
        texts = train_df[view].tolist()
        raw_params = params["raw"] if params.get("vectorizer") == "html" else params
        raw_key = (repr(sorted(raw_params.items())), view, augmentation)
        start = perf_counter()
        if raw_key != previous_key:
            counts = None
            counts = count_matrix(raw_params, texts, min_df=min_df_floor, n_jobs=settings["n_jobs"])
            previous_key = raw_key
        count_seconds = perf_counter() - start
        html = None
        start = perf_counter()
        if params.get("vectorizer") == "html":
            from training.html_features import build_html_content

            steps = build_html_content(params.get("content", {})).named_steps
            html = steps["vectorize"], steps["parse"].transform(texts)
        extract_seconds = perf_counter() - start
        key_name = "-".join(count_key)
        timings["counts"][key_name] = {"seconds": round(count_seconds, 2), "shape": list(counts.shape),
                                       "nnz": int(counts.nnz), "pages": len(train_df),
                                       "groups": int(len(np.unique(groups))),
                                       "html_extract_seconds": round(extract_seconds, 3)}
        log(f"counts {key_name}: {counts.shape[0]} pages x {counts.shape[1]} columns, nnz={counts.nnz:,} "
            f"in {count_seconds:.1f}s; {len(np.unique(groups))} groups")
        per_count_share = (count_seconds + extract_seconds) / len(count_group)
        for feature_key, feature_group in itertools.groupby(count_group, key=lambda t: t.feature_key):
            feature_group = list(feature_group)
            start = perf_counter()
            matrices = [fold_matrices(counts, train_index, held_index, min_df=feature_key[4],
                                      max_features=feature_key[3], html=html) for train_index, held_index in folds]
            fold_seconds = perf_counter() - start
            feature_name = f"{key_name}-mf{feature_key[3] or 'all'}-md{feature_key[4]}"
            timings["folds"][feature_name] = {"seconds": round(fold_seconds, 2),
                                              "columns": [int(m[0].shape[1]) for m in matrices]}
            log(f"  folds {feature_name}: {[m[0].shape[1] for m in matrices]} columns in {fold_seconds:.1f}s; "
                f"{len(feature_group)} trials x {len(folds)} folds")
            share = per_count_share + fold_seconds / max(len(feature_group), 1)
            tasks = (
                delayed(_fit_fold)(trial, trial_model_params(trial, settings), seed, fold,
                                   matrices[fold][0], labels[train_index], groups[train_index],
                                   matrices[fold][1], labels[held_index])
                for trial in feature_group for fold, (train_index, held_index) in enumerate(folds)
            )
            results: dict[Trial, dict[int, dict[str, Any]]] = {}
            parallel = Parallel(n_jobs=settings["n_jobs"], return_as="generator_unordered",
                                temp_folder=str(temp_folder), max_nbytes="1M")
            for result in parallel(tasks):
                per_trial = results.setdefault(result["trial"], {})
                per_trial[result["fold"]] = result
                if len(per_trial) < len(folds):
                    continue
                trial = result["trial"]
                scores = [per_trial[f]["pr_auc"] for f in range(len(folds))]
                seconds = [per_trial[f]["seconds"] for f in range(len(folds))]
                row = trial_row(trial, tag, split, settings, scores, seconds, len(train_df), share)
                if tensorboard:
                    log_trial_tensorboard(paths["runs"] / f"{split.tag}-tune" / row["run_id"], trial,
                                          row["cv_pr_auc"], scores, row["fit_seconds"])
                if force:
                    drop_runs(paths["experiments"], {row["run_id"]})
                append_experiment(paths["experiments"], row)
                rows.append(row)
                timings["trials"][row["run_id"]] = {"fold_seconds": [round(s, 3) for s in seconds],
                                                    "feature_share_seconds": round(share, 3)}
                log(f"    {row['run_id']}: cv PR-AUC={row['cv_pr_auc']:.4f} "
                    f"(+/-{np.std(scores):.4f}) fits={row['fit_seconds']:.1f}s")
            del matrices
    timings["cv_wall_seconds"] = round(perf_counter() - start_all, 2)
    return rows, timings


# --------------------------------------------------------------------------- refit


def best_trials(experiments_path: Path, trials: list[Trial], tag: str) -> dict[str, tuple[Trial, float]]:
    """Return, per configuration, the trial with the highest ``cv_pr_auc`` among those logged.

    Ties go to fewer ``max_features``, then the larger ``min_df`` (the smaller
    model), then grid order.
    """
    from training.select_best import read_experiments

    frame = read_experiments(experiments_path).set_index("run_id")
    best: dict[str, tuple[Trial, float, tuple]] = {}
    for index, trial in enumerate(trials):
        trial_id = trial.trial_id(tag)
        if trial_id not in frame.index or pd.isna(frame.loc[trial_id, "cv_pr_auc"]):
            continue
        score = float(frame.loc[trial_id, "cv_pr_auc"])
        key = (-score, trial.max_features or 10**12, -trial.min_df, index)
        current = best.get(trial.config_name)
        if current is None or key < current[2]:
            best[trial.config_name] = (trial, score, key)
    return {name: (trial, score) for name, (trial, score, _) in best.items()}


def tuned_run_config(trial: Trial, settings: dict[str, Any]) -> RunConfig:
    """The :class:`RunConfig` of a trial, with its tuned feature and model settings."""
    feature_params = {**settings["features"].get(trial.features, {}), "min_df": trial.min_df,
                      "max_features": trial.max_features}
    if feature_params.get("vectorizer") in {"hashing", "html"}:
        feature_params["selection"] = "column_selector"
    return RunConfig(trial.model, trial.features, trial.view, trial.augmentation, feature_params,
                     {**trial_model_params(trial, settings), trial.param: trial.value}, settings["seed"])


def fit_tuned(config: RunConfig, train_df: pd.DataFrame, val_df: pd.DataFrame, n_jobs: int = 1):
    """Fit a tuned configuration on ``train_df``, score ``val_df`` and fix the threshold there.

    Returns:
        A :class:`training.classical.TrainResult` whose pipeline takes raw text.
    """
    params = config.feature_params
    vectorizer = build_tuned_vectorizer(params, min_df=int(params.get("min_df", 2)),
                                        max_features=params.get("max_features"), n_jobs=n_jobs)
    start = perf_counter()
    x_train = vectorizer.fit_transform(train_df[config.view].tolist())
    fit_seconds = perf_counter() - start
    start = perf_counter()
    x_val = vectorizer.transform(val_df[config.view].tolist())
    features = FeatureMatrices(vectorizer, x_train, x_val, fit_seconds, perf_counter() - start)
    return train_one(config, train_df, val_df, features=features, n_jobs=n_jobs)


def write_top_ngrams(path: Path, run_id: str, table: pd.DataFrame) -> Path:
    """Write the n-gram table as JSON with a review flag (derived from gated data; git-ignored)."""
    payload = {
        "run_id": run_id,
        "derived_from_gated_data": True,
        "review_before_sharing": "These n-grams come from BrowseSafe++ pages (gated). Git ignores this "
                                 "file; a person must review it before it is committed, shown in the app "
                                 "or uploaded.",
        "git_sha": git_sha(),
        "ngrams": table.to_dict(orient="records"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def refit_row(run_id: str, config: RunConfig, result, split: SplitData, train_df: pd.DataFrame,
              cv_pr_auc: float | None, latencies: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
    """Build the ``experiments.csv`` row of a refitted configuration."""
    metrics = result.val_metrics
    params = {**config.params(), "stage": "refit", "data": split.source, "data_tag": split.tag,
              "n_train_pairs": int(train_df["pair_id"].nunique()), "n_features": result.n_features, **extra}
    return {
        "run_id": run_id, "family": "sklearn", "model": config.model, "view": config.view,
        "features": config.features, "augmentation": config.augmentation,
        "params_json": json.dumps(params, sort_keys=True), "cv_pr_auc": cv_pr_auc,
        "val_roc_auc": metrics.get("roc_auc"), "val_pr_auc": metrics.get("pr_auc"),
        "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"],
        "val_recall_at_1fpr": metrics["recall_at_1fpr"], "val_fpr": metrics["fpr"],
        "threshold": result.threshold, "fit_seconds": round(result.fit_seconds, 3),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3) if len(latencies) else None,
        "p95_ms": round(float(np.percentile(latencies, 95)), 3) if len(latencies) else None,
        "n_train": result.n_train, "n_val": len(split.val), "git_sha": git_sha(),
    }


def refit_best(settings: dict[str, Any], split: SplitData, trials: list[Trial], force: bool = False,
               tensorboard: bool = True) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Refit each configuration's best trial on all training pages and evaluate it on validation.

    Returns:
        ``(rows, seconds)``: the new ``experiments.csv`` rows and the refit time per run id.
    """
    from training.train import drop_runs, log_tensorboard, measure_latency

    paths, tag = settings["paths"], split.tag
    done = set() if force else finished_ids(paths["experiments"])
    rows, seconds = [], {}
    cv_tag = trial_tag(tag, settings["cv_max_pairs"])
    for name, (trial, cv_score) in best_trials(paths["experiments"], trials, cv_tag).items():
        run_id = f"{tag}-tuned-{name}"
        source_trial = trial.trial_id(cv_tag)
        model_dir = paths["models"] / run_id
        if (run_id in done and (model_dir / "model.joblib").is_file() and (model_dir / CARD_FILE).is_file()
                and read_model_card(model_dir)["params"].get("source_trial") == source_trial):
            log(f"refit {run_id}: already done")
            continue
        train_df = split.train_augmented if trial.augmentation == "augmented" else split.train
        config = tuned_run_config(trial, settings)
        start = perf_counter()
        result = fit_tuned(config, train_df, split.val, n_jobs=settings["n_jobs"])
        pipeline = for_inference(result.pipeline)
        val_texts = split.val[config.view].tolist()
        timed, latencies = measure_latency(pipeline, val_texts, settings["latency_sample"], settings["seed"])
        latency_column: list[float | None] = [None] * len(val_texts)
        for index, latency in zip(timed, latencies):
            latency_column[index] = float(latency)
        write_predictions(
            paths["results"] / run_id / "predictions.csv", run_id=run_id, split="val",
            entry_ids=split.val["entry_id"].tolist(), labels=split.val["label"].tolist(),
            scores=result.val_scores, threshold=result.threshold, texts=val_texts,
            pair_ids=split.val["pair_id"].tolist(), latencies_ms=latency_column,
        )
        extra = {"source_trial": source_trial, "folds": settings["folds"],
                 "cv_max_pairs": settings["cv_max_pairs"]}
        row = refit_row(run_id, config, result, split, train_df, cv_score, latencies, extra)
        save_sklearn_model(
            model_dir, pipeline, name=run_id, view=config.view, threshold=result.threshold,
            threshold_policy=THRESHOLD_POLICY, train_manifest_sha=split.manifest_sha,
            val_metrics={**result.val_metrics, "p50_ms": row["p50_ms"], "p95_ms": row["p95_ms"]},
            params=json.loads(row["params_json"]),
        )
        if tensorboard:
            log_tensorboard(paths["runs"] / run_id, run_id, config, result, split.val["label"].to_numpy(), row)
        if force or run_id in done:
            drop_runs(paths["experiments"], {run_id})
        append_experiment(paths["experiments"], row)
        rows.append(row)
        seconds[run_id] = round(perf_counter() - start, 2)
        log(f"refit {run_id} ({source_trial}): recall@1%FPR={row['val_recall_at_1fpr']:.4f} "
            f"PR-AUC={row['val_pr_auc']:.4f} cv={cv_score:.4f} fit={row['fit_seconds']:.1f}s "
            f"p95={row['p95_ms']}ms total={seconds[run_id]:.1f}s")
    return rows, seconds


def save_best_logreg_ngrams(settings: dict[str, Any], split: SplitData, k: int) -> Path | None:
    """Write the top n-grams of the best tuned Logistic Regression of this data tag, if any.

    Falls back to the best Logistic Regression comparison model saved by
    ``training.train`` when no Logistic Regression was tuned.
    """
    from training.select_best import find_model_folder, read_experiments

    import joblib

    frame = read_experiments(settings["paths"]["experiments"])
    logreg = frame[(frame["model"] == "logreg") & frame["val_recall_at_1fpr"].notna()
                   & frame["run_id"].str.startswith(f"{split.tag}-")]
    tuned = logreg[logreg["run_id"].str.startswith(f"{split.tag}-tuned-")]
    pool = tuned if not tuned.empty else logreg
    for run_id in rank(pool)["run_id"] if not pool.empty else []:
        folder = find_model_folder(run_id, (settings["paths"]["models"],
                                            REPO_ROOT / "training" / "artifacts" / "models" / "classical"))
        if folder is None:
            continue
        pipeline = joblib.load(folder / "model.joblib")
        view = json.loads((folder / "model_card.json").read_text())["view"]
        table = top_ngrams(pipeline, k=k, sample_texts=split.train[view].tolist())
        path = write_top_ngrams(settings["paths"]["top_ngrams"] / f"top_ngrams_{run_id}.json", run_id, table)
        log(f"top n-grams of {run_id} -> {path} (git-ignored; review before sharing)")
        return path
    log("No Logistic Regression model folder found; top n-grams skipped")
    return None


def refit_from_params(params: dict[str, Any], split: SplitData, target: Path, *, name: str,
                      source_run_id: str, n_jobs: int = 1) -> Path:
    """Refit a model from an ``experiments.csv`` ``params_json`` and save it as a named folder.

    Handles both comparison rows (``training.train``) and tuned rows
    (``stage: refit``). The threshold is fixed again on ``split.val``.
    """
    config = RunConfig.from_dict({key: params[key] for key in ("model", "features", "view", "augmentation",
                                                               "feature_params", "model_params", "seed")
                                  if key in params})
    train_df = split.train_augmented if config.augmentation == "augmented" else split.train
    if train_df is None:
        raise SystemExit("The winner was trained on train_augmented, which this data source lacks")
    if params.get("stage") == "refit":
        result = fit_tuned(config, train_df, split.val, n_jobs=n_jobs)
    else:
        result = train_one(config, train_df, split.val, n_jobs=n_jobs)
    save_sklearn_model(
        target, for_inference(result.pipeline), name=name, view=config.view, threshold=result.threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=split.manifest_sha, val_metrics=result.val_metrics,
        params={**params, "source_run_id": source_run_id, "refit_data": split.source},
    )
    return target


# --------------------------------------------------------------------------- command line


def push_outputs(settings: dict[str, Any], rows: list[dict[str, Any]], tag: str) -> None:
    """Upload refitted model folders, TensorBoard logs and ``experiments.csv`` to ``HF_MODEL_REPO``.

    The repo must already exist; nothing is created. Model folders go to
    ``tuning/<run_id>/``, TensorBoard logs to ``runs/<run_id>/`` and
    ``runs/<tag>-tune/``. The n-gram file is never uploaded.
    """
    from huggingface_hub import HfApi

    repo = os.environ.get("HF_MODEL_REPO")
    if not repo:
        raise SystemExit("--push needs HF_MODEL_REPO (set it in .env)")
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    paths = settings["paths"]
    for row in rows:
        if not str(row["run_id"]).startswith(f"{tag}-tuned-"):
            continue
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["models"] / row["run_id"]),
                          path_in_repo=f"tuning/{row['run_id']}", commit_message=f"Add tuned model {row['run_id']}")
        if (paths["runs"] / row["run_id"]).is_dir():
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["runs"] / row["run_id"]),
                              path_in_repo=f"runs/{row['run_id']}", commit_message=f"Add TensorBoard {row['run_id']}")
    if (paths["runs"] / f"{tag}-tune").is_dir():
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["runs"] / f"{tag}-tune"),
                          path_in_repo=f"runs/{tag}-tune", commit_message="Add tuning HParams")
    api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=str(paths["experiments"]),
                    path_in_repo="results/experiments.csv", commit_message="Update experiments.csv")
    log(f"Pushed tuning outputs to {repo}")


def write_summary(path: Path, summary: dict[str, Any]) -> Path:
    """Append this run's timing summary to ``path`` (a JSON object with a ``runs`` list).

    It holds ids, counts and timings only (no page text), so it can be committed.
    """
    runs: list[dict[str, Any]] = []
    if path.is_file():
        try:
            runs = list(json.loads(path.read_text()).get("runs", []))
        except (ValueError, AttributeError):
            runs = []
    from datetime import datetime, timezone

    summary = {"finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **summary}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs + [summary]}, indent=2, default=str) + "\n")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.tune",
        description="Tune the top-K classical configurations from experiments.csv with pair-grouped "
        "GroupKFold cross-validation scored by PR-AUC (PLAN 7.1 grid: C / alpha x max_features x min_df). "
        "Every trial is logged to experiments.csv and TensorBoard HParams; each configuration's best trial "
        "is refitted on the training split, thresholded at 1%% validation FPR and saved as a model folder. "
        "Finished trials are skipped. The test split is never read. Nothing is uploaded without --push.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="tuning YAML (default: training/configs/tuning.yaml)")
    parser.add_argument("--data", help="auto, splits/v1, a local folder, dev (TEMPORARY: BrowseSafe++ file 0) "
                        "or fixture (default: the config's data)")
    parser.add_argument("--top-k", type=int, help="number of comparison configurations to tune (default 3)")
    parser.add_argument("--configs", help="comma-separated configurations to tune instead of the top-K, "
                        "such as 'logreg-char-html-none,svm-char-html-none'")
    parser.add_argument("--source-tag", help="data tag of the comparison rows to rank (default: this data's "
                        "tag without its -mp/-vp suffix, such as v1 or dev0)")
    parser.add_argument("--folds", type=int, help="GroupKFold folds (default 5)")
    parser.add_argument("--max-trials", type=int, help="random subset of grid points per configuration "
                        "(seed 42; 0 = all trials in the configured grid)")
    parser.add_argument("--max-pairs", type=int, help="cap the training pairs for CV and refit (0 = all)")
    parser.add_argument("--cv-max-pairs", type=int, help="cross-validate on this many random training pairs "
                        "(seed 42) to save time and memory; the refit still uses every pair (0 = all)")
    parser.add_argument("--max-features", help="override the max_features grid, such as '50000,200000'")
    parser.add_argument("--min-df", help="override the min_df grid, such as '2,5'")
    parser.add_argument("--n-jobs", type=int, help="worker processes (default from config)")
    parser.add_argument("--experiments", type=Path, help="experiments.csv to read and append to")
    parser.add_argument("--stage", choices=("all", "cv", "refit"), default="all",
                        help="cv: trials only; refit: refit best trials already logged; all: both (default)")
    parser.add_argument("--top-ngrams", type=int, help="n-grams per direction for the best Logistic "
                        "Regression (0 = skip). Written to the git-ignored training/results/top_ngrams_<run_id>.json")
    parser.add_argument("--force", action="store_true", help="rerun trials and refits that already have rows")
    parser.add_argument("--no-tensorboard", action="store_true", help="skip TensorBoard logging")
    parser.add_argument("--list", action="store_true", help="print the trial ids and exit")
    parser.add_argument("--push", action="store_true",
                        help="upload tuned model folders, TensorBoard logs and experiments.csv to HF_MODEL_REPO")
    return parser.parse_args(argv)


def _int_list(text: str) -> list[int]:
    """Parse ``'50000,200000'`` into integers (``0``/``all`` means no limit)."""
    return [0 if part.strip() in ("0", "all") else int(part) for part in text.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Command-line entry point: pick configurations, cross-validate, refit, write the summary."""
    from training.train import load_dotenv, peak_rss_mb

    args = parse_args(argv)
    load_dotenv()
    settings = load_tuning_config(args.config)
    for key, value in (("data", args.data), ("top_k", args.top_k), ("folds", args.folds),
                       ("max_trials", args.max_trials), ("max_pairs", args.max_pairs), ("n_jobs", args.n_jobs),
                       ("cv_max_pairs", args.cv_max_pairs),
                       ("top_ngrams", args.top_ngrams)):
        if value is not None:
            settings[key] = value
    for key, value in (("max_features", args.max_features), ("min_df", args.min_df)):
        if value:
            settings["search"][key] = _int_list(value)
            settings["extras"] = {name: {**search, key: settings["search"][key]}
                                  for name, search in settings["extras"].items()}
    if args.experiments:
        settings["paths"]["experiments"] = args.experiments
    tensorboard = not args.no_tensorboard

    start = perf_counter()
    split = load_splits(settings["data"], settings["max_pairs"], 0, settings["seed"])
    load_seconds = perf_counter() - start
    log(describe(split))
    if args.configs:
        names = [c.strip() for c in args.configs.split(",") if c.strip()]
    elif settings["configs"]:
        names = list(settings["configs"])
    else:
        names = top_configs(settings["paths"]["experiments"], args.source_tag or comparison_tag(split.tag),
                            settings["top_k"], exclude=settings["extra_configs"])
    names = ["-".join(parse_config_name(n)) for n in names]
    trials = expand_trials(names, settings["search"], settings["max_trials"], settings["seed"],
                           extras=settings["extras"])
    log(f"Configurations: {names}")
    if args.list:
        for trial in trials:
            log(trial.trial_id(trial_tag(split.tag, settings["cv_max_pairs"])))
        return {"trials": [t.trial_id(trial_tag(split.tag, settings["cv_max_pairs"])) for t in trials]}

    links = grouping_links(grouping_file(settings["data"]))
    settings["grouping"] = ("pair_id + " + "/".join(c for c in links.columns if c != "pair_id")
                            if links is not None else "pair_id")
    log(f"CV groups: {settings['grouping']}")
    summary: dict[str, Any] = {"tag": split.tag, "data": split.source, "configs": names,
                               "n_trials": len(trials), "folds": settings["folds"], "n_jobs": settings["n_jobs"],
                               "search": settings["search"], "grouping": settings["grouping"],
                               "n_train": len(split.train), "n_val": len(split.val),
                               "load_seconds": round(load_seconds, 2), "git_sha": git_sha()}
    if any(trial.features in settings["extras"] for trial in trials):
        summary["extras_search"] = {trial.features: settings["extras"][trial.features] for trial in trials
                                    if trial.features in settings["extras"]}
    rows: list[dict[str, Any]] = []
    if args.stage in ("all", "cv"):
        cv_rows, timings = run_cv(settings, split, trials, links, force=args.force, tensorboard=tensorboard)
        rows += cv_rows
        summary["cv"] = timings
    if args.stage in ("all", "refit"):
        refit_rows, refit_seconds = refit_best(settings, split, trials, force=args.force, tensorboard=tensorboard)
        rows += refit_rows
        summary["refit_seconds"] = refit_seconds
        if settings["top_ngrams"]:
            path = save_best_logreg_ngrams(settings, split, settings["top_ngrams"])
            summary["top_ngrams_file"] = (str(path.relative_to(REPO_ROOT)) if path and path.is_relative_to(REPO_ROOT)
                                          else str(path) if path else None)
    summary["total_seconds"] = round(perf_counter() - start, 2)
    summary["peak_rss_mb"] = peak_rss_mb()
    summary_path = settings["paths"]["results"] / f"{split.tag}-tune" / "summary.json"
    write_summary(summary_path, summary)
    log(f"Done in {summary['total_seconds']:.0f}s: {len(rows)} new rows in {settings['paths']['experiments']}; "
        f"summary {summary_path}")
    if args.push:
        push_outputs(settings, rows, split.tag)
    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    main()
