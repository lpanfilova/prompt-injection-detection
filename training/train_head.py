"""Train the PyTorch head on frozen Qwen features and run its ablations (PLAN 7.2, task P2-07).

Usage::

    python -m training.train --config training/configs/qwen_head.yaml          # dispatches here
    python -m training.train_head --config training/configs/qwen_head.yaml     # the same
    python -m training.train_head --features <run folder> --feature-kind mean --only main

The features come from ``python -m training.qwen_embed`` (task P2-06): one
vector per page, the final-token state (``last``) and the mean over tokens
(``mean``), stored as described in :mod:`training.qwen_features`. Training
runs on the CPU in seconds: every split is loaded once into in-memory tensors
and mini-batches are sliced from them (no ``DataLoader``).

**The head** (:func:`training.head.build_head`)::

    LayerNorm(h) -> Linear(h, 256) -> GELU -> Dropout(0.2) -> Linear(256, 1) -> sigmoid

``BCEWithLogitsLoss`` with ``pos_weight = n_benign / n_injected`` on the
training pages, AdamW (learning rate 1e-3, weight decay 1e-2), batch size 64,
seed 42. After every epoch the validation PR-AUC is computed; training stops
when it has not improved for 5 epochs and the weights of the best epoch are
restored. Validation pages only choose the epoch and the threshold; the head
is never fitted on them. The threshold is the lowest validation score with a
validation false-positive rate of at most 1% (:mod:`training.metrics`).

**Runs** (one ``experiments.csv`` row each, family ``qwen_head``), from the
config's ``ablations``:

* ``main``: the MLP on ``clip`` final-token features, all training pairs.
* ablation 1, ``head``: a plain logistic layer (``LayerNorm -> Linear(h, 1)``) instead of the MLP.
* ablation 2, ``windows``: the main recipe on ``windows`` features, only if a
  ``windows*`` feature folder exists next to the ``clip`` one; otherwise it is
  skipped with a log line (``qwen_embed`` does not implement windows yet).
* ablation 3, ``pooling``: mean-over-tokens instead of final-token features.
* ablation 4, ``learning_curve``: 25% and 50% of the training *pairs* (the
  100% point is ``main``). Pairs are drawn with one seed-42 permutation, so
  both pages of a pair stay together and the 25% sample is inside the 50% one.

For every run it writes ``predictions.csv`` on validation (PLAN 6.4 columns,
ids and scores only) under ``training/results/qwen_head/<run_id>/``, a model
folder (``head.pt``, ``qwen.json``, ``model_card.json``) under
``training/artifacts/models/qwen_head/<run_id>/``, and TensorBoard logs
(train and validation loss, validation PR-AUC and ROC-AUC per epoch, the
validation PR curve and HParams) under ``training/runs/<run_id>/``. The
learning curve also goes to ``training/results/qwen_head/learning_curve.csv``
and to TensorBoard as ``learning_curve/val_pr_auc`` against the training-pair
count. All of these folders are git-ignored; ``experiments.csv`` is committed.

The best full-data ``clip`` run (validation recall at 1% FPR, then PR-AUC,
PLAN 7.4) is copied to ``training/artifacts/models/qwen-head/``, which
``training.detector.load_detector`` loads (Qwen itself is only loaded on the
first ``score`` call). Runs whose ``run_id`` already has a row in
``experiments.csv`` are skipped unless ``--force``. The test split is never
read. Nothing is uploaded unless ``--push`` is given.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from training.data_sources import REPO_ROOT
from training.logs import EXPERIMENT_COLUMNS, append_experiment, write_predictions
from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
from training.model_card import file_sha256, git_sha, write_model_card
from training.qwen_encoder import QWEN_FILE, write_qwen_config
from training.qwen_features import INDEX_FILE, KINDS, SHARD_DIR, load_feature_frame

DEFAULT_CONFIG = REPO_ROOT / "training" / "configs" / "qwen_head.yaml"
"""The head's config file."""

DEFAULT_FEATURES = REPO_ROOT / "training" / "artifacts" / "qwen_features"
"""Parent folder of the feature runs written by ``python -m training.qwen_embed``."""

FAMILY = "qwen_head"
"""``family`` value of the head's rows in ``experiments.csv``."""

CARD_FAMILY = "qwen-head"
"""``family`` in ``model_card.json``; tells ``load_detector`` to build a ``QwenHeadDetector``."""

HUB_FEATURES_PREFIX = "features/qwen"
"""Folder of the features in the private dataset repo (matches ``qwen_embed.HUB_PREFIX``)."""

TRAIN_SPLIT, VAL_SPLIT = "train", "val"
"""The only splits this module reads. The test split belongs to P3-06."""


def log(message: str) -> None:
    """Print a progress line immediately (also when output goes to a file)."""
    print(message, flush=True)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class HeadRun:
    """One configuration to train.

    Attributes:
        name: short label of the ablation (``main``, ``head-linear``, ...).
        head: ``mlp`` or ``linear``.
        kind: feature type, ``last`` or ``mean``.
        fraction: share of training pairs used (0 < fraction <= 1).
        features_dir: the feature run folder to read.
        ablation: which PLAN 7.2 ablation this row belongs to (``main``, ``head``,
            ``windows``, ``pooling`` or ``learning_curve``).
    """

    name: str
    head: str
    kind: str
    fraction: float
    features_dir: Path
    ablation: str

    def run_id(self, tag: str, feature_run: str) -> str:
        """Stable id, such as ``qwen_head-v1-clip4096-markdown-last-mlp-p100``."""
        return f"{FAMILY}-{tag}-{feature_run}-{self.kind}-{self.head}-p{round(self.fraction * 100):d}"


def load_config(path: str | Path) -> dict[str, Any]:
    """Read ``qwen_head.yaml`` and fill in defaults.

    Keys: ``family`` (must be ``qwen_head``), ``seed``, ``features`` (a run
    folder, or a parent folder searched for ``feature_tag/feature_run``),
    ``feature_tag``, ``feature_run``, ``feature_kind``, ``head`` (``kind``,
    ``width``, ``dropout``), ``train`` (``lr``, ``weight_decay``,
    ``batch_size``, ``max_epochs``, ``patience``), ``ablations``,
    ``model_name`` and ``paths`` (``experiments``, ``results``, ``models``, ``runs``).

    Raises:
        ValueError: on an unknown key or a family other than ``qwen_head``.
    """
    config = yaml.safe_load(Path(path).read_text()) or {}
    known = {"family", "seed", "features", "feature_tag", "feature_run", "feature_kind", "download",
             "head", "train", "ablations", "model_name", "paths"}
    unknown = set(config) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if config.get("family", FAMILY) != FAMILY:
        raise ValueError(f"{path} is not a {FAMILY} config (family={config.get('family')!r})")
    config["family"] = FAMILY
    config.setdefault("seed", 42)
    config.setdefault("features", str(DEFAULT_FEATURES.relative_to(REPO_ROOT)))
    config.setdefault("feature_tag", "v1")
    config.setdefault("feature_run", "clip4096-markdown")
    config.setdefault("feature_kind", "last")
    config.setdefault("download", False)
    config["head"] = {"kind": "mlp", "width": 256, "dropout": 0.2, **(config.get("head") or {})}
    config["train"] = {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 64, "max_epochs": 200, "patience": 5,
                       **(config.get("train") or {})}
    config["ablations"] = {"head": ["linear"], "pooling": True, "learning_curve": [0.25, 0.5],
                           "windows": True, **(config.get("ablations") or {})}
    config.setdefault("model_name", "qwen-head")
    paths = {"experiments": "training/results/experiments.csv", "results": "training/results/qwen_head",
             "models": "training/artifacts/models", "runs": "training/runs"}
    paths.update(config.get("paths") or {})
    config["paths"] = {key: _abs(value) for key, value in paths.items()}
    return config


def _abs(path: str | Path) -> Path:
    """Resolve a config path against the repository root (absolute paths are kept)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


# --------------------------------------------------------------------------- features


def is_feature_run(folder: Path) -> bool:
    """True if ``folder`` looks like a feature run folder (``qwen.json`` plus shards or consolidated files)."""
    return (folder / QWEN_FILE).is_file() and (
        (folder / SHARD_DIR).is_dir() or any((folder / kind).is_dir() for kind in KINDS))


def download_features(tag: str, feature_run: str, dest: Path, repo: str | None = None) -> Path:
    """Download ``features/qwen/<tag>/<feature_run>/`` from the private dataset repo ``HF_DATA_REPO``.

    Fetch the encoder config and consolidated train and validation features
    into ``dest/<tag>/<feature_run>/`` (git-ignored). The shared page index
    contains held-out metadata and is unnecessary for training. ``HF_TOKEN``
    is read from the environment.

    Returns:
        The local run folder.

    Raises:
        SystemExit: if ``HF_DATA_REPO`` is unset.
    """
    from huggingface_hub import snapshot_download

    repo = repo or os.environ.get("HF_DATA_REPO")
    if not repo:
        raise SystemExit("--download needs HF_DATA_REPO (set it in .env)")
    prefix = f"{HUB_FEATURES_PREFIX}/{tag}/{feature_run}"
    staging = dest / "_hub"
    files = [f"{kind}/{split}.parquet" for kind in KINDS for split in (TRAIN_SPLIT, VAL_SPLIT)]
    files.append(QWEN_FILE)
    snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=[f"{prefix}/{name}" for name in files],
                      local_dir=str(staging), token=os.environ.get("HF_TOKEN") or None)
    target = dest / tag / feature_run
    if not is_feature_run(target):
        for name in files:
            source = staging / prefix / name
            if source.is_file():
                output = target / name
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, output)
    log(f"downloaded hf://datasets/{repo}/{prefix} -> {target}")
    return target


def resolve_features(path: str | Path, tag: str, feature_run: str, download: bool = False) -> Path:
    """Find the feature run folder: ``path`` itself, or ``path/<tag>/<feature_run>``.

    Args:
        path: a run folder or a parent folder (such as ``training/artifacts/qwen_features``).
        tag: data name in the parent layout (``v1``).
        feature_run: run name in the parent layout (``clip4096-markdown``).
        download: fetch the folder from ``HF_DATA_REPO`` when it is missing locally.

    Raises:
        FileNotFoundError: if no features are found and ``download`` is off.
    """
    path = _abs(path)
    for candidate in (path, path / tag / feature_run):
        if is_feature_run(candidate):
            return candidate
    if download:
        return download_features(tag, feature_run, path)
    raise FileNotFoundError(
        f"no Qwen features in {path} or {path / tag / feature_run}; run python -m training.qwen_embed, "
        f"pass --features <run folder>, or add --download to fetch {HUB_FEATURES_PREFIX}/{tag}/{feature_run} "
        "from HF_DATA_REPO")


def windows_sibling(clip_dir: Path) -> Path | None:
    """Return a ``windows*`` feature folder next to the ``clip`` one with the same view, if any."""
    view = clip_dir.name.rsplit("-", 1)[-1]
    for candidate in sorted(clip_dir.parent.glob(f"windows*-{view}")):
        if is_feature_run(candidate):
            return candidate
    return None


def read_feature_settings(features_dir: Path) -> dict[str, Any]:
    """Read the feature run's ``qwen.json`` (model, revision, policy, view, data provenance)."""
    return json.loads((features_dir / QWEN_FILE).read_text())


def data_tag(features_dir: Path, settings: dict[str, Any]) -> str:
    """Short data name for run ids: ``qwen.json``'s ``data.tag``, else the parent folder name."""
    return str((settings.get("data") or {}).get("tag") or features_dir.parent.name)


def train_manifest_sha(features_dir: Path, settings: dict[str, Any]) -> str:
    """Use the recorded data hash, local index hash, or downloaded training feature hash."""
    shas = (settings.get("data") or {}).get("file_sha256") or {}
    if shas.get("manifest") or shas.get("train"):
        return str(shas.get("manifest") or shas.get("train"))
    index = features_dir / INDEX_FILE
    if index.is_file():
        return file_sha256(index)
    for kind in KINDS:
        train_file = features_dir / kind / f"{TRAIN_SPLIT}.parquet"
        if train_file.is_file():
            return file_sha256(train_file)
    return "unknown"


@dataclass
class SplitFeatures:
    """One split's features held in memory.

    Attributes:
        meta: index rows (``entry_id``, ``pair_id``, ``label``, ``n_tokens``, ``truncated``, ...).
        X: ``(n, hidden_size)`` float32 matrix in ``meta`` order.
    """

    meta: pd.DataFrame
    X: np.ndarray

    @property
    def y(self) -> np.ndarray:
        """0/1 labels as an int array."""
        return self.meta["label"].to_numpy(dtype=int)

    def subset(self, mask: np.ndarray) -> "SplitFeatures":
        """Return the rows where ``mask`` is true."""
        return SplitFeatures(self.meta[mask].reset_index(drop=True), self.X[mask])


def load_split(features_dir: Path, split: str, kind: str) -> SplitFeatures:
    """Load the train or validation features of one kind (never the test split).

    Raises:
        ValueError: if asked for any split other than ``train`` or ``val``.
    """
    if split not in (TRAIN_SPLIT, VAL_SPLIT):
        raise ValueError(f"train_head only reads train and val, not {split!r} (P3-06 owns test)")
    meta, X = load_feature_frame(features_dir, split, kind)
    if not len(meta):
        raise FileNotFoundError(f"no {split!r} pages in {features_dir}")
    return SplitFeatures(meta, X)


def subsample_pairs(meta: pd.DataFrame, fraction: float, seed: int = 42) -> np.ndarray:
    """Boolean mask keeping ``fraction`` of the pairs, so both pages of a pair stay together.

    The sorted pair ids are shuffled once with ``seed`` and the first
    ``ceil(fraction * n_pairs)`` are kept, so smaller samples are nested in
    larger ones (the 25% pairs are part of the 50% pairs).
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    pairs = np.array(sorted(meta["pair_id"].astype(str).unique()))
    if fraction >= 1:
        return np.ones(len(meta), dtype=bool)
    order = np.random.default_rng(seed).permutation(len(pairs))
    keep = set(pairs[order[: max(1, math.ceil(fraction * len(pairs)))]])
    return meta["pair_id"].astype(str).isin(keep).to_numpy()


# --------------------------------------------------------------------------- training


@dataclass
class FitResult:
    """Output of :func:`fit_head`.

    Attributes:
        head: the trained module with the best epoch's weights, in eval mode.
        head_config: :func:`training.head.build_head` arguments (saved in ``head.pt``).
        val_scores: sigmoid scores of the validation pages at the best epoch.
        best_epoch: 1-based epoch with the highest validation PR-AUC.
        epochs_run: epochs trained before stopping.
        history: per epoch, ``train_loss``, ``val_loss``, ``val_pr_auc`` and ``val_roc_auc``.
        fit_seconds: wall time of the training loop.
        pos_weight: the ``BCEWithLogitsLoss`` positive-class weight used.
    """

    head: Any
    head_config: dict[str, Any]
    val_scores: np.ndarray
    best_epoch: int
    epochs_run: int
    history: list[dict[str, float]] = field(default_factory=list)
    fit_seconds: float = 0.0
    pos_weight: float = 1.0

    @property
    def seconds_per_epoch(self) -> float:
        """Mean wall time per epoch."""
        return self.fit_seconds / max(self.epochs_run, 1)


def set_seed(seed: int) -> None:
    """Seed NumPy and torch and make torch use deterministic CPU kernels."""
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_head(train: SplitFeatures, val: SplitFeatures, head_settings: dict[str, Any],
             train_settings: dict[str, Any], seed: int = 42, writer=None) -> FitResult:
    """Train one head on in-memory features with early stopping on validation PR-AUC.

    Args:
        train: training features (the only rows the weights are fitted on).
        val: validation features (used to pick the epoch, never fitted on).
        head_settings: ``kind`` (``mlp`` or ``linear``), ``width``, ``dropout``.
        train_settings: ``lr``, ``weight_decay``, ``batch_size``, ``max_epochs``, ``patience``.
        seed: seeds torch and the batch order.
        writer: optional TensorBoard ``SummaryWriter`` for per-epoch curves.

    Returns:
        A :class:`FitResult` with the best epoch's weights restored.
    """
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from torch import nn

    from training.head import build_head

    set_seed(seed)
    X_train = torch.from_numpy(np.ascontiguousarray(train.X, dtype=np.float32))
    y_train = torch.from_numpy(train.y.astype(np.float32))
    X_val = torch.from_numpy(np.ascontiguousarray(val.X, dtype=np.float32))
    y_val_np = val.y
    y_val = torch.from_numpy(y_val_np.astype(np.float32))

    n_pos = float(train.y.sum())
    n_neg = float(len(train.y) - n_pos)
    pos_weight = n_neg / n_pos if n_pos and n_neg else 1.0
    config = {"hidden_size": int(train.X.shape[1]), "kind": head_settings.get("kind", "mlp"),
              "width": int(head_settings.get("width", 256)), "dropout": float(head_settings.get("dropout", 0.2))}
    head = build_head(**config)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(train_settings["lr"]),
                                  weight_decay=float(train_settings["weight_decay"]))
    batch_size = int(train_settings["batch_size"])
    patience = int(train_settings["patience"])
    max_epochs = int(train_settings["max_epochs"])
    generator = torch.Generator().manual_seed(seed)
    both_classes = 0 < y_val_np.sum() < len(y_val_np)

    best = {"pr_auc": -1.0, "epoch": 0, "state": None, "scores": None}
    history: list[dict[str, float]] = []
    start = perf_counter()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        head.train()
        order = torch.randperm(len(X_train), generator=generator)
        total, seen = 0.0, 0
        for begin in range(0, len(order), batch_size):
            index = order[begin:begin + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(X_train[index]).reshape(-1), y_train[index])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
            seen += len(index)
        head.eval()
        with torch.inference_mode():
            val_logits = head(X_val).reshape(-1)
            val_loss = float(loss_fn(val_logits, y_val))
            scores = torch.sigmoid(val_logits).numpy().astype(float)
        pr_auc = float(average_precision_score(y_val_np, scores)) if both_classes else float("nan")
        roc_auc = float(roc_auc_score(y_val_np, scores)) if both_classes else float("nan")
        history.append({"epoch": epoch, "train_loss": total / max(seen, 1), "val_loss": val_loss,
                        "val_pr_auc": pr_auc, "val_roc_auc": roc_auc})
        if writer is not None:
            writer.add_scalar("loss/train", total / max(seen, 1), epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("val/pr_auc", pr_auc, epoch)
            writer.add_scalar("val/roc_auc", roc_auc, epoch)
        if pr_auc > best["pr_auc"] or best["state"] is None:
            best = {"pr_auc": pr_auc, "epoch": epoch, "state": copy.deepcopy(head.state_dict()), "scores": scores}
        elif epoch - best["epoch"] >= patience:
            break
    fit_seconds = perf_counter() - start
    head.load_state_dict(best["state"])
    head.eval()
    return FitResult(head=head, head_config=config, val_scores=best["scores"], best_epoch=best["epoch"],
                     epochs_run=epoch, history=history, fit_seconds=fit_seconds, pos_weight=pos_weight)


# --------------------------------------------------------------------------- saving and logging


def save_model_folder(model_dir: Path, result: FitResult, *, name: str, view: str, kind: str,
                      features_dir: Path, feature_settings: dict[str, Any], threshold: float,
                      val_metrics: dict[str, Any], params: dict[str, Any], manifest_sha: str) -> Path:
    """Write ``head.pt``, ``qwen.json`` and ``model_card.json`` so ``load_detector`` can load the head.

    ``qwen.json`` is the feature run's own ``qwen.json`` (model, pinned
    revision, ``clip`` policy and token budget, end-of-text token, dtype) with
    ``pooling`` set to the feature kind the head was trained on, so the
    detector computes exactly the same features at inference.
    """
    from training.head import save_head

    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)
    save_head(model_dir, result.head, result.head_config)
    qwen = {**feature_settings, "pooling": kind, "hidden_size": result.head_config["hidden_size"],
            "features_dir": str(features_dir.relative_to(REPO_ROOT)) if features_dir.is_relative_to(REPO_ROOT)
            else str(features_dir)}
    write_qwen_config(model_dir, qwen)
    write_model_card(model_dir, name=name, family=CARD_FAMILY, view=view, threshold=threshold,
                     threshold_policy=THRESHOLD_POLICY, train_manifest_sha=manifest_sha,
                     val_metrics=val_metrics, params=params)
    return model_dir


def log_tensorboard_summary(writer, run: HeadRun, result: FitResult, val: SplitFeatures,
                            row: dict[str, Any]) -> None:
    """Add the validation PR curve and the HParams entry (settings plus final metrics) to a run's writer."""
    from torch.utils.tensorboard.summary import hparams

    writer.add_pr_curve("val/pr_curve", val.y, result.val_scores, global_step=result.best_epoch)
    hparam_values = {"head": run.head, "features": run.kind, "fraction": float(run.fraction),
                     "ablation": run.ablation, "policy": str(row["features"]).split("-")[1]}
    metrics = {f"hparam/{key}": float(row[key]) for key in
               ("val_recall_at_1fpr", "val_pr_auc", "val_roc_auc", "val_f1", "val_fpr", "fit_seconds")
               if row.get(key) not in (None, "") and not (isinstance(row[key], float) and math.isnan(row[key]))}
    metrics["hparam/best_epoch"] = float(result.best_epoch)
    domains = {"head": ["mlp", "linear"], "features": list(KINDS)}
    for summary in hparams(hparam_values, metrics, domains):
        writer.file_writer.add_summary(summary)
    for key, value in metrics.items():
        writer.add_scalar(key, value)


def finished_run_ids(path: Path) -> set[str]:
    """Run ids that already have a row in ``experiments.csv``."""
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    return set(pd.read_csv(path, usecols=["run_id"])["run_id"].astype(str))


def drop_runs(path: Path, run_ids: set[str]) -> None:
    """Remove the rows of ``run_ids`` from ``experiments.csv`` (for ``--force``)."""
    if not path.is_file() or not run_ids:
        return
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame[~frame["run_id"].isin(run_ids)].to_csv(path, index=False, columns=list(EXPERIMENT_COLUMNS))


def read_experiment_rows(path: Path, run_ids: list[str]) -> list[dict[str, Any]]:
    """Read back the ``experiments.csv`` rows of ``run_ids`` (for runs finished in an earlier session)."""
    if not path.is_file():
        return []
    frame = pd.read_csv(path)
    return frame[frame["run_id"].isin(run_ids)].to_dict("records")


# --------------------------------------------------------------------------- runs


def plan_runs(config: dict[str, Any], features_dir: Path, only: str | None = None) -> list[HeadRun]:
    """List the main run and the ablations from the config, in run order.

    The windows ablation is added only if a ``windows*`` feature folder sits
    next to ``features_dir``; otherwise a log line says it was skipped.
    ``only`` keeps the runs whose ``name`` or ``ablation`` equals it.
    """
    kind, head = config["feature_kind"], config["head"]["kind"]
    ablations = config["ablations"]
    runs = [HeadRun("main", head, kind, 1.0, features_dir, "main")]
    for other in ablations.get("head") or []:
        if other != head:
            runs.append(HeadRun(f"head-{other}", other, kind, 1.0, features_dir, "head"))
    if ablations.get("windows"):
        windows = windows_sibling(features_dir)
        if windows is None:
            log(f"SKIP ablation 2 (clip vs windows): no windows*-<view> feature folder next to {features_dir} "
                "(python -m training.qwen_embed implements clip only)")
        else:
            runs.append(HeadRun("windows", head, kind, 1.0, windows, "windows"))
    if ablations.get("pooling"):
        other = "mean" if kind == "last" else "last"
        runs.append(HeadRun(f"pooling-{other}", head, other, 1.0, features_dir, "pooling"))
    for fraction in ablations.get("learning_curve") or []:
        if float(fraction) < 1:
            runs.append(HeadRun(f"curve-{round(float(fraction) * 100):d}", head, kind, float(fraction),
                                features_dir, "learning_curve"))
    if only:
        runs = [r for r in runs if only in (r.name, r.ablation)]
    return runs


def run_one(run: HeadRun, config: dict[str, Any], cache: dict, force: bool = False,
            tensorboard: bool = True) -> dict[str, Any]:
    """Train, threshold, save and log one configuration; return its ``experiments.csv`` row.

    ``cache`` holds the loaded splits keyed by ``(features_dir, split, kind)``
    so ablations that share features read them once.
    """
    paths, seed = config["paths"], config["seed"]
    settings = read_feature_settings(run.features_dir)
    tag = data_tag(run.features_dir, settings)
    run_id = run.run_id(tag, run.features_dir.name)

    def get(split: str) -> SplitFeatures:
        """Load (once) one split of this run's features."""
        key = (str(run.features_dir), split, run.kind)
        if key not in cache:
            cache[key] = load_split(run.features_dir, split, run.kind)
        return cache[key]

    full_train, val = get(TRAIN_SPLIT), get(VAL_SPLIT)
    train = full_train.subset(subsample_pairs(full_train.meta, run.fraction, seed))

    writer = None
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        run_dir = paths["runs"] / run_id
        if run_dir.exists():
            shutil.rmtree(run_dir)
        writer = SummaryWriter(log_dir=str(run_dir))
    try:
        result = fit_head(train, val, {**config["head"], "kind": run.head}, config["train"], seed=seed,
                          writer=writer)
        threshold = threshold_at_fpr(val.y, result.val_scores)
        metrics = compute_metrics(val.y, result.val_scores, threshold, pair_ids=val.meta["pair_id"].tolist())
        view = str(settings.get("view", "markdown"))
        policy = f"{settings.get('policy', 'clip')}{settings.get('max_tokens', '')}"
        params = {
            "ablation": run.ablation, "name": run.name, "head": result.head_config, "train": config["train"],
            "seed": seed, "feature_kind": run.kind, "fraction": run.fraction,
            "n_train_pairs": int(train.meta["pair_id"].nunique()), "pos_weight": round(result.pos_weight, 6),
            "best_epoch": result.best_epoch, "epochs_run": result.epochs_run,
            "seconds_per_epoch": round(result.seconds_per_epoch, 4),
            "base_model": settings.get("base_model"), "revision": settings.get("revision"),
            "policy": settings.get("policy"), "max_tokens": settings.get("max_tokens"),
            "data_tag": tag, "features_dir": run.features_dir.name,
            "latency": "not measured here: Qwen encoding dominates; P3 measures it end to end",
        }
        row = {
            "run_id": run_id, "family": FAMILY, "model": run.head, "view": view,
            "features": f"qwen-{policy}-{run.kind}", "augmentation": "none",
            "params_json": json.dumps(params, sort_keys=True, default=str), "cv_pr_auc": None,
            "val_roc_auc": metrics.get("roc_auc"), "val_pr_auc": metrics.get("pr_auc"),
            "val_f1": metrics["f1"], "val_precision": metrics["precision"], "val_recall": metrics["recall"],
            "val_recall_at_1fpr": metrics["recall_at_1fpr"], "val_fpr": metrics["fpr"], "threshold": threshold,
            "fit_seconds": round(result.fit_seconds, 3), "p50_ms": None, "p95_ms": None,
            "n_train": len(train.meta), "n_val": len(val.meta), "git_sha": git_sha(),
        }
        if writer is not None:
            log_tensorboard_summary(writer, run, result, val, row)
    finally:
        if writer is not None:
            writer.close()

    results_dir = paths["results"] / run_id
    write_predictions(
        results_dir / "predictions.csv", run_id=run_id, split=VAL_SPLIT,
        entry_ids=val.meta["entry_id"].tolist(), labels=val.y.tolist(), scores=result.val_scores,
        threshold=threshold, pair_ids=val.meta["pair_id"].tolist(),
        n_tokens=val.meta["n_tokens"].tolist() if "n_tokens" in val.meta else None,
        truncated=val.meta["truncated"].astype(bool).tolist() if "truncated" in val.meta else None,
    )
    pd.DataFrame(result.history).to_csv(results_dir / "history.csv", index=False)
    save_model_folder(paths["models"] / FAMILY / run_id, result, name=run_id, view=row["view"], kind=run.kind,
                      features_dir=run.features_dir, feature_settings=settings, threshold=threshold,
                      val_metrics=metrics, params=params, manifest_sha=train_manifest_sha(run.features_dir, settings))
    if force:
        drop_runs(paths["experiments"], {run_id})
    append_experiment(paths["experiments"], row)
    log(f"  {run_id}: recall@1%FPR={row['val_recall_at_1fpr']:.4f} PR-AUC={row['val_pr_auc']:.4f} "
        f"best epoch {result.best_epoch}/{result.epochs_run}, {result.fit_seconds:.2f}s "
        f"({result.seconds_per_epoch * 1000:.0f} ms/epoch), n_train={row['n_train']}")
    return row


def write_learning_curve(config: dict[str, Any], rows: list[dict[str, Any]], tensorboard: bool = True) -> Path | None:
    """Write ``learning_curve.csv`` (training pairs vs. validation PR-AUC) and a TensorBoard scalar.

    Uses the learning-curve rows plus the ``main`` row (the 100% point).
    Returns the CSV path, or ``None`` when there are fewer than two points.
    """
    points = []
    for row in rows:
        params = json.loads(row["params_json"])
        if params.get("ablation") in ("main", "learning_curve"):
            points.append({"fraction": params["fraction"], "n_train_pairs": params["n_train_pairs"],
                           "n_train": int(row["n_train"]), "val_pr_auc": float(row["val_pr_auc"]),
                           "val_recall_at_1fpr": float(row["val_recall_at_1fpr"]), "run_id": row["run_id"]})
    if len(points) < 2:
        return None
    frame = pd.DataFrame(points).sort_values("fraction")
    path = config["paths"]["results"] / "learning_curve.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        run_dir = config["paths"]["runs"] / f"{FAMILY}-learning_curve"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        with SummaryWriter(log_dir=str(run_dir)) as writer:
            for point in frame.itertuples():
                writer.add_scalar("learning_curve/val_pr_auc", point.val_pr_auc, int(point.n_train_pairs))
                writer.add_scalar("learning_curve/val_recall_at_1fpr", point.val_recall_at_1fpr,
                                  int(point.n_train_pairs))
    log("learning curve (training pairs -> val PR-AUC): " + ", ".join(
        f"{p.n_train_pairs} -> {p.val_pr_auc:.4f}" for p in frame.itertuples()))
    return path


def pick_best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best full-data ``clip`` row: highest validation recall at 1% FPR, then PR-AUC (PLAN 7.4).

    Windows runs are left out because the detector only implements the ``clip`` policy.
    """
    candidates = [r for r in rows if float(json.loads(r["params_json"]).get("fraction", 1)) >= 1
                  and json.loads(r["params_json"]).get("policy", "clip") == "clip"]
    if not candidates:
        return None
    return max(candidates, key=lambda r: (float(r["val_recall_at_1fpr"]), float(r["val_pr_auc"])))


def publish_best(config: dict[str, Any], best: dict[str, Any]) -> Path:
    """Copy the best run's model folder to ``<models>/<model_name>/`` and rename it in the card."""
    source = config["paths"]["models"] / FAMILY / best["run_id"]
    target = config["paths"]["models"] / config["model_name"]
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    card_path = target / "model_card.json"
    card = json.loads(card_path.read_text())
    card["params"] = {**card["params"], "run_id": best["run_id"]}
    card["name"] = card["version"] = config["model_name"]
    card_path.write_text(json.dumps(card, indent=2) + "\n")
    return target


def run_all(config: dict[str, Any], force: bool = False, only: str | None = None,
            tensorboard: bool = True) -> dict[str, Any]:
    """Run the main configuration and the ablations; save the best head as ``<model_name>``.

    Returns:
        ``{"rows": new rows, "all_rows": rows of every planned run, "best": best row,
        "model_dir": path or None, "features_dir": path}``.
    """
    features_dir = resolve_features(config["features"], config["feature_tag"], config["feature_run"],
                                    download=config["download"])
    settings = read_feature_settings(features_dir)
    log(f"features: {features_dir} ({settings.get('base_model')}@{str(settings.get('revision'))[:12]}, "
        f"policy {settings.get('policy')}{settings.get('max_tokens')}, view {settings.get('view')}, "
        f"hidden size {settings.get('hidden_size')})")
    every_run = plan_runs(config, features_dir)
    selected = [r for r in every_run if not only or only in (r.name, r.ablation)]
    done = finished_run_ids(config["paths"]["experiments"])
    cache: dict = {}
    rows, planned_ids = [], []
    start = perf_counter()
    for run in every_run:
        run_settings = settings if run.features_dir == features_dir else read_feature_settings(run.features_dir)
        run_id = run.run_id(data_tag(run.features_dir, run_settings), run.features_dir.name)
        planned_ids.append(run_id)
        if run not in selected:
            continue
        if run_id in done and not force:
            log(f"  {run_id}: already in experiments.csv, skipped (--force reruns it)")
            continue
        rows.append(run_one(run, config, cache, force=force, tensorboard=tensorboard))
    all_rows = read_experiment_rows(config["paths"]["experiments"], planned_ids)
    write_learning_curve(config, all_rows, tensorboard=tensorboard)
    best = pick_best(all_rows)
    model_dir = None
    if best is not None and (config["paths"]["models"] / FAMILY / best["run_id"]).is_dir():
        model_dir = publish_best(config, best)
        log(f"best: {best['run_id']} (recall@1%FPR={float(best['val_recall_at_1fpr']):.4f}, "
            f"PR-AUC={float(best['val_pr_auc']):.4f}) -> {model_dir}")
    log(f"finished {len(rows)} runs in {perf_counter() - start:.1f}s; rows in {config['paths']['experiments']}")
    return {"rows": rows, "all_rows": all_rows, "best": best, "model_dir": model_dir, "features_dir": features_dir}


def push_outputs(config: dict[str, Any], result: dict[str, Any]) -> None:
    """Upload the model folders, TensorBoard logs and ``experiments.csv`` to ``HF_MODEL_REPO``.

    Run folders go to ``qwen_head/<run_id>/``, the best head to
    ``<model_name>/`` (``qwen-head``), TensorBoard logs to ``runs/<run_id>/``.
    The repo must already exist; nothing is created.
    """
    from huggingface_hub import HfApi

    repo = os.environ.get("HF_MODEL_REPO")
    if not repo:
        raise SystemExit("--push needs HF_MODEL_REPO (set it in .env)")
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    paths = config["paths"]
    for row in result["all_rows"]:
        run_id = row["run_id"]
        folder = paths["models"] / FAMILY / run_id
        if folder.is_dir():
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder),
                              path_in_repo=f"{FAMILY}/{run_id}", commit_message=f"Add Qwen head {run_id}")
        if (paths["runs"] / run_id).is_dir():
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(paths["runs"] / run_id),
                              path_in_repo=f"runs/{run_id}", commit_message=f"Add TensorBoard logs {run_id}")
    curve = paths["runs"] / f"{FAMILY}-learning_curve"
    if curve.is_dir():
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(curve),
                          path_in_repo=f"runs/{curve.name}", commit_message="Add Qwen head learning curve")
    if result["model_dir"] is not None:
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(result["model_dir"]),
                          path_in_repo=config["model_name"], commit_message=f"Upload {config['model_name']}")
    api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=str(paths["experiments"]),
                    path_in_repo="results/experiments.csv", commit_message="Update experiments.csv")
    log(f"pushed Qwen head outputs to {repo}")


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.train_head",
        description="Train the PyTorch head (LayerNorm -> Linear(h,256) -> GELU -> Dropout(0.2) -> Linear(256,1)) "
        "on frozen Qwen features from python -m training.qwen_embed, with early stopping on validation PR-AUC, "
        "and run the PLAN 7.2 ablations (logistic layer vs MLP, clip vs windows if present, final-token vs mean "
        "features, 25/50/100%% learning curve). Each run is thresholded at 1%% validation FPR and logged to "
        "experiments.csv, predictions.csv (validation) and TensorBoard; the best head is saved as a model folder "
        "that load_detector loads. CPU only, seconds per run. The test split is never read. Nothing is "
        "uploaded without --push. Also reached through python -m training.train --config "
        "training/configs/qwen_head.yaml.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML config (default: training/configs/qwen_head.yaml)")
    parser.add_argument("--features", type=Path,
                        help="feature run folder, or a parent holding <tag>/<run> "
                        "(default from config: training/artifacts/qwen_features -> v1/clip4096-markdown)")
    parser.add_argument("--feature-tag", help="data tag under the parent folder (default from config: v1)")
    parser.add_argument("--feature-run", help="run folder name under the tag (default from config: clip4096-markdown)")
    parser.add_argument("--feature-kind", choices=KINDS,
                        help="features of the main run: last (final token) or mean (default from config: last)")
    parser.add_argument("--download", action="store_true",
                        help="if the features are missing locally, download features/qwen/<tag>/<run>/ from the "
                        "private HF_DATA_REPO into the --features parent folder")
    parser.add_argument("--seed", type=int, help="random seed (default from config: 42)")
    parser.add_argument("--max-epochs", type=int, help="cap on epochs (default from config)")
    parser.add_argument("--only", help="run only one ablation: main, head, windows, pooling, learning_curve, "
                        "or a run name such as curve-25")
    parser.add_argument("--no-ablations", action="store_true", help="train only the main configuration")
    parser.add_argument("--force", action="store_true", help="rerun configurations that already have a row")
    parser.add_argument("--no-tensorboard", action="store_true", help="skip TensorBoard logging")
    parser.add_argument("--experiments", type=Path, help="experiments.csv path (default from config)")
    parser.add_argument("--output-root", type=Path,
                        help="write experiments.csv, results, models and runs under this folder instead of the "
                        "config paths (for dry runs on synthetic features)")
    parser.add_argument("--list", action="store_true", help="print the planned runs and exit")
    parser.add_argument("--push", action="store_true",
                        help="upload model folders, TensorBoard logs and experiments.csv to HF_MODEL_REPO")
    return parser.parse_args(argv)


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply the command-line options on top of the loaded config."""
    for key, value in (("features", args.features), ("feature_tag", args.feature_tag),
                       ("feature_run", args.feature_run), ("feature_kind", args.feature_kind),
                       ("seed", args.seed)):
        if value is not None:
            config[key] = value
    if args.download:
        config["download"] = True
    if args.max_epochs is not None:
        config["train"]["max_epochs"] = args.max_epochs
    if args.no_ablations:
        config["ablations"] = {"head": [], "pooling": False, "learning_curve": [], "windows": False}
    if args.output_root is not None:
        root = _abs(args.output_root)
        config["paths"] = {"experiments": root / "experiments.csv", "results": root / "results" / FAMILY,
                           "models": root / "models", "runs": root / "runs"}
    if args.experiments is not None:
        config["paths"]["experiments"] = _abs(args.experiments)
    return config


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Command-line entry point: load the config, train the runs, save the best head, optionally push."""
    from training.train import load_dotenv

    args = parse_args(argv)
    load_dotenv()
    config = apply_overrides(load_config(args.config), args)
    if args.list:
        features_dir = resolve_features(config["features"], config["feature_tag"], config["feature_run"],
                                        download=config["download"])
        for run in plan_runs(config, features_dir, only=args.only):
            log(f"{run.name:14s} ablation={run.ablation:15s} head={run.head:6s} features={run.kind} "
                f"fraction={run.fraction:g} dir={run.features_dir}")
        return {"rows": []}
    result = run_all(config, force=args.force, only=args.only, tensorboard=not args.no_tensorboard)
    if args.push:
        push_outputs(config, result)
    return result


if __name__ == "__main__":
    main()
