"""Write the training logs in the column layout fixed by PLAN section 6.4.

* ``predictions.csv``: one row per scored page.
* ``training/results/experiments.csv``: one row per configuration.

The files never contain page text, only ids, labels, scores and timings, so
they are safe to commit.
"""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

PREDICTION_COLUMNS = (
    "run_id", "entry_id", "pair_id", "split", "label", "score", "prediction",
    "latency_ms", "n_chars", "n_tokens", "truncated",
)
"""Columns of every ``predictions.csv``."""

EXPERIMENT_COLUMNS = (
    "run_id", "family", "model", "view", "features", "augmentation", "params_json", "cv_pr_auc",
    "val_roc_auc", "val_pr_auc", "val_f1", "val_precision", "val_recall", "val_recall_at_1fpr",
    "val_fpr", "threshold",
    "fit_seconds", "p50_ms", "p95_ms", "n_train", "n_val", "git_sha",
)
"""Columns of ``training/results/experiments.csv``."""


def score_one_by_one(
    score: Callable[[list[str]], np.ndarray], texts: Sequence[str], warmup: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Score pages one at a time to measure batch-one latency, as the app would.

    Args:
        score: a function such as ``Detector.score`` taking a list of texts.
        texts: the pages.
        warmup: score the first page once before timing (excludes one-off costs).

    Returns:
        ``(scores, latencies_ms)`` as two arrays of length ``len(texts)``.
    """
    if warmup and len(texts):
        score([texts[0]])
    scores, latencies = np.empty(len(texts)), np.empty(len(texts))
    for index, text in enumerate(texts):
        start = perf_counter()
        scores[index] = float(np.asarray(score([text]))[0])
        latencies[index] = (perf_counter() - start) * 1000
    return scores, latencies


def write_predictions(
    path: str | Path,
    *,
    run_id: str,
    split: str,
    entry_ids: Sequence[str],
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
    texts: Sequence[str] | None = None,
    pair_ids: Sequence[str | None] | None = None,
    latencies_ms: Sequence[float] | None = None,
    n_tokens: Sequence[int | None] | None = None,
    truncated: Sequence[bool | None] | None = None,
) -> Path:
    """Write ``predictions.csv`` with the PLAN section 6.4 columns.

    ``prediction`` is ``score >= threshold``. Scores retain round-trip precision.
    ``n_chars`` is taken from
    ``texts`` when given (the text itself is not written). Optional columns
    that are not supplied are left empty, except ``truncated``, which defaults
    to ``False`` because classical models read the full page. Pass individual
    ``None`` values when truncation was not measured.

    Returns:
        The written path.
    """
    count = len(entry_ids)
    empty: list[Any] = [None] * count
    pair_ids = pair_ids if pair_ids is not None else empty
    latencies_ms = latencies_ms if latencies_ms is not None else empty
    n_tokens = n_tokens if n_tokens is not None else empty
    truncated = truncated if truncated is not None else [False] * count
    n_chars = [len(text) for text in texts] if texts is not None else empty
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PREDICTION_COLUMNS)
        for row in zip(entry_ids, pair_ids, labels, scores, latencies_ms, n_chars, n_tokens, truncated):
            entry, pair, label, score, latency, chars, tokens, cut = row
            writer.writerow([
                run_id, entry, "" if pair is None else pair, split, int(label),
                repr(float(score)), int(float(score) >= threshold),
                "" if latency is None else f"{float(latency):.4f}",
                "" if chars is None else chars, "" if tokens is None else tokens, "" if cut is None else bool(cut),
            ])
    return path


def append_experiment(path: str | Path, row: dict[str, Any]) -> Path:
    """Append one configuration's row to ``experiments.csv``, writing the header if new.

    Keys outside :data:`EXPERIMENT_COLUMNS` raise ``ValueError``; missing keys
    are left empty.
    """
    unknown = set(row) - set(EXPERIMENT_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown experiments.csv columns: {sorted(unknown)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerow({key: ("" if value is None else value) for key, value in row.items()})
    return path
