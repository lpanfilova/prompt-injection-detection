"""Storage format and loader for the frozen Qwen features (tasks P2-06 and P2-07).

``python -m training.qwen_embed`` writes one *feature run folder* per data
source, input policy and text view, for example
``training/artifacts/qwen_features/v1/clip4096-markdown/`` (git-ignored)::

    qwen.json                       encoder settings: model, pinned revision, policy, dtype, ...
    timing.json                     throughput of the latest session (pages/hour, ETA, memory)
    index.parquet                   one row per finished page (columns: INDEX_COLUMNS)
    shards/<split>/shard-00000.parquet   resumable work units, 64 pages each by default
    last/<split>.parquet            consolidated final-token features, one row per page
    mean/<split>.parquet            consolidated mean-over-tokens features

A shard holds :data:`INDEX_COLUMNS` (minus ``shard``) plus two
``fixed_size_list<float32>[hidden_size]`` columns, ``last`` and ``mean``. It is
written to a temporary file and renamed, so a shard on disk is always complete.
The consolidated files hold the index columns plus one ``features`` column and
are what ``--push`` uploads (shards stay local).

**Index schema** (:data:`INDEX_COLUMNS`):

=================  ======  ============================================================
column             type    meaning
=================  ======  ============================================================
``entry_id``       str     page id (unique key)
``pair_id``        str     benign/injected pair id
``split``          str     ``train``, ``val`` or ``test``
``label``          int     0 = benign, 1 = injection
``n_tokens``       int     tokens fed to Qwen, end-of-text token included (<= max_tokens)
``n_page_tokens``  int     tokens of the whole page before clipping
``truncated``      bool    the page was longer than the budget and was clipped
``text_sha``       str     SHA-256 of the page text (detects changed data on resume; not the text)
``shard``          str     shard file the row lives in, relative to the run folder
=================  ======  ============================================================

No page text is ever stored. The features are derived from gated BrowseSafe++
pages: keep them in the git-ignored ``training/artifacts/`` folder or the
private dataset repo, never in git.

P2-07 reads them with :func:`load_features`::

    from training.qwen_features import load_features
    X, y, ids = load_features("training/artifacts/qwen_features/v1/clip4096-markdown", "train", kind="last")

``python -m training.qwen_features --dir <run folder> --probe`` fits a quick,
untuned logistic regression on the train pages (grouped by pair) as a sanity
check that the features carry signal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KINDS = ("last", "mean")
"""Feature types: final-token state, or mean over all real tokens."""

INDEX_COLUMNS = ("entry_id", "pair_id", "split", "label", "n_tokens", "n_page_tokens", "truncated",
                 "text_sha", "shard")
"""Columns of ``index.parquet`` (see the module docstring for their meaning)."""

INDEX_FILE = "index.parquet"
"""File name of the page index inside a run folder."""

SHARD_DIR = "shards"
"""Folder of the resumable work units inside a run folder."""

FEATURE_COLUMN = "features"
"""Name of the vector column in the consolidated ``<kind>/<split>.parquet`` files."""


def _vectors(column) -> np.ndarray:
    """Turn a pyarrow (fixed-size) list column into a 2-D float32 array."""
    import pyarrow as pa

    column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if len(column) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    width = len(column[0])
    return column.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(column), width)


def shard_paths(run_dir: str | Path, split: str | None = None) -> list[Path]:
    """Return the finished shard files of a run folder (optionally of one split), sorted.

    Temporary files left by a crash (``*.tmp``) are not shards and are ignored.
    """
    root = Path(run_dir) / SHARD_DIR
    pattern = f"{split}/shard-*.parquet" if split else "*/shard-*.parquet"
    return sorted(root.glob(pattern))


def read_index(run_dir: str | Path) -> pd.DataFrame:
    """Rebuild the page index from the shard files (the source of truth), or read ``index.parquet``.

    Returns:
        One row per finished page with :data:`INDEX_COLUMNS`, sorted by split and ``entry_id``.
    """
    import pyarrow.parquet as pq

    run_dir = Path(run_dir)
    meta_columns = [c for c in INDEX_COLUMNS if c != "shard"]
    frames = []
    for path in shard_paths(run_dir):
        frame = pq.read_table(path, columns=meta_columns).to_pandas()
        frame["shard"] = str(path.relative_to(run_dir))
        frames.append(frame)
    if frames:
        index = pd.concat(frames, ignore_index=True)
    elif (run_dir / INDEX_FILE).is_file():
        index = pd.read_parquet(run_dir / INDEX_FILE)
    else:
        index = pd.DataFrame({c: pd.Series(dtype=object) for c in INDEX_COLUMNS})
    index = index.drop_duplicates("entry_id", keep="last")
    return index.sort_values(["split", "entry_id"]).reset_index(drop=True)


def load_feature_frame(run_dir: str | Path, split: str, kind: str = "last") -> tuple[pd.DataFrame, np.ndarray]:
    """Load the index rows and feature matrix of one split, sorted by ``entry_id``.

    Reads the local shards when they exist (so a run that is still going, or was
    cut short, can be used), otherwise the consolidated ``<kind>/<split>.parquet``
    (the files downloaded from the dataset repo).

    Args:
        run_dir: a feature run folder.
        split: ``train``, ``val`` or ``test``.
        kind: ``last`` or ``mean``.

    Returns:
        ``(meta, X)``: a frame with the index columns, and a ``(n, hidden_size)`` float32 array.

    Raises:
        ValueError: for an unknown ``kind``.
        FileNotFoundError: if the split has no features.
    """
    import pyarrow.parquet as pq

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    run_dir = Path(run_dir)
    paths = shard_paths(run_dir, split)
    if paths:
        metas, blocks = [], []
        for path in paths:
            table = pq.read_table(path)
            metas.append(table.drop([k for k in KINDS]).to_pandas())
            blocks.append(_vectors(table.column(kind)))
        meta, X = pd.concat(metas, ignore_index=True), np.concatenate(blocks)
    else:
        path = run_dir / kind / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"no {split!r} features in {run_dir}")
        table = pq.read_table(path)
        meta, X = table.drop([FEATURE_COLUMN]).to_pandas(), _vectors(table.column(FEATURE_COLUMN))
    keep = ~meta["entry_id"].duplicated(keep="last").to_numpy()
    meta, X = meta[keep], X[keep]
    order = np.argsort(meta["entry_id"].to_numpy(), kind="stable")
    return meta.iloc[order].reset_index(drop=True), X[order]


def load_features(run_dir: str | Path, split: str, kind: str = "last") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the features of one split for the classifier head (P2-07).

    Args:
        run_dir: a feature run folder, such as
            ``training/artifacts/qwen_features/v1/clip4096-markdown``.
        split: ``train``, ``val`` or ``test``.
        kind: ``last`` (final-token state) or ``mean`` (average over tokens).

    Returns:
        ``(X, y, ids)``: a ``(n, hidden_size)`` float32 matrix, ``(n,)`` int labels
        and ``(n,)`` ``entry_id`` strings, all sorted by ``entry_id``. Use
        :func:`load_feature_frame` for ``pair_id``, ``n_tokens`` and ``truncated``.
    """
    meta, X = load_feature_frame(run_dir, split, kind)
    return X, meta["label"].to_numpy(dtype=int), meta["entry_id"].to_numpy(dtype=str)


def consolidate(run_dir: str | Path) -> list[Path]:
    """Write ``<kind>/<split>.parquet`` for every split and kind from the shards, plus ``index.parquet``.

    Each file is written to a temporary name and renamed. Returns the files written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    run_dir = Path(run_dir)
    written = []
    index = read_index(run_dir)
    write_parquet_atomic(pa.Table.from_pandas(index, preserve_index=False), run_dir / INDEX_FILE)
    written.append(run_dir / INDEX_FILE)
    for split in sorted(index["split"].unique()):
        for kind in KINDS:
            meta, X = load_feature_frame(run_dir, split, kind)
            table = pa.Table.from_pandas(meta[[c for c in INDEX_COLUMNS if c != "shard"]], preserve_index=False)
            table = table.append_column(FEATURE_COLUMN, fixed_list(X))
            path = run_dir / kind / f"{split}.parquet"
            write_parquet_atomic(table, path)
            written.append(path)
    return written


def fixed_list(X: np.ndarray):
    """Turn a 2-D float array into a pyarrow ``fixed_size_list<float32>`` array, one row per page."""
    import pyarrow as pa

    X = np.ascontiguousarray(X, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1)), X.shape[1])


def write_parquet_atomic(table, path: str | Path) -> Path:
    """Write a pyarrow table to ``path`` through a temporary file, so readers never see half a file."""
    import os

    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)
    return path


def probe(run_dir: str | Path, kind: str = "last", split: str = "train", val_fraction: float = 0.3,
          seed: int = 42) -> dict:
    """Sanity check: fit an untuned logistic regression on one split's features, grouped by pair.

    The split's pages are divided into a fitting part and a held-out part with
    ``GroupShuffleSplit`` on ``pair_id`` (both pages of a pair stay together),
    the features are standardized, and ``LogisticRegression(max_iter=2000)`` is
    fitted. This only shows whether the features carry signal; it is not a
    model result (tiny data, no tuning).

    Returns:
        Page counts, held-out PR-AUC and ROC-AUC.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    meta, X = load_feature_frame(run_dir, split, kind)
    y = meta["label"].to_numpy(dtype=int)
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    fit_index, held_index = next(splitter.split(X, y, groups=meta["pair_id"]))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    model.fit(X[fit_index], y[fit_index])
    scores = model.predict_proba(X[held_index])[:, 1]
    return {
        "kind": kind, "split": split, "n_fit": int(len(fit_index)), "n_held_out": int(len(held_index)),
        "held_out_positive_rate": float(y[held_index].mean()),
        "pr_auc": float(average_precision_score(y[held_index], scores)),
        "roc_auc": float(roc_auc_score(y[held_index], scores)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line of ``python -m training.qwen_features``."""
    parser = argparse.ArgumentParser(
        prog="python -m training.qwen_features",
        description="Inspect a Qwen feature run folder written by python -m training.qwen_embed: print "
                    "page counts per split (--summary, default), rebuild the consolidated files "
                    "(--consolidate), or fit a quick untuned logistic-regression sanity check on one split, "
                    "grouped by pair (--probe). Nothing is uploaded.")
    parser.add_argument("--dir", type=Path, required=True, help="feature run folder")
    parser.add_argument("--probe", action="store_true", help="fit the logistic-regression sanity check")
    parser.add_argument("--consolidate", action="store_true", help="rewrite index.parquet and <kind>/<split>.parquet")
    parser.add_argument("--split", default="train", help="split for --probe (default train)")
    parser.add_argument("--kind", choices=KINDS, default="last", help="feature type for --probe (default last)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Run the command and print a JSON summary."""
    args = parse_args(argv)
    if args.consolidate:
        consolidate(args.dir)
    index = read_index(args.dir)
    result: dict = {
        "pages": {split: int(n) for split, n in index["split"].value_counts().sort_index().items()},
        "truncated_share": float(index["truncated"].astype(bool).mean()) if len(index) else None,
    }
    if args.probe:
        result["probe"] = probe(args.dir, args.kind, args.split)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
