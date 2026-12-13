"""TEMPORARY development data: BrowseSafe++ file 0 split into train and validation.

Person 1's real splits (``splits/sample`` and ``splits/v1``) did not exist when
the classical comparison (P2-04) was built, so this module lets the grid run end
to end on the first BrowseSafe++ Parquet file (1,317 pairs). It lives in
``training/`` on purpose: ``data/`` belongs to Person 1, and this loader is
meant to be deleted once their splits are in use (``--data dev`` is then no
longer needed).

What it does:

* Reads **only** the text and label columns of
  ``perplexity-ai/browsesafe-plus-plus/data/members-train-0000.parquet``
  (never ``screenshot``), and caches them in the git-ignored
  ``training/artifacts/dev_cache/`` folder so later runs need no network.
* Maps them to our columns (PLAN section 6.2): ``pair_id`` is ``entry_id``
  without ``_malicious``/``_benign``; ``markdown``/``html`` come from
  ``content_markdown``/``content_html``; ``label`` "yes" -> 1, "no" -> 0;
  ``attack_type`` "None" -> "none".
* Splits by group with seed 42: pairs that share a ``title`` or
  ``benign_task`` are merged into one group, so near-identical template pages
  never land on both sides. ``title`` and ``benign_task`` are used **only** for
  this grouping and are dropped before anything else sees the data.

The dataset is gated: the Hugging Face login of the person running it is used.
Never commit the cache or anything holding page text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEV_REPO_PATH = "datasets/perplexity-ai/browsesafe-plus-plus/data/members-train-0000.parquet"
"""BrowseSafe++ file 0 on the Hugging Face Hub (gated, read through ``HfFileSystem``)."""

SOURCE_COLUMNS = (
    "entry_id", "label", "content_markdown", "content_html", "domain", "attack_type",
    "title", "benign_task",
)
"""The only BrowseSafe++ columns read. ``title``/``benign_task`` are for grouping only."""

GROUPING_ONLY = ("title", "benign_task")
"""Columns that reveal the label: used to build split groups, then dropped."""

DEFAULT_CACHE = Path(__file__).resolve().parent / "artifacts" / "dev_cache" / "members-train-0000.text.parquet"
"""Local cache of the text columns (git-ignored through ``training/.gitignore``)."""


def fetch_file0(cache_path: str | Path = DEFAULT_CACHE) -> Path:
    """Download the text columns of BrowseSafe++ file 0 once and cache them locally.

    Args:
        cache_path: where to keep the cached Parquet file.

    Returns:
        The cache path (already present, or freshly written).
    """
    cache_path = Path(cache_path)
    if cache_path.is_file():
        return cache_path
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(DEV_REPO_PATH, "rb") as handle:
        table = pq.ParquetFile(handle).read(columns=list(SOURCE_COLUMNS))  # never "screenshot"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, cache_path)
    return cache_path


def map_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename BrowseSafe++ columns to the team's columns (PLAN section 6.2).

    Args:
        raw: a frame with :data:`SOURCE_COLUMNS`.

    Returns:
        A frame with ``entry_id``, ``pair_id``, ``markdown``, ``html``, ``label``,
        ``domain``, ``attack_type``, plus ``title``/``benign_task`` for grouping.
    """
    frame = pd.DataFrame({
        "entry_id": raw["entry_id"].astype(str),
        "pair_id": raw["entry_id"].astype(str).str.replace(r"_(malicious|benign)$", "", regex=True),
        "markdown": raw["content_markdown"].fillna("").astype(str),
        "html": raw["content_html"].fillna("").astype(str),
        "label": raw["label"].map({"yes": 1, "no": 0}).astype(int),
        "domain": raw["domain"].fillna("").astype(str),
        "attack_type": raw["attack_type"].fillna("None").astype(str).replace({"None": "none"}),
    })
    for column in GROUPING_ONLY:
        frame[column] = raw[column].fillna("").astype(str)
    return frame


def split_groups(frame: pd.DataFrame) -> np.ndarray:
    """Return a group number per row: pairs sharing a ``title`` or ``benign_task`` are merged.

    A small union-find over ``pair_id``, ``title`` and ``benign_task`` values.
    Empty strings never link rows.
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        """Find a node's root, compressing the path on the way."""
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for pair, title, task in zip(frame["pair_id"], frame["title"], frame["benign_task"]):
        root = find(f"p:{pair}")
        for key, value in (("t", title), ("b", task)):
            if value:
                parent[find(f"{key}:{value}")] = root
    roots = [find(f"p:{pair}") for pair in frame["pair_id"]]
    return pd.factorize(pd.Series(roots))[0]


def load_dev_splits(
    val_fraction: float = 0.3, seed: int = 42, cache_path: str | Path = DEFAULT_CACHE
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load file 0 and split it by group into train and validation.

    Args:
        val_fraction: share of groups that go to validation (0.3 gives about 400 pairs).
        seed: random seed of the group split.
        cache_path: local cache of the text columns.

    Returns:
        ``(train, val, cache_path)``. ``title`` and ``benign_task`` are already dropped.
    """
    from sklearn.model_selection import GroupShuffleSplit

    path = fetch_file0(cache_path)
    frame = map_columns(pd.read_parquet(path, columns=list(SOURCE_COLUMNS)))
    groups = split_groups(frame)
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_index, val_index = next(splitter.split(frame, groups=groups))
    frame = frame.drop(columns=list(GROUPING_ONLY))
    train = frame.iloc[train_index].reset_index(drop=True)
    val = frame.iloc[val_index].reset_index(drop=True)
    assert not set(train["pair_id"]) & set(val["pair_id"]), "pair leaked across dev splits"
    return train, val, path
