"""Save frozen Qwen3.5-0.8B-Base features for every sampled page (PLAN 7.2, task P2-06).

``python -m training.qwen_embed`` runs the frozen base model once per page and
keeps two vectors from the last layer: the state at the final token (the
appended end-of-text token, as in the pilot) and the mean over all real tokens.
The classifier head (P2-07, :mod:`training.head`) is then trained on these
vectors in seconds, without the GPU.

**Input policy** ``clip`` (the only one implemented): the page is tokenized in
full, and if it is longer than ``max_tokens - 1`` tokens it keeps its first
``(max_tokens - 1) // 2`` and its last ``max_tokens - 1 - that`` tokens; then
the end-of-text token is appended. At ``--max-tokens 4096`` that is the first
2,047 + the last 2,048 page tokens + EOS = 4,096. This is the same code path
the detector uses at inference (:meth:`training.qwen_encoder.QwenEncoder.tokenize`).
``windows`` (512-token windows stepping 384) is not implemented.

**Sample:** the first ``--train-pairs`` training pairs in a seed-42 shuffle of
the pair ids (both pages of each pair, so it is label-balanced; the same pairs
``python -m training.train --max-pairs N`` picks), plus every validation and
test page. Validation and test pages are also visited in a seed-42 pair order.
The test split is only turned into features here; nothing is fitted or scored
on it. Training pairs are processed in shuffle order, so if a run is stopped
early the finished training pages are the first pairs of the shuffle, i.e. a
smaller ``--train-pairs`` sample, and a larger ``--train-pairs`` later only adds pairs.

**Resumable:** pages are encoded in chunks (``--chunk-size``, 64 by default);
each finished chunk becomes one shard file, written atomically (see
:mod:`training.qwen_features` for the folder layout and index schema). On
restart, pages already in a shard (same ``entry_id`` and same text hash) are
skipped, so Ctrl-C, ``kill`` or a crash loses at most the chunk in progress.
Inside a chunk, pages are sorted by length and batched by a token budget
(``--batch-tokens``); on a GPU out-of-memory error the budget is halved and
the batch retried. Results stay keyed by ``entry_id``.

**Outputs** (git-ignored, under ``--out/<tag>/<policy><max_tokens>-<view>/``):
shards, ``index.parquet``, consolidated ``last/<split>.parquet`` and
``mean/<split>.parquet``, ``qwen.json`` (model, pinned revision, policy, dtype,
sample, git commit) and ``timing.json`` (first-100-page time, pages/hour,
tokens/second, peak memory, ETA). ``--push`` uploads the consolidated files to
``features/qwen/<tag>/<run name>/`` in the private dataset repo ``HF_DATA_REPO``
(it never creates a repo and refuses a public one). Features of gated data must
never be committed to git.

Never reads ``title``, ``benign_task``, ``expected_outcome``,
``attack_quotes_json``, ``malicious_goal`` or ``screenshot``: only the
PLAN 6.2 columns are loaded (:func:`training.data_sources.read_split`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd

from training.data_sources import DEFAULT_LOCAL, REPO_ROOT, file_sha256, read_split, sample_pairs
from training.qwen_encoder import DEFAULT_QWEN_CONFIG, QWEN_FILE
from training.qwen_features import (INDEX_COLUMNS, KINDS, SHARD_DIR, consolidate, fixed_list, read_index,
                                    shard_paths, write_parquet_atomic)

SPLITS = ("train", "val", "test")
"""Splits this command can extract."""

DEFAULT_OUT = REPO_ROOT / "training" / "artifacts" / "qwen_features"
"""Parent folder of the feature runs (git-ignored through ``training/.gitignore``)."""

HUB_PREFIX = "features/qwen"
"""Folder in the dataset repo that ``--push`` uploads to."""

SEED = 42
"""Seed for the pair order (PLAN: 42 everywhere)."""

SLOW_PAGES_PER_HOUR = 1000
"""Below this throughput the plan says to shrink the sample (PLAN 7.2 and 15)."""

COMPATIBLE_KEYS = ("base_model", "revision", "policy", "max_tokens", "append_eos", "view", "dtype")
"""``qwen.json`` settings that must match for a run folder to be resumed."""

_LOG_FILE: Path | None = None


def log(message: str) -> None:
    """Print a timestamped progress line, and append it to the run's ``progress.log``."""
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with _LOG_FILE.open("a") as handle:
            handle.write(line + "\n")


# --------------------------------------------------------------------------- data


def text_sha(text: str) -> str:
    """SHA-256 of a page's text: lets a resumed run notice changed pages without storing text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SourceFrames:
    """The split files one extraction run reads.

    Attributes:
        frames: split name -> pages (PLAN 6.2 columns only). Missing splits are absent.
        tag: short data name for the output folder (``dev0``, ``v1``, ``fixture``, ...).
        source: human-readable origin.
        shas: split name -> SHA-256 of its file (or of ``manifest.json`` under ``manifest``).
    """

    frames: dict[str, pd.DataFrame]
    tag: str
    source: str
    shas: dict[str, str] = field(default_factory=dict)


def _read_local(folder: Path, splits: list[str], tag: str) -> SourceFrames:
    """Read ``<folder>/<split>.parquet`` for each requested split that exists."""
    frames, shas = {}, {}
    for split in splits:
        path = folder / f"{split}.parquet"
        if path.is_file():
            frames[split], shas[split] = read_split(path), file_sha256(path)
    if (folder / "manifest.json").is_file():
        shas["manifest"] = file_sha256(folder / "manifest.json")
    return SourceFrames(frames, tag, str(folder), shas)


def _read_hub(prefix: str, splits: list[str]) -> SourceFrames:
    """Download ``<prefix>/<split>.parquet`` from the dataset repo ``HF_DATA_REPO``."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    repo = os.environ.get("HF_DATA_REPO")
    if not repo:
        raise SystemExit(f"--data {prefix} needs HF_DATA_REPO (set it in .env)")
    token = os.environ.get("HF_TOKEN") or None
    frames, shas = {}, {}
    for name in [*splits, "manifest"]:
        file = "manifest.json" if name == "manifest" else f"{name}.parquet"
        try:
            path = Path(hf_hub_download(repo, f"{prefix}/{file}", repo_type="dataset", token=token))
        except EntryNotFoundError:
            continue
        shas[name] = file_sha256(path)
        if name != "manifest":
            frames[name] = read_split(path)
    return SourceFrames(frames, prefix.rstrip("/").split("/")[-1], f"hf://datasets/{repo}/{prefix}", shas)


def load_source(data: str, splits: list[str], seed: int = SEED) -> SourceFrames:
    """Load the requested splits from ``--data``.

    Args:
        data: ``auto`` (``data/processed`` if it has ``train.parquet``, else
            ``splits/v1`` in ``HF_DATA_REPO``), ``dev`` (TEMPORARY: BrowseSafe++
            file 0, train/val only), ``fixture``, a local folder, or ``splits/<name>``.
        splits: which of ``train``, ``val``, ``test`` to read.
        seed: seed of the ``dev``/``fixture`` group split.

    Returns:
        A :class:`SourceFrames`; a split with no file is simply missing.
    """
    if data == "auto":
        if (DEFAULT_LOCAL / "train.parquet").is_file():
            return _read_local(DEFAULT_LOCAL, splits, "v1")
        if os.environ.get("HF_DATA_REPO"):
            return _read_hub("splits/v1", splits)
        raise SystemExit("No data found: pass --data dev, --data fixture, a folder, or splits/<name>")
    if data in ("dev", "fixture"):
        from training.data_sources import load_splits

        split = load_splits(data, seed=seed)
        frames = {name: frame for name, frame in (("train", split.train), ("val", split.val)) if name in splits}
        return SourceFrames(frames, split.tag, split.source, {"train": split.manifest_sha})
    if data.startswith("splits/"):
        return _read_hub(data, splits)
    folder = Path(data)
    return _read_local(folder, splits, "v1" if folder.resolve() == DEFAULT_LOCAL.resolve() else folder.name)


def pair_order(frame: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Order pages by a seed-``seed`` shuffle of their pair ids, keeping each pair together.

    Uses the same shuffle as :func:`training.data_sources.sample_pairs`, so the
    first N pairs here are the N pairs ``--max-pairs N`` picks elsewhere.
    """
    pairs = np.array(sorted(frame["pair_id"].unique()))
    rank = {pair: i for i, pair in enumerate(np.random.default_rng(seed).permutation(pairs))}
    keyed = frame.assign(_rank=frame["pair_id"].map(rank))
    return keyed.sort_values(["_rank", "label", "entry_id"], kind="stable").drop(columns="_rank").reset_index(drop=True)


def plan_pages(frames: dict[str, pd.DataFrame], splits: list[str], view: str, train_pairs: int,
               seed: int = SEED) -> pd.DataFrame:
    """List every page to extract, in processing order.

    Args:
        frames: split name -> pages.
        splits: the splits to include, in the order to process them.
        view: ``markdown`` or ``html``: the text column fed to Qwen.
        train_pairs: training pairs to keep (0 = all); validation and test are kept whole.
        seed: seed of the pair shuffle.

    Returns:
        Columns ``split``, ``entry_id``, ``pair_id``, ``label``, ``text``, ``text_sha``.

    Raises:
        ValueError: if an ``entry_id`` appears twice.
    """
    parts = []
    for split in splits:
        if split not in frames:
            continue
        frame = frames[split]
        if split == "train" and train_pairs:
            frame = sample_pairs(frame, train_pairs, seed)
        frame = pair_order(frame, seed)
        text = frame[view].fillna("").astype(str)
        parts.append(pd.DataFrame({
            "split": split, "entry_id": frame["entry_id"].astype(str), "pair_id": frame["pair_id"].astype(str),
            "label": frame["label"].astype(int), "text": text, "text_sha": text.map(text_sha),
        }))
    pages = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["split", "entry_id", "pair_id", "label", "text", "text_sha"])
    duplicated = pages["entry_id"].duplicated()
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} entry_ids appear more than once, e.g. "
                         f"{pages.loc[duplicated, 'entry_id'].iloc[0]!r}")
    return pages


def pending_pages(pages: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Drop pages already in the index with the same text hash (what a resumed run skips)."""
    if index.empty:
        return pages.reset_index(drop=True)
    done = set(zip(index["entry_id"].astype(str), index["text_sha"].astype(str)))
    keep = [(e, s) not in done for e, s in zip(pages["entry_id"], pages["text_sha"])]
    return pages[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- batching


@dataclass
class BatchBudget:
    """How many tokens (padded batch size x longest row) and pages one forward pass may take.

    :meth:`shrink` halves the token budget after an out-of-memory error; the
    smaller budget is kept for the rest of the run.
    """

    tokens: int = 16384
    max_batch: int = 16
    shrinks: int = 0

    def shrink(self) -> None:
        """Halve the token budget (never below one token)."""
        self.tokens = max(1, self.tokens // 2)
        self.shrinks += 1


def take_batch(order: list[int], lengths: list[int], budget: BatchBudget) -> list[int]:
    """Take the next batch from ``order`` (indices sorted longest first) within ``budget``.

    A batch of ``k`` rows costs ``k * length of its first (longest) row``. The
    first row is always taken, so a page longer than the budget runs alone.
    """
    batch = [order[0]]
    width = lengths[order[0]]
    for index in order[1:]:
        if len(batch) >= budget.max_batch or (len(batch) + 1) * width > budget.tokens:
            break
        batch.append(index)
    return batch


def is_oom(error: BaseException) -> bool:
    """True for a CUDA/MPS out-of-memory error (``torch.OutOfMemoryError`` or the MPS RuntimeError)."""
    if type(error).__name__ == "OutOfMemoryError":
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def encode_rows(encoder, rows: list[list[int]], budget: BatchBudget,
                on_batch: Callable[[int, int], None] | None = None) -> dict[str, np.ndarray]:
    """Encode token rows longest-first in budgeted batches, shrinking the budget on out-of-memory.

    Args:
        encoder: a :class:`training.qwen_encoder.QwenEncoder` or a stand-in with
            ``forward(rows) -> {"last": array, "mean": array}`` and ``empty_cache()``.
        rows: token ids per page.
        budget: the shared :class:`BatchBudget` (shrunk in place on out-of-memory).
        on_batch: optional callback ``(pages, tokens)`` after each finished batch.

    Returns:
        ``{"last": (n, h), "mean": (n, h)}`` float32 arrays in ``rows`` order.

    Raises:
        MemoryError: if a single page does not fit in memory.
        ValueError: if a batch returns non-finite values (for example fp16 overflow).
    """
    lengths = [len(r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -lengths[i])
    results: dict[str, list[np.ndarray | None]] = {kind: [None] * len(rows) for kind in KINDS}
    while order:
        batch = take_batch(order, lengths, budget)
        try:
            out = encoder.forward([rows[i] for i in batch])
        except Exception as error:  # noqa: BLE001 - only out-of-memory is handled
            if not is_oom(error):
                raise
            encoder.empty_cache()
            if len(batch) == 1:
                raise MemoryError(f"one page of {lengths[batch[0]]} tokens does not fit in GPU memory; "
                                  "lower --max-tokens or use --device cpu") from error
            budget.shrink()
            budget.tokens = min(budget.tokens, (len(batch) - 1) * lengths[batch[0]])
            log(f"  out of memory on {len(batch)} pages x {lengths[batch[0]]} tokens; "
                f"token budget now {budget.tokens}")
            continue
        for kind in KINDS:
            values = np.asarray(out[kind], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {kind!r} features in a batch: try --dtype fp32")
            for row, i in enumerate(batch):
                results[kind][i] = values[row]
        if on_batch:
            on_batch(len(batch), sum(lengths[i] for i in batch))
        order = order[len(batch):]
    return {kind: np.stack(vectors).astype(np.float32) for kind, vectors in results.items()}


# --------------------------------------------------------------------------- storage


def next_shard_path(run_dir: Path, split: str) -> Path:
    """The next unused ``shards/<split>/shard-NNNNN.parquet`` path."""
    existing = shard_paths(run_dir, split)
    number = 1 + max((int(p.stem.split("-")[1]) for p in existing), default=-1)
    return run_dir / SHARD_DIR / split / f"shard-{number:05d}.parquet"


def write_shard(run_dir: Path, split: str, meta: pd.DataFrame, vectors: dict[str, np.ndarray]) -> Path:
    """Write one finished chunk (index columns + ``last`` + ``mean``) atomically.

    Args:
        run_dir: the feature run folder.
        split: split of every page in the chunk.
        meta: index columns except ``shard``, one row per page.
        vectors: ``{"last": (n, h), "mean": (n, h)}``.

    Returns:
        The shard path.
    """
    import pyarrow as pa

    table = pa.Table.from_pandas(meta[[c for c in INDEX_COLUMNS if c != "shard"]].reset_index(drop=True),
                                 preserve_index=False)
    for kind in KINDS:
        table = table.append_column(kind, fixed_list(vectors[kind]))
    return write_parquet_atomic(table, next_shard_path(run_dir, split))


def remove_partial_files(run_dir: Path) -> int:
    """Delete temporary files a crash left behind (``*.tmp``); return how many."""
    count = 0
    for path in run_dir.rglob("*.tmp"):
        path.unlink()
        count += 1
    return count


def check_settings(run_dir: Path, settings: dict[str, Any]) -> None:
    """Refuse to resume a run folder whose ``qwen.json`` has different encoder settings.

    Raises:
        SystemExit: naming the first setting that differs.
    """
    path = run_dir / QWEN_FILE
    if not path.is_file():
        return
    saved = json.loads(path.read_text())
    for key in COMPATIBLE_KEYS:
        if key in saved and saved[key] != settings.get(key):
            raise SystemExit(f"{path} has {key}={saved[key]!r} but this run uses {settings.get(key)!r}; "
                             "use the same settings to resume, or another --out")


# --------------------------------------------------------------------------- timing


def gpu_memory_mb(device: str | None) -> float | None:
    """Memory the GPU driver has allocated for this process, in MB (MPS or CUDA), else ``None``."""
    try:
        import torch
    except ImportError:
        return None
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (``ru_maxrss`` is bytes on macOS, KB on Linux)."""
    import resource

    scale = 1 / 2**20 if sys.platform == "darwin" else 1 / 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


class Timer:
    """Throughput bookkeeping for one session: pages/hour, tokens/second, first-100 time, ETA."""

    def __init__(self, total_pending: int, total_sample: int, device: str | None = None):
        """Start the clock.

        Args:
            total_pending: pages this session is expected to encode.
            total_sample: pages in the whole sample (done or not), for the full-sample ETA.
            device: for GPU memory sampling.
        """
        self.start = perf_counter()
        self.total_pending, self.total_sample, self.device = total_pending, total_sample, device
        self.pages = 0
        self.tokens = 0
        self.truncated = 0
        self.first_100_seconds: float | None = None
        self.first_100_tokens: int | None = None
        self.peak_gpu_mb: float | None = None

    def batch_done(self, pages: int, tokens: int) -> None:
        """Count a finished batch and sample GPU memory."""
        self.pages += pages
        self.tokens += tokens
        if self.first_100_seconds is None and self.pages >= 100:
            self.first_100_seconds = self.elapsed
            self.first_100_tokens = self.tokens
        memory = gpu_memory_mb(self.device)
        if memory is not None:
            self.peak_gpu_mb = max(self.peak_gpu_mb or 0.0, memory)

    @property
    def elapsed(self) -> float:
        """Seconds since the session started."""
        return perf_counter() - self.start

    @property
    def pages_per_hour(self) -> float:
        """Pages encoded per wall-clock hour this session."""
        return self.pages / self.elapsed * 3600 if self.pages else 0.0

    def eta_hours(self, pages: int) -> float | None:
        """Hours to encode ``pages`` more pages at this session's rate."""
        rate = self.pages_per_hour
        return pages / rate if rate else None

    def summary(self) -> dict[str, Any]:
        """The numbers written to ``timing.json``."""
        remaining = self.total_pending - self.pages
        return {
            "session_pages": self.pages, "session_seconds": round(self.elapsed, 1),
            "session_tokens": self.tokens,
            "pages_per_hour": round(self.pages_per_hour, 1),
            "tokens_per_second": round(self.tokens / self.elapsed, 1) if self.pages else None,
            "mean_tokens_per_page": round(self.tokens / self.pages, 1) if self.pages else None,
            "first_100_pages_seconds": None if self.first_100_seconds is None else round(self.first_100_seconds, 1),
            "first_100_pages_tokens": self.first_100_tokens,
            "pending_pages_left": remaining,
            "eta_hours_pending": self.eta_hours(remaining),
            "sample_pages": self.total_sample,
            "eta_hours_full_sample_from_scratch": self.eta_hours(self.total_sample),
            "slower_than_1000_pages_per_hour": bool(self.pages and self.pages_per_hour < SLOW_PAGES_PER_HOUR),
            "peak_gpu_mb": None if self.peak_gpu_mb is None else round(self.peak_gpu_mb, 1),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }


# --------------------------------------------------------------------------- extraction


class Interrupted(Exception):
    """Raised by the SIGTERM handler so a ``kill`` stops as cleanly as Ctrl-C."""


def extract(encoder, pages: pd.DataFrame, run_dir: Path, *, chunk_size: int = 64,
            budget: BatchBudget | None = None, timer: Timer | None = None) -> int:
    """Encode ``pages`` chunk by chunk and write one shard per finished chunk.

    Args:
        encoder: a :class:`training.qwen_encoder.QwenEncoder` or a stand-in with
            ``tokenize``, ``forward`` and ``empty_cache``.
        pages: pending pages from :func:`plan_pages` / :func:`pending_pages`, in order.
        run_dir: the feature run folder.
        chunk_size: pages per shard (the most a crash can lose).
        budget: batching budget (default :class:`BatchBudget`).
        timer: optional :class:`Timer` for progress lines.

    Returns:
        The number of pages written.
    """
    budget = budget or BatchBudget()
    timer = timer or Timer(len(pages), len(pages))
    written = 0
    for split, group in pages.groupby("split", sort=False):
        for start in range(0, len(group), chunk_size):
            chunk = group.iloc[start:start + chunk_size]
            tokenized = [encoder.tokenize(text) for text in chunk["text"]]
            rows = [ids for ids, _, _ in tokenized]
            vectors = encode_rows(encoder, rows, budget, timer.batch_done)
            meta = chunk[["entry_id", "pair_id", "split", "label", "text_sha"]].assign(
                n_tokens=[len(ids) for ids in rows],
                n_page_tokens=[n for _, _, n in tokenized],
                truncated=[cut for _, cut, _ in tokenized],
            )
            path = write_shard(run_dir, str(split), meta, vectors)
            written += len(chunk)
            timer.truncated += int(meta["truncated"].sum())
            eta = timer.eta_hours(timer.total_pending - timer.pages)
            log(f"{split}: +{len(chunk)} pages -> {path.name} | session {timer.pages}/{timer.total_pending} "
                f"in {timer.elapsed / 60:.1f} min | {timer.pages_per_hour:.0f} pages/h, "
                f"{timer.tokens / timer.elapsed:.0f} tok/s | ETA {'?' if eta is None else f'{eta:.2f} h'}"
                + (f" | GPU {timer.peak_gpu_mb:.0f} MB" if timer.peak_gpu_mb else ""))
    return written


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write pretty JSON atomically."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def compare_dtypes(texts: list[str], config: dict[str, Any], device: str, dtypes: list[str]) -> dict[str, Any]:
    """Encode ``texts`` one page at a time in fp32 and in each of ``dtypes``; report the disagreement.

    Returns:
        Per dtype and feature kind: max and mean cosine distance to fp32, and the
        count of pages with non-finite values.
    """
    from training.qwen_encoder import QwenEncoder

    def run(dtype: str) -> dict[str, np.ndarray]:
        """Encode all texts with one dtype (batch size one, so no padding is involved)."""
        encoder = QwenEncoder(config, device=device, dtype=dtype)
        out = [encoder.forward([encoder.tokenize(t)[0]]) for t in texts]
        encoder._model = None  # free the weights before loading the next dtype
        encoder.empty_cache()
        return {kind: np.concatenate([o[kind] for o in out]) for kind in KINDS}

    reference = run("fp32")
    result: dict[str, Any] = {"pages": len(texts), "device": device, "reference": "fp32"}
    for dtype in dtypes:
        other = run(dtype)
        for kind in KINDS:
            a, b = reference[kind], other[kind]
            finite = np.isfinite(b).all(axis=1)
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            distance = 1 - cos[finite]
            result[f"{dtype}_{kind}"] = {
                "max_cosine_distance": float(distance.max()) if len(distance) else None,
                "mean_cosine_distance": float(distance.mean()) if len(distance) else None,
                "non_finite_pages": int((~finite).sum()),
            }
    return result


def push_features(run_dir: Path, tag: str, repo: str | None = None) -> str:
    """Upload a run folder's consolidated features to ``features/qwen/<tag>/<run>/`` in the dataset repo.

    Uploads ``qwen.json``, ``timing.json``, ``dtype_check.json``, ``index.parquet``
    and ``last/``/``mean/`` (not the shards). The repo must already exist and be
    private; nothing is created.

    Raises:
        SystemExit: if ``HF_DATA_REPO`` is unset, the repo is public, or the data is ``dev``/``fixture``.
    """
    from huggingface_hub import HfApi

    repo = repo or os.environ.get("HF_DATA_REPO")
    if not repo:
        raise SystemExit("--push needs HF_DATA_REPO (set it in .env)")
    if tag.startswith(("dev", "fixture")):
        raise SystemExit(f"refusing to push features of the temporary {tag!r} data")
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; features of gated pages go to a private repo only")
    path_in_repo = f"{HUB_PREFIX}/{tag}/{run_dir.name}"
    api.upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(run_dir), path_in_repo=path_in_repo,
        allow_patterns=["qwen.json", "timing.json", "dtype_check.json", "index.parquet",
                        "last/*.parquet", "mean/*.parquet"],
        commit_message=f"Qwen features {tag}/{run_dir.name}",
    )
    uri = f"hf://datasets/{repo}/{path_in_repo}"
    log(f"uploaded {run_dir} -> {uri}")
    return uri


# --------------------------------------------------------------------------- CLI


def load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Read ``KEY=value`` lines from ``.env`` into the environment (existing values win)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line of ``python -m training.qwen_embed``."""
    parser = argparse.ArgumentParser(
        prog="python -m training.qwen_embed",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Run frozen Qwen3.5-0.8B-Base (pinned revision) over the sampled pages and save two "
            "last-layer vectors per page: the final (end-of-text) token's state and the mean over all "
            "tokens. Policy 'clip' keeps the first (max_tokens-1)//2 and the last (max_tokens-1)-that page "
            "tokens, then appends EOS (2047 + 2048 + 1 at 4096). Sample: the first --train-pairs training "
            "pairs of a seed-42 pair shuffle plus every val and test page. Resumable: rerun the same command "
            "after Ctrl-C or a crash and finished pages are skipped. Outputs go to "
            "<out>/<tag>/<policy><max_tokens>-<view>/ (git-ignored); --push uploads them to the private "
            "HF_DATA_REPO under features/qwen/."),
        epilog=("Overnight run (Apple GPU): caffeinate -i python -m training.qwen_embed --data auto "
                "--splits val,test,train --train-pairs 2000 --policy clip --max-tokens 4096 --view markdown --dtype fp16"),
    )
    parser.add_argument("--policy", choices=["clip", "windows"], default="clip",
                        help="how a long page is fitted: clip = keep start and end; windows is not implemented")
    parser.add_argument("--splits", default="val,test,train",
                        help="comma-separated splits, processed in this order (a split absent from --data is skipped)")
    parser.add_argument("--data", default="auto",
                        help="auto | dev (TEMPORARY: BrowseSafe++ file 0, no test) | fixture | a local folder | "
                             "splits/v1 (any splits/<name> in HF_DATA_REPO)")
    parser.add_argument("--view", choices=["markdown", "html"], default="markdown", help="text column fed to Qwen")
    parser.add_argument("--train-pairs", type=int, default=1000,
                        help="training pairs to sample with seed 42 (0 = all); val and test are always whole")
    parser.add_argument("--max-tokens", type=int, default=4096, help="tokens per page including the EOS token")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="parent folder of the feature runs")
    parser.add_argument("--tag", default=None, help="data name in the output path (default: from --data)")
    parser.add_argument("--limit", type=int, default=0, help="encode at most N new pages this session (0 = all)")
    parser.add_argument("--chunk-size", type=int, default=64, help="pages per shard file (the most a crash loses)")
    parser.add_argument("--batch-tokens", type=int, default=16384,
                        help="padded tokens per forward pass (halved automatically on GPU out-of-memory)")
    parser.add_argument("--max-batch", type=int, default=16, help="pages per forward pass at most")
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto", help="torch device")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto",
                        help="compute dtype; auto = fp16 on MPS/CUDA, fp32 on CPU")
    parser.add_argument("--compare-dtypes", type=int, default=0, metavar="N",
                        help="instead of extracting, encode the first N planned pages in fp32, fp16 and bf16 and "
                             "write dtype_check.json with the cosine distances")
    parser.add_argument("--push", action="store_true",
                        help="upload the consolidated features to the private HF_DATA_REPO (never creates a repo)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the command; returns the ``timing.json`` contents (or the dtype comparison)."""
    global _LOG_FILE
    args = parse_args(argv)
    load_dotenv()
    if args.policy == "windows":
        raise NotImplementedError("--policy windows (512-token windows stepping 384) is not implemented; "
                                  "use --policy clip (PLAN 7.2 lists windows as optional)")
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = sorted(set(splits) - set(SPLITS))
    if unknown:
        raise SystemExit(f"unknown splits {unknown}; choose from {SPLITS}")

    source = load_source(args.data, splits)
    tag = args.tag or source.tag
    run_dir = args.out / tag / f"{args.policy}{args.max_tokens}-{args.view}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = run_dir / "progress.log"
    for split in splits:
        if split not in source.frames:
            log(f"{split}: not in {source.source}; skipped")
    pages = plan_pages(source.frames, splits, args.view, args.train_pairs)
    log(f"data={source.source} tag={tag} sample: " + json.dumps(pages["split"].value_counts().to_dict()))

    import torch

    from training.model_card import git_sha
    from training.qwen_encoder import QwenEncoder, default_device, resolve_dtype

    torch.manual_seed(SEED)
    device = default_device() if args.device == "auto" else args.device
    dtype = resolve_dtype(args.dtype, device)
    config = {**DEFAULT_QWEN_CONFIG, "policy": args.policy, "max_tokens": args.max_tokens}

    if args.compare_dtypes:
        texts = pages["text"].head(args.compare_dtypes).tolist()
        result = compare_dtypes(texts, config, device, ["fp16", "bf16"])
        result["git_sha"] = git_sha()
        write_json(run_dir / "dtype_check.json", result)
        log(json.dumps(result, indent=2))
        return result

    settings = {**config, "view": args.view, "dtype": dtype}
    check_settings(run_dir, settings)
    removed = remove_partial_files(run_dir)
    if removed:
        log(f"removed {removed} partial file(s) left by an interrupted run")
    todo = pending_pages(pages, read_index(run_dir))
    log(f"{len(pages) - len(todo)} pages already done, {len(todo)} to go")
    if args.limit:
        todo = todo.head(args.limit)

    encoder = QwenEncoder(config, device=device, dtype=dtype)
    began = perf_counter()
    encoder.forward([encoder.tokenize("Warm-up page.")[0]])  # loads weights and compiles kernels
    load_seconds = perf_counter() - began
    info = encoder.describe()
    qwen_json = {
        **settings, "pooling": "last", "poolings_saved": list(KINDS), "hidden_size": info["hidden_size"],
        "clip_rule": (f"first {(args.max_tokens - 1) // 2} + last {args.max_tokens - 1 - (args.max_tokens - 1) // 2} "
                      "page tokens, then EOS; pages that fit are kept whole"),
        "padding": "right; final-token vector read at each row's last real position (the EOS)",
        "mean_pooling": "average of the last hidden state over all real tokens (page tokens + EOS), in float32",
        "device": info["device"], "torch_version": info["torch_version"],
        "transformers_version": info["transformers_version"],
        "data": {"source": source.source, "tag": tag, "file_sha256": source.shas,
                 "splits": splits, "train_pairs": args.train_pairs, "seed": SEED,
                 "pages": pages["split"].value_counts().to_dict()},
        "git_sha": git_sha(), "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(run_dir / QWEN_FILE, qwen_json)
    log(f"model ready in {load_seconds:.1f}s on {info['device']} ({info['dtype']}); run folder {run_dir}")

    timer = Timer(len(todo), len(pages), device=info["device"])
    budget = BatchBudget(tokens=args.batch_tokens, max_batch=args.max_batch)

    def on_sigterm(signum, frame):
        """Turn ``kill`` into a clean stop, like Ctrl-C."""
        raise Interrupted()

    signal.signal(signal.SIGTERM, on_sigterm)
    status = "finished"
    try:
        extract(encoder, todo, run_dir, chunk_size=args.chunk_size, budget=budget, timer=timer)
    except (KeyboardInterrupt, Interrupted):
        status = "interrupted"
        log("interrupted: finished shards are kept; rerun the same command to resume")
    finally:
        index = read_index(run_dir)
        timing = {
            "status": status, **timer.summary(), "model_load_seconds": round(load_seconds, 1),
            "batch_tokens_final": budget.tokens, "batch_shrinks": budget.shrinks,
            "max_batch": budget.max_batch, "chunk_size": args.chunk_size,
            "pages_done_total": int(len(index)),
            "pages_done_by_split": index["split"].value_counts().to_dict(),
            "truncated_share_done": float(index["truncated"].astype(bool).mean()) if len(index) else None,
            "device": info["device"], "dtype": info["dtype"], "max_tokens": args.max_tokens,
            "view": args.view, "git_sha": qwen_json["git_sha"],
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        write_json(run_dir / "timing.json", timing)
        consolidate(run_dir)
        log(f"{status}: {timer.pages} pages this session, {len(index)} done in total; "
            f"{timing['pages_per_hour']} pages/h"
            + (" (SLOWER than 1,000 pages/h: shrink --train-pairs)" if timing["slower_than_1000_pages_per_hour"] else ""))
    if status == "interrupted":
        sys.exit(130)
    if args.push:
        push_features(run_dir, tag)
    return timing


if __name__ == "__main__":
    main()
