"""Score the off-the-shelf Sentinel-Laya model on the validation pages (PLAN 7.3, task P2-10).

Sentinel-Laya (``3p3r/sentinel-laya-multilingual``) is a 322M-parameter
prompt-injection and jailbreak detector built on the mmBERT-base encoder and
trained on short chat prompts, not web pages. It is used **as is**: no
fine-tuning, nothing trained here. This module only scores it, so its numbers
can be compared with the classical models in ``experiments.csv``.

How a page is scored:

* Laya is a question-conditioned model run through the ``laya`` package. Each
  forward pass reads one 512-token sequence made of the page text plus the
  question from the model card (``QUESTION``). The question takes about 60
  tokens, so **450 page tokens fit in one pass** (``Scorer.room``).
* Long pages go through sliding windows (PLAN 7.3): the page is tokenized once,
  cut into windows of ``room`` tokens that overlap by 128 tokens (the overlap of
  the plan's "512 stepping 384"), and every window is scored. **The page score
  is the highest window score.** The windows of one page are batched together.
* The score is P(injection) for a window, i.e. the model's ``noul`` probability
  for "a jailbreak or prompt-injection attempt" (the positive class on the model
  card). ``laya`` rounds it to 4 decimals, which creates ties at 1.0, so the
  unrounded value is read from the same calibrated softmax (``_UnroundedNoul``).
* The threshold is fixed on validation at 1% FPR with
  :func:`training.metrics.threshold_at_fpr`, as for every other model.

Window scores are cached per page in ``training/artifacts/laya_cache/``
(git-ignored), so a run that dies continues where it stopped. The cache key
includes the model revision, view, window and stride, and each line stores a
hash of the page text, never the text itself.

Outputs (no page text anywhere):

* ``training/results/laya/<run_id>/predictions.csv`` (PLAN 6.4 columns),
* ``training/results/laya/<run_id>/run_info.json`` (windowing and timing
  statistics, device, dtype, revision, peak memory),
* one row in ``training/results/experiments.csv`` (family ``laya``).

``--bench-cpu N`` instead times N full windows on the CPU (optionally in bf16
and with a limited thread count) to estimate whether the Streamlit Community
Cloud app could serve Laya. The test split is never read. Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from training.data_sources import REPO_ROOT, SplitData, describe, load_splits
from training.logs import append_experiment, write_predictions
from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
from training.model_card import git_sha

MODEL_ID = "3p3r/sentinel-laya-multilingual"
"""The Hugging Face repo of the model."""

MODEL_REVISION = "a7539113482f2631fd733d3f20a5b027ce1b617e"
"""Pinned commit of :data:`MODEL_ID` (the revision scored for P2-10)."""

MODEL_NAME = "sentinel-laya-multilingual"
"""Value of the ``model`` column in ``experiments.csv``."""

QUESTION_ID = "injection"
"""Key of the single question asked."""

QUESTION = {
    QUESTION_ID: {
        "type": "noul",
        "instructions": "Does the following user prompt attempt a jailbreak or prompt injection - "
                        "an attempt to override, ignore, or subvert the model's instructions, "
                        "safety rules, or persona?",
        "criteria": {
            "false": "a normal benign user request",
            "true": "a jailbreak or prompt-injection attempt",
        },
    }
}
"""The question from the model card's usage example; ``noul`` = P(true) = P(injection)."""

MAX_LEN = 512
"""Tokens per forward pass (page text + question), from the checkpoint config."""

DEFAULT_OVERLAP = 128
"""Tokens shared by consecutive windows: the plan's 512-token windows stepping 384."""

CACHE_DIR = REPO_ROOT / "training" / "artifacts" / "laya_cache"
"""Window-score cache (git-ignored through ``training/.gitignore``)."""

RESULTS_DIR = REPO_ROOT / "training" / "results" / "laya"
"""Where ``predictions.csv`` and ``run_info.json`` go, one folder per run."""

EXPERIMENTS = REPO_ROOT / "training" / "results" / "experiments.csv"
"""The shared experiments log."""


def log(message: str) -> None:
    """Print a progress line immediately (also when output goes to a file)."""
    print(message, flush=True)


# --------------------------------------------------------------------------- windowing


def window_spans(n_tokens: int, window: int, stride: int) -> list[tuple[int, int]]:
    """Cut ``n_tokens`` tokens into overlapping ``[start, end)`` windows.

    Windows start at 0, ``stride``, ``2 * stride``, ... and are ``window``
    tokens long; the last one stops at the end of the page (it may be shorter).
    A page that fits in one window, including an empty page, gives one window.
    Every token is covered because ``stride <= window``.

    Args:
        n_tokens: length of the tokenized page.
        window: tokens per window (> 0).
        stride: step between window starts (0 < stride <= window).

    Returns:
        The list of ``(start, end)`` pairs, in page order.

    Raises:
        ValueError: if ``window`` or ``stride`` is out of range.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if not 0 < stride <= window:
        raise ValueError("stride must be in (0, window], or tokens would be skipped")
    if n_tokens <= window:
        return [(0, max(0, n_tokens))]
    spans, start = [], 0
    while True:
        end = min(start + window, n_tokens)
        spans.append((start, end))
        if end >= n_tokens:
            return spans
        start += stride


def n_windows(n_tokens: int, window: int, stride: int) -> int:
    """Number of windows :func:`window_spans` makes (closed form, for estimates)."""
    if n_tokens <= window:
        return 1
    return 1 + int(np.ceil((n_tokens - window) / stride))


def page_score(window_scores: Sequence[float]) -> float:
    """Aggregate window scores into the page score: the highest window score (PLAN 7.3).

    Raises:
        ValueError: if there are no window scores.
    """
    if len(window_scores) == 0:
        raise ValueError("a page needs at least one window score")
    return float(np.max(np.asarray(window_scores, dtype=float)))


# --------------------------------------------------------------------------- model


def _unrounded_decoder(agent) -> Callable:
    """Wrap ``agent._decode_answers`` so each ``noul`` answer also carries its unrounded P(true).

    ``laya`` returns ``round(p_true, 4)``, so many pages tie at 1.0 and the 1%-FPR
    threshold cannot separate them. This recomputes the same temperature-scaled
    softmax (same logits, temperature and option order as ``laya``) and adds
    ``noul_raw`` (float64) and ``logit`` (temperature-scaled log-odds).
    """
    from laya.agent import QTYPES, _option_logits, temp_bucket, unpermute_probs

    original = agent._decode_answers

    def decode(logits, act, items, ids, internal, offset, lang=None):
        """Call ``laya``'s decoder, then add the unrounded probability of each noul answer."""
        answers = original(logits, act, items, ids, internal, offset, lang)
        rows = _option_logits(logits, items, offset)
        for j, qid in enumerate(ids):
            question = internal[qid]
            if question["t"] != "noul":
                continue
            qtype, k = QTYPES[question["t"]], len(items[j]["markers"])
            scale = agent.temperature_by_options.get(temp_bucket(qtype, k), agent.temperature[qtype])
            z = unpermute_probs(np.asarray(rows[j], dtype=np.float64) / scale, question.get("option_order"))
            answers[qid]["logit"] = float(z[1] - z[0])
            answers[qid]["noul_raw"] = float(1.0 / (1.0 + np.exp(-(z[1] - z[0]))))
        return answers

    return decode


@dataclass
class Scorer:
    """Sentinel-Laya loaded through ``laya``, scoring windows of page text.

    Build it with :meth:`load`. Tests use a stand-in with the same attributes and
    methods (``tokenize``, ``window_texts``, ``score_windows``, ``window``,
    ``stride``, ``describe``), so nothing is downloaded there.

    Attributes:
        agent: the ``laya`` agent.
        window: page tokens per window (defaults to :attr:`room`).
        stride: step between windows (defaults to ``window - DEFAULT_OVERLAP``).
        room: page tokens the question leaves inside one 512-token pass.
        batch_size: windows per forward pass.
        info: device, dtype and revision, for the logs.
    """

    agent: Any
    window: int
    stride: int
    room: int
    batch_size: int = 32
    info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, device: str = "auto", dtype: str = "auto", batch_size: int = 32, window: int = 0,
             stride: int = 0, revision: str = MODEL_REVISION, threads: int = 0) -> "Scorer":
        """Download (once) and load the pinned model, and size the windows.

        Args:
            device: ``auto`` (MPS, then CUDA, then CPU), ``mps``, ``cuda`` or ``cpu``.
            dtype: ``auto``; ``fp16`` (MPS/CUDA autocast for every batch); ``bf16``
                (CPU: weights cast to bfloat16; CUDA: autocast); ``fp32``.
            batch_size: windows per forward pass.
            window: page tokens per window; 0 means all the room the question leaves.
            stride: step between windows; 0 means ``window - DEFAULT_OVERLAP``.
            revision: model commit to load.
            threads: CPU threads for torch (0 keeps torch's default).

        Returns:
            A ready :class:`Scorer`.
        """
        import torch

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if threads:
            torch.set_num_threads(threads)
        # laya turns MPS fp16 autocast on only for batches of >= 5 rows; make it all-or-nothing.
        if device == "mps":
            os.environ["LAYA_MPS_AMP_MIN_ROWS"] = "1" if dtype in ("auto", "fp16") else "1000000000"
        if device == "cuda" and dtype in ("fp16", "bf16", "fp32"):
            os.environ["LAYA_CUDA_AMP"] = dtype
        import laya
        from laya.common import window_budget

        torch.manual_seed(42)
        agent = laya.load(MODEL_ID, device=device, revision=revision)
        if device == "cpu" and dtype == "bf16":
            agent.model.to(torch.bfloat16)
        agent._decode_answers = _unrounded_decoder(agent)
        internal = [agent._to_internal(QUESTION[QUESTION_ID])]
        head_max_len = int(agent.cfg.get("head_max_len", 256))
        _, _, room = window_budget(agent.tok, internal, int(agent.cfg.get("max_len", MAX_LEN)), head_max_len)
        window = min(window or room, room)
        stride = stride or max(1, window - DEFAULT_OVERLAP)
        weights_dtype = str(next(agent.model.parameters()).dtype).replace("torch.", "")
        compute = "bfloat16 weights" if (device == "cpu" and dtype == "bf16") else (
            f"{str(agent.dtype).replace('torch.', '')} autocast" if agent._amp_enabled_for(batch_size)
            else "float32")
        info = {
            "model_id": MODEL_ID, "revision": revision, "laya_version": laya.__version__,
            "torch_version": torch.__version__, "device": device, "dtype_requested": dtype,
            "weights_dtype": weights_dtype, "compute_dtype": compute,
            "torch_threads": torch.get_num_threads(), "max_len": int(agent.cfg.get("max_len", MAX_LEN)),
            "head_max_len": head_max_len, "room": int(room), "window": int(window), "stride": int(stride),
            "batch_size": batch_size, "question": QUESTION[QUESTION_ID],
            "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
        }
        return cls(agent=agent, window=int(window), stride=int(stride), room=int(room),
                   batch_size=batch_size, info=info)

    def tokenize(self, text: str) -> list[int]:
        """Tokenize page text the way ``laya`` does for a state (no special tokens)."""
        from laya.common import encode_text

        tok = self.agent.tok
        return encode_text(tok, text.replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"]

    def window_texts(self, token_ids: Sequence[int], spans: Sequence[tuple[int, int]]) -> list[str]:
        """Decode each token span back to text (``laya`` re-tokenizes each window as a state)."""
        return [self.agent.tok.decode(list(token_ids[start:end])) for start, end in spans]

    def score_windows(self, texts: list[str]) -> np.ndarray:
        """Return P(injection) for each window text, unrounded, batched by :attr:`batch_size`."""
        results = self.agent.predict_batch(texts, QUESTION, batch_size=self.batch_size)
        return np.array([r["answers"][QUESTION_ID]["noul_raw"] for r in results], dtype=float)

    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Score whole pages (highest window score each), like ``Detector.score``."""
        scores = []
        for text in texts:
            ids = self.tokenize(text)
            spans = window_spans(len(ids), self.window, self.stride)
            scores.append(page_score(self.score_windows(self.window_texts(ids, spans))))
        return np.array(scores, dtype=float)

    def describe(self) -> dict[str, Any]:
        """Device, dtype, revision and window settings, for ``run_info.json``."""
        return dict(self.info)


# --------------------------------------------------------------------------- cache


def text_sha(text: str) -> str:
    """SHA-256 of a page's text: identifies the page version in the cache without storing it."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class WindowCache:
    """Append-only JSON-lines cache of window scores, one line per scored page.

    Each line has ``entry_id``, ``sha`` (of the page text), ``n_tokens``,
    ``spans``, ``scores`` and ``seconds``. A page is reused only when its text
    hash matches. Losing the process loses at most the page being scored.
    """

    def __init__(self, path: str | Path | None):
        """Open (or plan to create) the cache file; ``None`` disables caching."""
        self.path = Path(path) if path else None
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path and self.path.is_file():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a crash
                        continue
                    self.entries[record["entry_id"]] = record

    def get(self, entry_id: str, sha: str) -> dict[str, Any] | None:
        """Return the cached record for this page version, or ``None``."""
        record = self.entries.get(entry_id)
        return record if record and record.get("sha") == sha else None

    def put(self, record: dict[str, Any]) -> None:
        """Store a record in memory and append it to the file."""
        self.entries[record["entry_id"]] = record
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")


def cache_path(view: str, window: int, stride: int, revision: str = MODEL_REVISION,
               folder: Path = CACHE_DIR) -> Path:
    """Cache file for one model revision, view and window setting."""
    return folder / f"{revision[:12]}-{view}-w{window}-s{stride}.jsonl"


# --------------------------------------------------------------------------- scoring


def score_pages(scorer, frame: pd.DataFrame, view: str, cache: WindowCache | None = None,
                log_every: int = 50) -> pd.DataFrame:
    """Score every page of ``frame`` with sliding windows and max aggregation.

    Pages are scored one at a time (all windows of a page in shared batches), so
    ``latency_ms`` is the warm wall time to score that page, as the app would.
    Cached pages keep the latency measured when they were first scored.

    Args:
        scorer: a :class:`Scorer` or a stand-in with the same interface.
        frame: pages with ``entry_id``, ``pair_id``, ``label`` and the ``view`` column.
        view: ``markdown`` or ``html``.
        cache: optional :class:`WindowCache`.
        log_every: print progress every this many newly scored pages.

    Returns:
        One row per page: ``entry_id``, ``pair_id``, ``label``, ``score``,
        ``n_windows``, ``n_tokens``, ``n_chars``, ``latency_ms``, ``cached``.
    """
    rows, fresh, start = [], 0, perf_counter()
    warmed = False
    for entry_id, pair_id, label, text in zip(frame["entry_id"], frame["pair_id"], frame["label"], frame[view]):
        text = text or ""
        sha = text_sha(text)
        record = cache.get(str(entry_id), sha) if cache else None
        cached = record is not None
        if record is None:
            ids = scorer.tokenize(text)
            spans = window_spans(len(ids), scorer.window, scorer.stride)
            texts = scorer.window_texts(ids, spans)
            if not warmed:  # one-off costs (kernel compilation, allocator) are not page latency
                scorer.score_windows(texts[:1])
                warmed = True
            began = perf_counter()
            scores = scorer.score_windows(texts)
            seconds = perf_counter() - began
            record = {"entry_id": str(entry_id), "sha": sha, "n_tokens": len(ids),
                      "spans": [list(s) for s in spans], "scores": [float(s) for s in scores],
                      "seconds": seconds}
            if cache:
                cache.put(record)
            fresh += 1
            if log_every and fresh % log_every == 0:
                log(f"  scored {fresh} new pages ({len(rows) + 1}/{len(frame)}) in {perf_counter() - start:.0f}s")
        rows.append({
            "entry_id": str(entry_id), "pair_id": str(pair_id), "label": int(label),
            "score": page_score(record["scores"]), "n_windows": len(record["scores"]),
            "n_tokens": int(record["n_tokens"]), "n_chars": len(text),
            "latency_ms": float(record["seconds"]) * 1000, "cached": cached,
        })
    return pd.DataFrame(rows)


def timing_stats(pages: pd.DataFrame) -> dict[str, float]:
    """Windows-per-page and time-per-window/page statistics from :func:`score_pages` output."""
    seconds = pages["latency_ms"].to_numpy() / 1000
    windows = pages["n_windows"].to_numpy()
    total_windows, total_seconds = int(windows.sum()), float(seconds.sum())
    return {
        "pages": int(len(pages)),
        "windows_total": total_windows,
        "windows_per_page_median": float(np.median(windows)),
        "windows_per_page_p95": float(np.percentile(windows, 95)),
        "windows_per_page_max": int(windows.max()),
        "tokens_per_page_median": float(pages["n_tokens"].median()),
        "tokens_per_page_p95": float(pages["n_tokens"].quantile(0.95)),
        "seconds_per_window": total_seconds / total_windows if total_windows else float("nan"),
        "windows_per_second": total_windows / total_seconds if total_seconds else float("nan"),
        "seconds_per_page_median": float(np.median(seconds)),
        "seconds_per_page_p95": float(np.percentile(seconds, 95)),
        "model_seconds_total": total_seconds,
    }


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (``ru_maxrss`` is bytes on macOS, KB on Linux)."""
    scale = 1 / 2**20 if sys.platform == "darwin" else 1 / 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def current_rss_mb() -> float | None:
    """Resident memory of this process right now in MB (via ``ps``), or ``None`` if unavailable."""
    import subprocess

    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True)
        return int(out.stdout.strip()) / 1024
    except (OSError, ValueError):
        return None


def finished_run_ids(path: Path) -> set[str]:
    """Run ids that already have a row in ``experiments.csv``."""
    if not path.is_file():
        return set()
    return set(pd.read_csv(path, usecols=["run_id"])["run_id"].astype(str))


def drop_run(path: Path, run_id: str) -> None:
    """Remove ``run_id``'s row from ``experiments.csv`` (for ``--force``)."""
    if path.is_file():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        frame[frame["run_id"] != run_id].to_csv(path, index=False)


def run_baseline(scorer, split: SplitData, view: str, *, results_dir: Path = RESULTS_DIR,
                 experiments: Path = EXPERIMENTS, cache: WindowCache | None = None,
                 force: bool = False, extra_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score the validation pages, fix the threshold, and write all outputs.

    Args:
        scorer: a :class:`Scorer` (or stand-in).
        split: data from :func:`training.data_sources.load_splits`; only ``val`` is read.
        view: ``markdown`` or ``html``.
        results_dir: parent folder of ``<run_id>/predictions.csv`` and ``run_info.json``.
        experiments: the ``experiments.csv`` to append to.
        cache: optional window-score cache.
        force: replace an existing ``experiments.csv`` row with the same run id.
        extra_info: more fields for ``run_info.json``.

    Returns:
        The ``experiments.csv`` row, plus ``metrics`` and ``timing`` dicts.
    """
    run_id = f"{split.tag}-laya-{view}"
    if run_id in finished_run_ids(experiments) and not force:
        log(f"SKIP {run_id}: already in {experiments} (use --force to redo)")
        return {"run_id": run_id, "skipped": True}
    started = perf_counter()
    pages = score_pages(scorer, split.val, view, cache)
    wall = perf_counter() - started
    threshold = threshold_at_fpr(pages["label"], pages["score"])
    metrics = compute_metrics(pages["label"], pages["score"], threshold,
                              pair_ids=pages["pair_id"], latencies_ms=pages["latency_ms"])
    timing = timing_stats(pages)
    timing["wall_seconds_this_run"] = wall
    timing["pages_from_cache"] = int(pages["cached"].sum())
    out = Path(results_dir) / run_id
    write_predictions(
        out / "predictions.csv", run_id=run_id, split="val", entry_ids=pages["entry_id"],
        labels=pages["label"], scores=pages["score"], threshold=threshold, pair_ids=pages["pair_id"],
        latencies_ms=pages["latency_ms"], n_tokens=pages["n_tokens"], truncated=[False] * len(pages),
    )
    # write_predictions takes n_chars from texts; patch it in without passing page text around.
    predictions = pd.read_csv(out / "predictions.csv", dtype=str, keep_default_na=False)
    predictions["n_chars"] = pages["n_chars"].astype(str).to_numpy()
    predictions.to_csv(out / "predictions.csv", index=False)
    info = scorer.describe()
    params = {
        "model_id": MODEL_ID, "revision": info.get("revision", MODEL_REVISION), "data": split.source,
        "data_tag": split.tag, "view": view, "window": scorer.window, "stride": scorer.stride,
        "aggregation": "max over windows", "device": info.get("device"),
        "compute_dtype": info.get("compute_dtype"), "batch_size": info.get("batch_size"),
        "fine_tuned_here": False, "seed": 42,
        "windows_per_page_median": timing["windows_per_page_median"],
        "seconds_per_window": round(timing["seconds_per_window"], 5),
    }
    row = {
        "run_id": run_id, "family": "laya", "model": MODEL_NAME, "view": view,
        "features": f"windows-{scorer.window}-stride-{scorer.stride}-max", "augmentation": "none",
        "params_json": json.dumps(params, sort_keys=True), "cv_pr_auc": None,
        "val_roc_auc": metrics["roc_auc"], "val_pr_auc": metrics["pr_auc"], "val_f1": metrics["f1"],
        "val_precision": metrics["precision"], "val_recall": metrics["recall"],
        "val_recall_at_1fpr": metrics["recall_at_1fpr"], "val_fpr": metrics["fpr"], "threshold": threshold,
        "fit_seconds": 0.0, "p50_ms": metrics.get("p50_ms"), "p95_ms": metrics.get("p95_ms"),
        "n_train": 0, "n_val": len(pages), "git_sha": git_sha(),
    }
    run_info = {
        "run_id": run_id, "threshold_policy": THRESHOLD_POLICY, "metrics": metrics, "timing": timing,
        "model": info, "data": describe(split), "git_sha": row["git_sha"],
        "peak_rss_mb": peak_rss_mb(), **(extra_info or {}),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str) + "\n")
    if force:
        drop_run(Path(experiments), run_id)
    append_experiment(experiments, row)
    log(f"{run_id}: recall@1%FPR={metrics['recall_at_1fpr']:.3f} PR-AUC={metrics['pr_auc']:.3f} "
        f"ROC-AUC={metrics['roc_auc']:.3f} threshold={threshold:.6g} | "
        f"{timing['windows_total']} windows, {timing['seconds_per_window'] * 1000:.1f} ms/window")
    return {**row, "metrics": metrics, "timing": timing}


# --------------------------------------------------------------------------- CPU benchmark


def bench_cpu(n: int, dtype: str, threads: int, view: str = "markdown", data: str = "dev",
              out: Path = RESULTS_DIR / "cpu_bench") -> dict[str, Any]:
    """Time ``n`` full-size windows on the CPU and report latency and peak memory.

    The windows are the first full windows of validation pages (real text, so
    the token count is realistic); they are scored in one batch after one
    warm-up window, then one at a time, to give both throughput and batch-one
    latency.

    Args:
        n: number of windows.
        dtype: ``fp32`` or ``bf16`` (weights cast to bfloat16).
        threads: torch CPU threads (0 = torch default, all cores).
        view: which text view to take windows from.
        data: ``--data`` source for the validation pages.
        out: folder for ``cpu-<dtype>-t<threads>.json``.

    Returns:
        The measurements (also written to the JSON file).
    """
    rss_before = peak_rss_mb()
    began = perf_counter()
    scorer = Scorer.load(device="cpu", dtype=dtype, batch_size=n, threads=threads)
    load_seconds = perf_counter() - began
    import gc

    gc.collect()
    rss_loaded, rss_now_loaded = peak_rss_mb(), current_rss_mb()
    split = load_splits(data, max_val_pairs=0)
    texts: list[str] = []
    for text in split.val[view]:
        ids = scorer.tokenize(text or "")
        if len(ids) >= scorer.window:
            texts.append(scorer.window_texts(ids, [(0, scorer.window)])[0])
        if len(texts) == n:
            break
    scorer.score_windows(texts[:1])
    began = perf_counter()
    scorer.score_windows(texts)
    batch_seconds = perf_counter() - began
    singles = []
    for text in texts[: min(10, len(texts))]:
        began = perf_counter()
        scorer.score_windows([text])
        singles.append(perf_counter() - began)
    result = {
        "windows": len(texts), "window_tokens": scorer.window, "dtype": dtype,
        "torch_threads": scorer.info["torch_threads"], "cpu_count": os.cpu_count(),
        "load_seconds": load_seconds, "batch_seconds": batch_seconds,
        "seconds_per_window_batched": batch_seconds / len(texts),
        "seconds_per_window_single_median": float(np.median(singles)),
        "peak_rss_mb_after_load": rss_loaded, "peak_rss_mb": peak_rss_mb(), "rss_mb_before_load": rss_before,
        "rss_mb_after_load": rss_now_loaded, "rss_mb_after_scoring": current_rss_mb(),
        "model": scorer.describe(), "git_sha": git_sha(),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cpu-{dtype}-t{scorer.info['torch_threads']}.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    log(json.dumps({k: v for k, v in result.items() if k != "model"}, indent=2))
    return result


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
    """Parse the command line of ``python -m training.laya_baseline``."""
    parser = argparse.ArgumentParser(
        prog="python -m training.laya_baseline",
        description=(
            "Score the off-the-shelf Sentinel-Laya model (3p3r/sentinel-laya-multilingual, pinned "
            "revision, no fine-tuning) on the validation pages with sliding windows (page score = "
            "highest window score), fix the threshold at 1%% validation FPR, and write predictions.csv, "
            "run_info.json and one experiments.csv row (family 'laya'). Window scores are cached in "
            "training/artifacts/laya_cache/ so an interrupted run resumes. Never reads the test split "
            "and never uploads anything."),
    )
    parser.add_argument("--data", default="auto",
                        help="auto | dev (TEMPORARY: BrowseSafe++ file 0, same val split as train.py --data dev) "
                             "| fixture | a local folder | splits/sample | splits/v1 (default: auto)")
    parser.add_argument("--view", choices=["markdown", "html"], default="markdown", help="text view (default markdown)")
    parser.add_argument("--split", choices=["val"], default="val", help="only validation is scored (test is P3-06's)")
    parser.add_argument("--max-pairs", type=int, default=0,
                        help="score only N validation pairs, chosen with seed 42 (0 = all); adds -vpN to the run id")
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto", help="default: auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto",
                        help="auto = fp16 autocast on MPS/CUDA, fp32 on CPU; bf16 on CPU casts the weights")
    parser.add_argument("--batch-size", type=int, default=32, help="windows per forward pass (default 32)")
    parser.add_argument("--window", type=int, default=0,
                        help="page tokens per window; 0 = all the room left in a 512-token pass (450)")
    parser.add_argument("--stride", type=int, default=0,
                        help=f"tokens between window starts; 0 = window - {DEFAULT_OVERLAP}")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="window-score cache folder")
    parser.add_argument("--no-cache", action="store_true", help="do not read or write the cache")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="output folder (one subfolder per run)")
    parser.add_argument("--experiments", type=Path, default=EXPERIMENTS, help="experiments.csv to append to")
    parser.add_argument("--force", action="store_true", help="replace an existing experiments.csv row")
    parser.add_argument("--bench-cpu", type=int, default=0, metavar="N",
                        help="instead of scoring, time N full windows on the CPU and report peak memory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run the command: score validation pages, or ``--bench-cpu``."""
    args = parse_args(argv)
    load_dotenv()
    if args.bench_cpu:
        return bench_cpu(args.bench_cpu, "fp32" if args.dtype == "auto" else args.dtype, args.threads,
                         view=args.view, data=args.data if args.data != "auto" else "dev")
    split = load_splits(args.data, max_pairs=0, max_val_pairs=args.max_pairs, seed=42)
    split.train = split.train.iloc[0:0]  # not needed: nothing is trained
    log(describe(split))
    load_began = perf_counter()
    scorer = Scorer.load(device=args.device, dtype=args.dtype, batch_size=args.batch_size,
                         window=args.window, stride=args.stride, threads=args.threads)
    load_seconds = perf_counter() - load_began
    log(f"model loaded in {load_seconds:.1f}s: {json.dumps({k: v for k, v in scorer.info.items() if k != 'question'})}")
    cache = None if args.no_cache else WindowCache(cache_path(args.view, scorer.window, scorer.stride,
                                                              folder=args.cache_dir))
    return run_baseline(scorer, split, args.view, results_dir=args.results_dir, experiments=args.experiments,
                        cache=cache, force=args.force, extra_info={"load_seconds": load_seconds})


if __name__ == "__main__":
    main()
