"""Tests for the Qwen feature extractor (``training.qwen_embed``) and its loader (``training.qwen_features``).

A fake encoder stands in for Qwen, so nothing is downloaded and no GPU is
needed. Pages are synthetic (``training.data_sources.synthetic_frame``).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from training import qwen_embed as qe
from training.data_sources import sample_pairs, synthetic_frame
from training.qwen_encoder import clip_tokens
from training.qwen_features import (INDEX_COLUMNS, consolidate, load_feature_frame, load_features, probe,
                                    read_index, shard_paths)

HIDDEN = 8


class FakeEncoder:
    """Stand-in for ``QwenEncoder``: one token per character, deterministic vectors, optional OOM.

    Attributes:
        calls: the batch sizes passed to :meth:`forward`.
        oom_above: raise an MPS-style out-of-memory error when a batch has more
            padded tokens than this.
        crash_after: raise ``RuntimeError("boom")`` on this forward call (1-based).
    """

    def __init__(self, max_tokens: int = 64, oom_above: int | None = None, crash_after: int | None = None):
        """Configure the fake."""
        self.max_tokens, self.oom_above, self.crash_after = max_tokens, oom_above, crash_after
        self.calls: list[int] = []
        self.emptied = 0

    def tokenize(self, text: str):
        """Characters as token ids, clipped like the real encoder, plus an EOS id of 0."""
        ids = [ord(c) % 250 + 1 for c in text]
        kept, cut = clip_tokens(ids, self.max_tokens - 1)
        return kept + [0], cut, len(ids)

    def forward(self, rows):
        """Vectors that depend only on each row (not on the batch), so batching can be checked."""
        width = max(len(r) for r in rows)
        if self.oom_above is not None and len(rows) * width > self.oom_above:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        self.calls.append(len(rows))
        if self.crash_after is not None and len(self.calls) >= self.crash_after:
            raise RuntimeError("boom")
        last = np.array([[r[-2] if len(r) > 1 else 0] * HIDDEN for r in rows], dtype=np.float32)
        last += np.arange(HIDDEN, dtype=np.float32)
        mean = np.array([[np.mean(r)] * HIDDEN for r in rows], dtype=np.float32)
        return {"last": last, "mean": mean}

    def empty_cache(self):
        """Count cache releases."""
        self.emptied += 1


def frames(n_pairs: int = 12) -> dict[str, pd.DataFrame]:
    """Synthetic train/val/test frames with disjoint pairs."""
    frame = synthetic_frame(n_pairs=n_pairs)
    pairs = sorted(frame["pair_id"].unique())
    third = len(pairs) // 3
    parts = {"train": pairs[:third], "val": pairs[third:2 * third], "test": pairs[2 * third:]}
    return {name: frame[frame["pair_id"].isin(ids)].reset_index(drop=True) for name, ids in parts.items()}


def test_clip_keeps_head_and_tail():
    """At 4,096 tokens with EOS: first 2,047 + last 2,048 page tokens."""
    tokens = list(range(10_000))
    kept, cut = clip_tokens(tokens, 4095)
    assert cut and len(kept) == 4095
    assert kept[:2047] == tokens[:2047]
    assert kept[2047:] == tokens[-2048:]
    short, cut_short = clip_tokens(tokens[:100], 4095)
    assert short == tokens[:100] and not cut_short


def test_fake_tokenize_matches_budget():
    """The row fed to the model never exceeds max_tokens and ends with EOS."""
    encoder = FakeEncoder(max_tokens=16)
    ids, cut, n = encoder.tokenize("x" * 40)
    assert len(ids) == 16 and ids[-1] == 0 and cut and n == 40


def test_plan_pages_samples_whole_pairs_in_seed_order():
    """Train keeps N complete pairs (the same ones sample_pairs picks); val/test stay whole."""
    data = frames(30)
    pages = qe.plan_pages(data, ["val", "train", "test"], "markdown", train_pairs=4)
    train = pages[pages["split"] == "train"]
    assert train["pair_id"].nunique() == 4 and len(train) == 8
    assert train.groupby("pair_id")["label"].sum().eq(1).all()  # one injected page per pair
    assert set(train["pair_id"]) == set(sample_pairs(data["train"], 4, 42)["pair_id"])
    assert (pages["split"] == "val").sum() == len(data["val"])
    assert list(pages["split"].drop_duplicates()) == ["val", "train", "test"]
    # nested: a bigger sample starts with the smaller one
    bigger = qe.plan_pages(data, ["train"], "markdown", train_pairs=6)
    assert set(train["pair_id"]) <= set(bigger["pair_id"])
    assert "text" in pages and pages["text_sha"].str.len().eq(64).all()


def test_plan_pages_rejects_duplicate_ids():
    """An entry_id in two splits is an error."""
    data = frames(9)
    data["test"] = pd.concat([data["test"], data["train"].head(1)], ignore_index=True)
    with pytest.raises(ValueError):
        qe.plan_pages(data, ["train", "test"], "markdown", train_pairs=0)


def test_take_batch_respects_budget():
    """Batches are cut by padded tokens and page count; one long page still runs alone."""
    lengths = [100, 50, 50, 40, 10]
    order = [0, 1, 2, 3, 4]
    assert qe.take_batch(order, lengths, qe.BatchBudget(tokens=200, max_batch=8)) == [0, 1]
    assert qe.take_batch(order, lengths, qe.BatchBudget(tokens=50, max_batch=8)) == [0]
    assert qe.take_batch([1, 2, 3, 4], lengths, qe.BatchBudget(tokens=10_000, max_batch=2)) == [1, 2]


def test_encode_rows_is_batch_invariant_and_ordered():
    """Results come back in input order and match one-at-a-time encoding."""
    encoder = FakeEncoder()
    rows = [encoder.tokenize(t)[0] for t in ["aaa", "b" * 30, "cc", "d" * 12]]
    batched = qe.encode_rows(encoder, rows, qe.BatchBudget(tokens=1000, max_batch=4))
    single = qe.encode_rows(FakeEncoder(), rows, qe.BatchBudget(tokens=1, max_batch=1))
    for kind in ("last", "mean"):
        assert batched[kind].shape == (4, HIDDEN)
        np.testing.assert_array_equal(batched[kind], single[kind])
    np.testing.assert_allclose(batched["mean"][:, 0], [np.mean(r) for r in rows], rtol=1e-6)


def test_encode_rows_shrinks_batch_on_oom():
    """A simulated out-of-memory error halves the budget and retries; results are unchanged."""
    encoder = FakeEncoder(oom_above=100)
    rows = [encoder.tokenize("x" * 39)[0] for _ in range(6)]  # 40 tokens each
    budget = qe.BatchBudget(tokens=1000, max_batch=16)
    out = qe.encode_rows(encoder, rows, budget)
    assert out["last"].shape == (6, HIDDEN)
    assert budget.shrinks >= 1 and budget.tokens <= 100
    assert encoder.emptied >= 1 and max(encoder.calls) <= 2


def test_encode_rows_single_page_oom_raises():
    """If one page alone does not fit, shrinking cannot help: MemoryError."""
    encoder = FakeEncoder(oom_above=10)
    with pytest.raises(MemoryError):
        qe.encode_rows(encoder, [encoder.tokenize("x" * 30)[0]], qe.BatchBudget())


def test_is_oom():
    """Only out-of-memory errors are retried."""
    assert qe.is_oom(RuntimeError("MPS backend out of memory"))
    assert qe.is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not qe.is_oom(RuntimeError("shape mismatch"))
    assert not qe.is_oom(ValueError("out of memory"))


def test_extract_writes_shards_index_and_resumes(tmp_path):
    """Chunks become shards; a rerun skips finished pages; the loader returns sorted, aligned data."""
    pages = qe.plan_pages(frames(12), ["train", "val", "test"], "markdown", train_pairs=0)
    run = tmp_path / "run"
    first = qe.extract(FakeEncoder(), pages.head(10), run, chunk_size=4)
    assert first == 10
    assert len(shard_paths(run)) == 3  # 4 + 4 + 2 train pages
    index = read_index(run)
    assert list(index.columns) == list(INDEX_COLUMNS)
    assert len(index) == 10 and index["entry_id"].is_unique

    todo = qe.pending_pages(pages, index)
    assert len(todo) == len(pages) - 10 and not set(todo["entry_id"]) & set(index["entry_id"])
    qe.extract(FakeEncoder(), todo, run, chunk_size=4)
    index = read_index(run)
    assert len(index) == len(pages)
    assert qe.pending_pages(pages, index).empty

    X, y, ids = load_features(run, "val", kind="last")
    val = pages[pages["split"] == "val"].sort_values("entry_id")
    assert list(ids) == list(val["entry_id"]) and list(y) == list(val["label"])
    assert X.shape == (len(val), HIDDEN) and X.dtype == np.float32
    expected = FakeEncoder().forward([FakeEncoder().tokenize(t)[0] for t in val["text"]])["last"]
    np.testing.assert_array_equal(X, expected)


def test_changed_text_is_recomputed(tmp_path):
    """A page whose text changed (different hash) is not treated as done."""
    pages = qe.plan_pages(frames(6), ["train"], "markdown", train_pairs=0)
    run = tmp_path / "run"
    qe.extract(FakeEncoder(), pages, run, chunk_size=8)
    changed = pages.copy()
    changed.loc[0, "text"] = "edited"
    changed.loc[0, "text_sha"] = qe.text_sha("edited")
    todo = qe.pending_pages(changed, read_index(run))
    assert list(todo["entry_id"]) == [changed.loc[0, "entry_id"]]


def test_crash_mid_chunk_keeps_finished_shards(tmp_path):
    """A crash inside a chunk loses only that chunk; temporary files are cleaned on restart."""
    pages = qe.plan_pages(frames(12), ["train", "val"], "markdown", train_pairs=0)
    run = tmp_path / "run"
    with pytest.raises(RuntimeError, match="boom"):
        qe.extract(FakeEncoder(crash_after=3), pages, run, chunk_size=4,
                   budget=qe.BatchBudget(tokens=10_000, max_batch=4))
    done = read_index(run)
    assert len(done) == 8  # two finished chunks of four
    (run / "shards" / "train" / "shard-00002.parquet.tmp").write_bytes(b"half a file")
    assert qe.remove_partial_files(run) == 1
    todo = qe.pending_pages(pages, read_index(run))
    qe.extract(FakeEncoder(), todo, run, chunk_size=4)
    assert len(read_index(run)) == len(pages)


def test_consolidate_and_loader_without_shards(tmp_path):
    """Consolidated <kind>/<split>.parquet files load the same as the shards (as after a download)."""
    import shutil

    pages = qe.plan_pages(frames(9), ["train", "val"], "markdown", train_pairs=0)
    run = tmp_path / "run"
    qe.extract(FakeEncoder(), pages, run, chunk_size=5)
    from_shards = load_features(run, "train", kind="mean")
    written = consolidate(run)
    assert (run / "last" / "val.parquet") in written and (run / "index.parquet").is_file()
    shutil.rmtree(run / "shards")
    from_files = load_features(run, "train", kind="mean")
    for a, b in zip(from_shards, from_files):
        np.testing.assert_array_equal(a, b)
    meta, _ = load_feature_frame(run, "train", "last")
    assert {"pair_id", "n_tokens", "truncated", "n_page_tokens"} <= set(meta.columns)
    assert len(read_index(run)) == len(pages)
    with pytest.raises(FileNotFoundError):
        load_features(run, "test")
    with pytest.raises(ValueError):
        load_features(run, "train", kind="max")


def test_probe_runs_on_fake_features(tmp_path):
    """The logistic-regression sanity check returns held-out PR-AUC on a pair-grouped split."""
    pages = qe.plan_pages(frames(30), ["train"], "markdown", train_pairs=0)
    run = tmp_path / "run"
    qe.extract(FakeEncoder(max_tokens=512), pages, run, chunk_size=16)
    result = probe(run, kind="mean")
    assert result["n_fit"] + result["n_held_out"] == len(pages)
    assert 0 <= result["pr_auc"] <= 1


def test_check_settings_refuses_mismatch(tmp_path):
    """A run folder made with other encoder settings is not resumed."""
    (tmp_path / "qwen.json").write_text(json.dumps({"max_tokens": 4096, "dtype": "fp16"}))
    qe.check_settings(tmp_path, {"max_tokens": 4096, "dtype": "fp16"})
    with pytest.raises(SystemExit):
        qe.check_settings(tmp_path, {"max_tokens": 2048, "dtype": "fp16"})


def test_timer_summary():
    """Throughput, first-100 time and ETA are reported."""
    timer = qe.Timer(total_pending=300, total_sample=6000)
    timer.start -= 360  # pretend six minutes have passed
    timer.batch_done(100, 250_000)
    summary = timer.summary()
    assert summary["first_100_pages_seconds"] is not None
    assert 900 < summary["pages_per_hour"] < 1100
    assert summary["slower_than_1000_pages_per_hour"] in (True, False)
    assert summary["eta_hours_full_sample_from_scratch"] == pytest.approx(6000 / summary["pages_per_hour"], rel=0.05)


def test_windows_policy_not_implemented():
    """--policy windows fails with a clear message instead of silently clipping."""
    with pytest.raises(NotImplementedError, match="windows"):
        qe.main(["--policy", "windows", "--data", "fixture"])


def test_help_text(capsys):
    """--help documents the command."""
    with pytest.raises(SystemExit):
        qe.parse_args(["--help"])
    out = capsys.readouterr().out
    assert "--train-pairs" in out and "resum" in out.lower()


def test_push_refuses_dev_data(tmp_path, monkeypatch):
    """Features of the temporary dev data are never uploaded."""
    monkeypatch.setenv("HF_DATA_REPO", "someone/private-data")
    with pytest.raises(SystemExit, match="dev"):
        qe.push_features(tmp_path, "dev0")
