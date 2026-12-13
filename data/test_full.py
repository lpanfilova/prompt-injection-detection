"""Offline full-corpus tests using only invented rows and fake token counts."""

from collections import Counter
import json
import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.full import cache_source, compact_rows, file_hash, prepare_full
from data.lengths import count_rows, summarize
from data.make_fixture import synthetic_rows
from data.prepare import (SCHEMA, clean_pairs, connected_groups, map_source,
                          normalize_text, publish, split_rows, validate_splits)
from data.stratify import attack_counts, quotas, take_balanced_groups


def source_rows():
    """Represent invented fixture pages with the upstream column names."""
    return [{"entry_id": r["entry_id"], "label": "yes" if r["label"] else "no",
             "content_html": r["html"], "content_markdown": r["markdown"],
             "title": r["pair_id"], "benign_task": "task-" + r["pair_id"],
             **{k: r[k] for k in ("domain", "attack_type", "injection_strategy", "page_type", "language_page")}}
            for r in synthetic_rows()]


class FakeTokenizer:
    """Count whitespace words in tests while remembering complete batch inputs."""

    def __init__(self):
        """Keep batches for asserting no page is cut into smaller fragments."""
        self.batches = []

    def encode_batch(self, texts, add_special_tokens):
        """Return stand-in encodings without reading any model or using a network."""
        assert not add_special_tokens
        self.batches.append(list(texts))
        return [text.split() for text in texts]


def test_normalization_is_lossless_and_strict():
    """Normalize UTF-8 input, preserve invisible payload text and reject corruption."""
    text = '<!-- café -->\r\n<div style="display:none">\u200bhidden</div>'
    assert normalize_text(text) == text
    assert normalize_text(text.encode()) == text
    assert normalize_text(b"\xef\xbb\xbfhello") == "hello"
    with pytest.raises(UnicodeError):
        normalize_text(b"\xff")
    with pytest.raises(UnicodeError):
        normalize_text("\ud800")


def test_projected_cache_reuse_and_corruption_repair(monkeypatch, tmp_path):
    """Cache receipts bind columns and revision; corrupted files must be refetched."""
    import huggingface_hub
    from data.prepare import SOURCE_COLUMNS

    calls = []
    info = SimpleNamespace(sha="a" * 40, siblings=[SimpleNamespace(rfilename="data/members-train-0000.parquet"),
                                                 SimpleNamespace(rfilename="test/data/test-0000.parquet")])

    class FakeApi:
        """Provide a training/test listing without accessing Hugging Face."""

        def __init__(self, **kwargs):
            """Accept the test's fake authentication."""

        def dataset_info(self, *a, **kw):
            """Return immutable invented metadata."""
            return info

    def fake_read(fs, path, columns):
        """Verify projection and refuse any official test or screenshot request."""
        assert columns == SOURCE_COLUMNS and "screenshot" not in columns
        assert "/test/" not in path
        calls.append(path)
        return pa.Table.from_pylist(source_rows())

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "invented-test-token")
    monkeypatch.setattr("data.hub.RangeFileSystem", lambda **kwargs: object())
    monkeypatch.setattr("data.hub.read_columns", fake_read)
    paths, source = cache_source("a" * 40, tmp_path)
    assert len(paths) == 1 and source["partition"] == "train"
    cache_source("a" * 40, tmp_path)
    assert len(calls) == 1
    paths[0].write_bytes(b"corrupted invented cache")
    cache_source("a" * 40, tmp_path)
    assert len(calls) == 2 and pq.read_table(paths[0]).num_rows == 40


def test_compact_index_has_same_cleaning_and_groups():
    """Digests must preserve the decisions made by full text and metadata."""
    rows = map_source(source_rows())
    rows[0]["title"] = rows[2]["title"] = "shared title"
    rows[2]["benign_task"] = rows[4]["benign_task"] = "shared task"
    rows[6]["markdown"] = rows[4]["markdown"]
    compact = compact_rows(rows)
    assert all("html" not in row and "markdown" not in row for row in compact)
    plain_groups = [{r["pair_id"] for r in g} for g in connected_groups(rows)]
    compact_groups = [{r["pair_id"] for r in g} for g in connected_groups(compact)]
    assert plain_groups == compact_groups
    assert len(clean_pairs(compact)[0]) == len(clean_pairs(rows)[0]) == 40


def test_balancing_and_exact_group_sizes():
    """Achieve proportional holdouts where possible and keep mixed groups intact."""
    rows = synthetic_rows()
    for i, row in enumerate(rows):
        if row["label"]:
            row["attack_type"] = "A" if i // 2 < 10 else "B"
    groups = connected_groups(rows)
    selected, remaining = take_balanced_groups(groups, 4, random.Random(42))
    assert attack_counts([r for g in selected for r in g]) == {"A": 2, "B": 2}
    assert sum(len(g) for g in remaining) == 32
    splits = split_rows(rows, 0, 4, 4, stratify=True)
    assert {k: len(v) // 2 for k, v in splits.items()} == {"train": 12, "val": 4, "test": 4}
    assert all(attack_counts(splits[k]) == {"A": 2, "B": 2} for k in ("val", "test"))
    assert splits == split_rows(list(reversed(rows)), 0, 4, 4, stratify=True)
    assert quotas(Counter({"common": 97, "rare": 3}), 10) == {"common": 9, "rare": 1}
    for row in rows[:4]:
        row["title"] = "one indivisible group"
    selected, _ = take_balanced_groups(connected_groups(rows[:4]), 2, random.Random(42))
    assert len(selected) == 1
    with pytest.raises(ValueError):
        take_balanced_groups(connected_groups(rows[:4]), 1, random.Random(42))


def test_length_batches_and_percentiles():
    """Long pages remain whole; character counts and interpolated quantiles are exact."""
    tokenizer = FakeTokenizer()
    rows = [{"html": "a " * 100, "markdown": "café"}, {"html": "x y z", "markdown": "one two"}]
    counts = count_rows(rows, tokenizer, max_batch_chars=10)
    assert counts["html"] == {"chars": [200, 5], "tokens": [100, 3]}
    assert counts["markdown"] == {"chars": [4, 7], "tokens": [1, 2]}
    assert any(batch == ["a " * 100] for batch in tokenizer.batches)
    stats = summarize([0, 1, 2, 3])
    assert stats["median"] == 1.5 and stats["max"] == 3
    assert stats["p95"] == pytest.approx(2.85)


def test_full_pipeline_and_resumable_lengths(monkeypatch, tmp_path):
    """Run global grouping across shard boundaries, export, hashing and cached counts."""
    rows = source_rows()
    rows[0]["content_html"] = ""  # Remove a complete pair, even across source chunks.
    paths = [tmp_path / "part-0.parquet", tmp_path / "part-1.parquet"]
    pq.write_table(pa.Table.from_pylist(rows[:17]), paths[0])
    pq.write_table(pa.Table.from_pylist(rows[17:]), paths[1])
    source = {"repo": "invented/test", "revision": "a" * 40, "partition": "train", "shards": [p.name for p in paths]}
    monkeypatch.setattr("data.full.cache_source", lambda *a: (paths, source))
    tokenizer = FakeTokenizer()
    monkeypatch.setattr("data.lengths.make_tokenizer", lambda *a: (tokenizer, "tokenizer-hash"))
    args = SimpleNamespace(revision="a" * 40, cache_dir=tmp_path, out=tmp_path / "out",
                           val_pairs=2, test_pairs=2, seed=42, tokenizer_revision="b" * 40)
    manifest = prepare_full(args)
    assert manifest["source_pages_before_cleaning"] == 40
    assert manifest["dropped_pairs"] == {"empty_pairs": 1}
    loaded = {}
    for name, pairs in (("train", 15), ("val", 2), ("test", 2)):
        path = args.out / f"{name}.parquet"
        table = pq.read_table(path)
        assert table.schema.remove_metadata() == SCHEMA
        assert table.num_rows == 2 * pairs
        assert manifest["files"][path.name]["sha256"] == file_hash(path)
        loaded[name] = table.to_pylist()
    validate_splits(loaded)
    stats = json.loads((args.out / "length_stats.json").read_text())
    assert stats["views"]["html"]["tokens"]["count"] == 38
    assert manifest["length_stats"]["sha256"] == file_hash(args.out / "length_stats.json")
    batches = len(tokenizer.batches)
    assert prepare_full(args) == manifest
    assert len(tokenizer.batches) == batches  # Counts were reused, not recomputed.


def test_full_publish_preserves_sample_card(monkeypatch, tmp_path):
    """Add v1 configuration and length stats without deleting the sample or notes."""
    import huggingface_hub
    import yaml

    captured = {}
    card_path = tmp_path / "root.md"
    card_path.write_text("---\nlicense: cc-by-4.0\nconfigs:\n- config_name: sample\n  data_files: []\n---\nTeam notes to retain.\n")
    license_path = tmp_path / "upstream.md"
    license_path.write_text("Invented upstream notice")
    for name in ("train.parquet", "val.parquet", "test.parquet", "manifest.json", "length_stats.json"):
        (tmp_path / name).write_bytes(b"invented test artifact")

    class FakeApi:
        """Capture writes and report an existing sample-only private repository."""

        def repo_info(self, *a, **kw):
            """Return a parent commit for compare-and-swap publishing."""
            return SimpleNamespace(private=True, sha="parent")

        def list_repo_files(self, *a, **kw):
            """Expose existing sample paths, which must remain untouched."""
            return ["README.md", "splits/sample/train.parquet"]

        def create_commit(self, *a, **kw):
            """Record the attempted atomic commit."""
            captured.update(kw)
            return SimpleNamespace(oid="new")

    def fake_download(repo, filename, **kwargs):
        """Serve a root card or license from the test's local invented files."""
        return str(card_path if filename == "README.md" else license_path)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert publish(tmp_path, "invented/team", "splits/v1", {"revision": "a" * 40}) == "new"
    operations = {op.path_in_repo: op for op in captured["operations"]}
    assert "splits/v1/length_stats.json" in operations
    assert not any(path.startswith("splits/sample/") for path in operations)
    card = operations["README.md"].path_or_fileobj.decode()
    metadata = yaml.safe_load(card.split("---\n")[1])
    assert [c["config_name"] for c in metadata["configs"]] == ["sample", "v1"]
    assert "Team notes to retain." in card
