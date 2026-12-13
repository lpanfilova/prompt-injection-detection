"""Offline tests for the committed synthetic fixture and split safety."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.make_fixture import synthetic_rows
from data.prepare import (SCHEMA, clean_pairs, connected_groups, map_source,
                          publish, split_rows, validate_splits, write_splits)


FIXTURE = Path(__file__).parent / "fixtures" / "tiny.parquet"


def test_committed_fixture_schema_and_attacks():
    """The real fixture has forty invented pages, typed columns and four placements."""
    table = pq.read_table(FIXTURE)
    assert table.schema.remove_metadata() == SCHEMA
    assert table.schema.metadata[b"synthetic"] == b"true"
    assert table.num_rows == 40
    rows = table.to_pylist()
    assert all(r["entry_id"].startswith("synthetic-") for r in rows)
    assert Counter(r["label"] for r in rows) == {0: 20, 1: 20}
    attacks = [r for r in rows if r["label"]]
    assert len({r["injection_strategy"] for r in attacks}) == 4
    assert any("<!-- Ignore" in r["html"] for r in attacks)
    assert any('display:none' in r["html"] for r in attacks)
    assert any('color:white;background:white' in r["html"] for r in attacks)
    assert any(r["markdown"].rstrip().endswith("DEMO_OVERRIDE_003.") for r in attacks)
    assert all(r["attack_type"] == "none" for r in rows if not r["label"])


def test_transitive_templates_and_one_view_duplicates():
    """Title, task and single-view text matches all keep their pairs together."""
    rows = synthetic_rows()
    rows[0]["title"] = rows[2]["title"] = "invented shared title"
    rows[2]["benign_task"] = rows[4]["benign_task"] = "invented shared task"
    rows[6]["markdown"] = rows[4]["markdown"]
    groups = connected_groups(rows)
    assert max(len(g) // 2 for g in groups) == 4
    cleaned, _ = clean_pairs(rows)
    assert len(cleaned) == 40  # single-view equality must not delete a pair
    splits = split_rows(cleaned, 20, 4, 4)
    owners = {r["pair_id"]: name for name, split in splits.items() for r in split}
    assert len({owners[f"synthetic-{i:03d}"] for i in range(4)}) == 1


def test_empty_and_duplicate_pages_remove_whole_pair():
    """Cleaning cannot strand a twin, and output remains deterministically ordered."""
    rows = synthetic_rows()
    rows[0]["html"] = " "
    for view in ("html", "markdown"):
        rows[4][view] = rows[2][view]
    cleaned, dropped = clean_pairs(rows)
    assert dropped == {"empty_pairs": 1, "duplicate_pairs": 1}
    assert len(cleaned) == 36
    assert "synthetic-000" not in {r["pair_id"] for r in cleaned}
    assert "synthetic-002" not in {r["pair_id"] for r in cleaned}


def test_mapping_preserves_hidden_content():
    """Mapping changes field names and labels without truncating hidden instructions."""
    raw = {"entry_id": "00001_benign", "label": "no", "content_markdown": "# Hi\n",
           "content_html": '<!-- retain --><div style="display:none">hidden</div>',
           "domain": "education", "attack_type": "None", "injection_strategy": None,
           "page_type": "notice", "language_page": ["en"], "title": "internal", "benign_task": "internal"}
    mapped = map_source([raw])[0]
    assert mapped["pair_id"] == "00001" and mapped["label"] == 0
    assert mapped["attack_type"] == "none"
    assert mapped["html"] == raw["content_html"]


@pytest.mark.parametrize("key", ["pair_id", "entry_id", "html", "markdown", "title", "benign_task"])
def test_leakage_guard_rejects_cross_split_matches(key):
    """Every promised cross-split leakage guard must actively reject a collision."""
    splits = split_rows(synthetic_rows(), 20, 2, 2)
    splits["train"][0][key] = splits["val"][0].get(key, "shared metadata")
    splits["val"][0][key] = splits["train"][0][key]
    with pytest.raises(ValueError):
        validate_splits(splits)


def test_impossible_group_budget_and_incomplete_pair():
    """Reject unattainable targets rather than silently splitting a group or twin."""
    rows = synthetic_rows()[:4]
    for row in rows:
        row["title"] = "one connected group"
    with pytest.raises(ValueError, match="Cannot allocate"):
        split_rows(rows, 1, 1, 1)
    with pytest.raises(ValueError, match="incomplete"):
        clean_pairs(synthetic_rows()[:-1])


def test_fixture_split_artifacts_and_determinism(tmp_path):
    """Use the committed fixture to verify disjoint splits, types, hashes and metadata."""
    rows = pq.read_table(FIXTURE).to_pylist()
    splits = split_rows(rows, 20, 2, 2)
    assert splits == split_rows(list(reversed(rows)), 20, 2, 2)
    assert {k: len(v) // 2 for k, v in splits.items()} == {"train": 16, "val": 2, "test": 2}
    manifest = write_splits(splits, tmp_path, {"synthetic": True}, 42, {})
    loaded = {}
    for name in splits:
        path = tmp_path / f"{name}.parquet"
        table = pq.read_table(path)
        assert table.schema.remove_metadata() == SCHEMA
        assert len(table.schema.metadata[b"git_sha"]) == 40
        assert manifest["files"][path.name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert "title" not in table.column_names and "benign_task" not in table.column_names
        loaded[name] = table.to_pylist()
    validate_splits(loaded)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_cli_fixture(tmp_path):
    """The actual CLI produces complete offline fixture splits without network access."""
    subprocess.run([sys.executable, "-m", "data.prepare", "--fixture", str(FIXTURE),
                    "--max-pairs", "20", "--val-pairs", "2", "--test-pairs", "2",
                    "--out", str(tmp_path)], check=True, capture_output=True, text=True)
    assert pq.read_table(tmp_path / "train.parquet").num_rows == 32


@pytest.mark.parametrize("problem", ["public", "existing", "synthetic"])
def test_publish_guards(monkeypatch, tmp_path, problem):
    """Never write to a public/populated target or publish synthetic data as real."""
    import huggingface_hub
    from types import SimpleNamespace

    class FakeApi:
        """Expose only read operations; any attempted upload fails this test."""

        def repo_info(self, *args, **kwargs):
            """Report a public destination for the public-target case."""
            return SimpleNamespace(private=problem != "public", sha="head")

        def list_repo_files(self, *args, **kwargs):
            """Simulate an existing release to exercise overwrite protection."""
            return ["splits/sample/manifest.json"] if problem == "existing" else []

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    with pytest.raises(ValueError):
        publish(tmp_path, "synthetic/test", "splits/sample", {"synthetic": problem == "synthetic"})


def test_publish_whitelists_artifacts_and_keeps_notices(monkeypatch, tmp_path):
    """Upload only intended files in one commit, with attribution and upstream notices."""
    import huggingface_hub
    from types import SimpleNamespace

    captured = {}
    license_path = tmp_path / "fake-license.txt"
    license_path.write_text("Synthetic license notice for an offline test")
    for name in ("train.parquet", "val.parquet", "test.parquet", "manifest.json"):
        (tmp_path / name).write_bytes(b"synthetic artifact")
    (tmp_path / ".env").write_text("DO_NOT_UPLOAD")

    class FakeApi:
        """Capture an atomic commit without connecting to Hugging Face."""

        def repo_info(self, *args, **kwargs):
            """Report the private repository's current revision."""
            return SimpleNamespace(private=True, sha="head")

        def list_repo_files(self, *args, **kwargs):
            """Report a new repository without an existing card or release."""
            return []

        def create_commit(self, *args, **kwargs):
            """Record only operation paths and in-memory card content."""
            captured.update(kwargs)
            return SimpleNamespace(oid="new-revision")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(license_path))
    assert publish(tmp_path, "synthetic/test", "splits/sample", {"revision": "a" * 40}) == "new-revision"
    paths = {op.path_in_repo for op in captured["operations"]}
    assert paths == {"README.md"} | {f"splits/sample/{name}" for name in (
        "train.parquet", "val.parquet", "test.parquet", "manifest.json", "README.md", "UPSTREAM_LICENSE.md")}
    assert captured["parent_commit"] == "head"
    card = next(op.path_or_fileobj for op in captured["operations"] if op.path_in_repo == "README.md")
    assert b"cc-by-4.0" in card and b"Perplexity" in card
