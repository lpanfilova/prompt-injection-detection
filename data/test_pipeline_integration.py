"""Exercise the fixture CLI, release reuse and app handoff without real data."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest

from data.augment import main
from data.fetch_release import FILES, fetch
from data.full import file_hash


ROOT = Path(__file__).resolve().parents[1]


def test_exact_fixture_command_is_offline_and_deterministic(tmp_path, monkeypatch):
    """Run the issue's exact arguments without network or fixture-directory writes."""
    import huggingface_hub

    def no_network(*args, **kwargs):
        """Fail if a fixture command attempts any Hub access."""
        pytest.fail("Fixture mode must stay offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", no_network)
    monkeypatch.setattr(huggingface_hub, "HfApi", no_network)
    fixture = ROOT / "data/fixtures/tiny.parquet"
    before = file_hash(fixture)
    hashes = []
    for name in ("first", "repeat"):
        output = tmp_path / name / "train_augmented.parquet"
        monkeypatch.setattr(sys, "argv", ["data.augment", "--in", str(fixture), "--out", str(output)])
        main()
        rows = pq.read_table(output).to_pylist()
        original = pq.read_table(fixture).to_pylist()
        assert len(rows) == 60
        assert [{k: row[k] for k in original[0]} for row in rows[:40]] == original
        assert {r["source_entry_id"] for r in rows} <= {r["entry_id"] for r in original}
        assert {r["augmentation"] for r in rows} == {"none", "obfuscate", "relocate"}
        assert len({r["entry_id"] for r in rows}) == 60
        report = json.loads(output.with_suffix(".report.json").read_text())
        assert report["source"]["synthetic"] and report["seed"] == 42
        assert report["original_and_heldout_hashes_unchanged"]
        assert output.with_suffix(".png").is_file()
        hashes.append(file_hash(output))
    assert hashes[0] == hashes[1] and file_hash(fixture) == before
    monkeypatch.setattr(sys, "argv", ["data.augment", "--in", str(fixture), "--out", str(tmp_path / "never"), "--push"])
    with pytest.raises(SystemExit):
        main()
    assert not (tmp_path / "never").exists()


@pytest.fixture()
def fake_hub(tmp_path, monkeypatch):
    """Provide checksum-bound invented downloads with a pinned manifest."""
    import huggingface_hub
    import data.fetch_release as module

    folder = tmp_path / "hub"
    folder.mkdir()
    manifest = {"files": {}}
    for name in FILES:
        (folder / name).write_bytes(("invented " + name).encode())
        manifest["files"][name] = {"sha256": file_hash(folder / name)}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"hub_revision": "a" * 40, "manifest_sha256": file_hash(folder / "manifest.json")}))
    monkeypatch.setattr(module, "RECEIPT", receipt)
    info = SimpleNamespace(private=True)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(repo_info=lambda *a, **kw: info))
    calls = []

    def download(repo, path, **kwargs):
        """Record exact requested paths and reject unpinned calls."""
        assert kwargs == {"repo_type": "dataset", "revision": "a" * 40}
        calls.append(path)
        return str(folder / Path(path).name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return folder, info, calls


def test_release_reuse_pins_checksums_and_never_downloads_test(fake_hub, tmp_path):
    """Download only training inputs, then reuse matching files on a repeat run."""
    folder, _, calls = fake_hub
    out = tmp_path / "out"
    result = fetch(out, "invented/private")
    assert result["checksums_verified"]
    assert set(calls) == {"splits/v1/" + name for name in (*FILES, "manifest.json")}
    assert set(p.name for p in out.iterdir()) == {*FILES, "manifest.json"}
    calls.clear()
    fetch(out, "invented/private")
    assert calls == ["splits/v1/manifest.json"]
    assert all(file_hash(out / n) == file_hash(folder / n) for n in FILES)


def test_release_refuses_public_corrupt_and_conflicting_files(fake_hub, tmp_path):
    """Protect privacy, downloaded integrity and existing local work."""
    folder, info, _ = fake_hub
    out = tmp_path / "out"
    info.private = False
    with pytest.raises(ValueError, match="private"):
        fetch(out)
    info.private = True
    (folder / "val.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        fetch(out)
    assert not out.exists()
    out.mkdir()
    (out / "train.parquet").write_bytes(b"existing local work")
    with pytest.raises(ValueError, match="conflicts"):
        fetch(out)
    assert (out / "train.parquet").read_bytes() == b"existing local work"


def test_normal_pipeline_reuses_release_without_upload_or_test(tmp_path):
    """Execute the real shell orchestration with stand-in trainer/evaluator CLIs."""
    stub = '''#!/usr/bin/env python3
import json, pathlib, sys
with pathlib.Path("calls.jsonl").open("a") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
if "training.train" in sys.argv:
    model = pathlib.Path("training/artifacts/models/demo/model_card.json")
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("{}")
'''
    for folder in (".venv", ".eval-venv"):
        path = tmp_path / folder / "bin/python"
        path.parent.mkdir(parents=True)
        path.write_text(stub)
        path.chmod(0o755)
    env = dict(os.environ, HF_TOKEN="invented", HF_DATA_REPO="invented/private", HF_MODEL_REPO="invented/models",
               PREPARE="false", CONFIGS="classical", MAX_PAIRS="0", PIPELINE_EXPERIMENTS="experiments.csv")
    subprocess.run(["bash", str(ROOT / "infra/run_validation.sh")], cwd=tmp_path, env=env, check=True, capture_output=True)
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert calls[0] == ["-m", "data.fetch_release", "--repo", "invented/private", "--out", "data/processed"]
    assert not any("--push" in call or "data.augment" in call or "data.prepare" in call for call in calls)
    assert calls[-1][1] == "evaluation.evaluate" and calls[-1][calls[-1].index("--split") + 1] == "val"


def test_app_data_page_loads_all_seven_aggregate_charts(monkeypatch):
    """Render the actual app Data page through Streamlit's in-process test runner."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("EDA_DIR", str(ROOT / "data/eda"))
    app = AppTest.from_string("from app.reports import data\ndata()")
    app.run(timeout=30)
    assert not app.exception
    images = app.get("image")
    assert len(images) == 7
    expected = [p.stem.replace("_", " ").capitalize() for p in sorted((ROOT / "data/eda").glob("*.png"))]
    assert [image.proto.imgs[0].caption for image in images] == expected
