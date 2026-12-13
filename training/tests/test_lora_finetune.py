"""Exercise Qwen LoRA on the synthetic fixture without downloads or a GPU."""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from training import lora_finetune as lora

ROOT = Path(__file__).resolve().parents[2]


class TinyTokenizer:
    """Stand in for the pinned tokenizer while exercising the normal clipping path."""

    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens, split_special_tokens):
        """Map text bytes to a small vocabulary."""
        assert not add_special_tokens and split_special_tokens
        return [2 + byte % 62 for byte in text.encode()]


def tiny_backbone():
    """Build the real Qwen text class with one layer of each attention type."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return transformers.Qwen3_5TextModel(config)


def test_attention_targets_cover_both_mixers():
    """Verify inspected names and exclude feed-forward and recurrence-control projections."""
    model = tiny_backbone()
    names = lora.select_targets(model)
    assert set(names) == {
        "layers.1.self_attn.q_proj", "layers.1.self_attn.k_proj",
        "layers.1.self_attn.v_proj", "layers.1.self_attn.o_proj",
        "layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z", "layers.0.linear_attn.out_proj",
    }
    del model.layers[0].linear_attn.in_proj_z
    with pytest.raises(ValueError, match="in_proj_z"):
        lora.select_targets(model)


@pytest.mark.parametrize("local", [False, True])
def test_sample_matches_extractor_and_pairs_stay_in_step(tmp_path, local):
    """Sampling uses exactly the extractor's pair shuffle and every window keeps both twins."""
    from training.qwen_embed import load_source, plan_pages

    source = load_source("fixture", ["train", "val"])
    data = "fixture"
    if local:
        for split, frame in source.frames.items():
            frame.assign(screenshot=b"unused", title="unused").to_parquet(tmp_path / f"{split}.parquet")
        data = str(tmp_path)
    pages, sha = lora.load_pages(data, 5)
    expect = plan_pages(source.frames, ["train", "val"], "markdown", 5)
    assert sha and pages.to_dict("records") == expect.to_dict("records")
    train = [
        lora.Page(row.entry_id, row.pair_id, row.label, row.text, [2] * (3 + i % 6), False)
        for i, row in enumerate(pages[pages["split"] == "train"].itertuples())
    ]
    order = lora.plan_steps(train, 2, 2, 4, 10)
    seen = Counter()
    for step in order:
        labels = []
        for batch in step:
            assert len(batch) * max(len(train[i].ids) for i in batch) <= 10
            labels.extend(train[i].label for i in batch)
        assert labels.count(0) == labels.count(1)
        pair_ids = [train[i].pair_id for batch in step for i in batch]
        assert set(Counter(pair_ids).values()) == {2}
        seen.update(pair_ids)
    assert set(seen.values()) == {4}


def test_checkpoint_preserves_optimizer_scaler_and_rng(tmp_path):
    """Round-trip a live optimizer and all CPU RNGs along with the saved step plan."""
    torch = pytest.importorskip("torch")
    model = lora.Model(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1), "cpu", 0)
    optimizer = torch.optim.AdamW(model.named_trainable().values(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", growth_interval=2)
    for _ in range(2):
        optimizer.zero_grad()
        scaler.scale(model.head(model.backbone(torch.ones(2))).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
    path = tmp_path / lora.CHECKPOINT
    state = {"signature": {"data": "fixture"}, "step": 1, "order": [[[0], [1]], [[2, 3]]]}
    lora.save_checkpoint(path, state, model, optimizer, scaler)
    weights = model.weights()
    adam_step = next(iter(optimizer.state.values()))["step"].clone()
    scaler_state = scaler.state_dict()
    expected_rng = (random.random(), np.random.random(), torch.rand(1).item())
    with torch.no_grad():
        model.head.weight.zero_()
    optimizer.state.clear()
    scaler.update(scaler.get_scale() / 2)
    restored = lora.load_checkpoint(path, state["signature"], model, optimizer, scaler)
    assert restored == state
    assert all(torch.equal(value, model.weights()[name]) for name, value in weights.items())
    assert torch.equal(next(iter(optimizer.state.values()))["step"], adam_step)
    assert scaler.state_dict() == scaler_state
    assert (random.random(), np.random.random(), torch.rand(1).item()) == expected_rng
    with pytest.raises(ValueError, match="data"):
        lora.load_checkpoint(path, {"data": "different"}, model, optimizer, scaler)


def test_cpu_fixture_resume_and_adapter_detector(monkeypatch, tmp_path):
    """Train, interrupt, resume and reload a real tiny Qwen/PEFT bundle with a mock tokenizer."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from training import data_sources
    from training.detector import load_detector
    from training.logs import EXPERIMENT_COLUMNS, PREDICTION_COLUMNS

    calls = []

    def fake_load(config, device):
        """Record the pinned model request and return locally initialized weights."""
        calls.append((config["revision"], device))
        return tiny_backbone()

    def fake_tokenizer(*args, **kwargs):
        """Always use the offline test tokenizer."""
        return TinyTokenizer()

    monkeypatch.setattr(lora, "load_backbone", fake_load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)
    monkeypatch.setattr(data_sources, "REPO_ROOT", tmp_path)
    parse = lora.build_parser().parse_args
    settings = {**lora.read_settings(lora.CONFIG), "eval_every": 1, "save_every": 1, "log_every": 1}
    flags = ["--data", "fixture", "--train-pairs", "4", "--max-tokens", "32", "--batch-tokens", "32", "--cpu-fp32"]
    interrupted, reference = tmp_path / "split", tmp_path / "reference"
    interrupted.mkdir()
    reference.mkdir()
    stop = lora.StopSignal()
    original = lora.train_step

    def interrupt_after_first(*args, **kwargs):
        """Deliver SIGTERM behavior after the first optimizer update."""
        result = original(*args, **kwargs)
        stop.request(15, None)
        return result

    monkeypatch.setattr(lora, "train_step", interrupt_after_first)
    lora.run(parse([*flags, "--out", str(interrupted)]), settings, stop)
    first = torch.load(interrupted / lora.CHECKPOINT, weights_only=True)
    assert first["step"] == 1 and first["last_eval_step"] == 0
    assert not (interrupted / "model_card.json").exists()

    monkeypatch.setattr(lora, "train_step", original)
    lora.run(parse([*flags, "--out", str(interrupted), "--resume"]), settings, lora.StopSignal())
    lora.run(parse([*flags, "--out", str(reference)]), settings, lora.StopSignal())
    resumed, baseline = [torch.load(path / lora.CHECKPOINT, weights_only=True) for path in (interrupted, reference)]
    assert resumed["step"] == baseline["step"] == 2
    assert resumed["order"] == baseline["order"] == first["order"]
    assert resumed["history"] == baseline["history"]
    assert resumed["best_step"] == baseline["best_step"]
    assert all(torch.equal(value, baseline["weights"][name]) for name, value in resumed["weights"].items())

    with (interrupted / "experiments.csv").open() as handle:
        experiments = csv.DictReader(handle)
        rows = list(experiments)
        assert tuple(experiments.fieldnames) == EXPERIMENT_COLUMNS
        assert len(rows) == 1 and rows[0]["family"] == "qwen_lora"
    with (interrupted / "predictions.csv").open() as handle:
        predictions = csv.DictReader(handle)
        rows = list(predictions)
        assert tuple(predictions.fieldnames) == PREDICTION_COLUMNS
        assert {row["split"] for row in rows} == {"val"}
    seen = len(calls)
    detector = load_detector(interrupted, device="cpu")
    assert len(calls) == seen and detector.score([]).size == 0
    pages, sha = lora.load_pages("fixture", 4)
    val = pages[pages["split"] == "val"]
    assert detector.card["train_manifest_sha"] == sha
    assert detector.card["val_metrics"]["fpr"] <= 0.01
    scores = detector.score(val["text"])
    assert len(calls) == seen + 1 and all(device == "cpu" for _, device in calls)
    np.testing.assert_allclose(scores, [float(row["score"]) for row in rows], atol=1e-7)
    np.testing.assert_array_equal(detector.predict(val["text"]), [int(row["prediction"]) for row in rows])
    lora.run(parse([*flags, "--out", str(interrupted), "--evaluate-only"]), settings, lora.StopSignal())
    assert len(calls) == seen + 1


def test_validation_uses_shared_threshold_and_writes_all_rows(tmp_path):
    """Calibrate on the complete validation scores, including a tied benign/injected score."""
    from training.metrics import threshold_at_fpr

    labels = [0] * 100 + [1] * 2
    scores = np.array([0.1] * 99 + [0.7, 0.7, 0.9])
    pages = [lora.Page(str(i), str(i), label, "page", [1], False) for i, label in enumerate(labels)]
    metadata = {"run_id": "tiny", "params": {}, "git_sha": "fixture", "manifest_sha": "manifest",
                "n_train": 8, "fit_seconds": 0}
    metrics = lora.validation_outputs(tmp_path, pages, scores, np.ones(len(pages)), metadata)
    assert metrics["threshold"] == threshold_at_fpr(labels, scores) == 0.7
    assert metrics["fpr"] == 0.01 and metrics["recall_at_1fpr"] == 1
    assert len((tmp_path / "predictions.csv").read_text().splitlines()) == len(pages) + 1
    assert json.loads((tmp_path / "model_card.json").read_text())["git_sha"] == "fixture"


def test_full_validation_resumes_committed_blocks(monkeypatch, tmp_path):
    """Reconnect during final scoring without repeating a committed validation block."""
    val = [lora.Page(str(i), str(i), i % 2, "", [1], False) for i in range(70)]
    calls = []

    def score(_model, pages, _batches, stop):
        """Return indexed scores, or interrupt the second block of the first attempt."""
        indices = [int(page.entry_id) for page in pages]
        calls.append(indices[0])
        if indices[0] == 32 and len(indices) == 32 and calls.count(32) == 1:
            stop.request(15, None)
            return None
        return np.array(indices, dtype=float) / 100, np.ones(len(indices))

    monkeypatch.setattr(lora, "score_pages", score)
    assert lora.score_full_validation(None, val, tmp_path, "one", lora.StopSignal()) is None
    assert calls == [0, 0, 32]
    scores, latency = lora.score_full_validation(None, val, tmp_path, "one", lora.StopSignal())
    assert calls == [0, 0, 32, 32, 32, 64]
    np.testing.assert_array_equal(scores, np.arange(70) / 100)
    np.testing.assert_array_equal(latency, np.ones(70))


def test_help_lists_cpu_resume_and_time_options():
    """The help path is available without a model or data source."""
    result = subprocess.run([sys.executable, "-m", "training.lora_finetune", "--help"],
                            cwd=ROOT, check=True, capture_output=True, text=True)
    for flag in ("--cpu-fp32", "--resume", "--max-hours", "--max-tokens", "--evaluate-only"):
        assert flag in result.stdout
