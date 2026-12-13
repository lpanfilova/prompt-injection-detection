"""Fine-tune attention LoRA and a final-token head on train/validation Markdown."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import signal
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from training.qwen_encoder import DEFAULT_QWEN_CONFIG, QwenEncoder, write_qwen_config

SEED = 42
CONFIG = Path(__file__).with_name("configs") / "qwen_lora.yaml"
ADAPTER = "adapter"
CHECKPOINT = "checkpoint.pt"
CHECKPOINT_TEMP = ".checkpoint.tmp"
HISTORY_COLUMNS = ("git_sha", "step", "event", "loss", "val_pr_auc", "tokens", "pages")
# Inspected on the text backbone at DEFAULT_QWEN_CONFIG["revision"].
TARGETS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z", "out_proj"),
}


def select_targets(backbone: Any) -> list[str]:
    """Select inspected linear projections and require every target in each mixer."""
    from torch import nn

    names = {name for name, module in backbone.named_modules() if isinstance(module, nn.Linear)}
    selected = []
    for mixer, projections in TARGETS.items():
        blocks = [name for name, _ in backbone.named_modules() if name.rsplit(".", 1)[-1] == mixer]
        if not blocks:
            raise ValueError(f"Qwen backbone has no {mixer} blocks")
        for block in blocks:
            paths = [f"{block}.{projection}" for projection in projections]
            missing = set(paths) - names
            if missing:
                raise ValueError(f"Expected Qwen linear projections are missing: {sorted(missing)}")
            selected.extend(paths)
    return selected


def load_backbone(config: dict, device: str) -> Any:
    """Load the pinned checkpoint and keep its text model without the vision stack."""
    import torch
    from transformers import AutoModel

    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        config["base_model"], revision=config["revision"], dtype=dtype,
        device_map={"": device}, attn_implementation="sdpa",
    )
    return model.language_model


def last_features(backbone: Any, rows: list[list[int]], pad: int, device: str) -> Any:
    """Run one right-padded batch and gather the last real state in float32."""
    import torch

    lengths = [len(row) for row in rows]
    width = max(lengths)
    ids = torch.tensor([row + [pad] * (width - len(row)) for row in rows], device=device)
    ends = torch.tensor(lengths, device=device) - 1
    mask = torch.arange(width, device=device)[None, :] <= ends[:, None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(device).type == "cuda"):
        hidden = backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return hidden[torch.arange(len(rows), device=device), ends].float()


def pad_id(encoder: QwenEncoder) -> int:
    """Use the same right-padding token as the frozen encoder."""
    eos = encoder.eos_ids[0]
    pad = encoder._tokenizer.pad_token_id
    return eos if pad is None else pad


class QwenLoraEncoder(QwenEncoder):
    """Load a PEFT adapter lazily and reuse the frozen encoder's clipping interface."""

    def __init__(self, config: dict, model_dir: Path, device: str):
        """Store the adapter path and use last-token pooling."""
        super().__init__(config, device=device)
        self.adapter = model_dir / ADAPTER

    def _load(self) -> None:
        """Load the base and apply the inference adapter on the selected device."""
        from peft import PeftModel

        base = load_backbone(self.config, self.device)
        self._model = PeftModel.from_pretrained(base, self.adapter).eval()
        self.hidden_size = int(base.config.hidden_size)

    def forward(self, rows: list[list[int]]) -> dict[str, np.ndarray]:
        """Return final-token features using the same precision as validation."""
        import torch

        with torch.inference_mode():
            return {"last": last_features(self._model, rows, pad_id(self), self.device).cpu().numpy()}


@dataclass
class Page:
    """A clipped page and the metadata needed for batching and prediction logs."""

    entry_id: str
    pair_id: str
    label: int
    text: str
    ids: list[int]
    truncated: bool


def load_pages(data: str, train_pairs: int) -> tuple[Any, str]:
    """Read only allowed train/val columns, selecting train pairs before retaining text."""
    import pandas as pd
    import pyarrow.parquet as pq

    from training.data_sources import DEFAULT_LOCAL, file_sha256
    from training.qwen_embed import load_source, plan_pages, sample_pairs

    if data == "fixture":
        source = load_source("fixture", ["train", "val"])
        frames, manifest_sha = source.frames, source.shas["train"]
    else:
        local = DEFAULT_LOCAL if data == "auto" else Path(data).expanduser()
        paths = {name: local / name for name in ("train.parquet", "val.parquet", "manifest.json")}
        if data.startswith("splits/") or (data == "auto" and not paths["train.parquet"].is_file()):
            from huggingface_hub import snapshot_download

            repo = os.environ.get("HF_DATA_REPO")
            if not repo:
                raise ValueError("Set HF_DATA_REPO or pass a folder with train.parquet and val.parquet")
            prefix = "splits/v1" if data == "auto" else data.rstrip("/")
            snapshot = Path(snapshot_download(repo, repo_type="dataset",
                                              allow_patterns=[f"{prefix}/{name}" for name in paths]))
            paths = {name: snapshot / prefix / name for name in paths}
        if not all(paths[name].is_file() for name in ("train.parquet", "val.parquet")):
            raise ValueError("LoRA requires both train.parquet and val.parquet")
        train = pq.ParquetFile(paths["train.parquet"])
        pairs = train.read(columns=["pair_id"]).to_pandas()
        selected = set(sample_pairs(pairs, train_pairs, SEED)["pair_id"])
        columns = ["entry_id", "pair_id", "label", "markdown"]
        batches = (batch.to_pandas() for batch in train.iter_batches(batch_size=128, columns=columns))
        frames = {
            "train": pd.concat((batch[batch["pair_id"].isin(selected)] for batch in batches), ignore_index=True),
            "val": pq.read_table(paths["val.parquet"], columns=columns).to_pandas(),
        }
        manifest = paths["manifest.json"]
        manifest_sha = file_sha256(manifest if manifest.is_file() else paths["train.parquet"])
    pages = plan_pages(frames, ["train", "val"], "markdown", train_pairs, SEED)
    train_ids = set(pages.loc[pages["split"] == "train", "pair_id"])
    val_ids = set(pages.loc[pages["split"] == "val", "pair_id"])
    if not train_ids or not val_ids or train_ids & val_ids:
        raise ValueError("LoRA requires nonempty, pair-disjoint train and validation splits")
    return pages, manifest_sha


def tokenize_pages(frame: Any, tokenizer: QwenEncoder) -> list[Page]:
    """Tokenize Markdown exactly as in the frozen feature run, including EOS."""
    pages = []
    for row in frame.itertuples(index=False):
        ids, truncated, _ = tokenizer.tokenize(row.text)
        pages.append(Page(row.entry_id, row.pair_id, row.label, row.text, ids, truncated))
    return pages


def token_batches(pages: list[Page], indices: Iterable[int], budget: int) -> list[list[int]]:
    """Pack pages contiguously within a padded-token budget."""
    batches: list[list[int]] = []
    batch: list[int] = []
    width = 0
    for index in indices:
        length = len(pages[index].ids)
        if length > budget:
            raise ValueError("Token budget must fit one clipped page")
        if batch and max(length, width) * (len(batch) + 1) > budget:
            batches.append(batch)
            batch, width = [], 0
        batch.append(index)
        width = max(width, length)
    if batch:
        batches.append(batch)
    return batches


def plan_steps(
    pages: list[Page], epochs: int, pairs_per_step: int, bucket_pairs: int, budget: int,
) -> list[list[list[int]]]:
    """Shuffle pair windows reproducibly, bucket by length, and preplan optimizer steps."""
    pairs: dict[str, list[int]] = {}
    for index, page in enumerate(pages):
        pairs.setdefault(page.pair_id, []).append(index)
    groups = list(pairs.values())
    if any(sorted(pages[index].label for index in pair) != [0, 1] for pair in groups):
        raise ValueError("Each training pair must contain exactly one benign page and one injection")
    order = []
    for epoch in range(epochs):
        rng = np.random.default_rng(SEED + epoch)
        pair_order = rng.permutation(len(groups)).tolist() if epoch else list(range(len(groups)))
        steps = []
        for start in range(0, len(pair_order), bucket_pairs):
            bucket = pair_order[start:start + bucket_pairs]
            bucket.sort(key=lambda index: max(len(pages[row].ids) for row in groups[index]))
            for offset in range(0, len(bucket), pairs_per_step):
                group = bucket[offset:offset + pairs_per_step]
                indices = sorted((row for index in group for row in groups[index]), key=lambda i: len(pages[i].ids))
                steps.append(token_batches(pages, indices, budget))
        # Start with a representative mix of short and long pages, including in the benchmark.
        order.extend(steps[index] for index in rng.permutation(len(steps)))
    return order


def rng_state(device: str) -> dict:
    """Capture Python, NumPy, Torch, and the selected CUDA generator."""
    import torch

    name, keys, position, has_gauss, gaussian = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (name, keys.tolist(), position, has_gauss, gaussian),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
    }


def restore_rng(state: dict, device: str) -> None:
    """Restore the generators after weights and optimizer have been re-created."""
    import torch

    random.setstate(state["python"])
    name, keys, position, has_gauss, gaussian = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, gaussian))
    torch.set_rng_state(state["torch"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda"])


@dataclass
class Model:
    """The LoRA backbone and classifier head shared by training and evaluation."""

    backbone: Any
    head: Any
    device: str
    pad: int

    def named_trainable(self) -> dict:
        """Return only adapter and head parameters, with stable component prefixes."""
        return {
            f"{prefix}.{name}": param
            for prefix, module in (("backbone", self.backbone), ("head", self.head))
            for name, param in module.named_parameters() if param.requires_grad
        }

    def weights(self) -> dict:
        """Snapshot the small trainable state on CPU, independent of both modules."""
        return {name: param.detach().cpu().clone() for name, param in self.named_trainable().items()}

    def load_weights(self, weights: dict) -> None:
        """Restore the adapter and head into the existing optimizer's parameters."""
        import torch

        params = self.named_trainable()
        if params.keys() != weights.keys():
            raise ValueError("Checkpoint parameter names do not match the adapter and head")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(weights[name])

    def train(self, mode: bool) -> None:
        """Toggle dropout and backbone checkpointing behavior together."""
        self.head.train(mode)
        self.backbone.train(mode)

    def logits(self, pages: list[Page]) -> Any:
        """Read the final-token feature and apply the fp32 MLP head."""
        return self.head(last_features(self.backbone, [page.ids for page in pages], self.pad, self.device)).flatten()


def make_model(config: dict, settings: dict, tokenizer: QwenEncoder, device: str) -> tuple[Model, dict]:
    """Build attention adapters, enable recomputation, and keep trainable weights in fp32."""
    from peft import LoraConfig, get_peft_model

    from training.head import build_head

    base = load_backbone(config, device)
    lora = LoraConfig(
        r=settings["rank"], lora_alpha=settings["alpha"], lora_dropout=settings["lora_dropout"],
        target_modules=select_targets(base), bias="none",
    )
    backbone = get_peft_model(base, lora)
    lora.base_model_name_or_path = config["base_model"]
    lora.revision = config["revision"]
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    for param in backbone.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    head_config = {"hidden_size": base.config.hidden_size, "width": settings["head_width"],
                   "dropout": settings["head_dropout"], "kind": "mlp"}
    return Model(backbone, build_head(**head_config).to(device=device).float(), device, pad_id(tokenizer)), head_config


def save_checkpoint(path: Path, state: dict, model: Model, optimizer: Any, scaler: Any) -> None:
    """Commit completed optimizer windows in one atomic, weights-only-loadable file."""
    import torch

    payload = {**state, "weights": model.weights(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "rng": rng_state(model.device)}
    temp = path.with_name(CHECKPOINT_TEMP)
    with temp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def load_checkpoint(path: Path, signature: dict, model: Model, optimizer: Any, scaler: Any) -> dict:
    """Restore exactly the saved step plan, optimizer, scaler, weights and RNG."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        keys = sorted(key for key in signature if signature[key] != state["signature"].get(key))
        raise ValueError(f"Resume settings or data changed: {', '.join(keys) or 'checkpoint format'}")
    model.load_weights(state.pop("weights"))
    optimizer.load_state_dict(state.pop("optimizer"))
    scaler.load_state_dict(state.pop("scaler"))
    restore_rng(state.pop("rng"), model.device)
    return state


def train_step(model: Model, train: list[Page], batches: list[list[int]], optimizer: Any,
               scaler: Any, loss_fn: Any) -> tuple[float, int, int]:
    """Accumulate page-weighted BCE across an optimizer window of intact pairs."""
    import torch

    count = sum(map(len, batches))
    optimizer.zero_grad(set_to_none=True)
    losses = []
    tokens = 0
    for batch in batches:
        pages = [train[index] for index in batch]
        logits = model.logits(pages)
        labels = torch.tensor([page.label for page in pages], device=model.device, dtype=torch.float32)
        loss = loss_fn(logits, labels) / count
        scaler.scale(loss).backward()
        losses.append(loss.detach())
        tokens += sum(len(page.ids) for page in pages)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.named_trainable().values(), 1.0, error_if_nonfinite=model.device == "cpu")
    scaler.step(optimizer)
    scaler.update()
    return float(torch.stack(losses).sum().item()), tokens, count


class StopSignal:
    """Let SIGTERM or SIGINT finish the current optimizer window and save it."""

    requested = False

    def request(self, signum: int, _frame: Any) -> None:
        """Record the interruption so training can stop at a consistent boundary."""
        self.requested = True
        print(f"Signal {signum}; saving at the next safe boundary.", flush=True)


def score_pages(
    model: Model, pages: list[Page], batches: list[list[int]], stop: StopSignal,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Score pretokenized batches and measure forward latency per page."""
    import torch

    model.train(False)
    scores, latency = np.empty(len(pages)), np.empty(len(pages))
    with torch.inference_mode():
        for batch in batches:
            if stop.requested:
                return None
            start = perf_counter()
            logits = model.logits([pages[index] for index in batch])
            scores[batch] = logits.sigmoid().cpu().numpy()
            latency[batch] = (perf_counter() - start) * 1000 / len(batch)
    if not np.isfinite(scores).all():
        raise ValueError("Validation produced nonfinite model scores")
    return scores, latency


def fixed_validation(val: list[Page], cap: int) -> list[Page]:
    """Take a stable prefix of seed-42 pair-ordered validation pages."""
    subset = val[:cap]
    if {page.label for page in subset} != {0, 1}:
        raise ValueError("Validation must contain both classes")
    return subset


def validate_subset(model: Model, val: list[Page], batches: list[list[int]], stop: StopSignal) -> float | None:
    """Return average precision for model selection and early stopping."""
    from sklearn.metrics import average_precision_score

    result = score_pages(model, val, batches, stop)
    if result is None:
        return None
    return float(average_precision_score([page.label for page in val], result[0]))


def record_history(path: Path, state: dict, writer: Any, event: str, **values: Any) -> None:
    """Append loss or validation PR-AUC to the CSV and TensorBoard."""
    row = {"git_sha": state["signature"]["git_sha"], "step": state["step"], "event": event, **values}
    state["history"].append(row)
    with path.open("a", newline="") as handle:
        csv.DictWriter(handle, HISTORY_COLUMNS).writerow(row)
    if event == "train":
        writer.add_scalar("train/loss", row["loss"], row["step"])
    else:
        writer.add_scalar("val/pr_auc", row["val_pr_auc"], row["step"])


def fit(model: Model, optimizer: Any, scaler: Any, train: list[Page], val: list[Page],
        state: dict, args: argparse.Namespace, settings: dict, writer: Any, stop: StopSignal) -> dict:
    """Train through optimizer windows, validating on schedule and saving one resumable state."""
    import torch

    counts = Counter(page.label for page in train)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(counts[0] / counts[1], device=model.device), reduction="sum",
    )
    path, history = args.out / CHECKPOINT, args.out / "history.csv"
    with history.open("w", newline="") as handle:
        csv_writer = csv.DictWriter(handle, HISTORY_COLUMNS)
        csv_writer.writeheader()
        csv_writer.writerows(state["history"])
    val_batches = token_batches(val, sorted(range(len(val)), key=lambda i: len(val[i].ids)), args.batch_tokens)
    order = state["order"]
    start_at = state["step"]
    limit = min(len(order), start_at + args.max_steps) if args.max_steps else len(order)
    start = chunk_start = perf_counter()
    chunk_step = start_at
    chunk_tokens = chunk_pages = 0
    benchmark_start = start
    benchmark_tokens = benchmark_pages = 0
    initial_fit = state["fit_seconds"]
    while not stop.requested:
        step = state["step"]
        state["fit_seconds"] = initial_fit + perf_counter() - start
        if args.max_hours and perf_counter() - start >= args.max_hours * 3600:
            print("Training time budget reached. Saving and moving to full validation.", flush=True)
            break
        if (step and not args.benchmark and step > state["last_eval_step"]
                and (step % settings["eval_every"] == 0 or step == len(order))):
            score = validate_subset(model, val, val_batches, stop)
            if score is None:
                break
            state["last_eval_step"] = step
            if state["best_pr_auc"] is None or score > state["best_pr_auc"]:
                state.update(best_pr_auc=score, best_step=step, best_weights=model.weights(), stale=0)
            else:
                state["stale"] += 1
            record_history(history, state, writer, "val", val_pr_auc=score)
            print(f"step {step}: validation PR-AUC {score:.5f}", flush=True)
            state["fit_seconds"] = initial_fit + perf_counter() - start
            save_checkpoint(path, state, model, optimizer, scaler)
        if stop.requested or step >= limit or state["stale"] >= settings["patience"]:
            break
        model.train(True)
        loss, tokens, pages = train_step(model, train, order[step], optimizer, scaler, loss_fn)
        state["step"] = step = step + 1
        chunk_tokens += tokens
        chunk_pages += pages
        if step - start_at > 2:
            benchmark_tokens += tokens
            benchmark_pages += pages
        else:
            benchmark_start = perf_counter()
        record_history(history, state, writer, "train", loss=loss, tokens=tokens, pages=pages)
        if step % settings["log_every"] == 0 or step == limit:
            now = perf_counter()
            elapsed = now - chunk_start
            remaining = (limit - step) * elapsed / (step - chunk_step)
            print(f"step {step}/{limit} | loss {loss:.4f} | {chunk_tokens / elapsed:,.0f} tokens/s | "
                  f"{chunk_pages / elapsed:,.2f} pages/s | training ETA {remaining / 3600:.2f} h", flush=True)
            chunk_step, chunk_start, chunk_tokens, chunk_pages = step, now, 0, 0
        if step % settings["save_every"] == 0:
            state["fit_seconds"] = initial_fit + perf_counter() - start
            save_checkpoint(path, state, model, optimizer, scaler)
            writer.flush()
    state["fit_seconds"] = initial_fit + perf_counter() - start
    save_checkpoint(path, state, model, optimizer, scaler)
    writer.flush()
    elapsed = max(perf_counter() - benchmark_start, 1e-9)
    return {"steps": state["step"] - start_at, "train_tokens_per_second": benchmark_tokens / elapsed,
            "train_pages_per_second": benchmark_pages / elapsed}


def score_full_validation(model: Model, val: list[Page], out: Path, key: str,
                          stop: StopSignal) -> tuple[np.ndarray, np.ndarray] | None:
    """Resume batch-one full validation at the last committed block for the selected weights."""
    path = out / ".validation-progress.npz"
    scores, latency = np.empty(len(val)), np.empty(len(val))
    start = 0
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                start = len(saved["scores"])
                scores[:start], latency[:start] = saved["scores"], saved["latency"]
    if start < len(val) and score_pages(model, val[start:start + 1], [[0]], stop) is None:
        return None
    for offset in range(start, len(val), 32):
        pages = val[offset:offset + 32]
        result = score_pages(model, pages, [[i] for i in range(len(pages))], stop)
        if result is None:
            return None
        end = offset + len(pages)
        scores[offset:end], latency[offset:end] = result
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, key=key, scores=scores[:end], latency=latency[:end])
        temp.replace(path)
        if end % 128 == 0 or end == len(val):
            print(f"Full validation: {end:,}/{len(val):,} pages scored.", flush=True)
    return scores, latency


def validation_outputs(out: Path, val: list[Page], scores: np.ndarray, latency: np.ndarray, metadata: dict) -> dict:
    """Apply the shared threshold policy and write the requested single-run CSVs and card."""
    from training.logs import append_experiment, write_predictions
    from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
    from training.model_card import write_model_card

    labels = [page.label for page in val]
    pair_ids = [page.pair_id for page in val]
    threshold = threshold_at_fpr(labels, scores)
    metrics = compute_metrics(labels, scores, threshold, pair_ids, latency)
    run_id, params, sha = metadata["run_id"], metadata["params"], metadata["git_sha"]
    write_predictions(
        out / "predictions.csv", run_id=run_id, split="val", entry_ids=[page.entry_id for page in val],
        labels=labels, scores=scores, threshold=threshold, pair_ids=pair_ids, latencies_ms=latency,
        texts=[page.text for page in val], n_tokens=[len(page.ids) for page in val],
        truncated=[page.truncated for page in val],
    )
    append_experiment(out / "experiments.csv", {
        "run_id": run_id, "family": "qwen_lora", "model": "qwen-lora", "view": "markdown",
        "features": "clip-last", "augmentation": "none", "params_json": json.dumps(params, sort_keys=True),
        **{f"val_{key}": metrics[key] for key in ("roc_auc", "pr_auc", "f1", "precision", "recall",
                                                   "recall_at_1fpr", "fpr")},
        "threshold": threshold, "fit_seconds": metadata["fit_seconds"], "p50_ms": metrics["p50_ms"],
        "p95_ms": metrics["p95_ms"], "n_train": metadata["n_train"], "n_val": len(val), "git_sha": sha,
    })
    write_model_card(
        out, name="qwen-lora", version=run_id, family="qwen-lora", view="markdown", threshold=threshold,
        threshold_policy=THRESHOLD_POLICY, val_metrics=metrics, params=params,
        train_manifest_sha=metadata["manifest_sha"], sha=sha,
    )
    return metrics


def finish(model: Model, head_config: dict, state: dict, train: list[Page], val: list[Page],
           subset: list[Page], out: Path, run_id: str, stop: StopSignal) -> None:
    """Select weights on the fixed subset, then score all validation pages and export."""
    from training.head import save_head

    signature = state["signature"]
    best_weights, best_score, best_step = state["best_weights"], state["best_pr_auc"], state["best_step"]
    if state["step"] != state["last_eval_step"] or best_weights is None:
        budget = signature["batch_tokens"]
        batches = token_batches(subset, sorted(range(len(subset)), key=lambda i: len(subset[i].ids)), budget)
        score = validate_subset(model, subset, batches, stop)
        if score is None:
            return
        if best_score is None or score > best_score:
            best_weights, best_score, best_step = model.weights(), score, state["step"]
    model.load_weights(best_weights)
    print(f"step {best_step}: selected by subset PR-AUC {best_score:.5f}; scoring {len(val):,} validation pages.",
          flush=True)
    result = score_full_validation(model, val, out, f"{run_id}/{state['step']}/{best_step}", stop)
    if result is None:
        return
    settings = signature["settings"]
    lora = model.backbone.peft_config["default"]
    params = {
        **settings, "lora_targets": sorted(lora.target_modules), "seed": SEED, "epochs": signature["epochs"],
        "batch_tokens": signature["batch_tokens"], "max_tokens": signature["max_tokens"],
        "device": signature["device"], "versions": signature["versions"],
        "checkpoint_step": state["step"], "best_step": best_step, "subset_pr_auc": best_score,
        "trainable_parameters": sum(param.numel() for param in model.named_trainable().values()),
    }
    metadata = {
        "run_id": run_id, "params": params, "git_sha": signature["git_sha"], "manifest_sha": signature["manifest_sha"],
        "n_train": len(train), "fit_seconds": state["fit_seconds"],
    }
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out) as staging:
        stage = Path(staging)
        model.backbone.save_pretrained(stage / ADAPTER, save_embedding_layers=False)
        save_head(stage, model.head, head_config)
        write_qwen_config(stage, {
            "max_tokens": signature["max_tokens"], "hidden_size": head_config["hidden_size"],
            "git_sha": signature["git_sha"],
            "lora": {"rank": lora.r, "alpha": lora.lora_alpha, "dropout": lora.lora_dropout,
                     "target_modules": sorted(lora.target_modules)},
        })
        metrics = validation_outputs(stage, val, *result, metadata)
        # The card serves as the completion marker and is published after the weights and logs.
        (out / "model_card.json").unlink(missing_ok=True)
        (out / ADAPTER).mkdir(exist_ok=True)
        for path in (stage / ADAPTER).iterdir():
            path.replace(out / ADAPTER / path.name)
        for name in ("head.pt", "qwen.json", "predictions.csv", "experiments.csv", "model_card.json"):
            (stage / name).replace(out / name)
    (out / ".validation-progress.npz").unlink(missing_ok=True)
    print(f"Full validation: PR-AUC {metrics['pr_auc']:.5f}, "
          f"recall at 1% FPR {metrics['recall_at_1fpr']:.5f}, FPR {metrics['fpr']:.5f}. Saved to {out}.",
          flush=True)


def benchmark_result(model: Model, val: list[Page], stats: dict, signature: dict, out: Path, stop: StopSignal) -> None:
    """Measure batch-one evaluation throughput and report the session's peak GPU allocation."""
    import torch

    subset = val[:64]
    result = score_pages(model, subset, [[i] for i in range(len(subset))], stop)
    if result is None:
        return
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3) if model.device == "cuda" else None
    stats.update(
        git_sha=signature["git_sha"], val_pages=len(val), benchmark_val_pages=len(subset),
        val_pages_per_second=float(len(subset) * 1000 / result[1].sum()), peak_gpu_gib=peak,
    )
    (out / "benchmark.json").write_text(json.dumps(stats, indent=2) + "\n")
    memory = f"{peak:.2f} GiB peak allocated GPU memory" if peak is not None else "CPU"
    print(f"Smoke: {stats['train_tokens_per_second']:,.0f} train tokens/s, "
          f"{stats['train_pages_per_second']:.2f} train pages/s, "
          f"{stats['val_pages_per_second']:.2f} val pages/s, {memory}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Describe the validation-only LoRA CLI, including the CPU and timing options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG, help="training hyperparameters YAML")
    parser.add_argument("--data", default="auto", help="auto, fixture, a local split folder, or splits/<name>")
    parser.add_argument("--view", choices=["markdown"], default="markdown", help="page input view")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="clip head and tail to this length including EOS (default 2048, optional 4096)")
    parser.add_argument("--batch-tokens", type=int, help="padded tokens per forward pass (default: --max-tokens)")
    parser.add_argument("--train-pairs", type=int, default=1000, help="number of seed-42 train pairs (0 means all)")
    parser.add_argument("--epochs", type=int, default=1, help="passes over the selected pairs (default 1)")
    parser.add_argument("--out", type=Path, required=True, help="private run folder for checkpoints, model, and CSVs")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cuda fp16 or cpu fp32")
    precision.add_argument("--cpu-fp32", action="store_const", const="cpu", dest="device",
                           help="use CPU fp32 for tiny checks (equivalent to --device cpu)")
    parser.add_argument("--resume", action="store_true", help="continue from the existing optimizer checkpoint")
    parser.add_argument("--max-hours", type=float, default=0,
                        help="training time per invocation before final validation (0 means unlimited)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="cap optimizer windows this invocation (0 means unlimited, or 20 with --benchmark)")
    parser.add_argument("--benchmark", action="store_true",
                        help="time training and 64 validation pages without exporting a model")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="finalize the saved checkpoint and score all validation, or verify a completed export")
    return parser


def read_settings(path: Path) -> dict:
    """Read the YAML recipe and reject invalid sizes and optimization settings."""
    import yaml

    defaults = yaml.safe_load(CONFIG.read_text())
    overrides = yaml.safe_load(path.read_text())
    if not isinstance(overrides, dict) or set(overrides) - set(defaults):
        raise ValueError(f"Unknown or invalid LoRA configuration in {path}")
    settings = {**defaults, **overrides}
    for key in ("rank", "alpha", "head_width", "grad_accum_pairs", "length_bucket_pairs", "eval_every",
                "val_pages", "patience", "save_every", "log_every"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lora_dropout", "head_dropout"):
        if not 0 <= settings[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if settings["adapter_lr"] <= 0 or settings["head_lr"] <= 0 or settings["weight_decay"] < 0:
        raise ValueError("Learning rates must be positive and weight_decay must be nonnegative")
    if settings["val_pages"] < 2:
        raise ValueError("val_pages must include at least one validation pair")
    return settings


def run(args: argparse.Namespace, settings: dict, stop: StopSignal) -> None:
    """Prepare data and model, resume if requested, then fit and export or benchmark."""
    from importlib.metadata import PackageNotFoundError, version

    import torch
    from torch.utils.tensorboard import SummaryWriter

    from training.data_sources import REPO_ROOT
    from training.model_card import git_sha

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --cpu-fp32 only for tiny fixture checks")
    path = args.out / CHECKPOINT
    resume = args.resume or args.evaluate_only
    if resume != path.is_file():
        raise ValueError("No checkpoint to resume" if resume else "Checkpoint already exists; pass --resume")
    if not resume and any(file.name != CHECKPOINT_TEMP for file in args.out.iterdir()):
        raise ValueError("Choose an empty output folder for a new run")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pages, manifest_sha = load_pages(args.data, args.train_pairs)
    data_hash = hashlib.sha256(
        pages[["split", "entry_id", "pair_id", "label", "text_sha"]].to_csv(index=False).encode(),
    ).hexdigest()
    versions = {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "tokenizers")}
    for name in ("flash-linear-attention", "fla-core", "causal-conv1d"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    signature = {
        "format": 1, "git_sha": git_sha(), "manifest_sha": manifest_sha, "pages_sha": data_hash,
        "base_model": DEFAULT_QWEN_CONFIG["base_model"], "revision": DEFAULT_QWEN_CONFIG["revision"],
        "max_tokens": args.max_tokens, "batch_tokens": args.batch_tokens, "epochs": args.epochs,
        "device": args.device, "versions": versions, "settings": settings, "benchmark": args.benchmark,
    }
    if args.device == "cuda":
        signature.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    run_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    run_id = f"qwen-lora-{signature['git_sha'][:7]}-{run_hash}"
    if args.evaluate_only and (args.out / "model_card.json").is_file():
        from training.model_card import read_model_card

        card = read_model_card(args.out)
        exported = all((args.out / file).is_file() for file in (
            "predictions.csv", "experiments.csv", "qwen.json", "head.pt", f"{ADAPTER}/adapter_config.json",
            f"{ADAPTER}/adapter_model.safetensors",
        ))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (exported and run_id == card["version"] and signature == checkpoint["signature"]
                and card["params"]["checkpoint_step"] == checkpoint["step"]):
            print(json.dumps(card["val_metrics"], indent=2), flush=True)
            return

    config = {**DEFAULT_QWEN_CONFIG, "max_tokens": args.max_tokens}
    tokenizer = QwenEncoder(config, device=args.device)
    train = tokenize_pages(pages[pages["split"] == "train"], tokenizer)
    val = tokenize_pages(pages[pages["split"] == "val"], tokenizer)
    subset = fixed_validation(val, settings["val_pages"])
    if stop.requested:
        return
    model, head_config = make_model(config, settings, tokenizer, args.device)
    adapter_params = [param for param in model.backbone.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": adapter_params, "lr": settings["adapter_lr"]},
        {"params": model.head.parameters(), "lr": settings["head_lr"]},
    ], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")
    if resume:
        state = load_checkpoint(path, signature, model, optimizer, scaler)
    else:
        order = plan_steps(train, args.epochs, settings["grad_accum_pairs"], settings["length_bucket_pairs"],
                           args.batch_tokens)
        state = {
            "signature": signature, "order": order, "step": 0, "last_eval_step": 0,
            "best_step": None, "best_pr_auc": None, "best_weights": None, "stale": 0, "fit_seconds": 0.0,
            "history": [],
        }
        save_checkpoint(path, state, model, optimizer, scaler)
    print(f"{run_id} | {len(train):,} train pages, {len(val):,} validation pages | "
          f"{state['step']}/{len(state['order'])} windows complete", flush=True)
    if not args.evaluate_only:
        log_dir = REPO_ROOT / "training" / "runs" / f"{run_id}-{args.out.name}"
        with SummaryWriter(str(log_dir), purge_step=state["step"] + 1 if resume else None) as writer:
            writer.add_text("run/git_sha", signature["git_sha"], state["step"])
            stats = fit(model, optimizer, scaler, train, subset, state, args, settings, writer, stop)
        if args.benchmark:
            if not stop.requested:
                benchmark_result(model, val, stats, signature, args.out, stop)
            return
    if not stop.requested:
        finish(model, head_config, state, train, val, subset, args.out, run_id, stop)


def main() -> int:
    """Run P2-11 without reading a test split or writing any network artifacts."""
    parser = build_parser()
    args = parser.parse_args()
    args.out = args.out.expanduser().resolve()
    args.batch_tokens = args.max_tokens if args.batch_tokens is None else args.batch_tokens
    if args.max_tokens < 2 or args.batch_tokens < args.max_tokens:
        parser.error("--max-tokens must be at least 2 and fit within --batch-tokens")
    if args.train_pairs < 0 or args.epochs < 1 or args.max_steps < 0 or not np.isfinite(args.max_hours) or args.max_hours < 0:
        parser.error("train pairs, step limits, and time must be nonnegative; epochs must be positive")
    if args.benchmark and args.evaluate_only:
        parser.error("--benchmark and --evaluate-only cannot be used together")
    if args.benchmark and not args.max_steps:
        args.max_steps = 20
    args.out.mkdir(parents=True, exist_ok=True)
    stop = StopSignal()
    previous = {sig: signal.signal(sig, stop.request) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        run(args, read_settings(args.config), stop)
    except ValueError as error:
        parser.exit(2, f"qwen-lora: {error}\n")
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 130 if stop.requested else 0


if __name__ == "__main__":
    raise SystemExit(main())
