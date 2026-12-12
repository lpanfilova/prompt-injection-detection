"""Turn page text into frozen Qwen feature vectors, as described by ``qwen.json``.

``qwen.json`` sits in every Qwen model folder and records how features were
made, so inference matches training exactly::

    {
      "base_model": "Qwen/Qwen3.5-0.8B-Base",
      "revision": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
      "policy": "clip",          # keep the start and end of the page
      "max_tokens": 4096,        # including the appended end-of-text token
      "pooling": "last",         # final-token state, or "mean" over tokens
      "append_eos": true,
      "hidden_size": 1024
    }

This matches the pilot's run C (``training/pilot_qwen.py``). Only the
``clip`` policy is implemented; ``windows`` is future work (PLAN section 7.2).
torch and transformers are imported inside the methods, so importing this
module is cheap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

QWEN_FILE = "qwen.json"
"""File name of the encoder settings inside a Qwen model folder."""

DEFAULT_QWEN_CONFIG: dict[str, Any] = {
    "base_model": "Qwen/Qwen3.5-0.8B-Base",
    "revision": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "policy": "clip",
    "max_tokens": 4096,
    "pooling": "last",
    "append_eos": True,
}
"""Defaults matching PLAN section 7.2; ``hidden_size`` is added once known."""


def read_qwen_config(model_dir: str | Path) -> dict[str, Any]:
    """Read ``qwen.json`` from a model folder, filling in defaults for missing keys."""
    config = json.loads((Path(model_dir) / QWEN_FILE).read_text())
    return {**DEFAULT_QWEN_CONFIG, **config}


def write_qwen_config(model_dir: str | Path, config: dict[str, Any]) -> Path:
    """Write ``qwen.json`` (defaults merged with ``config``) into a model folder."""
    path = Path(model_dir) / QWEN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**DEFAULT_QWEN_CONFIG, **config}, indent=2) + "\n")
    return path


def clip_tokens(tokens: list[int], budget: int) -> tuple[list[int], bool]:
    """Keep the first and last tokens of a page so that at most ``budget`` remain.

    Returns:
        The kept tokens and whether anything was cut.
    """
    if len(tokens) <= budget:
        return tokens, False
    head = budget // 2
    return tokens[:head] + tokens[len(tokens) - (budget - head):], True


def default_device() -> str:
    """Pick ``cuda``, then ``mps``, then ``cpu``, whichever is available first."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenEncoder:
    """Frozen Qwen backbone that maps pages to one feature vector each.

    The model is downloaded at the pinned ``revision`` the first time
    :meth:`encode` is called, not when the encoder is created.

    Attributes:
        config: the ``qwen.json`` settings.
        device: torch device string.
        last_truncated: per-page cut flags from the latest :meth:`encode` call.
        last_n_tokens: per-page token counts from the latest :meth:`encode` call.
    """

    def __init__(self, config: dict[str, Any], device: str | None = None):
        """Store the settings; the model itself loads lazily.

        Args:
            config: ``qwen.json`` contents.
            device: ``"cuda"``, ``"mps"`` or ``"cpu"``; picked automatically if omitted.
        """
        if config.get("policy", "clip") != "clip":
            raise NotImplementedError(f"Input policy {config['policy']!r} is not implemented")
        self.config = {**DEFAULT_QWEN_CONFIG, **config}
        self.device = device
        self._model = None
        self._tokenizer = None
        self.last_truncated: list[bool] = []
        self.last_n_tokens: list[int] = []

    def _load(self) -> None:
        """Download (if needed) and load the tokenizer and backbone at the pinned revision."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = self.device or default_device()
        name, revision = self.config["base_model"], self.config["revision"]
        self._tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        model = AutoModel.from_pretrained(name, revision=revision, dtype=dtype)
        # Multimodal checkpoints wrap the text model; use the language backbone only.
        backbone = getattr(getattr(model, "model", model), "language_model", None)
        if backbone is None:
            backbone = getattr(model, "language_model", model)
        self._model = backbone.eval().requires_grad_(False).to(self.device)

    def encode(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
        """Return a ``(len(texts), hidden_size)`` float32 array of page features.

        Args:
            texts: raw page text in the model's view.
            batch_size: pages per forward pass.
        """
        import torch

        if self._model is None:
            self._load()
        tokenizer, cfg = self._tokenizer, self.config
        eos = [tokenizer.eos_token_id] if cfg["append_eos"] else []
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        vectors, self.last_truncated, self.last_n_tokens = [], [], []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                rows, lengths = [], []
                for text in texts[start:start + batch_size]:
                    ids = tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
                    ids, cut = clip_tokens(ids, cfg["max_tokens"] - len(eos))
                    rows.append(ids + eos)
                    lengths.append(len(rows[-1]))
                    self.last_truncated.append(cut)
                    self.last_n_tokens.append(lengths[-1])
                width = max(lengths)
                inputs = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
                lengths_t = torch.tensor(lengths, device=self.device)
                mask = torch.arange(width, device=self.device)[None, :] < lengths_t[:, None]
                hidden = self._model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
                if cfg["pooling"] == "mean":
                    weights = mask.unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * weights).sum(1) / weights.sum(1)
                else:
                    pooled = hidden[torch.arange(len(rows), device=self.device), lengths_t - 1]
                vectors.append(pooled.float().cpu().numpy())
        return np.concatenate(vectors).astype(np.float32)
