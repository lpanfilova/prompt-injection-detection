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


DTYPES = ("auto", "fp16", "bf16", "fp32")
"""Compute dtypes :class:`QwenEncoder` accepts; ``auto`` = fp16 on CUDA/MPS, fp32 on CPU."""

POOLINGS = ("last", "mean")
"""Feature types: the final (end-of-text) token's state, or the mean over all page tokens."""


def resolve_dtype(dtype: str, device: str) -> str:
    """Turn ``auto`` into a concrete dtype name for ``device`` (``fp16`` on CUDA/MPS, else ``fp32``)."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, not {dtype!r}")
    if dtype == "auto":
        return "fp16" if device in ("cuda", "mps") else "fp32"
    return dtype


class QwenEncoder:
    """Frozen Qwen backbone that maps pages to one feature vector each.

    The model is downloaded at the pinned ``revision`` the first time it is
    needed (:meth:`tokenize` loads only the tokenizer), not when the encoder is
    created. Work is split in two steps so callers can sort pages by length
    before batching: :meth:`tokenize` cuts a page to ``max_tokens`` with the
    ``clip`` policy, and :meth:`forward` runs one padded batch and returns both
    poolings. :meth:`encode` chains them, as ``training.detector`` needs.

    Padding is on the right and the final-token vector is read at each row's
    last real position (the appended end-of-text token), exactly as in the
    pilot's run C. Mean pooling averages the states of all real tokens
    (page tokens plus the end-of-text token), never padding.

    Attributes:
        config: the ``qwen.json`` settings.
        device: torch device string.
        dtype: ``auto``, ``fp16``, ``bf16`` or ``fp32`` (resolved when the model loads).
        last_truncated: per-page cut flags from the latest :meth:`encode` call.
        last_n_tokens: per-page token counts from the latest :meth:`encode` call.
    """

    def __init__(self, config: dict[str, Any], device: str | None = None, dtype: str = "auto"):
        """Store the settings; the tokenizer and model load lazily.

        Args:
            config: ``qwen.json`` contents.
            device: ``"cuda"``, ``"mps"`` or ``"cpu"``; picked automatically if omitted.
            dtype: compute dtype, see :data:`DTYPES`.
        """
        if config.get("policy", "clip") != "clip":
            raise NotImplementedError(f"Input policy {config['policy']!r} is not implemented")
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, not {dtype!r}")
        self.config = {**DEFAULT_QWEN_CONFIG, **config}
        self.device = device
        self.dtype = dtype
        self._model = None
        self._tokenizer = None
        self.hidden_size: int | None = None
        self.last_truncated: list[bool] = []
        self.last_n_tokens: list[int] = []

    def _load_tokenizer(self) -> None:
        """Load the tokenizer at the pinned revision (cheap; no model weights)."""
        from transformers import AutoTokenizer

        name, revision = self.config["base_model"], self.config["revision"]
        self._tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)

    def _load(self) -> None:
        """Download (if needed) and load the tokenizer and backbone at the pinned revision."""
        import torch
        from transformers import AutoModel

        if self._tokenizer is None:
            self._load_tokenizer()
        self.device = self.device or default_device()
        self.dtype = resolve_dtype(self.dtype, self.device)
        torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[self.dtype]
        name, revision = self.config["base_model"], self.config["revision"]
        model = AutoModel.from_pretrained(name, revision=revision, dtype=torch_dtype)
        # Multimodal checkpoints wrap the text model; use the language backbone only.
        backbone = getattr(getattr(model, "model", model), "language_model", None)
        if backbone is None:
            backbone = getattr(model, "language_model", model)
        self._model = backbone.eval().requires_grad_(False).to(self.device)
        self.hidden_size = int(self._model.config.hidden_size)

    @property
    def eos_ids(self) -> list[int]:
        """The token(s) appended to every page: ``[eos]`` when ``append_eos`` is set, else ``[]``."""
        if self._tokenizer is None:
            self._load_tokenizer()
        return [self._tokenizer.eos_token_id] if self.config["append_eos"] else []

    def tokenize(self, text: str) -> tuple[list[int], bool, int]:
        """Tokenize one page and cut it with the ``clip`` policy.

        The page keeps its first ``(max_tokens - len(eos)) // 2`` tokens and its
        last ``max_tokens - len(eos) - that`` tokens (2,047 + 2,048 at 4,096),
        then gets the end-of-text token, so a row never exceeds ``max_tokens``.

        Returns:
            ``(ids, truncated, n_page_tokens)``: the model input ids (end-of-text
            token included), whether the page was cut, and the page's full
            token count before cutting.
        """
        eos = self.eos_ids
        ids = self._tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
        kept, cut = clip_tokens(ids, self.config["max_tokens"] - len(eos))
        return kept + eos, cut, len(ids)

    def forward(self, rows: list[list[int]]) -> dict[str, np.ndarray]:
        """Run one right-padded batch through the frozen backbone.

        Args:
            rows: token ids per page, as returned by :meth:`tokenize`.

        Returns:
            ``{"last": (n, h), "mean": (n, h)}`` float32 arrays in ``rows`` order.
        """
        import torch

        if self._model is None:
            self._load()
        tokenizer = self._tokenizer
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        lengths = [len(r) for r in rows]
        width = max(lengths)
        with torch.inference_mode():
            inputs = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
            lengths_t = torch.tensor(lengths, device=self.device)
            mask = torch.arange(width, device=self.device)[None, :] < lengths_t[:, None]
            hidden = self._model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(rows), device=self.device), lengths_t - 1]
            weights = mask.unsqueeze(-1).to(torch.float32)
            mean = (hidden.float() * weights).sum(1) / weights.sum(1)
            return {"last": last.float().cpu().numpy(), "mean": mean.cpu().numpy()}

    def empty_cache(self) -> None:
        """Release cached GPU memory (after an out-of-memory error)."""
        import torch

        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    def describe(self) -> dict[str, Any]:
        """Device, dtype, model and versions, for ``qwen.json`` and ``timing.json``."""
        import torch
        import transformers

        return {
            "base_model": self.config["base_model"], "revision": self.config["revision"],
            "device": self.device, "dtype": self.dtype, "hidden_size": self.hidden_size,
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        }

    def encode(self, texts: list[str], batch_size: int = 1) -> np.ndarray:
        """Return a ``(len(texts), hidden_size)`` float32 array of page features.

        Uses the ``pooling`` setting of :attr:`config` (``last`` or ``mean``).

        Args:
            texts: raw page text in the model's view.
            batch_size: pages per forward pass.
        """
        if self._model is None:
            self._load()
        pooling = self.config["pooling"]
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, not {pooling!r}")
        vectors, self.last_truncated, self.last_n_tokens = [], [], []
        for start in range(0, len(texts), batch_size):
            rows = []
            for text in texts[start:start + batch_size]:
                ids, cut, _ = self.tokenize(text)
                rows.append(ids)
                self.last_truncated.append(cut)
                self.last_n_tokens.append(len(ids))
            vectors.append(self.forward(rows)[pooling])
        return np.concatenate(vectors).astype(np.float32)
