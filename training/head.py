"""The PyTorch classifier head trained on frozen Qwen features (PLAN section 7.2).

Architecture (``kind="mlp"``)::

    LayerNorm(h) -> Linear(h, 256) -> GELU -> Dropout(0.2) -> Linear(256, 1)

The head returns a logit; the sigmoid is applied by the caller
(``BCEWithLogitsLoss`` during training, ``torch.sigmoid`` in
``training.detector``). ``kind="linear"`` is the plain logistic-layer ablation.

``head.pt`` stores ``{"config": {...}, "state_dict": {...}}`` so the head can be
rebuilt without knowing its settings in advance. This module imports torch at
the top, so only import it where torch is installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

HEAD_FILE = "head.pt"
"""File name of the saved head inside a model folder."""


def build_head(
    hidden_size: int, kind: str = "mlp", width: int = 256, dropout: float = 0.2
) -> nn.Module:
    """Build an untrained head that maps a Qwen feature vector to one logit.

    Args:
        hidden_size: size ``h`` of the Qwen feature vector.
        kind: ``"mlp"`` (the main head) or ``"linear"`` (the ablation).
        width: hidden width of the MLP.
        dropout: dropout rate of the MLP.

    Returns:
        A ``torch.nn.Module`` whose output has shape ``(batch, 1)``.
    """
    if kind == "mlp":
        return nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )
    if kind == "linear":
        return nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))
    raise ValueError(f"Unknown head kind {kind!r}")


def save_head(path: str | Path, head: nn.Module, config: dict[str, Any]) -> Path:
    """Save a head's weights and the settings needed to rebuild it.

    Args:
        path: a ``head.pt`` path, or a folder to save ``head.pt`` into.
        head: the trained module.
        config: the :func:`build_head` arguments (``hidden_size``, ``kind``, ...).

    Returns:
        The path written.
    """
    path = Path(path)
    if path.suffix != ".pt":
        path = path / HEAD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": dict(config), "state_dict": head.state_dict()}, path)
    return path


def load_head(path: str | Path, device: str = "cpu") -> nn.Module:
    """Rebuild a head from ``head.pt`` and put it in evaluation mode.

    Args:
        path: a ``head.pt`` path, or the model folder that contains it.
        device: where to load the weights.

    Returns:
        The head, ready for inference (dropout disabled).
    """
    path = Path(path)
    if path.is_dir():
        path = path / HEAD_FILE
    saved = torch.load(path, map_location=device, weights_only=True)
    head = build_head(**saved["config"])
    head.load_state_dict(saved["state_dict"])
    return head.to(device).eval()
