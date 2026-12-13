"""Write and read ``model_card.json``, the metadata file in every model folder.

The fields are fixed by PLAN section 6.3. :func:`write_model_card` refuses to
write a card with a field missing, so every model the team publishes can be
read the same way by the evaluation code and the app.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CARD_FIELDS = (
    "name",
    "version",
    "family",
    "view",
    "threshold",
    "threshold_policy",
    "train_manifest_sha",
    "val_metrics",
    "params",
    "created_at",
    "git_sha",
)
"""The fields every ``model_card.json`` has, in the order they are written."""

FAMILIES = ("sklearn", "qwen-head", "qwen-lora", "line-qwen")
"""Model families ``training.detector.load_detector`` knows how to load."""

VIEWS = ("markdown", "html")
"""The page text a model reads."""

CARD_FILE = "model_card.json"
"""File name of the card inside a model folder."""


def git_sha(short: bool = False) -> str:
    """Return the current git commit hash, with ``-dirty`` if there are uncommitted changes.

    Args:
        short: return the 7-character abbreviation instead of the full hash.

    Returns:
        The hash, or ``"unknown"`` when git or the repository is unavailable.
    """
    root = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short" if short else "--verify", "HEAD"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file, read in 1 MB chunks.

    Use it for ``train_manifest_sha`` (hash the split manifest, or the training
    file itself when there is no manifest).
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert NumPy scalars and NaN to plain JSON values (NaN becomes ``None``)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def build_model_card(
    *,
    name: str,
    family: str,
    view: str,
    threshold: float,
    threshold_policy: str,
    train_manifest_sha: str,
    val_metrics: dict,
    params: dict,
    version: str | None = None,
    created_at: str | None = None,
    sha: str | None = None,
) -> dict[str, Any]:
    """Assemble a model card dict with exactly the PLAN section 6.3 fields.

    Args:
        name: published model name, such as ``"v0"``, ``"v1"`` or ``"final"``.
        family: ``"sklearn"``, ``"qwen-head"`` or ``"qwen-lora"``; selects the loader.
        view: ``"markdown"`` or ``"html"``, the page text the model reads.
        threshold: decision threshold fixed on validation.
        threshold_policy: how the threshold was chosen.
        train_manifest_sha: SHA-256 of the data the model was trained on.
        val_metrics: validation metrics, usually from ``training.metrics.compute_metrics``.
        params: model and training settings (anything needed to reproduce it).
        version: version string; defaults to ``name``.
        created_at: ISO-8601 UTC time; defaults to now.
        sha: git commit hash; defaults to :func:`git_sha`.

    Returns:
        The card as a JSON-safe dict.

    Raises:
        ValueError: on an unknown family or view, or a threshold outside 0..1.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    if not 0.0 <= float(threshold) <= 1.0 + 1e-9:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    card = {
        "name": name,
        "version": version or name,
        "family": family,
        "view": view,
        "threshold": float(threshold),
        "threshold_policy": threshold_policy,
        "train_manifest_sha": train_manifest_sha,
        "val_metrics": val_metrics,
        "params": params,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": sha or git_sha(),
    }
    return _json_safe(card)


def write_model_card(model_dir: str | Path, **fields: Any) -> Path:
    """Build a card with :func:`build_model_card` and write it to ``<model_dir>/model_card.json``.

    Args:
        model_dir: the model folder; created if missing.
        **fields: keyword arguments for :func:`build_model_card`.

    Returns:
        The path of the written card.
    """
    card = build_model_card(**fields)
    path = Path(model_dir) / CARD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(card, indent=2, sort_keys=False) + "\n")
    return path


def read_model_card(model_dir: str | Path) -> dict[str, Any]:
    """Read ``model_card.json`` from a model folder and check its fields.

    Raises:
        FileNotFoundError: if the folder has no card.
        ValueError: if a PLAN section 6.3 field is missing.
    """
    path = Path(model_dir) / CARD_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No {CARD_FILE} in {model_dir}")
    card = json.loads(path.read_text())
    missing = [field for field in CARD_FIELDS if field not in card]
    if missing:
        raise ValueError(f"{path} is missing fields: {missing}")
    return card
