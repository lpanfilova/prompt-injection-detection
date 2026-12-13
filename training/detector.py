"""Load any trained model folder behind one interface (PLAN section 6.3).

Usage::

    from training.detector import load_detector

    det = load_detector("training/artifacts/models/v0")   # local folder
    det = load_detector("hf://<org>/pid-detector/v0")     # model repo subfolder
    det.score(["<html>...</html>", "# Page"])   # np.ndarray of floats in [0, 1]
    det.predict(texts)                          # np.ndarray of 0/1 at det.threshold
    det.threshold                               # float fixed on validation
    det.card                                    # dict: model_card.json

The implementation is chosen from ``model_card.json``'s ``family``:

* ``"sklearn"``: ``model.joblib`` is a complete scikit-learn pipeline that takes
  raw text. The parsed HTML features also use lxml.
* ``"qwen-head"``: ``head.pt`` plus ``qwen.json``; the frozen Qwen model is
  loaded at the pinned revision on first use.
* ``"qwen-lora"``: additionally loads PEFT weights from ``adapter/`` on first use.
  CUDA is recommended for inference because the CPU path is slow.

Texts must be in the model's ``view`` (``det.view``: ``"markdown"`` or
``"html"``). A prediction is 1 (injection) when ``score >= threshold``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from training.model_card import read_model_card

HF_SCHEME = "hf://"
"""Prefix that marks a Hugging Face model-repo location."""

MODEL_FILE = "model.joblib"
"""File name of a classical model's pipeline inside its folder."""


def _as_text_list(texts: str | Iterable[str]) -> list[str]:
    """Accept one string or any iterable of strings (list, array, pandas Series)."""
    if isinstance(texts, str):
        return [texts]
    return ["" if text is None else str(text) for text in texts]


class Detector:
    """Common behaviour of every detector: threshold, card and ``predict``.

    Subclasses implement :meth:`score`.

    Attributes:
        model_dir: the local folder the model was loaded from.
        card: the contents of ``model_card.json``.
        threshold: decision threshold fixed on validation.
    """

    def __init__(self, model_dir: str | Path, card: dict[str, Any]):
        """Keep the folder and card; subclasses load their weights."""
        self.model_dir = Path(model_dir)
        self.card = card
        self.threshold = float(card["threshold"])

    @property
    def name(self) -> str:
        """Model name from the card, such as ``"v0"``."""
        return str(self.card["name"])

    @property
    def view(self) -> str:
        """The page text the model expects: ``"markdown"`` or ``"html"``."""
        return str(self.card["view"])

    def score(self, texts: str | Iterable[str]) -> np.ndarray:
        """Return the injection probability of each page as floats from 0 to 1."""
        raise NotImplementedError

    def predict(self, texts: str | Iterable[str]) -> np.ndarray:
        """Return 1 (injection) or 0 (benign) per page, using :attr:`threshold`."""
        return (self.score(texts) >= self.threshold).astype(int)

    def __repr__(self) -> str:
        """Short description with name, family, view and threshold."""
        return (
            f"{type(self).__name__}(name={self.name!r}, family={self.card['family']!r}, "
            f"view={self.view!r}, threshold={self.threshold:.6g})"
        )


class SklearnDetector(Detector):
    """A classical model: ``model.joblib`` holds a full pipeline that takes raw text."""

    def __init__(self, model_dir: str | Path, card: dict[str, Any]):
        """Load ``model.joblib`` from ``model_dir``."""
        import joblib

        super().__init__(model_dir, card)
        self.pipeline = joblib.load(self.model_dir / MODEL_FILE)

    def score(self, texts: str | Iterable[str]) -> np.ndarray:
        """Return ``predict_proba`` for class 1 (or a squashed decision function)."""
        texts = _as_text_list(texts)
        if not texts:
            return np.zeros(0, dtype=float)
        if hasattr(self.pipeline, "predict_proba"):
            classes = list(self.pipeline.classes_)
            return self.pipeline.predict_proba(texts)[:, classes.index(1)].astype(float)
        margin = np.asarray(self.pipeline.decision_function(texts), dtype=float)
        return 1.0 / (1.0 + np.exp(-margin))


class QwenHeadDetector(Detector):
    """Frozen Qwen features (``qwen.json``) followed by a trained head (``head.pt``).

    Attributes:
        encoder: object with ``encode(texts) -> (n, hidden_size) array``; by
            default a lazily loaded :class:`training.qwen_encoder.QwenEncoder`.
        head: the PyTorch head from :func:`training.head.load_head`.
    """

    def __init__(
        self,
        model_dir: str | Path,
        card: dict[str, Any],
        encoder: Any | None = None,
        device: str | None = None,
    ):
        """Load ``head.pt`` and ``qwen.json``; Qwen itself loads on the first ``score`` call.

        Args:
            model_dir: the model folder.
            card: its model card.
            encoder: optional replacement encoder (tests use a fake one).
            device: torch device; picked automatically if omitted.
        """
        from training.head import load_head
        from training.qwen_encoder import QwenEncoder, default_device, read_qwen_config

        super().__init__(model_dir, card)
        self.qwen_config = read_qwen_config(self.model_dir)
        self.device = device or ("cpu" if encoder is not None else default_device())
        if encoder is None and card["family"] == "qwen-lora":
            from training.lora_finetune import QwenLoraEncoder

            if device is None and self.device == "mps":
                self.device = "cpu"
            encoder = QwenLoraEncoder(self.qwen_config, self.model_dir, self.device)
        self.head = load_head(self.model_dir, device=self.device)
        self.encoder = encoder or QwenEncoder(self.qwen_config, device=self.device)

    def score(self, texts: str | Iterable[str]) -> np.ndarray:
        """Encode the pages with Qwen and return ``sigmoid(head(features))``."""
        import torch

        texts = _as_text_list(texts)
        if not texts:
            return np.zeros(0, dtype=float)
        features = np.asarray(self.encoder.encode(texts), dtype=np.float32)
        with torch.inference_mode():
            logits = self.head(torch.from_numpy(features).to(self.device)).reshape(-1)
            return torch.sigmoid(logits.float()).cpu().numpy().astype(float)


FAMILY_CLASSES: dict[str, type[Detector]] = {
    "sklearn": SklearnDetector,
    "qwen-head": QwenHeadDetector,
    "qwen-lora": QwenHeadDetector,
}
"""Maps ``model_card.json``'s ``family`` to the class that loads it."""


def parse_hf_uri(uri: str) -> tuple[str, str, str | None]:
    """Split ``hf://<org>/<repo>/<subfolder>[@<revision>]`` into its parts.

    Examples:
        ``hf://team/pid-detector/v0`` gives ``("team/pid-detector", "v0", None)``.
        ``hf://team/pid-detector/v0@abc123`` pins the revision ``"abc123"``.
        ``hf://team/pid-detector`` means the model sits at the repo root (``""``).

    Raises:
        ValueError: if the string does not start with ``hf://`` or lacks org and repo.
    """
    if not uri.startswith(HF_SCHEME):
        raise ValueError(f"Not an hf:// URI: {uri!r}")
    rest, revision = uri[len(HF_SCHEME):], None
    if "@" in rest:
        rest, revision = rest.rsplit("@", 1)
        revision = revision or None
    parts = [part for part in rest.split("/") if part]
    if len(parts) < 2:
        raise ValueError(f"Expected hf://<org>/<repo>/<name>, got {uri!r}")
    return f"{parts[0]}/{parts[1]}", "/".join(parts[2:]), revision


def resolve_model_dir(path_or_hf_uri: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Return a local folder for a model, downloading it first for ``hf://`` URIs.

    Only the requested subfolder is downloaded (cached by ``huggingface_hub``).
    A token, if needed for a private repo, is read from the ``HF_TOKEN``
    environment variable by ``huggingface_hub``.

    Args:
        path_or_hf_uri: a local folder or ``hf://<org>/<repo>/<name>[@rev]``.
        cache_dir: optional Hugging Face cache folder.

    Raises:
        FileNotFoundError: if a local folder does not exist.
    """
    location = str(path_or_hf_uri)
    if not location.startswith(HF_SCHEME):
        folder = Path(location).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"Model folder not found: {folder}")
        return folder
    from huggingface_hub import snapshot_download

    repo_id, subfolder, revision = parse_hf_uri(location)
    root = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        allow_patterns=[f"{subfolder}/*"] if subfolder else None,
        cache_dir=cache_dir,
        token=os.environ.get("HF_TOKEN") or None,
    )
    return Path(root) / subfolder if subfolder else Path(root)


def save_sklearn_model(model_dir: str | Path, pipeline: Any, **card_fields: Any) -> Path:
    """Save a fitted scikit-learn pipeline as a loadable model folder.

    Writes ``model.joblib`` and ``model_card.json`` (``family="sklearn"``).
    The pipeline must take raw text and include all preprocessing.

    Args:
        model_dir: the folder to create or overwrite.
        pipeline: the fitted pipeline with ``predict_proba`` or ``decision_function``.
        **card_fields: the remaining ``training.model_card.build_model_card`` fields
            (``name``, ``view``, ``threshold``, ``threshold_policy``, ...).

    Returns:
        The model folder.
    """
    import joblib

    from training.model_card import write_model_card

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / MODEL_FILE, compress=3)
    write_model_card(model_dir, family="sklearn", **card_fields)
    return model_dir


def load_detector(path_or_hf_uri: str | Path, **kwargs: Any) -> Detector:
    """Load a model folder (local or ``hf://``) and return its detector.

    Args:
        path_or_hf_uri: a local model folder, or ``hf://<org>/pid-detector/<name>``.
        **kwargs: passed to the detector class; for Qwen models,
            ``device`` and ``encoder`` are accepted.

    Returns:
        A :class:`Detector` with ``score``, ``predict``, ``threshold`` and ``card``.

    Raises:
        ValueError: if the card's ``family`` is unknown.
    """
    model_dir = resolve_model_dir(path_or_hf_uri, cache_dir=kwargs.pop("cache_dir", None))
    card = read_model_card(model_dir)
    family = card["family"]
    if family not in FAMILY_CLASSES:
        raise ValueError(f"Unknown model family {family!r} in {model_dir}")
    return FAMILY_CLASSES[family](model_dir, card, **kwargs)
