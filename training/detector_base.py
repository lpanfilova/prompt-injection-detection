"""Common scoring interface for all detector families."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np


def _as_text_list(texts: str | Iterable[str]) -> list[str]:
    """Accept one string or any iterable of strings (list, array, pandas Series)."""
    if isinstance(texts, str):
        return [texts]
    return ["" if text is None else str(text) for text in texts]


class Detector:
    """Common behaviour of every detector: threshold, card and ``predict``."""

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
