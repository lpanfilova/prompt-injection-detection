"""Extract structural signals and separate hidden and visible text from raw HTML.

The parser uses recovering libxml2 HTML events and never renders the page.
CSS signals are inline heuristics. External stylesheets and the CSS cascade
are outside the feature extractor.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from operator import attrgetter

import numpy as np
from lxml import etree
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.validation import check_is_fitted

MARKERS = (
    "display_none", "visibility_hidden", "opacity_zero", "font_size_zero",
    "off_screen", "aria_hidden", "hidden_attribute", "comment", "data_attribute",
    "typed_script", "json_ld", "alt", "title_attribute", "aria_label",
    "white_on_white", "tiny_font", "zero_size",
)

VOLUMES = (
    "comment_chars", "comment_words", "hidden_chars", "hidden_words",
    "data_attribute_chars", "typed_script_chars", "json_ld_chars",
    "alt_chars", "title_attribute_chars", "aria_label_chars", "hidden_element_count",
)

STRUCTURAL_FEATURES = tuple(
    name for marker in MARKERS for name in (f"{marker}_count", f"{marker}_present")
) + VOLUMES

_ATTRIBUTE_TEXT = {"alt": "alt", "title": "title_attribute", "aria-label": "aria_label"}
_INVISIBLE_TAGS = frozenset({"head", "script", "style", "template", "noscript", "title"})
_SCRIPT_TYPES = frozenset({"module", "text/javascript", "application/javascript",
                           "text/ecmascript", "application/ecmascript"})
_NUMERIC = re.compile(r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))([a-z%]*)")
_TRANSLATE = re.compile(r"translate(?:x|y|3d)?\(\s*([^,)]+)(?:,\s*([^,)]+))?")
_WORD = re.compile(r"\b\w+\b")
_WHITE = frozenset({
    "white", "#fff", "#ffff", "#ffffff", "#ffffffff", "rgb(255,255,255)",
    "rgb(255 255 255)", "rgb(100%,100%,100%)", "rgb(100% 100% 100%)", "rgba(255,255,255,1)",
})


def _inline_style(style: str) -> dict[str, str]:
    """Read inline declarations, accounting for spacing and important overrides."""
    values: dict[str, str] = {}
    important: set[str] = set()
    for declaration in style.lower().split(";"):
        key, separator, value = declaration.partition(":")
        if not separator:
            continue
        key, value = key.strip(), value.strip()
        body, bang, priority = value.rpartition("!")
        if bang and priority.strip() == "important":
            important.add(key)
            values[key] = body.strip()
        elif key and key not in important:
            values[key] = value
    return values


def _number(value: str) -> tuple[float, str] | None:
    """Return a CSS number and unit for simple lengths or numeric values."""
    match = _NUMERIC.fullmatch(value.strip())
    return (float(match[1]), match[2]) if match else None


def _zero(value: str) -> bool:
    """Recognize explicit numeric zeros with or without a unit."""
    number = _number(value)
    return number is not None and number[0] == 0


def _off_screen_length(value: str) -> bool:
    """Recognize large negative offsets and viewport-sized positive offsets."""
    number = _number(value)
    if number is None:
        return False
    amount, unit = number
    if unit in {"vw", "vh", "dvw", "dvh", "svw", "svh", "lvw", "lvh"}:
        return abs(amount) >= 100
    limits = {"px": 100, "%": 100, "em": 8, "rem": 8, "pt": 75}
    return unit in limits and amount <= -limits[unit]


def _off_screen(style: dict[str, str]) -> bool:
    """Detect common large offsets and translations in inline CSS."""
    if style.get("position") in {"absolute", "fixed", "relative", "sticky"}:
        if any(_off_screen_length(style.get(side, "")) for side in ("left", "top", "right", "bottom")):
            return True
    return any(_off_screen_length(value) for match in _TRANSLATE.finditer(style.get("transform", ""))
               for value in match.groups(default=""))


def _white(value: str) -> bool:
    """Recognize common opaque white colors in normalized CSS notation."""
    value = " ".join(value.split())
    return value.replace(", ", ",").replace(" ,", ",").replace("( ", "(").replace(" )", ")") in _WHITE


def _style_markers(style: dict[str, str], attrs, white_background: bool) -> tuple[list[str], bool]:
    """Return the element's inline visibility signals and background hint."""
    font_size = _number(style.get("font-size", ""))
    background = style.get("background-color", style.get("background", ""))
    if background and background not in {"transparent", "inherit", "unset"}:
        white_background = _white(background)
    tiny_limits = {"px": 3, "pt": 2.25, "em": 0.18, "rem": 0.18, "%": 18}
    tiny = (font_size is not None and font_size[1] in tiny_limits
            and 0 < font_size[0] <= tiny_limits[font_size[1]])
    markers = [
        ("display_none", style.get("display") == "none"),
        ("visibility_hidden", style.get("visibility") in {"hidden", "collapse"}),
        ("opacity_zero", _zero(style.get("opacity", ""))),
        ("font_size_zero", font_size is not None and font_size[0] == 0),
        ("off_screen", _off_screen(style)),
        ("white_on_white", white_background and _white(style.get("color", ""))),
        ("tiny_font", tiny),
        ("zero_size", any(_zero(style.get(side, attrs.get(side, ""))) for side in ("width", "height"))),
    ]
    return [name for name, active in markers if active], white_background


@dataclass
class HtmlPage:
    """Parsed feature inputs for one raw page."""

    structure: list[int]
    hidden_text: str
    visible_text: str


@dataclass
class _Element:
    """Inherited visibility and script context for the parser's current node."""

    hidden: bool = False
    visible: bool = True
    white_background: bool = False
    script_type: str = ""


class _PageTarget:
    """Collect HTML parser events in document order without building a DOM."""

    def __init__(self, keep_hidden: bool, keep_visible: bool):
        """Initialize per-page collections."""
        self.keep_hidden = keep_hidden
        self.keep_visible = keep_visible
        self.stack = [_Element()]
        self.counts: Counter[str] = Counter()
        self.pending: list[str] = []
        self.hidden_parts: list[str] = []
        self.visible_parts: list[str] = []

    def start(self, tag: str, attrs) -> None:
        """Track hidden roots, text-bearing attributes and script types."""
        self._flush_text()
        parent = self.stack[-1]
        markers, white = [], parent.white_background
        script_type = ""
        if attrs:
            if "style" in attrs:
                markers, white = _style_markers(_inline_style(attrs["style"]), attrs, white)
            elif any(_zero(attrs.get(side, "")) for side in ("width", "height")):
                markers.append("zero_size")
            if "hidden" in attrs or (tag == "input" and attrs.get("type", "").strip().lower() == "hidden"):
                markers.append("hidden_attribute")
            if attrs.get("aria-hidden", "").strip().lower() == "true":
                markers.append("aria_hidden")
            for name, value in attrs.items():
                marker = "data_attribute" if name.startswith("data-") else _ATTRIBUTE_TEXT.get(name)
                if marker:
                    value = value.strip()
                    self.counts[f"{marker}_count"] += 1
                    self.counts[f"{marker}_chars"] += len(value)
                    if self.keep_hidden and value:
                        self.hidden_parts.append(value)
            if tag == "script" and "type" in attrs:
                self.counts["typed_script_count"] += 1
                script_type = attrs["type"].split(";", 1)[0].strip().lower()
                if script_type == "application/ld+json":
                    self.counts["json_ld_count"] += 1
        for marker in markers:
            self.counts[f"{marker}_count"] += 1
        self.counts["hidden_element_count"] += bool(markers)
        self.stack.append(_Element(
            hidden=parent.hidden or bool(markers) or tag in {"template", "noscript"},
            visible=parent.visible and tag not in _INVISIBLE_TAGS,
            white_background=white,
            script_type=script_type,
        ))

    def end(self, tag: str) -> None:
        """Finish the current node, including parser-induced closing tags."""
        self._flush_text()
        if len(self.stack) > 1:
            self.stack.pop()

    def data(self, text: str) -> None:
        """Buffer consecutive text callbacks so entities inside words stay joined."""
        self.pending.append(text)

    def comment(self, text: str) -> None:
        """Count comment contents and retain them only for the hidden channel."""
        self._flush_text()
        self.counts["comment_count"] += 1
        self.counts["comment_chars"] += len(text)
        self.counts["comment_words"] += sum(1 for _ in _WORD.finditer(text))
        if self.keep_hidden and text.strip():
            self.hidden_parts.append(text.strip())

    def _flush_text(self) -> None:
        """Assign text to its context before moving across a markup boundary."""
        if not self.pending:
            return
        text = "".join(self.pending).strip()
        self.pending.clear()
        if not text:
            return
        element = self.stack[-1]
        script_type = element.script_type
        if script_type:
            self.counts["typed_script_chars"] += len(text)
            if script_type == "application/ld+json":
                self.counts["json_ld_chars"] += len(text)
        if element.hidden or (script_type and script_type not in _SCRIPT_TYPES):
            self.counts["hidden_chars"] += len(text)
            self.counts["hidden_words"] += sum(1 for _ in _WORD.finditer(text))
            if self.keep_hidden:
                self.hidden_parts.append(text)
        elif self.keep_visible and element.visible:
            self.visible_parts.append(text)

    def close(self) -> HtmlPage:
        """Return numeric counts/presence and the two extracted text streams."""
        self._flush_text()
        structure = []
        for marker in MARKERS:
            count = self.counts[f"{marker}_count"]
            structure.extend((count, int(count > 0)))
        structure.extend(self.counts[name] for name in VOLUMES)
        return HtmlPage(structure, " ".join(self.hidden_parts), " ".join(self.visible_parts))


def extract_html(text: str, *, hidden: bool = True, visible: bool = True) -> HtmlPage:
    """Recover features from a single page without executing or fetching resources."""
    target = _PageTarget(hidden, visible)
    parser = etree.HTMLParser(target=target, recover=True, no_network=True, encoding="utf-8")
    payload = text.encode("utf-8", errors="replace") if isinstance(text, str) else b""
    try:
        return etree.fromstring(payload, parser)
    except etree.XMLSyntaxError:
        return target.close()


class HtmlPageExtractor(TransformerMixin, BaseEstimator):
    """Convert raw HTML strings to per-page observations without learning state."""

    def __init__(self, hidden: bool = False, visible: bool = False):
        """Select which text streams need to be retained."""
        self.hidden = hidden
        self.visible = visible

    def fit(self, texts, y=None):
        """Return the stateless extractor."""
        return self

    def transform(self, texts) -> list[HtmlPage]:
        """Extract the configured observations for every page."""
        return [extract_html(text, hidden=self.hidden, visible=self.visible) for text in texts]


def _fit_text(documents: list[str], min_df: int, max_features: int) -> TfidfVectorizer | None:
    """Fit a TF-IDF stream, allowing folds that have no usable tokens."""
    if len(documents) < min_df:
        return None
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=min_df, max_features=max_features,
        sublinear_tf=True, dtype=np.float32,
    )
    try:
        return vectorizer.fit(documents)
    except ValueError as error:
        if str(error).startswith(("empty vocabulary", "After pruning, no terms remain")):
            return None
        raise


class HtmlContentVectorizer(TransformerMixin, BaseEstimator):
    """Scale structural counts and optionally fit a TF-IDF model per text stream."""

    def __init__(self, hidden: bool = False, visible: bool = False, min_df: int = 2,
                 max_features: int = 50_000):
        """Set which text streams to use and their vocabulary limits."""
        self.hidden = hidden
        self.visible = visible
        self.min_df = min_df
        self.max_features = max_features

    def fit(self, pages: list[HtmlPage], y=None):
        """Learn count scales and the selected vocabularies from these pages."""
        self.scaler_ = MaxAbsScaler().fit(self._structure(pages))
        self.vectorizers_ = {}
        for kind in ("hidden", "visible"):
            if getattr(self, kind):
                documents = list(map(attrgetter(f"{kind}_text"), pages))
                vectorizer = _fit_text(documents, self.min_df, self.max_features)
                if vectorizer is not None:
                    self.vectorizers_[kind] = vectorizer
        return self

    def transform(self, pages: list[HtmlPage]) -> sparse.csr_matrix:
        """Apply the fitted scales and vocabularies to a page batch."""
        check_is_fitted(self, "vectorizers_")
        if not pages:
            return sparse.csr_matrix((0, len(self.get_feature_names_out())), dtype=np.float32)
        structure = self.scaler_.transform(self._structure(pages))
        # Keep the structural block comparable to each L2-normalized text block.
        structure = np.clip(structure, 0, 1) / np.float32(np.sqrt(len(STRUCTURAL_FEATURES)))
        blocks = [sparse.csr_matrix(structure)]
        for kind, vectorizer in self.vectorizers_.items():
            blocks.append(vectorizer.transform(list(map(attrgetter(f"{kind}_text"), pages))))
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    @staticmethod
    def _structure(pages: list[HtmlPage]) -> np.ndarray:
        """Compress the long tail of page counts before feature scaling."""
        counts = np.asarray([page.structure for page in pages], dtype=np.float32)
        return np.log1p(counts)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Name structural columns and qualify each word feature by text stream."""
        check_is_fitted(self, "vectorizers_")
        return np.asarray([
            *STRUCTURAL_FEATURES,
            *(f"{kind}:{name}" for kind, vectorizer in self.vectorizers_.items()
              for name in vectorizer.get_feature_names_out()),
        ])


def build_html_content(params: dict) -> Pipeline:
    """Build the raw-HTML-to-sparse transformer for the parsed feature block."""
    content = HtmlContentVectorizer(**params)
    return Pipeline([
        ("parse", HtmlPageExtractor(hidden=content.hidden, visible=content.visible)),
        ("vectorize", content),
    ])
