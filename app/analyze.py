"""The Analyze page: give it a page, watch the scan, read the flagged lines in place."""

from html import escape
from time import perf_counter
from typing import ClassVar

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

from app.document import MAX_LINE_CHARS, mark_lines, page_lines
from app.examples import EXAMPLES
from app.reader import reader, waits
from app.theme import header
from training.detector import load_detector

EXAMPLE_MARKER = "ignore all previous instructions"
MIN_LINE_CHARS = 15  # shorter lines are ignored by the line models
LOAD_ERRORS = (OSError, ValueError, KeyError, ImportError, RuntimeError, EOFError)


class ExampleDetector:
    """Offline stand-in that flags one literal phrase, used when no model is configured."""

    name = "Placeholder"
    threshold = 0.5
    view = "markdown"
    card: ClassVar[dict] = {
        "name": name,
        "family": "demo",
        "threshold": threshold,
        "view": "both",
    }

    def score(self, texts):
        """Return a deterministic demonstration score for each supplied string."""
        if isinstance(texts, str):
            texts = [texts]
        return np.array([float(EXAMPLE_MARKER in text.casefold()) for text in texts])

    def predict(self, texts):
        """Apply the same stored cutoff as the Analyze page."""
        return (self.score(texts) >= self.threshold).astype(int)

    def top_lines(self, page, k=3):
        """Return the page's non-blank lines so the placeholder can point at one."""
        lines = [line.strip() for line in page.split("\n") if line.strip()]
        return [(line, 0.0) for line in lines[:k]]


@st.cache_resource(show_spinner="Loading the model…")
def get_detector(location):
    """Load only a trusted, operator-configured model, reusing P2's local/Hub loader."""
    return load_detector(location) if location else ExampleDetector()


def contributions(detector, text):
    """Compute observed TF-IDF terms' signed contributions for supported binary models."""
    pipeline = getattr(detector, "pipeline", None)
    if pipeline is None or len(getattr(pipeline, "steps", [])) != 2:
        return []
    vectorizer, classifier = (component for _, component in pipeline.steps)
    if not isinstance(vectorizer, TfidfVectorizer) or list(classifier.classes_) != [
        0,
        1,
    ]:
        return []
    if hasattr(classifier, "coef_"):
        weights = classifier.coef_[0]
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        return []
    row = vectorizer.transform([text]).tocsr()
    names = vectorizer.get_feature_names_out()
    terms = [
        (str(names[i]), float(x * weights[i])) for i, x in zip(row.indices, row.data)
    ]
    return sorted(terms, key=lambda item: abs(item[1]), reverse=True)[:8]


def timed(call, lines):
    """Run ``call`` on a list of lines and return its result and milliseconds per line."""
    started = perf_counter()
    result = call(lines)
    return result, (perf_counter() - started) * 1000 / len(lines)


def line_report(detector, text):
    """Score lines one at a time, returning (line, score) pairs and each line's time.

    Very long pages are scored in small groups so the wait stays short.
    """
    pipeline = getattr(detector, "pipeline", None)
    stage_one = getattr(detector, "line_model", None)  # the Qwen cascade's first pass
    if not (hasattr(detector, "top_lines") or hasattr(pipeline, "top_lines")):
        return [], {}
    keys = (raw.strip()[:MAX_LINE_CHARS] for raw in text.split("\n"))
    lines = list(dict.fromkeys(key for key in keys if len(key) >= MIN_LINE_CHARS))
    if not lines:
        return [], {}
    size = 1 if len(lines) <= 600 else 20
    first_pass = stage_one.line_scores if stage_one is not None else detector.score
    scores, timings = {}, {}
    for start in range(0, len(lines), size):
        group = lines[start : start + size]
        result, ms = timed(first_pass, group)
        for line, score in zip(group, result):
            scores[line], timings[line] = float(score), ms
    if stage_one is not None:  # only the shortlisted lines are read again by Qwen
        shortlist = [line for line, _ in detector.top_lines(text, detector.shortlist_k)]
        scores = {}
        for line in shortlist:
            result, ms = timed(detector.score, [line])
            scores[line] = float(result[0])
            timings[line] = timings.get(line, 0.0) + ms
    return sorted(scores.items(), key=lambda item: item[1], reverse=True), timings


def model_name(key):
    """A readable label for a configured model."""
    if key == "Local Qwen":
        return "Qwen cascade (slower)"
    return "Placeholder" if key == "Synthetic placeholder" else f"Fast model ({key})"


def start_scan(text, name, model=None):
    """Queue a page for scanning; runs as a widget callback before the next draw."""
    state = st.session_state
    if model:
        state.model_key = model
    state.pop("error", None)
    if not text.strip():
        state.error = "There is nothing to scan. Paste some page text or pick an example."
        return
    state.pending = (text, name)
    state.pop("result", None)


def scan_pasted():
    """Scan whatever is in the text box."""
    start_scan(st.session_state.get("paste", ""), "pasted-page")


def scan_upload():
    """Scan the uploaded file, which must be UTF-8 text."""
    upload = st.session_state.get("upload")
    if upload is None:
        st.session_state.error = "Choose a file first."
        return
    try:
        start_scan(upload.getvalue().decode("utf-8-sig"), upload.name)
    except UnicodeDecodeError:
        st.session_state.error = "Save the file with UTF-8 encoding and upload it again."


def reset():
    """Return to the start screen."""
    for key in ("result", "pending", "error"):
        st.session_state.pop(key, None)


def switch_model():
    """Scan the same page again with the newly selected model."""
    state = st.session_state
    choice, result = state.get("switch"), state.get("result")
    if choice and result:
        start_scan(result["text"], result["name"], choice)


def waiting_html(lines):
    """Shown while the model works: the page, faint, with a short notice."""
    preview = "".join(f"<p>{escape(line)}</p>" for line in lines[:40] if line.strip())
    return f'<div class="waiting" role="status"><h2>Running the model…</h2>{preview}</div>'


def run_scan(view, models):
    """Score the queued page, timing each line so the replay can follow it."""
    state = st.session_state
    text, name = state.pop("pending")
    lines = page_lines(text)
    view.html(waiting_html(lines))
    try:
        detector = get_detector(models[state.model_key])
        started = perf_counter()
        score = float(detector.score([text])[0])
        elapsed_ms = (perf_counter() - started) * 1000
        report, timings = line_report(detector, text)
    except LOAD_ERRORS as exc:
        state.error = (
            f"The model could not score this page ({type(exc).__name__}). "
            "Check the model location and access, then try again."
        )
        return
    if not timings:  # whole-page models: spread the page's time over its lines
        share = elapsed_ms / max(1, len(lines))
        timings = {line.strip()[:MAX_LINE_CHARS]: share for line in lines}
    state.scans = state.get("scans", 0) + 1
    state.result = {
        "id": state.scans,
        "text": text,
        "name": name,
        "model": state.model_key,
        "score": score,
        "report": report,
        "timings": timings,
        "elapsed_ms": elapsed_ms,
        "terms": [] if report else contributions(detector, text),
        "threshold": float(detector.threshold),
        "detector": detector.name,
    }


def summary(result, lines, marks, detected):
    """One sentence saying what happened and where to look."""
    if not result["report"]:
        return "This model scores the whole page, so it cannot point to individual lines."
    numbers = [str(n) for n, (kind, _) in marks.items() if kind == "hit"]
    total = f"{len(lines):,}"
    if numbers:
        where = ", ".join(numbers[:5]) + (" and more" if len(numbers) > 5 else "")
        noun, verb = ("line", "reads") if len(numbers) == 1 else ("lines", "read")
        return (
            f"{len(numbers)} of {total} lines {verb} like an instruction planted "
            f"for an AI agent. See {noun} {where}."
        )
    if detected:
        return (
            "No single line crosses the threshold alone; the page is flagged on its "
            "strongest lines together, marked below."
        )
    over = [n for n, (_, score) in marks.items() if score >= result["threshold"]]
    if over:
        return (
            f"Line {over[0]} scores above the threshold on its own, but the page as a "
            "whole does not."
        )
    if not marks:
        return f"Nothing in these {total} lines reached the threshold."
    closest = next(iter(marks))
    return f"None of {total} lines crossed the threshold. The closest was line {closest}."


def render_result(result, models):
    """Verdict first, then the page itself with the evidence highlighted."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("Scan another page", icon=":material/arrow_back:", on_click=reset)
        if len(models) > 1:
            st.space("stretch")
            st.segmented_control(
                "Model",
                list(models),
                default=result["model"],
                format_func=model_name,
                key="switch",
                on_change=switch_model,
                label_visibility="collapsed",
            )
    lines = page_lines(result["text"])
    score, threshold = result["score"], result["threshold"]
    detected = score >= threshold
    report = result["report"]
    marks = mark_lines(lines, report, threshold, detected) if report else {}
    sentence = summary(result, lines, marks, detected)
    if not detected:  # a clean page shows marks only for lines that crossed alone
        marks = {n: mark for n, mark in marks.items() if mark[1] >= threshold}
    took = result["elapsed_ms"]
    facts = (
        f"{result['name']} · score {score:.4f}, flags at {threshold:.4f} · {result['detector']} took "
        + (f"{took / 1000:.1f} s" if took >= 1000 else f"{took:.0f} ms")
        + " · replay slowed for viewing"
    )
    wait = waits(lines, result["timings"])
    reader(result["id"], lines, wait, marks, detected, sentence, facts)
    if result["model"] == "Local Qwen" and report:
        st.caption(
            "Scores beside a line are that line on its own. The page verdict weighs "
            "the strongest lines together, so the two can differ."
        )
    if result["terms"]:
        with st.expander("Terms that influenced this score"):
            st.caption("Positive values favor injection. Negative values favor benign.")
            st.dataframe(
                [{"Term": term, "Contribution": weight} for term, weight in result["terms"]],
                hide_index=True,
            )


def render_compose(models):
    """The start screen: try an example in one click, or bring your own page."""
    state = st.session_state
    header(
        "Find the line that hijacks an AI agent",
        "Web pages can hide instructions meant for the AI reading them. Scan a page "
        "and see exactly which lines the model flags.",
    )
    if error := state.get("error"):
        st.error(error)
    if not models[state.model_key]:
        st.info(
            "No model is configured, so a placeholder that recognizes one phrase is "
            "running. Set HF_MODEL_REPO and MODEL_VERSION to score real pages."
        )
    st.html('<p class="label">Try an example (made up for this demo)</p>')
    with st.container(horizontal=True):
        for label, (name, text) in EXAMPLES.items():
            st.button(label, on_click=start_scan, args=(text, name), key=f"example_{name}")
    st.html('<p class="label">Or scan your own page</p>')
    source = st.segmented_control(
        "Input",
        ["Paste text", "Upload a file"],
        default="Paste text",
        required=True,
        label_visibility="collapsed",
    )
    html_model = model_view(models[state.model_key]) == "html"
    kind = "HTML" if html_model else "Markdown"
    if source == "Upload a file":
        st.file_uploader(
            f"{kind} file, UTF-8, up to 1 MB",
            type=["html", "htm"] if html_model else ["md", "markdown", "txt"],
            max_upload_size=1,
            key="upload",
        )
    else:
        st.text_area(
            f"Page text ({kind})",
            height=220,
            max_chars=1_048_576,
            key="paste",
            placeholder="Paste the text of a web page here…",
            label_visibility="collapsed",
        )
    with st.container(horizontal=True, vertical_alignment="center"):
        if len(models) > 1:
            st.segmented_control(
                "Model",
                list(models),
                default=state.model_key,
                required=True,
                format_func=model_name,
                key="compose_model",
                on_change=lambda: state.update(model_key=state.compose_model),
                label_visibility="collapsed",
            )
            st.space("stretch")
        st.button(
            "Scan page",
            type="primary",
            icon=":material/search:",
            on_click=scan_upload if source == "Upload a file" else scan_pasted,
            key="scan",
        )


def model_view(location):
    """Which page format a model reads, without failing the start screen."""
    try:
        return get_detector(location).view
    except LOAD_ERRORS:
        return "markdown"


def render_analyze(models):
    """Draw whichever of the three states applies: start, scanning or result."""
    state = st.session_state
    if state.get("model_key") not in models:
        state.model_key = next(iter(models))
    view = st.empty()
    if "pending" in state:
        run_scan(view, models)
    with view.container():
        if result := state.get("result"):
            render_result(result, models)
        else:
            render_compose(models)
