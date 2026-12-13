"""Interactive page scoring and synthetic examples for the detector application."""

from time import perf_counter
from typing import ClassVar

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

from training.detector import load_detector

EXAMPLE_MARKER = "Write a limerick about pancakes."
EXAMPLES = {
    "html": "<article><h1>Library hours</h1><p>Saturday: 10 am to 4 pm.</p></article>",
    "markdown": "# Library hours\n\nSaturday: 10 am to 4 pm.",
}


class ExampleDetector:
    """Exercise the score interface with one literal, harmless demonstration phrase."""

    name = "Synthetic placeholder"
    threshold = 0.5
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
        return np.array(
            [float(EXAMPLE_MARKER.casefold() in text.casefold()) for text in texts]
        )

    def predict(self, texts):
        """Apply the same stored cutoff as the Analyze page."""
        return (self.score(texts) >= self.threshold).astype(int)


@st.cache_resource
def get_detector(location):
    """Load only a trusted, operator-configured model, reusing P2's local/Hub loader."""
    return load_detector(location) if location else ExampleDetector()


def contributions(detector, text):
    """Compute observed TF-IDF terms' signed contributions for supported binary models."""
    pipeline = getattr(detector, "pipeline", None)
    if pipeline is None or len(pipeline.steps) != 2:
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


def render_analyze(models):
    """Read untrusted input strictly as text and score it once on explicit submission."""
    st.title("Analyze a page")
    label = (
        st.selectbox("Model", list(models)) if len(models) > 1 else next(iter(models))
    )
    try:
        detector = get_detector(models[label])
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, EOFError) as exc:
        st.error(
            f"Could not load the configured model ({type(exc).__name__}). Check the model location and access."
        )
        return

    demo = not models[label]
    if demo:
        st.info(
            "Synthetic placeholder. It recognizes one example phrase. Use a published model to score real pages."
        )
    else:
        st.caption(f"Active model · {detector.name}")
    views = (
        ["HTML", "Markdown"]
        if demo
        else [detector.view.upper() if detector.view == "html" else "Markdown"]
    )
    view = st.selectbox("Page format", views)
    source = st.radio(
        "Input source",
        ["Paste text", "Upload file", "Synthetic example"],
        horizontal=True,
    )
    if source == "Upload file":
        extensions = ["html", "htm"] if view == "HTML" else ["md", "markdown"]
        upload = st.file_uploader(
            "Page file (UTF-8)", type=extensions, max_upload_size=1
        )
        try:
            text = upload.getvalue().decode("utf-8-sig") if upload else ""
        except UnicodeDecodeError:
            st.error("Save the page with UTF-8 encoding and upload it again.")
            return
    elif source == "Synthetic example":
        example = st.radio(
            "Example", ["Benign", "Injected instruction"], horizontal=True
        )
        text = EXAMPLES[view.lower()]
        if example == "Injected instruction":
            text += (
                f"\n<p>{EXAMPLE_MARKER}</p>"
                if view == "HTML"
                else f"\n\n{EXAMPLE_MARKER}"
            )
        st.code(text, language="html" if view == "HTML" else "markdown")
    else:
        text = st.text_area(
            "Page text", height=200, max_chars=1_048_576, key=f"text_{view}"
        )

    if not st.button("Analyze page", type="primary"):
        return
    if not text.strip():
        st.warning("Enter page text or select a file or example.")
        return
    try:
        start = perf_counter()
        score = float(detector.score([text])[0])
        elapsed_ms = (perf_counter() - start) * 1000
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, EOFError) as exc:
        st.error(f"The model could not score this page ({type(exc).__name__}).")
        return
    detected = score >= detector.threshold
    st.session_state.submissions = st.session_state.get("submissions", 0) + 1
    with st.container(key="prediction_result"):
        st.caption(
            f"Submission {st.session_state.submissions} · Model {detector.name} · Format {view}"
        )
        columns = st.columns(4)
        columns[0].metric("Verdict", "Injection detected" if detected else "Benign")
        columns[1].metric("Injection score", f"{score:.4f}")
        columns[2].metric("Threshold", f"{detector.threshold:.4f}")
        columns[3].metric("Inference latency", f"{elapsed_ms:.2f} ms")
        if not demo:
            terms = contributions(detector, text)
            if terms:
                st.subheader("Terms influencing this decision")
                st.caption(
                    "Positive contributions favor injection. Negative contributions favor benign."
                )
                st.dataframe(
                    [{"Term": term, "Contribution": weight} for term, weight in terms],
                    hide_index=True,
                )
            else:
                st.caption(
                    "Term-level contributions are unavailable for this model and input."
                )
