"""Start the public prompt-injection detector with 'streamlit run app/app.py'."""

import sys
from pathlib import Path

import streamlit as st

# Streamlit launches scripts from app/. Make the repository's training package importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import theme
from app.analyze import render_analyze
from app.reports import about, data, design, experiments, performance, setting


def analyze():
    """Choose the configured deployed model or the offline synthetic placeholder."""
    repo = setting("HF_MODEL_REPO")
    version = setting("MODEL_VERSION", "v0")
    uri = setting("MODEL_URI", f"hf://{repo}/{version}" if repo else "")
    models = {version if uri else "Synthetic placeholder": uri}
    if qwen := setting("LOCAL_QWEN_MODEL"):
        models["Local Qwen"] = qwen
    render_analyze(models)


st.set_page_config(page_title="Prompt injection detector", layout="wide")
theme.inject()
st.navigation(
    [
        st.Page(analyze, title="Analyze", default=True),
        st.Page(performance, title="Performance", url_path="performance"),
        st.Page(experiments, title="Experiments", url_path="experiments"),
        st.Page(design, title="Design", url_path="design"),
        st.Page(data, title="Data", url_path="data"),
        st.Page(about, title="About", url_path="about"),
    ],
    position="top",
).run()
