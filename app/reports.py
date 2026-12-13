"""Render the team's approved aggregate charts, metrics and rerun information."""

import json
import os
from pathlib import Path, PurePosixPath

import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "https://github.com/lpanfilova/prompt-injection-detection"


def setting(key, default=""):
    """Read operator settings from the environment or top-level Streamlit secrets."""
    if key in os.environ:
        return os.environ[key]
    try:
        return str(st.secrets.get(key, default))
    except FileNotFoundError:
        return default


@st.cache_data(ttl=300)
def hub_artifacts(repo, subfolder, revision):
    """Cache a single Hub snapshot with display artifacts only, excluding per-page exports."""
    directory = snapshot_download(
        repo_id=repo,
        revision=revision or None,
        allow_patterns=[
            f"{subfolder}/run_metadata.json",
            f"{subfolder}/metrics/model_comparison.csv",
            f"{subfolder}/charts/chart_status.json",
            f"{subfolder}/charts/*.png",
        ],
    )
    return Path(directory) / subfolder


def run_folder():
    """Locate a configured result or the most recent available team split by priority."""
    if directory := setting("EVAL_RESULTS_DIR"):
        return Path(directory)
    if subfolder := setting("HF_RESULTS_PATH"):
        repo = setting("HF_MODEL_REPO")
        if not repo:
            raise ValueError("Configure HF_MODEL_REPO for remote results.")
        return hub_artifacts(repo, subfolder.strip("/"), setting("HF_RESULTS_REVISION"))
    for folder in (
        "evaluation/output/test",
        "evaluation/output/val",
        "evaluation/results",
    ):
        if (ROOT / folder / "run_metadata.json").is_file():
            return ROOT / folder
    return None


def results_links():
    """Link to the training record and dashboards when configured by the deployer."""
    run_url = setting("ACTIONS_RUN_URL")
    st.link_button(
        "Cloud run" if run_url else "Cloud workflow runs",
        run_url or f"{PROJECT}/actions",
    )
    repo = setting("HF_MODEL_REPO")
    tb_url = setting(
        "TENSORBOARD_URL", f"https://huggingface.co/{repo}/tensorboard" if repo else ""
    )
    if tb_url:
        st.link_button("TensorBoard", tb_url)


def performance():
    """Check P3's run marker before displaying published metrics and listed charts."""
    st.title("Model performance")
    results_links()
    try:
        folder = run_folder()
        if folder is None:
            st.subheader("Public BrowseSafe-Bench HTML pilot")
            st.caption(
                "Recorded pilot metrics. The final BrowseSafe++ evaluation is pending."
            )
            st.dataframe(
                pd.read_csv(ROOT / "training/results/pilot/metrics.csv"),
                hide_index=True,
            )
            return
        metadata = json.loads((folder / "run_metadata.json").read_text())
        split = metadata["evaluation_split"]
        if metadata.get("has_leakage") is True:
            st.warning("The evaluator detected data overlap. This diagnostic run cannot be used for performance reporting.")
            return
        if split == "test" and not (
            metadata.get("is_final_test") is True
            and metadata.get("data_source") == "real"
            and metadata.get("has_leakage") is False
        ):
            st.warning("The configured test run lacks the final evaluation checks.")
            return
        st.subheader(f"{'Final test' if split == 'test' else split.title()} results")
        st.caption(
            f"Data source · {metadata['data_source']}   |   Run · {metadata['run_id']}"
        )
        st.dataframe(
            pd.read_csv(folder / "metrics/model_comparison.csv"), hide_index=True
        )
        status_file = folder / "charts/chart_status.json"
        if status_file.is_file():
            for info in json.loads(status_file.read_text())["charts"].values():
                path = PurePosixPath(info.get("path") or "")
                if (
                    info.get("status") == "written"
                    and path.parts[:1] == ("charts",)
                    and ".." not in path.parts
                    and path.suffix == ".png"
                ):
                    chart = folder / path
                    if chart.is_file():
                        st.image(
                            str(chart),
                            caption=chart.stem.replace("_", " ").capitalize(),
                        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        st.warning(
            f"Evaluation results could not be loaded ({type(exc).__name__}). Check the configured result location."
        )


@st.cache_data(ttl=300)
def experiment_table(repo, revision, filename):
    """Fetch the full comparison from the team model repository at a single revision."""
    file = hf_hub_download(repo, filename, revision=revision or None)
    return pd.read_csv(file)


def experiments():
    """Filter completed validation experiments using the contract's categorical columns."""
    st.title("Experiments")
    local_csv = setting("EXPERIMENTS_CSV")
    checkout_csv = ROOT / "training/results/experiments.csv"
    if local_csv:
        if not Path(local_csv).is_file():
            st.warning("The configured experiment table is missing.")
            return
        table = pd.read_csv(local_csv)
    elif repo := setting("HF_MODEL_REPO"):
        try:
            report = PurePosixPath(setting("HF_RESULTS_PATH") or "results/val")
            table = experiment_table(repo, setting("HF_RESULTS_REVISION"), str(report.parent / "experiments.csv"))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            st.info(
                f"The published experiment table is unavailable ({type(exc).__name__})."
            )
            if not checkout_csv.is_file():
                return
            st.caption("Showing the experiment table from the app checkout.")
            table = pd.read_csv(checkout_csv)
    elif checkout_csv.is_file():
        table = pd.read_csv(checkout_csv)
    else:
        st.info("Waiting for Person 2’s validation experiments.")
        return
    for column in ("model", "view", "features", "augmentation"):
        if column in table:
            options = sorted(table[column].dropna().unique(), key=str)
            selected = st.multiselect(column.capitalize(), options)
            if selected:
                table = table[table[column].isin(selected)]
    st.dataframe(table, hide_index=True)


def design():
    """Display the model team's design notes and values from the actual pilot card."""
    st.title("Design decisions")
    notes = Path(setting("DESIGN_NOTES", str(ROOT / "app/design-decisions.md")))
    if notes.is_file():
        st.markdown(notes.read_text())
    else:
        st.info("The final design notes will appear after the model handoff.")
    st.subheader("Pilot model configuration")
    card = json.loads((ROOT / "training/results/v0/model_card.json").read_text())
    st.caption(
        f"{card['name']} · {card['view'].upper()} input · Threshold policy: {card['threshold_policy']}"
    )
    st.json(card["params"])


def data():
    """Show P1's inspection counts and any supplied aggregate EDA charts."""
    st.title("Data")
    st.subheader("BrowseSafe++")
    snapshot = json.loads((ROOT / "data/inspection.json").read_text())
    pages, pairs = st.columns(2)
    pages.metric("Pages inspected", f"{snapshot['pages']:,}")
    pairs.metric("Benign / injected pairs", f"{snapshot['pairs']:,}")
    st.caption(
        "Inspection totals cover the source dataset, before grouped splitting or sampling."
    )
    for image in sorted(Path(setting("EDA_DIR", str(ROOT / "data/eda"))).glob("*.png")):
        st.image(str(image), caption=image.stem.replace("_", " ").capitalize())
    st.link_button(
        "Dataset inspection", f"{PROJECT}/blob/main/data/DATASET_INSPECTION.md"
    )


def about():
    """Expose inference and retraining entry points plus the team-authored CRISP-DM overview."""
    st.title("About and how to rerun")
    st.subheader("Run the app")
    st.code(
        "uv venv --python 3.12\nuv pip install -r app/requirements.txt\n.venv/bin/streamlit run app/app.py",
        language="bash",
    )
    st.subheader("Retrain and evaluate")
    st.write(
        "Open the pipeline in GitHub Actions and select Run workflow. The workflow publishes models, validation metrics and a run summary."
    )
    results_links()
    overview = ROOT / "docs/crisp-dm/README.md"
    if overview.is_file():
        st.link_button(
            "Six CRISP-DM phases", f"{PROJECT}/blob/main/docs/crisp-dm/README.md"
        )
    st.link_button("Project team and report", PROJECT)
    st.link_button(
        "Pipeline commands and shared interfaces",
        f"{PROJECT}/blob/main/PLAN.md#66-commands-what-the-pipeline-runs",
    )
