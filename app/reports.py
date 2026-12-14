"""Render the team's approved aggregate charts, metrics and rerun information."""

import json
import os
from html import escape
from pathlib import Path, PurePosixPath

import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download, snapshot_download

from app.theme import header

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "https://github.com/sjsu-prompt-injection-detection/prompt-injection-detection"

PUBLISHED = (  # run id in the experiment log, display name, what it is
    ("processed-tuned-logreg-char-markdown-none", "v1", "whole-page classifier"),
    ("processed-line-logreg-r4-b3000-302ad3a", "final", "line classifier"),
    ("line-qwen-v2-d5c37de", "final-qwen", "Qwen cascade"),
)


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


def validation_bars():
    """Compare the published models on validation, read from the experiment log."""
    log = ROOT / "training/results/experiments.csv"
    if not log.is_file():
        return False
    table = pd.read_csv(log).set_index("run_id")
    models = [(label, note, table.loc[run]) for run, label, note in PUBLISHED if run in table.index]
    if not models:
        return False
    best = max(float(row["val_recall_at_1fpr"]) for _, _, row in models)
    bars = []
    for label, note, row in models:
        recall = float(row["val_recall_at_1fpr"])
        speed = f"{float(row['p50_ms']):.0f} ms per page"
        bars.append(
            f'<div class="bar{" best" if recall == best else ""}"><div>{escape(label)}'
            f"<small>{escape(note)} · {speed}</small></div>"
            f'<div class="track"><i style="width:{100 * recall:.1f}%"></i></div>'
            f'<div class="v">{recall:.1%}</div></div>'
        )
    st.subheader("Injected pages caught at a 1% false-alarm rate")
    st.html(f'<div class="bars">{"".join(bars)}</div>')
    st.caption(
        f"Validation split, {int(models[-1][2]['n_val']):,} pages, with each threshold set on "
        "that split. Times are medians on the training laptop. The held-out test run is still pending."
    )
    return True


def performance():
    """Check P3's run marker before displaying published metrics and listed charts."""
    header("Performance", "How often each model catches an injected page without raising false alarms.")
    try:
        folder = run_folder()
        if folder is None:
            validation_bars()
            with st.expander("Earlier pilot on a different dataset (BrowseSafe-Bench, HTML)"):
                st.dataframe(
                    pd.read_csv(ROOT / "training/results/pilot/metrics.csv"),
                    hide_index=True,
                )
            with st.container(horizontal=True):
                results_links()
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
        if split == "val":
            validation_bars()
        st.subheader("Final test results" if split == "test" else "Cloud validation results")
        results_links()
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
    header("Experiments", "Every training run we logged, best first. Filter to compare choices.")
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
            if checkout_csv.is_file():
                table = pd.concat([pd.read_csv(checkout_csv), table], ignore_index=True)
                table = table.drop_duplicates("run_id", keep="last")
                st.caption("Includes the project log and the selected cloud run.")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            if not checkout_csv.is_file():
                st.info("The experiment table is not published yet.")
                return
            st.caption("Showing the experiment log saved with the app.")
            table = pd.read_csv(checkout_csv)
    elif checkout_csv.is_file():
        table = pd.read_csv(checkout_csv)
    else:
        st.info("No validation experiments have been logged yet.")
        return
    with st.container(horizontal=True):
        for column in ("model", "view", "features", "augmentation"):
            if column in table:
                options = sorted(table[column].dropna().unique(), key=str)
                selected = st.multiselect(column.capitalize(), options, width=190)
                if selected:
                    table = table[table[column].isin(selected)]
    with st.container(horizontal=True):
        early = st.toggle("Include early runs on the small development set")
        everything = st.toggle("Show every column")
    if "run_id" in table and not early:
        table = table[~table["run_id"].astype(str).str.startswith("dev0")]
    if "val_recall_at_1fpr" in table:
        table = table.sort_values("val_recall_at_1fpr", ascending=False)
    short = ["model", "view", "features", "augmentation", "val_recall_at_1fpr", "val_pr_auc", "p50_ms"]
    st.caption(f"{len(table):,} runs")
    st.dataframe(
        table,
        hide_index=True,
        column_order=None if everything else [c for c in short if c in table],
        column_config={
            "val_recall_at_1fpr": st.column_config.ProgressColumn(
                "Caught at 1% false alarms", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "val_pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "p50_ms": st.column_config.NumberColumn("Median ms", format="%.0f"),
        },
    )


def design():
    """Show how a scan works, the team's design notes and the recorded model settings."""
    header("Design", "What happens when you press Scan, and the settings behind it.")
    st.markdown(
        "1. The page is split into lines. Very short lines are skipped.\n"
        "2. The fast model scores every line. The page takes its highest line score.\n"
        "3. The Qwen cascade re-reads the strongest lines and combines them into one score.\n"
        "4. A page is flagged when its score reaches the threshold set on validation."
    )
    notes = Path(setting("DESIGN_NOTES", str(ROOT / "app/design-decisions.md")))
    if notes.is_file():
        st.markdown(notes.read_text())
    else:
        st.markdown(
            "The public app uses the Markdown line classifier. Scoring each line lets the "
            "app highlight a short instruction even on a long page. The local Qwen model "
            "takes a second look at up to eight lines, which adds inference time. "
            "The 1% validation false-alarm limit keeps alerts infrequent, but the detector "
            "can miss short instructions. A clear result does not guarantee a safe page."
        )
        st.link_button("Training parameters and evidence", f"{PROJECT}/blob/main/training/results/writeup/facts.md")
    for folder, title in (("line_qwen_v2", "Qwen cascade settings"), ("v0", "First pilot settings")):
        card_file = ROOT / "training/results" / folder / "model_card.json"
        if not card_file.is_file():
            continue
        card = json.loads(card_file.read_text())
        with st.expander(f"{title} · {card['name']}", expanded=folder == "line_qwen_v2"):
            st.caption(f"{card['view'].upper()} input · threshold: {card['threshold_policy']}")
            st.dataframe(
                [
                    {"Setting": key, "Value": str(value)}
                    for key, value in card["params"].items()
                    if not key.endswith(("sha", "sha256"))
                ],
                hide_index=True,
            )


def data():
    """Show P1's inspection counts and any supplied aggregate EDA charts."""
    snapshot = json.loads((ROOT / "data/inspection.json").read_text())
    header(
        "Data",
        f"BrowseSafe++: {snapshot['pages']:,} pages in {snapshot['pairs']:,} pairs, "
        "each a clean page and the same page with an injection.",
    )
    images = sorted(Path(setting("EDA_DIR", str(ROOT / "data/eda"))).glob("*.png"))
    if images:
        titles = [
            image.stem.split("_", 1)[-1].replace("_", " ").capitalize().replace("Ngrams", "N-grams")
            for image in images
        ]
        for tab, image in zip(st.tabs(titles), images):
            tab.image(str(image), caption=image.stem.replace("_", " ").capitalize())
    st.caption("Counts cover the source dataset, before grouped splitting or sampling.")
    st.link_button("Read the dataset inspection", f"{PROJECT}/blob/main/data/DATASET_INSPECTION.md")


def about():
    """Expose inference and retraining entry points plus the team-authored CRISP-DM overview."""
    header("About", "A CMPE 255 team project that finds prompt injections hidden in web pages.")
    st.subheader("Run it yourself")
    st.code(
        "uv venv --python 3.12\nuv pip install -r app/requirements.txt\nexport HF_MODEL_REPO=sjsu-prompt-injection-detection/pid-detector\nexport MODEL_VERSION=final\n.venv/bin/streamlit run app/app.py",
        language="bash",
    )
    st.subheader("Retrain and evaluate")
    st.write(
        "In GitHub Actions, open Train and evaluate and choose Run workflow. Select real, line, 0 pairs (all), and leave data preparation off to reuse the verified splits. This publishes models, "
        "validation metrics and a run summary."
    )
    with st.container(horizontal=True):
        results_links()
        if (ROOT / "docs/crisp-dm/README.md").is_file():
            st.link_button("Six CRISP-DM phases", f"{PROJECT}/blob/main/docs/crisp-dm/README.md")
        st.link_button("Project and report", PROJECT)
        st.link_button("Pipeline commands", f"{PROJECT}/blob/main/PLAN.md#66-commands-what-the-pipeline-runs")
