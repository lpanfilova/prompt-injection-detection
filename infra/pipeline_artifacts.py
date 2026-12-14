"""Stage aggregate P3 validation outputs and P2/P3 TensorBoard events for publication."""

import argparse
import csv
import json
import os
import shutil
from pathlib import Path


def copy_events(source: Path, destination: Path) -> None:
    """Preserve TensorBoard run directories, omitting all non-event files."""
    events = sorted(source.rglob("events.out.tfevents.*"))
    if not events:
        raise ValueError(f"No TensorBoard event files in {source}")
    for event in events:
        target = destination / event.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(event, target)


def stage(source: Path, output: Path, mode: str) -> None:
    """Publish only completed validation runs and keep sample-level files private."""
    metadata = json.loads((source / "run_metadata.json").read_text())
    expected = "synthetic" if mode == "fixture" else "real"
    # P3's isolated demo exercises its synthetic test split; only P3 runs the
    # real test split. Production automation is validation-only.
    split = "test" if mode == "fixture" else "val"
    if (metadata["data_source"] != expected or metadata["evaluation_split"] != split
            or metadata["is_final_test"] or metadata["has_leakage"]):
        raise ValueError("Evaluator metadata disagrees with the requested validation run")
    destination = output / "results" / ("fixture" if mode == "fixture" else "val")
    destination.mkdir(parents=True)
    # Explicit scope prevents publishing private page IDs, per-row predictions,
    # error exports, fixture data, or sample-level leakage diagnostics.
    aggregates = ["metrics/model_comparison.csv", "metrics/metrics.json", "charts/chart_status.json"]
    for chart in (source / "charts").rglob("*.png"):
        aggregates.append(str(chart.relative_to(source)))
    for relative in aggregates:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    public_fields = ("schema_version", "run_id", "git_sha", "data_source", "evaluation_split",
                     "is_final_test", "has_leakage", "evaluation_timestamp_utc", "n_evaluated")
    provenance = {key: metadata[key] for key in public_fields}
    for key in ("dataset_scope", "prediction_source", "split_audit_status"):
        if key in metadata:
            provenance[key] = metadata[key]
    provenance["workflow_sha"] = os.environ["GITHUB_SHA"]
    (destination / "run_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")
    shutil.copyfile(os.environ["PIPELINE_EXPERIMENTS"], output / "results/experiments.csv")

    columns = ("model_name", "recall_at_1fpr", "false_positive_rate", "precision", "f1", "roc_auc")
    with (source / "metrics/model_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Evaluator did not report any models")
    table = [" | ".join(columns), " | ".join(["---"] * len(columns))]
    for row in rows:
        table.append(" | ".join((row[key] or "—").replace("|", "\\|") for key in columns))
    scope_note = (
        "Fixture checks use separate synthetic datasets. P2 trains its classical grid; "
        "the metrics below describe P3's independently fitted demo models.\n\n"
        if mode == "fixture" else ""
    )
    (destination / "summary.md").write_text(
        f"## {expected.capitalize()} {split} results\n\nWorkflow commit `{provenance['workflow_sha']}`\n\n"
        + scope_note + "\n".join(table) + "\n"
    )

    logs = output / "runs" / metadata["run_id"]
    training_events = Path("training/runs")
    copy_events(training_events if training_events.is_dir() else Path("runs"), logs / "training")
    copy_events(source / "tensorboard", logs / "evaluation")


def stage_models(source: Path, output: Path) -> None:
    """Preserve P2's Hub folder names and stage exactly the detector load files."""
    cards = sorted(source.rglob("model_card.json"))
    if not cards:
        raise ValueError(f"No fitted models under {source}")
    for card in cards:
        family = json.loads(card.read_text())["family"]
        filenames = {
            "sklearn": ["model.joblib"],
            "qwen-head": ["qwen.json", "head.pt"],
            "line-qwen": ["qwen.json", "line_model.joblib", "head.joblib", "stacker.joblib"],
        }[family]
        relative = card.parent.relative_to(source)
        target = output / relative
        target.mkdir(parents=True, exist_ok=False)
        for name in ["model_card.json", *filenames]:
            source_file = card.parent / name
            try:
                os.link(source_file, target / name)
            except OSError:
                shutil.copyfile(source_file, target / name)


def main() -> None:
    """Read the completed evaluator directory and stage a bounded artifact tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="P3 directory containing run_metadata.json")
    parser.add_argument("output", type=Path, help="new staging directory")
    parser.add_argument("--mode", choices=("fixture", "real"), default=os.environ.get("MODE", "fixture"))
    parser.add_argument("--add-models", action="store_true", help="stage deployment files after validation")
    args = parser.parse_args()
    if args.add_models:
        stage_models(args.source, args.output)
    else:
        stage(args.source, args.output, args.mode)


if __name__ == "__main__":
    main()
