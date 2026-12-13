"""Exercise the local P2-09 generator with synthetic aggregate experiment logs."""

import csv
import json
from decimal import Decimal
from pathlib import Path

from training.factsheet import main
from training.logs import EXPERIMENT_COLUMNS


def write_experiments(path: Path, rows: list[dict], columns=EXPERIMENT_COLUMNS) -> None:
    """Write synthetic aggregate rows in the experiment schema or a partial schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def experiment(run_id: str, **overrides) -> dict:
    """Build a small validation run without page IDs, text or model artifacts."""
    row = {"run_id": run_id, "family": "sklearn", "model": "logreg", "features": "word",
           "view": "markdown", "augmentation": "none", "n_train": 80, "n_val": 20,
           "val_recall_at_1fpr": "0.3", "val_pr_auc": "0.6", "p95_ms": "5", "threshold": "0.91",
           "git_sha": "f" * 40}
    row.update(overrides)
    if "params_json" in row:
        row["params_json"] = json.dumps(row["params_json"])
    return row


def generate(experiments: Path, output: Path, *extra: str) -> None:
    """Invoke the same CLI entry point used from the repository root."""
    main(["--experiments", str(experiments), "--out", str(output), *extra])


def table(output: Path, name: str) -> list[dict]:
    """Read generated CSV rows without coercing empty cells to zeros."""
    with (output / "tables" / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_rank_and_regeneration(tmp_path):
    """Rank each data cohort independently and produce identical bytes on rerun."""
    experiments = tmp_path / "experiments.csv"
    output = tmp_path / "writeup"
    rows = [
        experiment("dev0-logreg-word-markdown-none"),
        experiment("dev0-logreg-char-markdown-none", features="char", p95_ms="6"),
        experiment("dev0-logreg-word-html-none", view="html", val_pr_auc="0.7"),
        experiment("v1-logreg-word-markdown-none", val_recall_at_1fpr="0.1"),
        experiment("sample-logreg-word-markdown-none", val_recall_at_1fpr="0.9"),
        experiment("v1-nb-word-markdown-none", model="nb", val_recall_at_1fpr=""),
    ]
    write_experiments(experiments, rows)
    generate(experiments, output)
    first = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    write_experiments(experiments, rows[::-1])
    generate(experiments, output)
    second = {path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    assert len(first) == 8
    assert first == second
    comparison = table(output, "comparison")
    assert [row["run_id"] for row in comparison if row["winner"]] == [
        "dev0-logreg-word-html-none", "sample-logreg-word-markdown-none", "v1-logreg-word-markdown-none",
    ]
    assert [row["run_id"] for row in comparison if row["data_tag"] == "dev0"][1:] == [
        "dev0-logreg-word-markdown-none", "dev0-logreg-char-markdown-none",
    ]
    assert all(row["generator_git_sha"] for row in comparison)
    assert "Validation recall missing" in (output / "tables/comparison.md").read_text()


def test_missing_experiment_columns_and_rows(tmp_path):
    """Generate explicit and unscored empty states for both sparse and header-only logs."""
    experiments = tmp_path / "experiments.csv"
    output = tmp_path / "writeup"
    columns = ("run_id", "model", "view", "features")
    write_experiments(experiments, [experiment("dev0-logreg-word-markdown-none")], columns)
    generate(experiments, output)
    comparison = table(output, "comparison")
    assert comparison[0]["threshold"] == comparison[0]["winner"] == ""
    assert comparison[1]["status"] == "No classical comparison runs logged"
    ablations = table(output, "ablations")
    for label in ("Training set", "Head", "Pooling", "Learning curve", "Outside baseline"):
        empty = [row for row in ablations if row["ablation"] == label]
        assert empty and all(row["status"] and not row["delta_recall"] for row in empty)
    assert table(output, "tuning")[0]["status"] == "No tuning trials or validation refits logged"
    write_experiments(experiments, [], columns)
    generate(experiments, output)
    assert all(not row["run_id"] for row in table(output, "comparison"))


def test_matched_ablation_deltas(tmp_path):
    """Match head, feature, view, augmentation and baseline contrasts on the right cohort."""
    experiments = tmp_path / "experiments.csv"
    output = tmp_path / "writeup"
    runs = [
        experiment("dev0-logreg-word-markdown-none", val_recall_at_1fpr="0.3"),
        experiment("dev0-logreg-char-markdown-none", features="char", val_recall_at_1fpr="0.5"),
        experiment("dev0-logreg-word-html-none", view="html", val_recall_at_1fpr="0.2"),
        experiment("dev0-logreg-word-markdown-augmented", augmentation="augmented",
                   n_train=160, val_recall_at_1fpr="0.6"),
        experiment("v1-logreg-word-markdown-none", val_recall_at_1fpr="0.8"),
        experiment("dev0-keyword-rules-markdown-none", model="keyword", features="rules"),
        experiment("dev0-laya-markdown", model="sentinel-laya-multilingual", family="laya",
                   val_recall_at_1fpr="0.1"),
        experiment("dev0-vp5-laya-html", model="sentinel-laya-multilingual", family="external",
                   view="html", n_val=10),
        experiment("v1-zero-shot-qwen-markdown", model="zero_shot_qwen", family="external",
                   val_recall_at_1fpr="0.2"),
    ]
    for pooling, head, percent, recall, name in [
        ("last", "mlp", 100, "0.8", "main"),
        ("last", "linear", 100, "0.6", "head"),
        ("mean", "mlp", 100, "0.7", "pooling"),
        ("last", "mlp", 25, "0.4", "learning_curve"),
        ("last", "mlp", 50, "0.65", "learning_curve"),
    ]:
        runs.append(experiment(f"qwen_head-dev0-clip4096-markdown-{pooling}-{head}-p{percent}",
                               family="qwen_head", model=head, n_train=80 * percent // 100,
                               val_recall_at_1fpr=recall, params_json={"ablation": name}))
    write_experiments(experiments, runs)
    generate(experiments, output)
    rows = table(output, "ablations")

    def lookup(ablation: str, variant: str) -> dict:
        """Find one contrast for a particular variant ID."""
        return next(row for row in rows if row["ablation"] == ablation and row["run_id"].endswith(variant))

    assert Decimal(lookup("View", "word-html-none")["delta_recall"]) == Decimal("-0.1")
    assert Decimal(lookup("Features", "char-markdown-none")["delta_recall"]) == Decimal("0.2")
    assert Decimal(lookup("Training set", "markdown-augmented")["delta_recall"]) == Decimal("0.3")
    assert lookup("Head", "linear-p100")["scope"] == "DEV"
    assert Decimal(lookup("Head", "linear-p100")["delta_recall"]) == Decimal("-0.2")
    assert Decimal(lookup("Pooling", "mean-mlp-p100")["delta_recall"]) == Decimal("-0.1")
    for percent, difference in [(25, "-0.4"), (50, "-0.15"), (100, "0")]:
        row = lookup("Learning curve", f"last-mlp-p{percent}")
        assert row["reference_run_id"].endswith("last-mlp-p100")
        assert Decimal(row["delta_recall"]) == Decimal(difference)
    assert lookup("Outside baseline", "dev0-laya-markdown")["reference_run_id"].endswith("markdown-augmented")
    partial = lookup("Outside baseline", "dev0-vp5-laya-html")
    assert partial["delta_recall"] == "" and "same validation cohort" in partial["status"]
    assert Decimal(lookup("Outside baseline", "v1-zero-shot-qwen-markdown")["delta_recall"]) == Decimal("-0.6")


def test_tuning_reads_paired_refits_and_sidecar_ranges(tmp_path):
    """Resolve CV ranges from actual trials and honor the refit's recorded source trial."""
    experiments = tmp_path / "experiments.csv"
    sidecar = tmp_path / "tuning/dev0-tune/trials.csv"
    output = tmp_path / "writeup"
    untuned_id = "dev0-logreg-word-markdown-none"
    refit_id = "dev0-tuned-logreg-word-markdown-none"
    cv_a, cv_b = ("dev0-tune-logreg-word-markdown-none-C1", "dev0-tune-logreg-word-markdown-none-C10")
    common = {"min_df": 2, "max_features": 1000}
    base_params = {"model_params": {"C": 1}, "feature_params": {"vectorizer": "tfidf", **common}}
    write_experiments(experiments, [experiment(untuned_id, params_json=base_params)])
    write_experiments(sidecar, [
        experiment(cv_a, val_recall_at_1fpr="", threshold="", cv_pr_auc="0.73",
                   params_json={"stage": "cv", "data_tag": "dev0", "folds": 5,
                                "trial": {"param": "C", "value": 1, **common}}),
        experiment(cv_b, val_recall_at_1fpr="", threshold="", cv_pr_auc="0.8",
                   params_json={"stage": "cv", "data_tag": "dev0", "folds": 5,
                                "trial": {"param": "C", "value": 10, **common}}),
        experiment(refit_id, val_recall_at_1fpr="0.6", cv_pr_auc="0.8",
                   params_json={"stage": "refit", "source_trial": cv_b, "data_tag": "dev0",
                                "model_params": {"C": 10}, "feature_params": common}),
    ])
    generate(experiments, output)
    row = table(output, "tuning")[0]
    assert row["untuned_run_id"] == untuned_id and row["tuned_run_id"] == refit_id
    assert row["best_trial_id"] == cv_b and row["untuned_trial_id"] == cv_a
    assert row["tuned_cv_pr_auc"] == "0.8" and row["untuned_cv_pr_auc"] == "0.73"
    assert Decimal(row["delta_recall"]) == Decimal("0.3")
    assert row["best_parameters"] == "C=10, max_features=1000, min_df=2"
    assert row["tried_ranges"] == "C=[1, 10], max_features=[1000], min_df=[2]"
    assert row["trial_log"].endswith("tuning/dev0-tune/trials.csv")


def test_fact_sources_manifest_and_privacy(tmp_path):
    """Give every fact complete provenance and ignore unrelated fields and test metadata."""
    experiments = tmp_path / "experiments.csv"
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "writeup"
    sentinel = "PRIVATE_VALUE_DO_NOT_COPY"
    write_experiments(experiments, [experiment(
        "dev0-logreg-word-markdown-none", params_json={"seed": 42, "title": sentinel, "vocab": [sentinel]},
    )])
    manifest.write_text(json.dumps({"git_sha": "1" * 40, "files": {
        "val.parquet": {"rows": 20, "pairs": 10, "labels": {"0": 10, "1": 10}},
        "test.parquet": {"rows": 123456},
    }}), encoding="utf-8")
    generate(experiments, output, "--manifest", str(manifest))
    facts = (output / "facts.md").read_text(encoding="utf-8")
    assert sentinel not in facts and "123456" not in facts
    assert "DEV | Threshold · dev0-logreg-word-markdown-none | 0.91" in facts
    assert "MANIFEST | val label 0 | 10" in facts
    assert "Qwen max_tokens | 4096" in facts and "SVM calibration method | sigmoid" in facts
    for line in facts.splitlines():
        if line.startswith("|") and not line.startswith(("| Scope ", "| --- ")):
            cells = [part.strip() for part in line.strip("|").split("|")]
            assert len(cells) == 6
            assert all(cell and cell != "—" for cell in cells)
            assert "#" in cells[3] or ".py:" in cells[3]
    outline = (output / "outline.md").read_text(encoding="utf-8")
    assert all(line.startswith(("#", "- Evidence available", "- Open questions"))
               for line in outline.splitlines() if line)
