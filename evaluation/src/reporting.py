"""Build readable summaries from the published metric tables."""

import html
import re

from .error_analysis import CONFIDENCE_CUTOFF
from .experiments import COMPARISONS
from .robustness import EXPOSURES


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def md_text(value):
    escaped = html.escape(" ".join(str(value).split()), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#|!~])", r"\\\1", escaped)


def run_banner(run):
    lines = []
    if run["data_source"] == "synthetic":
        lines.append("> **Synthetic demo.** The input pages, models, and validation trials are fixtures.")
    if run["has_leakage"]:
        lines.append("> **Leakage diagnostic.** Overlapping splits can inflate apparent performance.")
    return lines


def write_error_report(path, run, results, tables):
    repeated = tables["repeated_errors"]
    summary = tables["error_summary"]
    lines = ["# Held-out error analysis", "", *run_banner(run), "",
             f"{repeated['entry_id'].nunique()} test examples were misclassified by at least two of "
             f"the {len(results)} evaluated models.", ""]
    for result in results:
        name = result["model_name"]
        lines += [
            f"## {md_text(name)}", "",
            f"False positives affected {result['false_positives']} of {result['negatives']} benign examples "
            f"({percent(result['false_positive_rate'])}). False negatives affected {result['false_negatives']} "
            f"of {result['positives']} malicious examples ({percent(result['false_negative_rate'])}).", "",
        ]
        groups = summary[summary["model_name"].eq(name)]
        domains = groups[groups["scope"].eq("domain") & groups["error_count"].gt(0)].sort_values(
            ["error_rate", "error_count", "group"], ascending=[False, False, True]
        ).head(5)
        attacks = groups[groups["scope"].eq("attack_type") & groups["false_negatives"].gt(0)].sort_values(
            ["false_negatives", "false_negative_rate", "group"], ascending=[False, False, True]
        ).head(5)
        if domains.empty:
            lines += ["No domain had a misclassified example.", ""]
        else:
            lines += ["| Domains with the highest error rates | Errors / examples | Error rate |",
                      "| --- | ---: | ---: |"]
            for row in domains.itertuples():
                lines.append(f"| {md_text(row.group)} | {row.error_count} / {row.n_samples} | {percent(row.error_rate)} |")
            lines.append("")
        if attacks.empty:
            lines += ["No malicious attack category had a missed example.", ""]
        else:
            lines += ["| Attack categories with the most misses | Misses / malicious examples | Miss rate |",
                      "| --- | ---: | ---: |"]
            for row in attacks.itertuples():
                lines.append(f"| {md_text(row.group)} | {row.false_negatives} / {row.positives} | "
                             f"{percent(row.false_negative_rate)} |")
            lines.append("")
        if result["score_method"] == "predict_proba" and result["score_availability"]["missing_scores"] < result["n_samples"]:
            high_confidence = int(tables["high_confidence_errors"]["model_name"].eq(name).sum())
            lines += [
                f"{high_confidence} errors met the probability cutoff of at least {CONFIDENCE_CUTOFF:.0%} "
                "for the class predicted by the model.", "",
            ]
        else:
            lines += ["High-confidence error counts require available class probabilities.", ""]
    lines += ["The CSV files show the denominators for all groups. Small groups can produce extreme rates.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(path, run, results, data, generalization, experiment, charts):
    lines = ["# Evaluation summary", "", *run_banner(run), "",
             f"Run `{run['run_id']}` evaluated {len(results)} models on the same "
             f"{run['test_samples']} test examples.", "",
             "| Split | Examples | Benign | Malicious | Unpaired |", "| --- | ---: | ---: | ---: | ---: |"]
    for split, stats in data.splits.items():
        lines.append(f"| {split} | {stats['n_samples']} | {stats['class_counts']['0']} | "
                     f"{stats['class_counts']['1']} | {stats['unpaired_rows']} |")
    lines += ["", "## Split integrity", ""]
    if not any(check["has_overlap"] for check in data.leakage_checks):
        lines.append("The original split audit found zero shared entry IDs, pair IDs, or exact text values.")
    findings = [(None, check) for check in data.leakage_checks]
    findings.extend((item["model_name"], check)
                    for item in data.augmentation_checks for check in item["checks"])
    for model, check in findings:
        matches = ", ".join(f"{count} {name}" for name, count in check["unique_overlaps"].items() if count)
        if matches:
            scope = f" for {md_text(model)}" if model is not None else ""
            lines.append(f"- {' and '.join(check['splits'])}{scope} overlap in {matches}.")
    if data.warnings:
        lines.extend(["", *[f"- {md_text(warning)}" for warning in data.warnings]])
    lines += ["", "## Test performance", "",
              "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | FPR | FNR | Inference (s) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in results:
        values = [percent(row[key]) for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                                               "average_precision", "false_positive_rate", "false_negative_rate")]
        lines.append(f"| {md_text(row['model_name'])} | " + " | ".join(values)
                     + f" | {row['inference_time_seconds']:.4f} |")
    lines += ["", "A dash indicates an undefined or unavailable value.", ""]
    for row in results:
        if not row["score_availability"]["available"]:
            reasons = " ".join(row["score_availability"]["reasons"])
            lines.append(f"- {md_text(row['model_name'])} ranking metrics are unavailable. {reasons}")

    lines += ["", "## Domains and attack categories", "",
              "Training exposure is model-specific. Validation exposure is recorded separately.", ""]
    for name, model in generalization.items():
        lines += [f"### {md_text(name)}", ""]
        for kind, analysis in model.items():
            lines += [f"#### {kind.replace('_', ' ').capitalize()}", "",
                      "| Training exposure | Groups | Groups also in validation | Benign | Malicious | Recall | FNR |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for exposure in EXPOSURES:
                row = analysis["cohorts"][exposure]
                lines.append(f"| {exposure} | {row['n_groups']} | {row['n_groups_seen_in_validation']} | "
                             f"{row['negatives']} | {row['positives']} | {percent(row['recall'])} | "
                             f"{percent(row['false_negative_rate'])} |")
            both = analysis["unseen_in_training_and_validation"]
            lines += ["", f"{both['n_samples']} test examples were in groups confirmed absent from both training and validation."]
            if analysis["coverage_reason"]:
                lines.append(analysis["coverage_reason"])
            if analysis["unseen_unavailable_reason"]:
                lines.append(f"Training-unseen evaluation unavailable. {analysis['unseen_unavailable_reason']}")
            elif both["unavailable_reason"]:
                lines.append(both["unavailable_reason"])
            delta = analysis["unseen_minus_seen"]["recall"]
            if delta is not None:
                lines.append(f"Training-unseen recall minus training-seen recall was {delta * 100:+.1f} percentage points.")
            lines.append("")
    lines += ["## Validation experiments", ""]
    if experiment["reason"]:
        lines += [md_text(experiment["reason"]), ""]
    else:
        lines += [f"Analyzed {experiment['validation_rows']} validation rows and excluded "
                  f"{experiment['ignored_non_validation_rows']} rows from other splits.", "",
                  "| Model family | Validation protocol | Trials | Observed F1 range |",
                  "| --- | --- | ---: | ---: |"]
        for row in experiment["validation_f1_ranges"]:
            lines.append(f"| {md_text(row['model_family'])} | {md_text(row['comparison_group']) or 'Unspecified'} | "
                         f"{row['n_trials']} | {percent(row['min_f1'])}–{percent(row['max_f1'])} |")
        lines.append("")
        for key, details in experiment["matched_comparisons"].items():
            title = COMPARISONS[key][3]
            line = (f"- {title} had {details['matched_configurations']} matched configuration pairs "
                    f"and {details['unmatched_configurations']} unmatched configurations.")
            varying = details["varying_fields_among_unmatched_configurations"]
            if varying:
                line += " Unmatched settings varied in " + ", ".join(f"`{field}`" for field in varying) + "."
            lines.append(line)
        if experiment["warnings"]:
            lines += ["", *experiment["warnings"]]
    lines += ["", "## Chart availability", ""]
    notes = [(name, row["reason"]) for name, row in charts.items() if row["reason"]]
    if notes:
        lines.extend(f"- `{name}` — {md_text(reason)}" for name, reason in notes)
    else:
        lines.append("All requested charts were generated.")
    lines += ["", "See [held-out error analysis](error_analysis.md) for per-model mistakes and group counts.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
