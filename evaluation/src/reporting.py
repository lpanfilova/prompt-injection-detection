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
    """Describe the dataset scope and the provenance of its predictions."""
    lines = []
    if run["dataset_scope"] == "demo":
        lines.append("> **Synthetic demo.** The input pages, models, and validation trials are fixtures.")
    if run["dataset_scope"] == "fixture":
        lines.append("> **Synthetic fixture validation.** Performance describes the marked engineering fixture.")
    if run["dataset_scope"] == "sample":
        lines.append("> **Development sample.** Performance describes Person 1's limited sample release.")
    if run["dataset_scope"] == "full":
        lines.append("> **Full release.** Evaluation used Person 1's full release splits.")
    if run["evaluation_split"] == "pilot":
        config = run["pilot_config"]
        lines.append(f"> **Recorded pilot.** {md_text(config['dataset'])} {config['view']} predictions "
                     f"from the source split {md_text(config['source_splits'][1])}.")
    if run["evaluation_split"] == "val" and run["prediction_source"] == "recorded":
        config = run["pilot_config"]
        label = "Recorded placeholder validation" if run["dataset_scope"] == "placeholder-validation" else "Recorded validation"
        lines.append(f"> **{label}.** {md_text(config['dataset'])} {config['view']} predictions.")
    elif run["evaluation_split"] == "val":
        lines.append("> **Validation.** This run scored the validation split.")
    if run["has_leakage"]:
        lines.append("> **Leakage diagnostic.** Overlapping splits can inflate apparent performance.")
    return lines


def write_error_report(path, run, results, tables):
    """Summarize the mistakes and cohort rates from the private error tables."""
    repeated = tables["repeated_errors"]
    summary = tables["error_summary"]
    title = "# Validation error analysis" if run["evaluation_split"] == "val" else "# Held-out error analysis"
    lines = [title, "", *run_banner(run), "",
             f"{repeated['entry_id'].nunique()} evaluated examples were misclassified by at least two of "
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
        if not groups["scope"].eq("domain").any():
            lines += ["Domain metadata is unavailable for this analysis.", ""]
        elif domains.empty:
            lines += ["No domain had a misclassified example.", ""]
        else:
            lines += ["| Domains with the highest error rates | Errors / examples | Error rate |",
                      "| --- | ---: | ---: |"]
            for row in domains.itertuples():
                lines.append(f"| {md_text(row.group)} | {row.error_count} / {row.n_samples} | {percent(row.error_rate)} |")
            lines.append("")
        if result["positives"] and not groups["scope"].eq("attack_type").any():
            lines += ["Attack category metadata is unavailable for this analysis.", ""]
        elif attacks.empty:
            lines += ["No malicious attack category had a missed example.", ""]
        else:
            lines += ["| Attack categories with the most misses | Misses / malicious examples | Miss rate |",
                      "| --- | ---: | ---: |"]
            for row in attacks.itertuples():
                lines.append(f"| {md_text(row.group)} | {row.false_negatives} / {row.positives} | "
                             f"{percent(row.false_negative_rate)} |")
            lines.append("")
        if result["score_type"] == "probability" and result["score_availability"]["missing_scores"] < result["n_samples"]:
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
    """Summarize provenance, frozen metrics, cohorts, and chart availability."""
    lines = ["# Evaluation summary", "", *run_banner(run), "",
             f"Run `{run['run_id']}` evaluated {len(results)} models on the same "
             f"{run['n_evaluated']} examples.", "",
             "| Split | Examples | Benign | Malicious | Unpaired |", "| --- | ---: | ---: | ---: | ---: |"]
    for split, stats in data.splits.items():
        lines.append(f"| {split} | {stats['n_samples']} | {stats['class_counts']['0']} | "
                     f"{stats['class_counts']['1']} | {stats['unpaired_rows']} |")
    lines += ["", "## Split integrity", ""]
    if not data.leakage_checks:
        lines.append("The supplied records do not support an independent split overlap audit.")
    elif not any(check["has_overlap"] for check in data.leakage_checks):
        lines.append("The split audit found zero overlaps among the evidence it checked.")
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
    lines += ["", "## Performance at the configured decision rules", "",
              "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | FPR | FNR | Inference (s) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in results:
        values = [percent(row[key]) for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                                               "average_precision", "false_positive_rate", "false_negative_rate")]
        seconds = row["inference_time_seconds"]
        values.append("—" if seconds is None else f"{seconds:.4f}")
        lines.append(f"| {md_text(row['model_name'])} | " + " | ".join(values) + " |")
    lines += ["", "A dash indicates an undefined or unavailable value.", ""]
    for row in results:
        if not row["score_availability"]["available"]:
            reasons = " ".join(row["score_availability"]["reasons"])
            lines.append(f"- {md_text(row['model_name'])} ranking metrics are unavailable. {reasons}")
    lines += [
        "", "| Model | Recall at validation's 1% FPR cutoff | Observed FPR | Meets 90% recall and ≤1% FPR | PR-AUC | Pair accuracy | Pair ranking | Timed pages | P50 ms | P95 ms |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        target = row["meets_team_target"]
        values = [percent(row["recall_at_1fpr"]), percent(row["false_positive_rate"]),
                  "—" if target is None else "Yes" if target else "No"]
        values.extend(percent(row[key]) for key in ("pr_auc", "pair_accuracy", "pair_ranking"))
        values.append(str(row["n_timed_pages"]))
        values += ["—" if row[key] is None else f"{row[key]:.2f}" for key in ("p50_latency_ms", "p95_latency_ms")]
        lines.append(f"| {md_text(row['model_name'])} | " + " | ".join(values) + " |")
    lines += ["", "The target assessment uses the observed recall and FPR at the validation-selected cutoff. "
              "`metrics/latency_by_page_length.csv` contains timing coverage and percentiles by input length.", ""]

    lines += ["", "## Domains and attack categories", "",
              "Training exposure is model-specific. Validation exposure is recorded separately.", ""]
    for name, model in generalization.items():
        lines += [f"### {md_text(name)}", ""]
        for kind, analysis in model.items():
            if analysis.get("status") == "unavailable":
                lines += [md_text(analysis["reason"]), ""]
                continue
            lines += [f"#### {kind.replace('_', ' ').capitalize()}", "",
                      "| Training exposure | Groups | Groups also in validation | Benign | Malicious | Recall | FNR |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for exposure in EXPOSURES:
                row = analysis["cohorts"][exposure]
                lines.append(f"| {exposure} | {row['n_groups']} | {row['n_groups_seen_in_validation']} | "
                             f"{row['negatives']} | {row['positives']} | {percent(row['recall'])} | "
                             f"{percent(row['false_negative_rate'])} |")
            both = analysis["unseen_in_training_and_validation"]
            lines += ["", f"{both['n_samples']} evaluated examples were in groups confirmed absent from training and validation."]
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
        lines += [f"Analyzed {experiment['validation_rows']} validation rows and {experiment['cv_trial_rows']} "
                  "training cross-validation trials. Excluded "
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
