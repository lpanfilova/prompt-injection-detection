"""Analyze validation experiments while matching the other recorded settings."""

from collections import defaultdict
import json
from math import isfinite
from statistics import mean

import pandas as pd

from .artifacts import finite_json_float, reject_json_constant, unique_json_object
from .data_loader import read_table, require_columns
from .model_loader import augmentation_kind

BASE_SETTINGS = ("model_family", "input_column", "feature_type", "augmentation", "comparison_group")
SETTINGS = (*BASE_SETTINGS, "hyperparameters")
REQUIRED = ("split", "model_family", "input_column", "feature_type", "augmentation", "hyperparameters", "f1")
TEAM_REQUIRED = ("family", "model", "view", "features", "augmentation", "params_json", "val_f1")
TEAM_METRICS = ("cv_pr_auc", "val_pr_auc", "val_recall_at_1fpr", "val_fpr")
EXPERIMENT_COSTS = ("fit_seconds", "p50_ms", "n_train")
ANALYSIS_FIELDS = (*SETTINGS, "f1", *TEAM_METRICS, "run_id", *EXPERIMENT_COSTS)
TEAM_BOOKKEEPING = {
    "augmentation", "view", "features", "model", "data", "data_tag", "stage", "n_features", "n_train_pairs",
    "source_trial", "trial", "fold_pr_auc", "fold_fit_seconds", "cv_pr_auc_std", "feature_seconds_share",
}
COMPARISONS = {
    "markdown_vs_html": ("input_column", "markdown", "html", "Markdown vs. HTML"),
    "word_vs_char": ("feature_type", "word_tfidf", "char_tfidf", "Word vs. character features"),
    "augmentation": ("augmentation", "original", "augmented", "Original vs. augmented training"),
}
PAIRS_FIELDS = (
    "comparison", *SETTINGS, "left_value", "right_value", "left_mean_f1", "right_mean_f1",
    "right_minus_left_f1", "left_runs", "right_runs",
)
SWEEP_FIELDS = (
    "sweep_id", *BASE_SETTINGS, "parameter", "fixed_hyperparameters", "value", "mean_f1", "mean_cv_pr_auc", "runs",
)
FEATURE_ALIASES = {
    "word": "word_tfidf", "character": "char_tfidf", "char": "char_tfidf",
    "character_tfidf": "char_tfidf",
}


def json_key(value):
    """Canonicalize a JSON setting for equality comparisons."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def validation_rows(path, *, allow_synthetic=False):
    """Parse team validation and tuning records into separate cohorts."""
    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a validation experiment .csv.")
    frame = read_table(path, allow_synthetic=allow_synthetic)
    team_schema = set(TEAM_REQUIRED) <= set(frame)
    if team_schema:
        frame = frame.assign(input_column=frame["view"], feature_type=frame["features"],
                             hyperparameters=frame["params_json"], f1=frame["val_f1"],
                             model_family=frame["family"].str.strip() + "/" + frame["model"].str.strip())
        if "split" not in frame:
            frame["split"] = "val"  # Team table fields are explicitly validation-prefixed.
        if "comparison_group" not in frame and {"git_sha", "n_val"} <= set(frame):
            valid = frame["git_sha"].ne("") & frame["n_val"].ne("")
            frame["comparison_group"] = (frame["git_sha"] + "/val-" + frame["n_val"]).where(valid, "")
    elif {"run", "rows", "threshold", "f1"} <= set(frame) and "split" not in frame:
        raise ValueError("Pilot metrics.csv contains fixed-cutoff pilot scores. Supply the validation experiment grid.")
    require_columns(frame, REQUIRED, path)
    result, cv_trials = [], []
    validation = frame["split"].str.strip().str.lower().isin(("val", "validation"))
    for index, row in frame[validation].iterrows():
        try:
            family = row["model_family"].strip()
            column = row["input_column"].strip().lower()
            feature = row["feature_type"].strip().lower()
            aliases = {"none": "original", "false": "original", "0": "original", "true": "augmented", "1": "augmented"}
            setting = row["augmentation"].strip().lower()
            augmentation = augmentation_kind(aliases.get(setting, setting))
            if (not family or not feature or column not in ("markdown", "html")
                    or (team_schema and not (row["family"].strip() and row["model"].strip()))):
                raise ValueError("Provide model_family, feature_type, and a Markdown or HTML input_column.")
            params = json.loads(
                row["hyperparameters"], parse_constant=reject_json_constant,
                parse_float=finite_json_float, object_pairs_hook=unique_json_object,
            )
            if not isinstance(params, dict):
                raise ValueError("hyperparameters must be a JSON object.")
            cv_trial = team_schema and params.get("stage") == "cv"
            comparison_group = row.get("comparison_group", "").strip()
            if team_schema:
                if cv_trial:
                    comparison_group = f"{row.get('git_sha', '')}/cv-train-{row.get('n_train', '')}"
                dataset = params.get("data_tag") or params.get("data")
                if dataset:
                    comparison_group = f"{comparison_group}/{dataset}"
                params = {key: value for key, value in params.items() if key not in TEAM_BOOKKEEPING}
                model_params = params.pop("model_params", {})
                if not isinstance(model_params, dict):
                    raise ValueError("model_params must be a JSON object.")
                params.update({f"model.{key}": value for key, value in model_params.items()})
            metrics = {key: unit_metric(row.get(key, ""), key) for key in TEAM_METRICS}
            f1 = unit_metric(row["f1"], "f1")
            record = {
                "model_family": family, "input_column": column,
                "feature_type": FEATURE_ALIASES.get(feature, feature), "augmentation": augmentation,
                "comparison_group": comparison_group, "hyperparameters": json_key(params), "f1": f1, **metrics,
                "run_id": row.get("run_id", ""),
                **{key: number_or_none(row.get(key, ""), key) for key in EXPERIMENT_COSTS},
            }
            if cv_trial:
                if f1 is not None or any(metrics[key] is not None for key in ("val_pr_auc", "val_recall_at_1fpr")):
                    raise ValueError("Training cross-validation trials must leave validation metrics blank.")
                if metrics["cv_pr_auc"] is None:
                    raise ValueError("Training cross-validation trials must include cv_pr_auc.")
                cv_trials.append(record)
            elif f1 is not None:
                result.append(record)
            else:
                raise ValueError("Validation rows require a finite F1 between 0 and 1.")
        except (TypeError, ValueError) as exc:
            # +2 accounts for the header and human-facing 1-based numbering.
            raise ValueError(f"Experiment data record {index + 2}: {exc}") from exc
    return (pd.DataFrame(result, columns=ANALYSIS_FIELDS), pd.DataFrame(cv_trials, columns=ANALYSIS_FIELDS),
            int((~validation).sum()))


def number_or_none(value, name):
    """Parse an optional nonnegative measured cost or sample count."""
    if value == "":
        return None
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return number


def unit_metric(value, name):
    """Parse an optional reported score on the unit interval."""
    if value == "":
        return None
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1].")
    return number


def matched_configurations(frame, comparison):
    axis, left, right, _ = COMPARISONS[comparison]
    fixed = [field for field in SETTINGS if field != axis]
    eligible = frame[frame[axis].isin((left, right))]
    pairs = []
    unmatched = []
    for settings, trials in eligible.groupby(fixed, sort=True):
        controls = dict(zip(fixed, settings))
        values = trials.groupby(axis)["f1"].agg(["mean", "size"])
        if left not in values.index or right not in values.index:
            unmatched.append(controls)
            continue
        pairs.append({
            "comparison": comparison, **controls, "left_value": left, "right_value": right,
            "left_mean_f1": float(values.loc[left, "mean"]), "right_mean_f1": float(values.loc[right, "mean"]),
            "right_minus_left_f1": float(values.loc[right, "mean"] - values.loc[left, "mean"]),
            "left_runs": int(values.loc[left, "size"]), "right_runs": int(values.loc[right, "size"]),
        })
    return pairs, {
        "eligible_rows": len(eligible),
        "matched_configurations": len(pairs),
        "unmatched_configurations": len(unmatched),
        "fixed_fields": fixed,
        "varying_fields_among_unmatched_configurations": [
            key for key in fixed if len({row[key] for row in unmatched}) > 1
        ],
    }


def value_order(value):
    parsed = json.loads(value)
    if type(parsed) in (int, float):
        return (0, parsed)
    return (1, value)


def hyperparameter_sweeps(frame):
    """Find one-parameter changes under otherwise identical recorded settings."""
    sweeps = defaultdict(lambda: defaultdict(list))
    for row in frame.to_dict(orient="records"):
        settings = tuple(row[field] for field in BASE_SETTINGS)
        values = json.loads(row["hyperparameters"])
        for parameter, value in values.items():
            fixed = {key: val for key, val in values.items() if key != parameter}
            sweeps[(settings, parameter, json_key(fixed))][json_key(value)].append((row["f1"], row["cv_pr_auc"]))
    rows = []
    count = 0
    for (settings, parameter, fixed), trials in sorted(sweeps.items()):
        if len(trials) < 2:
            continue
        count += 1
        for value, scores in sorted(trials.items(), key=lambda item: value_order(item[0])):
            cv_scores = [cv for _, cv in scores if pd.notna(cv)]
            validation_scores = [f1 for f1, _ in scores if pd.notna(f1)]
            rows.append({
                "sweep_id": f"sweep-{count:03d}", **dict(zip(BASE_SETTINGS, settings)),
                "parameter": parameter, "fixed_hyperparameters": fixed, "value": value,
                "mean_f1": mean(validation_scores) if len(validation_scores) == len(scores) else None,
                "mean_cv_pr_auc": mean(cv_scores) if len(cv_scores) == len(scores) else None, "runs": len(scores),
            })
    return rows, count


def analyze_experiments(path, output, *, allow_synthetic=False):
    """Write matched validation comparisons and cross-validation tuning tables."""
    report = {"status": "skipped", "reason": None, "validation_rows": 0, "ignored_non_validation_rows": 0,
              "cv_trial_rows": 0, "validation_f1_ranges": [], "matched_comparisons": {},
              "hyperparameter_sweeps": 0, "warnings": []}
    pairs, sweeps = [], []
    frame = pd.DataFrame(columns=ANALYSIS_FIELDS)
    cv_trials = frame.copy()
    if path is None or not path.is_file():
        report["reason"] = "Optional validation experiment CSV was not supplied or does not exist."
    else:
        try:
            frame, cv_trials, ignored = validation_rows(path, allow_synthetic=allow_synthetic)
        except ValueError as exc:
            report["reason"] = f"Validation experiment CSV could not be used: {exc}"
        else:
            report["validation_rows"] = len(frame)
            report["cv_trial_rows"] = len(cv_trials)
            report["ignored_non_validation_rows"] = ignored
            if frame.empty and cv_trials.empty:
                report["reason"] = "The experiment CSV has no validation or training cross-validation rows."
            else:
                report["status"] = "available"
                report["validation_f1_ranges"] = (
                    frame.groupby(["model_family", "comparison_group"], as_index=False)
                    .agg(n_trials=("f1", "size"), min_f1=("f1", "min"), max_f1=("f1", "max"))
                    .to_dict(orient="records")
                )
                if frame["comparison_group"].eq("").any():
                    report["warnings"].append(
                        "Some validation rows have no comparison_group. Matching assumes that unrecorded "
                        "settings and validation data agree for those rows."
                    )
                for comparison in COMPARISONS:
                    matches, details = matched_configurations(frame, comparison)
                    pairs.extend(matches)
                    report["matched_comparisons"][comparison] = details
                sweeps, report["hyperparameter_sweeps"] = hyperparameter_sweeps(
                    pd.concat([table for table in (frame, cv_trials) if not table.empty], ignore_index=True),
                )

    pairs_table = pd.DataFrame(pairs, columns=PAIRS_FIELDS)
    sweeps_table = pd.DataFrame(sweeps, columns=SWEEP_FIELDS)
    pairs_table.to_csv(output / "matched_configurations.csv", index=False)
    sweeps_table.to_csv(output / "hyperparameter_sweeps.csv", index=False)
    frame.to_csv(output / "validation_results.csv", index=False)
    cv_trials.to_csv(output / "cv_trials.csv", index=False)
    return report, pairs_table, sweeps_table
