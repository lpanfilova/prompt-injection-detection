"""Read Person 2's A–C pilot results and the optional saved raw-text pipeline."""

from dataclasses import dataclass, replace
from math import isclose
import re

import numpy as np
import pandas as pd

from .artifacts import SYNTHETIC, check_input_source, read_json
from .data_loader import DataAudit, TEXT_COLUMNS, is_text, read_table, require_columns
from .metrics import binary_metrics, operating_metrics
from .model_loader import ModelSpec, Prediction, artifact_id_for, detector_spec, parse_spec

PILOT_RUNS = {
    "A_keyword": ("A", "keywords", "rule_count", "keyword"),
    "A_tfidf_logistic": ("A", "word_tfidf", "predict_proba", "logreg"),
    "B_qwen_zero_shot": ("B", "qwen_answer_tokens", "token_probability", "qwen"),
    "C_qwen_frozen_head": ("C", "qwen_final_token", "predict_proba", "qwen"),
}
RESULT_FILES = ("config.json", "metrics.csv", "predictions.csv")
GROUPS_UNAVAILABLE = "The recorded predictions contain no domain or attack-category metadata."


@dataclass
class PilotResults:
    config: dict
    frame: pd.DataFrame
    specs: list
    predictions: dict
    audit: DataAudit
    metrics: dict


def numbers(column, *, optional=False):
    """Parse numeric pilot fields, retaining only explicitly blank optional values."""
    values = pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)
    missing = column.eq("").to_numpy() if optional else np.zeros(len(column), dtype=bool)
    if not np.isfinite(values[~missing]).all():
        raise ValueError(f"Recorded {column.name!r} must contain finite numbers.")
    return values


def load_config(directory, *, allow_synthetic=False):
    """Read the actual config emitted by training.run_pilot."""
    path = directory / "config.json"
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a pilot configuration object in {path}.")
    check_input_source(path, allow_synthetic=allow_synthetic, tagged_synthetic=config.get("data_source") == SYNTHETIC)
    if not is_text(config.get("dataset")) or config.get("view") not in TEXT_COLUMNS:
        raise ValueError("The pilot config must identify a dataset and a Markdown or HTML view.")
    if type(config.get("paired")) is not bool:
        raise ValueError("The pilot config must identify whether its source has pairs.")
    for field, minimum in (("train_pages", 1), ("validation_pages", 1), ("max_chars", 3)):
        if type(config.get(field)) is not int or config[field] < minimum:
            raise ValueError(f"The pilot config requires an integer {field} of at least {minimum}.")
    ids = config.get("train_ids")
    if (not isinstance(ids, list) or not all(is_text(value) for value in ids)
            or len({value.strip() for value in ids}) != len(ids) or len(ids) != config["train_pages"]):
        raise ValueError("The pilot config must list one unique train_id per training page.")
    source_splits = config.get("source_splits")
    if not isinstance(source_splits, list) or len(source_splits) != 2 or not all(map(is_text, source_splits)):
        raise ValueError("The pilot config must identify its two source splits.")
    runs = config.get("runs")
    if not isinstance(runs, list) or not runs or any(run not in ("A", "B", "C") for run in runs):
        raise ValueError("The pilot config must list the A, B, or C runs it contains.")
    return config


def load_summaries(directory, config, *, allow_synthetic=False):
    """Read per-run sample counts and fixed score cutoffs."""
    path = directory / "metrics.csv"
    frame = read_table(path, allow_synthetic=allow_synthetic)
    require_columns(frame, ("run", "rows", "threshold"), path)
    expected = {name for name, (key, _, _, _) in PILOT_RUNS.items() if key in config["runs"]}
    if set(frame["run"]) != expected or frame["run"].duplicated().any():
        raise ValueError("Pilot metrics must contain exactly one row per configured run.")
    frame["threshold"] = numbers(frame["threshold"])
    if not np.all(numbers(frame["rows"]) == config["validation_pages"]):
        raise ValueError("Pilot metric row counts do not match config.validation_pages.")
    return frame.set_index("run")


def read_pilot_model(directory):
    """Adapt a fitted team-data Run A pipeline using its actual view and recorded cutoff."""
    config = load_config(directory)
    if config["dataset"] != "team_parquet" or not config.get("paired"):
        raise ValueError("Live pilot validation expects a team_parquet bundle. Use --pilot-results for the public proxy.")
    summaries = load_summaries(directory, config)
    if "A_tfidf_logistic" not in summaries.index:
        raise ValueError("This bundle does not contain the fitted Run A TF-IDF logistic pipeline.")
    return parse_spec({
        "model_name": "A_tfidf_logistic", "model_path": "tfidf_logistic.joblib",
        "input_column": config["view"], "feature_type": "word_tfidf", "augmentation": "original",
        "model_family": "logreg",
        "score_method": "predict_proba", "threshold": float(summaries.at["A_tfidf_logistic", "threshold"]),
        "hyperparameters": {"max_chars": config["max_chars"]},
    }, directory), config


def read_pilot_results(directory, *, allow_synthetic=False):
    """Align recorded predictions by entry ID and reconcile them with the published summaries."""
    config = load_config(directory, allow_synthetic=allow_synthetic)
    summaries = load_summaries(directory, config, allow_synthetic=allow_synthetic)
    path = directory / "predictions.csv"
    rows = read_table(path, allow_synthetic=allow_synthetic)
    require_columns(rows, ("run", "entry_id", "pair_id", "label", "score", "prediction", "latency_ms",
                           "original_chars", "used_chars", "char_truncated", "input_tokens", "token_truncated"), path)
    if set(rows["run"]) != set(summaries.index):
        raise ValueError("Pilot predictions and metrics list different runs.")
    for field in ("entry_id", "pair_id"):
        rows[field] = rows[field].str.strip()
    if rows["entry_id"].eq("").any() or rows.duplicated(["run", "entry_id"]).any():
        raise ValueError("Pilot entry IDs must be nonblank and unique within each run.")
    for field in ("label", "prediction"):
        values = numbers(rows[field])
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f"Pilot {field} must be 0 or 1.")
        rows[field] = values.astype("int8")
    first = rows.loc[rows["run"].eq(summaries.index[0])]
    index = first["entry_id"].tolist()
    frame = first.loc[:, ["entry_id", "pair_id", "label"]].reset_index(drop=True)
    frame["pair_id"] = pd.Series([value or None for value in frame["pair_id"]], dtype=object)
    frame["domain"] = None
    frame["attack_type"] = None
    if len(index) != config["validation_pages"]:
        raise ValueError("Pilot prediction row count does not match config.validation_pages.")
    if set(index) & {value.strip() for value in config["train_ids"]}:
        raise ValueError("Pilot train and evaluation entry IDs overlap.")
    paired = config.get("paired")
    if ((paired is True and (frame["pair_id"].isna().any()
                             or any(sorted(group) != [0, 1] for _, group in frame.groupby("pair_id")["label"])))
            or (paired is False and frame["pair_id"].notna().any())):
        raise ValueError("Pilot pair IDs disagree with config.paired or lack one page per class.")

    predictions, metrics = {}, {}
    specs = []
    for name, summary in summaries.iterrows():
        run = rows.loc[rows["run"].eq(name)].set_index("entry_id")
        if set(run.index) != set(index):
            raise ValueError(f"Pilot run {name} scored a different set of entry IDs.")
        run = run.loc[index]
        metadata = ("label", "pair_id", "original_chars", "used_chars", "char_truncated")
        if any(run[field].tolist() != first[field].tolist() for field in metadata):
            raise ValueError(f"Pilot run {name} disagrees on page labels, pairs, or character counts.")
        _, feature, method, family = PILOT_RUNS[name]
        threshold = float(summary["threshold"])
        score = numbers(run["score"])
        if method == "rule_count":
            if np.any((score < 0) | (score % 1 != 0)):
                raise ValueError("Keyword pilot scores must be nonnegative rule counts.")
        elif np.any((score < 0) | (score > 1)) or not 0 <= threshold <= 1:
            raise ValueError(f"Pilot {name} requires probabilities and a cutoff in [0, 1].")
        predicted = run["prediction"].to_numpy()
        if not np.array_equal(predicted, score >= threshold):
            raise ValueError(f"Pilot run {name} predictions disagree with its recorded cutoff.")
        latency = numbers(run["latency_ms"])
        chars, used = numbers(run["original_chars"]), numbers(run["used_chars"])
        if np.any(latency < 0) or np.any((chars < 1) | (chars % 1 != 0)) or not np.array_equal(
            used, np.minimum(chars, config["max_chars"]),
        ):
            raise ValueError(f"Pilot run {name} has invalid latency or character counts.")
        truncation = chars > used
        if run["char_truncated"].str.lower().tolist() != [str(flag).lower() for flag in truncation]:
            raise ValueError(f"Pilot run {name} has inconsistent character truncation flags.")
        token_flags = run["token_truncated"].str.lower()
        if not token_flags.isin(("", "true", "false")).all():
            raise ValueError(f"Pilot run {name} has invalid token truncation flags.")
        tokens = numbers(run["input_tokens"], optional=True)
        recorded_tokens = tokens[np.isfinite(tokens)]
        if np.any((recorded_tokens < 1) | (recorded_tokens % 1 != 0)):
            raise ValueError(f"Pilot run {name} has invalid token counts.")
        details = {
            "latency_ms": latency, "n_chars": chars.astype(int), "used_chars": used.astype(int),
            "char_truncated": truncation, "n_tokens": tokens,
            "token_truncated": token_flags.map({"true": True, "false": False}).to_numpy(),
            "truncated": truncation | token_flags.eq("true").to_numpy(),
        }
        prediction = Prediction(predicted, score, float(latency.sum() / 1000), details)
        stats = binary_metrics(frame["label"], predicted, score)
        stats.update(operating_metrics(frame, prediction, stats))
        for key in ("f1", "precision", "recall", "false_positive_rate", "roc_auc", "pair_accuracy",
                    "p50_latency_ms", "p95_latency_ms"):
            reported = summary.get(key, "")
            if reported != "" and not isclose(float(reported), stats[key] or 0, abs_tol=1e-9):
                raise ValueError(f"Pilot run {name} has an inconsistent {key} in metrics.csv.")
        specs.append(ModelSpec(name, artifact_id_for(name), None, config["view"], feature, "original", method,
                               threshold, {"max_chars": config["max_chars"]}, None, None, model_family=family))
        predictions[name] = prediction
        metrics[name] = stats

    positives = int(frame["label"].sum())
    audit = DataAudit(
        {"pilot": {"n_samples": len(frame), "class_counts": {"0": len(frame) - positives, "1": positives},
                   "unpaired_rows": int(frame["pair_id"].isna().sum())}},
        [{"splits": ["train", "pilot"], "unique_overlaps": {"entry_id": 0}, "has_overlap": False}],
        ["The pilot audit checked recorded entry IDs. Independent pair and content overlap checks require source pages."],
    )
    return PilotResults(config, frame, specs, predictions, audit, metrics)


def validation_files(directory, card_path=None):
    """Find the saved model card or the Laya baseline's recorded run metadata."""
    card = directory / "model_card.json"
    run_info = directory / "run_info.json"
    return (card_path or (run_info if not card.is_file() and run_info.is_file() else card),
            directory / "predictions.csv")


def verify_recorded_run(card, spec, run_id, experiments, n_pages):
    """Bind each supported export ID to its card and the supplied experiment row."""
    params = spec.hyperparameters
    declared = {card["name"]}
    if is_text(params.get("run_id")):
        declared.add(params["run_id"])
    revision = card.get("git_sha")
    if isinstance(revision, str) and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})(?:-dirty)?", revision):
        prefix = revision[:7]
        if spec.detector_family == "line-qwen":
            declared.add(f"{card['name']}-{prefix}")
        if experiments is not None:
            if is_text(params.get("source_run_id")):
                declared.add(params["source_run_id"])
            if spec.detector_family == "sklearn" and spec.card_name == "line-v1":
                declared.add(
                    f"{params.get('data_tag')}-line-logreg-r{params.get('rounds')}-b{params.get('holdout_pairs')}-{prefix}"
                )
    if run_id not in declared:
        raise ValueError("The export must contain validation rows for the model named in model_card.json.")
    if experiments is not None:
        matched = experiments[experiments["run_id"].eq(run_id)]
        if len(matched) != 1:
            raise ValueError(f"Expected one experiment row for recorded run {run_id!r}.")
        row = matched.iloc[0]
        if (not revision or row["git_sha"] != revision or row["view"] != spec.input_column
                or float(row["threshold"]) != spec.threshold or float(row["n_val"]) != n_pages):
            raise ValueError(f"Experiment revision, view, cutoff or validation count disagrees with {run_id!r}.")


def verify_recorded_metrics(summary, computed):
    """Reconcile the published metrics while allowing the producer's CSV rounding."""
    for expected, field in {
        "n": "n_samples", "n_pos": "positives", "n_neg": "negatives",
        "tp": "true_positives", "fp": "false_positives", "tn": "true_negatives", "fn": "false_negatives",
        "accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "fpr": "false_positive_rate",
        "pr_auc": "pr_auc", "roc_auc": "roc_auc", "recall_at_1fpr": "recall_at_1fpr",
        "n_pairs": "n_complete_pairs", "pair_accuracy": "pair_accuracy", "pair_ranking": "pair_ranking",
        "p50_ms": "p50_latency_ms", "p95_ms": "p95_latency_ms",
    }.items():
        if summary.get(expected) is not None and (
            computed[field] is None or not isclose(float(summary[expected]), computed[field],
                                                   abs_tol=0.00055 if expected in ("p50_ms", "p95_ms") else 5e-5)
        ):
            raise ValueError(f"Recorded validation disagrees with the card's {expected}.")


def read_recorded_validation(directory, *, allow_synthetic=False, card_path=None, experiments=None):
    """Reconcile the trainer's validation predictions with its saved model or Laya run metadata."""
    metadata_path, path = validation_files(directory, card_path)
    card = read_json(metadata_path)
    archived_card = directory / "model_card.json"
    if metadata_path != archived_card and archived_card.is_file() and card != read_json(archived_card):
        raise ValueError("The archived validation card disagrees with the supplied frozen model card.")
    if metadata_path.name == "run_info.json":
        # Laya has a standalone scoring command and writes no model card.
        if not isinstance(card, dict) or not isinstance(card.get("model"), dict) or not isinstance(card.get("metrics"), dict):
            raise ValueError("Recorded Laya results require run_info.json with model and metrics objects.")
        model_info = card["model"]
        if not str(model_info.get("model_id", "")).endswith("/sentinel-laya-multilingual"):
            raise ValueError("Recorded validation requires a model card or Laya run_info.json.")
        card = {
            "name": card.get("run_id"), "view": model_info.get("view") or str(card.get("run_id")).rsplit("-", 1)[-1],
            "family": "laya", "threshold": card["metrics"].get("threshold"), "val_metrics": card["metrics"],
            "threshold_policy": card.get("threshold_policy"), "data_source": card.get("data_source"),
            "params": {**model_info, "train_data": card.get("data")},
        }
    spec = replace(detector_spec(card, metadata_path, allow_synthetic=allow_synthetic), model_path=None)
    rows = read_table(path, allow_synthetic=allow_synthetic)
    require_columns(rows, ("run_id", "entry_id", "pair_id", "split", "label", "score", "prediction",
                           "latency_ms", "n_chars", "n_tokens", "truncated"), path)
    if rows.empty or set(rows["split"]) != {"val"} or rows["run_id"].nunique() != 1:
        raise ValueError("The export must contain validation rows for the model named in model_card.json.")
    run_id = rows["run_id"].iloc[0]
    verify_recorded_run(card, spec, run_id, experiments, len(rows))
    ids = rows["entry_id"].str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Recorded validation entry IDs must be nonblank and unique.")
    actual, predicted = numbers(rows["label"]), numbers(rows["prediction"])
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Recorded validation labels and predictions must be binary.")
    scores = numbers(rows["score"])
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Recorded detector scores must be in [0, 1].")
    differs = predicted != (scores >= spec.threshold)
    # Earlier training.logs exports rounded scores after assigning the prediction.
    if not np.isclose(scores[differs], spec.threshold, rtol=6e-8, atol=0).all():
        raise ValueError("Recorded predictions disagree with the model-card cutoff beyond CSV rounding.")
    frame = pd.DataFrame({
        "entry_id": ids, "pair_id": pd.Series([value.strip() or None for value in rows["pair_id"]], dtype=object),
        "label": actual.astype("int8"), "domain": None, "attack_type": None,
    })
    details = {}
    for key in ("latency_ms", "n_chars", "n_tokens"):
        values = numbers(rows[key], optional=True)
        present = np.isfinite(values)
        if np.any(values[present] < 0) or (key != "latency_ms" and np.any(values[present] % 1 != 0)):
            raise ValueError(f"Recorded validation {key} contains invalid values.")
        if present.any():
            details[key] = values
    flags = rows["truncated"].str.lower()
    if not flags.isin(("", "true", "false")).all():
        raise ValueError("Recorded validation truncation flags are invalid.")
    details["truncated"] = flags.map({"true": True, "false": False}).to_numpy()
    latency = details.get("latency_ms")
    total_latency = float(latency.sum() / 1000) if latency is not None and np.isfinite(latency).all() else None
    prediction = Prediction(predicted.astype("int8"), scores, total_latency, details)
    stats = binary_metrics(actual, predicted, scores)
    stats.update(operating_metrics(frame, prediction, stats, threshold_policy=spec.threshold_policy))
    verify_recorded_metrics(card.get("val_metrics", {}), stats)
    summary_path = directory / "metrics.json"
    if spec.detector_family == "line-qwen" and summary_path.is_file():
        summary = read_json(summary_path)
        if (summary.get("git_sha") != card.get("git_sha") or summary.get("run_id") != run_id
                or summary.get("stacked_val", {}).get("threshold") != spec.threshold):
            raise ValueError("Recorded line-Qwen metrics disagree with the model revision, run ID or cutoff.")
        verify_recorded_metrics(summary["stacked_val"], stats)
    audit = DataAudit(
        {"val": {"n_samples": len(frame), "class_counts": {"0": stats["negatives"], "1": stats["positives"]},
                 "unpaired_rows": int(frame["pair_id"].isna().sum())}},
        [], ["The validation export contains no training IDs or source text for an independent overlap audit."],
    )
    config = {"dataset": spec.hyperparameters.get("train_data", "Recorded model-card dataset"),
              "view": spec.input_column, "source_splits": ["train", "val"], "seed": spec.hyperparameters.get("seed"),
              "model_card": card, "recorded_run_id": run_id, "experiment_verified": experiments is not None}
    return PilotResults(config, frame, [spec], {spec.model_name: prediction}, audit, {spec.model_name: stats})


def align_recorded_validation(exports, frame):
    """Align every export to the same entry IDs, pair IDs and true labels."""
    columns = ["pair_id", "label"]
    expected = frame[columns].reset_index(drop=True)
    predictions = {}
    for export in exports:
        spec, = export.specs
        if spec.model_name in predictions:
            raise ValueError(f"Duplicate model name in the recorded validation inputs: {spec.model_name!r}.")
        positions = pd.Index(export.frame["entry_id"]).get_indexer(frame["entry_id"])
        if (len(export.frame) != len(frame) or (positions < 0).any()
                or not export.frame.iloc[positions][columns].reset_index(drop=True).equals(expected)):
            raise ValueError(f"Recorded validation for {spec.model_name!r} disagrees on entry IDs, pair IDs or labels.")
        prediction = export.predictions[spec.model_name]
        predictions[spec.model_name] = replace(
            prediction, labels=prediction.labels[positions], scores=prediction.scores[positions],
            page_details={key: values[positions] for key, values in prediction.page_details.items()},
        )
    return predictions
