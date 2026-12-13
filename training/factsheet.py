"""Generate P2-09 write-up tables and evidence from local aggregate logs and configuration."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from training.logs import EXPERIMENT_COLUMNS
from training.select_best import rank

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("training/results")
CLASSICAL = {"logreg", "nb", "svm"}
PILOT = "PUBLIC PILOT"
SCOPES = {"DEV": "DEV — BrowseSafe++ file 0 development split",
          "REAL": "Real splits", "FIXTURE": "Synthetic fixture",
          PILOT: "Public BrowseSafe-Bench pilot"}
RECALL = "val_recall_at_1fpr"
KEYS = ("model", "features", "view", "augmentation")
CLASSICAL_CONFIG = re.compile(r"-(?:tuned-)?(logreg|nb|svm)-(.+)-(markdown|html)-(none|augmented)$")
QWEN_ID = re.compile(r"^qwen[_-]head-(.+)-((?:clip|windows)[^-]*-(?:markdown|html))-(last|mean)-(mlp|linear)-p(\d+)$")
METRICS = (RECALL, "val_pr_auc", "val_roc_auc", "val_f1", "val_precision", "val_fpr",
           "threshold", "fit_seconds", "p50_ms", "p95_ms", "n_train", "n_val")
IDENTITY = ("scope", "data_tag")
COMPARISON = (*IDENTITY, "winner", "run_id", *KEYS, *METRICS, "status")
ABLATIONS = (*IDENTITY, "ablation", "contrast", "view", "features", "augmentation", "n_train", "n_val",
             "run_id", "reference_run_id", RECALL, "reference_recall", "delta_recall", "val_pr_auc",
             "reference_pr_auc", "val_roc_auc", "status")
TUNING = (*IDENTITY, "config", "cv_max_pairs", "folds", "untuned_run_id", "untuned_trial_id",
          "untuned_cv_pr_auc", "best_trial_id", "tuned_run_id", "tuned_cv_pr_auc",
          "untuned_recall", "tuned_recall", "delta_recall", "untuned_pr_auc", "tuned_pr_auc",
          "best_parameters", "tried_ranges", "n_trials", "status")
LOG_FIELDS = ("log", "git_sha")
TABLE_PROVENANCE = {
    "comparison": LOG_FIELDS,
    "ablations": (*LOG_FIELDS, "reference_log", "reference_git_sha"),
    "tuning": tuple(prefix + field for prefix in ("untuned_", "untuned_trial_", "trial_", "tuned_")
                    for field in LOG_FIELDS),
}
LABELS = {RECALL: "Val recall @ 1% FPR", "val_pr_auc": "Val PR-AUC",
          "val_roc_auc": "Val ROC-AUC", "val_f1": "Val F1", "val_precision": "Val precision",
          "val_fpr": "Val FPR", "fit_seconds": "Fit (s)", "p50_ms": "p50 (ms)", "p95_ms": "p95 (ms)",
          "augmentation": "Training set", "n_train": "Train pages", "n_val": "Val pages",
          "run_id": "Run ID", "reference_run_id": "Reference run ID", "reference_recall": "Reference recall",
          "delta_recall": "Δ recall", "reference_pr_auc": "Reference PR-AUC",
          "untuned_pr_auc": "Untuned val PR-AUC", "tuned_pr_auc": "Tuned val PR-AUC",
          "untuned_cv_pr_auc": "Untuned CV PR-AUC", "tuned_cv_pr_auc": "Tuned CV PR-AUC",
          "untuned_recall": "Untuned val recall", "tuned_recall": "Tuned val recall",
          "cv_max_pairs": "CV pair cap"}
Row = dict[str, Any]


def number(value: Any) -> Decimal | None:
    """Parse a finite logged number without rounding the source value."""
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def delta(value: Any, reference: Any) -> Decimal | None:
    """Subtract a reference metric if both scores exist."""
    left, right = number(value), number(reference)
    return left - right if left is not None and right is not None else None


def mapping(value: Any) -> dict:
    """Return a JSON object or an empty dictionary for missing metadata."""
    return value if isinstance(value, dict) else {}


def source(path: Path) -> str:
    """Show repository-relative paths when available."""
    absolute = path.resolve()
    return str(absolute.relative_to(ROOT)) if absolute.is_relative_to(ROOT) else str(path)


def read_json(path: Path) -> dict:
    """Read an optional object-shaped metadata log."""
    return mapping(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else {}


@dataclass(frozen=True)
class Run:
    """A contracted experiment row and its originating log."""

    fields: Row
    params: dict
    log: str

    def get(self, key: str) -> str:
        """Return a CSV cell, using a blank for absent columns."""
        return self.fields.get(key) or ""

    @property
    def id(self) -> str:
        """Return the experiment run ID."""
        return self.get("run_id")

    @property
    def tag(self) -> str:
        """Resolve the data cohort from recorded metadata or the producer's ID format."""
        if self.params.get("data_tag"):
            return str(self.params["data_tag"])
        if match := QWEN_ID.match(self.id):
            return match[1]
        if match := CLASSICAL_CONFIG.search(self.id):
            return self.id[:match.start()]
        tag = re.split(r"-(?:tune-|keyword-|laya-|zero[-_]shot|qwen[-_]zero)", self.id, maxsplit=1)[0]
        match = re.match(r"^(dev0|fixture|sample|v\d+)(?:-(?:mp|vp)\d+)*(?=-|$)", self.id)
        return match[0] if tag == self.id and match else tag

    @property
    def scope(self) -> str:
        """Identify the data origin, including dev-tagged Qwen heads."""
        if self.tag == "dev0" or self.tag.startswith("dev0-") or self.id.startswith("dev0-"):
            return "DEV"
        if self.tag == "fixture" or self.tag.startswith("fixture-"):
            return "FIXTURE"
        if self.tag == "public-pilot":
            return PILOT
        return "REAL"

    @property
    def identity(self) -> Row:
        """Return columns shared by all tables."""
        return {"scope": self.scope, "data_tag": self.tag}

    @property
    def config(self) -> tuple[str, ...]:
        """Return the four factors of a classical run."""
        return tuple(self.get(key) for key in KEYS)

    @property
    def stage(self) -> str:
        """Distinguish matrix runs, CV trials and validation refits."""
        if self.params.get("stage"):
            return self.params["stage"]
        if "-tuned-" in self.id:
            return "refit"
        if "-tune-" in self.id:
            return "cv"
        return "grid"

    @property
    def validation_key(self) -> tuple:
        """Match validation cohorts while allowing training-only pair caps."""
        tag = re.sub(r"-mp\d+(?=-|$)", "", self.tag)
        return self.scope, tag, number(self.get("n_val"))


def read_runs(experiments: Path) -> list[Run]:
    """Read the shared CSV and split tuning logs, with shared rows taking precedence."""
    runs: dict[str, Run] = {}
    paths = [experiments, *sorted(experiments.parent.glob("tuning/*/trials.csv"))]
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                run_id = row.get("run_id")
                if not run_id or run_id in runs:
                    continue
                try:
                    params = mapping(json.loads(row.get("params_json") or "{}"))
                except json.JSONDecodeError:
                    params = {}
                fields = {key: row[key] for key in EXPERIMENT_COLUMNS if key in row}
                runs[run_id] = Run(fields, params, source(path))
    return sorted(runs.values(), key=lambda run: run.id)


def provenance(run: Run | None, prefix: str = "") -> Row:
    """Name the source log and producer git revision for a table row."""
    return {f"{prefix}log": run.log, f"{prefix}git_sha": run.get("git_sha")} if run else {}


def ranked(runs: list[Run]) -> list[Run]:
    """Reuse the deployment selector's validation ranking."""
    by_id = {run.id: run for run in runs}
    fields = [RECALL, "val_pr_auc", "p95_ms"]
    frame = pd.DataFrame(
        [{"run_id": run.id, **{field: float(value) if (value := number(run.get(field))) is not None
                              else float("nan") for field in fields}} for run in runs],
        columns=["run_id", *fields],
    )
    return [by_id[run_id] for run_id in rank(frame)["run_id"]]


def grid_runs(runs: list[Run]) -> list[Run]:
    """Select untuned classical matrix rows, including rows with partial metrics."""
    return [run for run in runs if run.stage == "grid" and run.get("model") in CLASSICAL]


def grouped(runs: list[Run]) -> dict[tuple[str, str], list[Run]]:
    """Group experiment rows by data scope and tag."""
    cohorts = defaultdict(list)
    for run in runs:
        cohorts[run.scope, run.tag].append(run)
    return cohorts


def comparison_rows(grid: list[Run]) -> list[Row]:
    """Rank the untuned matrix separately for every data cohort."""
    rows = []
    cohorts = grouped(grid)
    for (scope, tag), pool in sorted(cohorts.items()):
        for position, run in enumerate(ranked(pool)):
            measured = number(run.get(RECALL)) is not None
            rows.append({
                **run.identity, **{key: run.get(key) for key in (*KEYS, *METRICS, "run_id")},
                "winner": "Winner" if position == 0 and measured else "",
                "status": "" if measured else "Validation recall missing", **provenance(run),
            })
    for scope in ("DEV", "REAL"):
        if not any(key[0] == scope for key in cohorts):
            rows.append({"scope": scope, "status": "No classical comparison runs logged"})
    return rows


def ablation_row(identity: Row, ablation: str, contrast: str,
                 variant: Run | None, reference: Run | None, status: str = "") -> Row:
    """Build a paired contrast, preserving missing scores and provenance."""
    row = {**identity, "ablation": ablation, "contrast": contrast, "status": status}
    if variant:
        row.update({key: variant.get(key) for key in (
            "run_id", "view", "features", "augmentation", "n_train", "n_val", RECALL,
            "val_pr_auc", "val_roc_auc")})
        row.update(provenance(variant))
    if reference:
        row.update(reference_run_id=reference.id, reference_recall=reference.get(RECALL),
                   reference_pr_auc=reference.get("val_pr_auc"), **provenance(reference, "reference_"))
    row["delta_recall"] = delta(row.get(RECALL), row.get("reference_recall"))
    if row["delta_recall"] is None and not status:
        row["status"] = "Validation recall missing"
    return row


def one_factor(pool: list[Run], settings: Callable[[Run], tuple], index: int, variant_value: Any,
               reference_value: Any, *, same_train_size: bool = True) -> list[tuple[Run, Run | None]]:
    """Pair configurations that differ at one index and share the requested sizes."""
    variants, references = {}, {}
    for run in pool:
        config = settings(run)
        key = config[:index] + config[index + 1:]
        if same_train_size:
            key += (number(run.get("n_train")),)
        if config[index] == reference_value:
            references.setdefault(key, run)
        elif config[index] == variant_value:
            variants.setdefault(key, run)
    return [(run, references.get(key)) for key, run in variants.items()]


def classical_settings(run: Run) -> tuple:
    """Preserve the validation cohort and size when pairing matrix configurations."""
    return (*run.config, run.validation_key)


def head_settings(run: Run) -> tuple:
    """Extract head, pooling, fraction and feature-run identity from the head log."""
    match = QWEN_ID.match(run.id)
    head = run.get("model") or (match[4] if match else "")
    head = "linear" if head in {"logistic", "logreg"} else head
    pooling = run.params.get("feature_kind") or (match[3] if match else "")
    fraction = number(run.params.get("fraction"))
    if fraction is None and match:
        fraction = Decimal(match[5]) / 100
    feature_run = run.params.get("features_dir") or (match[2] if match else run.params.get("policy"))
    return (head, pooling, fraction, feature_run, run.get("view"), run.validation_key,
            run.params.get("base_model"), run.params.get("revision"), run.params.get("max_tokens"))


def is_head(run: Run) -> bool:
    """Recognize the head trainer's family and the model-card spelling."""
    return run.get("family") in {"qwen_head", "qwen-head"} or bool(QWEN_ID.match(run.id))


def baseline_name(run: Run) -> str:
    """Recognize the rule baseline and supported external baseline names."""
    name = f'{run.get("model")} {run.get("family")} {run.id}'.lower().replace("_", "-")
    if "keyword" in name:
        return "Keyword"
    if "laya" in name:
        return "Laya"
    if "zero-shot" in name or "zeroshot" in name:
        return "Zero-shot Qwen"
    return ""


def ablation_rows(runs: list[Run], grid: list[Run], pilot_path: Path) -> list[Row]:
    """Generate matched classical, head and baseline contrasts for every cohort."""
    rows = []
    heads = [run for run in runs if is_head(run)]
    baselines = [run for run in runs if baseline_name(run)]
    cohorts = grouped(grid + heads + baselines)
    if not any(scope == "REAL" for scope, _ in cohorts):
        cohorts["REAL", ""] = []
    for (scope, tag), pool in sorted(cohorts.items()):
        identity = {"scope": scope, "data_tag": tag}
        classical, qwen = grid_runs(pool), [run for run in pool if is_head(run)]
        variant_cohort = classical or qwen or not pool
        comparisons = (
            ("View", "HTML − Markdown", classical, classical_settings, 2, "html", "markdown"),
            ("Features", "Char − word", classical, classical_settings, 1, "char", "word"),
            ("Training set", "Augmented − original", classical, classical_settings, 3, "augmented", "none"),
            ("Head", "Logistic − MLP", qwen, head_settings, 0, "linear", "mlp"),
            ("Pooling", "Mean − last token", qwen, head_settings, 1, "mean", "last"),
        )
        if variant_cohort:
            rows.extend(factor_ablations(identity, comparisons, qwen))
        cohort_baselines = [run for run in pool if baseline_name(run)]
        for baseline in cohort_baselines:
            reference = ranked([run for run in runs if run.stage != "cv" and run.get("model") in CLASSICAL
                                and run.validation_key == baseline.validation_key
                                and baseline.validation_key[2] is not None
                                and run.get("view") == baseline.get("view")
                                and number(run.get(RECALL)) is not None])
            rows.append(ablation_row(identity, "Outside baseline", f"{baseline_name(baseline)} − best classical",
                                      baseline, reference[0] if reference else None,
                                      "" if reference else "No classical run on the same validation cohort and view"))
        if variant_cohort:
            present = {baseline_name(run) for run in cohort_baselines}
            for baseline in ("Keyword", "Laya", "Zero-shot Qwen"):
                if baseline not in present:
                    rows.append(ablation_row(identity, "Outside baseline", f"{baseline} − best classical",
                                             None, None, "No matching validation baseline runs logged"))
    if pilot_path.is_file():
        with pilot_path.open(encoding="utf-8", newline="") as handle:
            for record in csv.DictReader(handle):
                if record.get("run") != "B_qwen_zero_shot":
                    continue
                rows.append({"scope": PILOT, "data_tag": "public-pilot", "ablation": "Outside baseline",
                             "contrast": "Zero-shot Qwen", "view": "html", "n_val": record.get("rows"),
                             "run_id": record["run"], "val_roc_auc": record.get("roc_auc"),
                             "status": "Fixed-threshold public pilot; no comparable validation recall",
                             "log": source(pilot_path)})
    return rows


def factor_ablations(identity: Row, comparisons: tuple, qwen: list[Run]) -> list[Row]:
    """Build the model-factor and learning-curve contrasts for a cohort."""
    rows = []
    for name, contrast, candidates, settings, index, value, control in comparisons:
        pairs = one_factor(candidates, settings, index, value, control, same_train_size=name != "Training set")
        for variant, reference in pairs or [(None, None)]:
            status = "" if reference else (
                "Matched reference missing" if variant else f"No {contrast.split(' − ')[0]} runs logged"
            )
            rows.append(ablation_row(identity, name, contrast, variant, reference, status))
    for percent in (25, 50, 100):
        contrast = f"{percent}% − 100%"
        if percent == 100:
            pairs = [(run, run) for run in qwen if head_settings(run)[2] == 1
                     and run.params.get("ablation", "main") == "main"]
        else:
            pairs = one_factor(qwen, head_settings, 2, Decimal(percent) / 100, Decimal(1), same_train_size=False)
            pairs = [(run, ref) for run, ref in pairs if run.params.get("ablation") in (None, "learning_curve")]
        for variant, reference in pairs or [(None, None)]:
            status = "" if reference else ("100% reference missing" if variant else f"No {percent}% head runs logged")
            rows.append(ablation_row(identity, "Learning curve", contrast, variant, reference, status))
    return rows


def trial_params(run: Run | None) -> dict:
    """Extract only tuning knobs from a trial or refit."""
    if run is None:
        return {}
    trial = mapping(run.params.get("trial"))
    features = mapping(run.params.get("feature_params"))
    model = mapping(run.params.get("model_params"))
    keys = ("C", "alpha", "max_features", "min_df")
    values = {key: model.get(key, features.get(key)) for key in keys}
    if trial.get("param") in keys:
        values[trial["param"]] = trial.get("value")
    values.update({key: trial[key] for key in ("max_features", "min_df") if key in trial})
    return {key: value for key, raw in values.items() if (value := number(raw)) is not None}


def parameter_text(params: dict) -> str:
    """Format allowlisted knobs and ranges as compact cells."""
    return ", ".join(f"{key}={value}" for key, value in params.items())


def best_cv(trials: list[Run]) -> Run | None:
    """Rank logged trials by CV score, with the trainer's feature-size tie-breaks."""
    measured = [run for run in trials if number(run.get("cv_pr_auc")) is not None]
    return min(measured, key=lambda run: (
        -number(run.get("cv_pr_auc")), trial_params(run).get("max_features", Decimal("Infinity")),
        -trial_params(run).get("min_df", 0), run.id), default=None)


def same_fit_size(left: Run, right: Run) -> bool:
    """Use matching validation cohorts and training page counts for tuning deltas."""
    return left.validation_key == right.validation_key and number(left.get("n_train")) == number(right.get("n_train"))


def cell(run: Run | None, field: str) -> str:
    """Return a selected experiment cell if its source row exists."""
    return run.get(field) if run else ""


def tuning_rows(runs: list[Run], grid: list[Run]) -> list[Row]:
    """Join CV trials and validation refits to the corresponding untuned matrix row."""
    cohorts = defaultdict(list)
    for run in runs:
        if run.stage in {"cv", "refit"} and run.get("model") in CLASSICAL:
            cap = int(number(run.params.get("cv_max_pairs")) or 0)
            cohorts[run.scope, run.tag, run.config, cap].append(run)
    rows = []
    for (scope, tag, config, cap), pool in sorted(cohorts.items()):
        trials = [run for run in pool if run.stage == "cv"]
        refit = next((run for run in pool if run.stage == "refit"), None)
        picked_id = refit.params.get("source_trial") if refit else None
        best = (next((run for run in trials if run.id == picked_id), None) if picked_id else best_cv(trials))
        untuned = next((run for run in grid if run.tag == tag and run.config == config
                        and (refit is None or same_fit_size(run, refit))), None)
        defaults = trial_params(untuned)
        is_hashed = untuned and mapping(untuned.params.get("feature_params")).get("vectorizer") == "hashing"
        untuned_trial = best_cv([run for run in trials if defaults and not cap and not is_hashed
                                 and defaults == trial_params(run)
                                 and number(run.get("n_train")) == number(untuned.get("n_train"))])
        search = defaultdict(set)
        for trial in trials:
            for key, value in trial_params(trial).items():
                search[key].add(value)
        ranges = {key: "[" + ", ".join(map(str, sorted(values))) + "]" for key, values in sorted(search.items())}
        rows.append({
            "scope": scope, "data_tag": tag, "config": "-".join(config), "cv_max_pairs": cap,
            "folds": (best or refit).params.get("folds") if best or refit else None,
            "untuned_run_id": cell(untuned, "run_id"), "untuned_trial_id": cell(untuned_trial, "run_id"),
            "untuned_cv_pr_auc": cell(untuned, "cv_pr_auc") or cell(untuned_trial, "cv_pr_auc"),
            "best_trial_id": picked_id or cell(best, "run_id"),
            "tuned_run_id": cell(refit, "run_id"),
            "tuned_cv_pr_auc": cell(refit, "cv_pr_auc") or cell(best, "cv_pr_auc"),
            "untuned_recall": cell(untuned, RECALL), "tuned_recall": cell(refit, RECALL),
            "delta_recall": delta(cell(refit, RECALL), cell(untuned, RECALL)),
            "untuned_pr_auc": cell(untuned, "val_pr_auc"), "tuned_pr_auc": cell(refit, "val_pr_auc"),
            "best_parameters": parameter_text(trial_params(refit or best)),
            "tried_ranges": parameter_text(ranges), "n_trials": len(trials),
            "status": "CV only; no validation refit logged" if not refit else
                      "Matched untuned run missing" if not untuned else
                      "Trial search log missing" if not trials else "",
            **provenance(untuned, "untuned_"), **provenance(untuned_trial, "untuned_trial_"),
            **provenance(best, "trial_"), **provenance(refit, "tuned_"),
        })
    if not any(row["scope"] == "REAL" for row in rows):
        rows.append({"scope": "REAL", "status": "No tuning trials or validation refits logged"})
    return rows


FACTS = ("scope", "parameter", "value", "where_set", "decision_or_measurement", "support")
TRAIN_PARAMS = ("lr", "weight_decay", "batch_size", "patience", "max_epochs")
HEAD_PARAMS = ("kind", "hidden_size", "width", "dropout")
FEATURE_PARAMS = ("vectorizer", "analyzer", "ngram_range", "max_features", "min_df", "n_features", "selection")
MODEL_PARAMS = ("C", "alpha", "max_iter", "calibration_folds")


def code_ref(file: str, name: str) -> str:
    """Locate a function, method or constant in the current source checkout."""
    pattern = re.compile(rf"^\s*(?:(?:def|class)\s+{name}[( :]|{name}(?=\s*[:=]))")
    for line, content in enumerate((ROOT / file).read_text(encoding="utf-8").splitlines(), 1):
        if pattern.match(content):
            return f"{file}:{line} ({name})"
    raise ValueError(f"Missing source anchor {name} in {file}")


def run_ref(run: Run, field: str) -> str:
    """Point a fact to a named field in its originating experiment row."""
    sha = f" @ {run.get('git_sha')}" if run.get("git_sha") else ""
    return f"{run.log} / {run.id} / {field}{sha}"


def metric_evidence(run: Run) -> str:
    """Attach a logged validation or CV metric without implying causation."""
    values = [f"{label} {run.get(key)}" for key, label in (
        (RECALL, "val recall @ 1% FPR"), ("val_pr_auc", "val PR-AUC"),
        ("cv_pr_auc", "CV PR-AUC")) if number(run.get(key)) is not None]
    return "; ".join(values) or "Metric unavailable"


def fact_rows(runs: list[Run], tables: Path, manifest: Path | None) -> list[Row]:
    """Build sourced implementation settings and observed per-run facts."""
    import yaml

    from training.classical import RunConfig, build_classifier, build_vectorizer
    from training.metrics import TARGET_FPR, THRESHOLD_POLICY
    from training.qwen_encoder import DEFAULT_QWEN_CONFIG

    classical_cfg, tuning_cfg, head_cfg = ("training/configs/" + name + ".yaml"
                                             for name in ("classical", "tuning", "qwen_head"))
    classical = yaml.safe_load((ROOT / classical_cfg).read_text(encoding="utf-8"))
    head = yaml.safe_load((ROOT / head_cfg).read_text(encoding="utf-8"))
    tuning = yaml.safe_load((ROOT / tuning_cfg).read_text(encoding="utf-8"))
    vectorizer = code_ref("training/classical.py", "build_vectorizer")
    classifier = code_ref("training/classical.py", "build_classifier")
    threshold = code_ref("training/metrics.py", "threshold_at_fpr")
    encoder = code_ref("training/qwen_encoder.py", "DEFAULT_QWEN_CONFIG")
    fit_head = code_ref("training/train_head.py", "fit_head")
    head_arch = code_ref("training/head.py", "build_head")
    defaults = "Code/configuration default"
    no_ablation = "No isolated validation ablation logged"
    facts = []

    def add(scope: str, parameter: str, value: Any, setting: str, evidence: str, support: Any) -> None:
        """Append a fact with both a setting reference and an evidence reference."""
        if value is None or value == "":
            return
        if isinstance(value, (bool, dict, list, tuple)):
            value = json.dumps(value, sort_keys=True)
        facts.append(dict(zip(FACTS, (scope, parameter, value, setting, evidence, support))))

    def design(parameter: str, value: Any, setting: str, evidence: str = defaults,
               support: Any = no_ablation) -> None:
        """Record configured behavior separately from measured DEV and real results."""
        add("CONFIG", parameter, value, setting, evidence, support)

    design("Seed", classical["seed"], f"{classical_cfg}#seed",
           f"{tuning_cfg}#seed; {head_cfg}#seed; PLAN.md §6.7", "Fixed project seed")
    design("Threshold policy", THRESHOLD_POLICY, threshold, "PLAN.md §6.5", f"Validation FPR cap {TARGET_FPR:.0%}")
    design("Primary metric", "Recall at the fixed validation threshold", threshold, "PLAN.md §6.5",
           f"Validation FPR cap {TARGET_FPR:.0%}")
    design("Selection priority", "Validation recall @ 1% FPR, PR-AUC, p95 latency",
           code_ref("training/select_best.py", "rank"), "PLAN.md §7.4", "Classical grid winners in tables/comparison.md")
    design("Inputs", "Full raw Markdown or HTML in the model view",
           code_ref("training/classical.py", "train_one"), "PLAN.md §6.2–6.3", "Two text views")
    design("Output score", "Class 1 score, 0 to 1", code_ref("training/detector_base.py", "score"),
           "PLAN.md §6.3", "One score per page")
    design("Output labels", "0 benign, 1 injection; score ≥ stored threshold",
           code_ref("training/detector_base.py", "predict"), "PLAN.md §6.2–6.3", "Two labels")
    design("Classical text cutting", "None", code_ref("training/classical.py", "train_one"),
           "PLAN.md §7.1", "Full input")
    design("Dataset split group", "Pairs linked by shared title, benign_task or identical page text",
           code_ref("data/prepare.py", "connected_groups"), "PLAN.md §6.2", "Metadata for grouping only")
    design("Augmentation scope", "Training only; original rows plus added rows",
           f"{classical_cfg}#grid.augmentation", "PLAN.md §6.2", "Augmentation deltas in tables/ablations.md")
    design("Tuning splitter", "GroupKFold", code_ref("training/tune.py", "make_folds"), "PLAN.md §7.1")
    design("Tuning folds", tuning["folds"], f"{tuning_cfg}#folds", "PLAN.md §7.1")
    design("Tuning CV grouping", "Pair or source pair; merge shared grouping fields when available",
           code_ref("training/tune.py", "cv_groups"), "PLAN.md §7.1", "Grouping field names only")
    design("Tuning selection metric", "Mean CV PR-AUC", code_ref("training/tune.py", "best_trials"),
           "PLAN.md §7.1", "CV scores and observed search ranges in tables/tuning.md")
    design("Classical timing sample", classical["latency_sample"], f"{classical_cfg}#latency_sample",
           code_ref("training/train.py", "measure_latency"), "Maximum batch-one validation pages timed")

    for name, settings in classical["features"].items():
        model = build_vectorizer(settings)
        options = model.named_steps["idf"].get_params() if hasattr(model, "named_steps") else model.get_params()
        for key in (*FEATURE_PARAMS, "sublinear_tf", "norm"):
            value = settings.get(key, options.get(key))
            if value is None and name == "char" and key in {"max_features", "min_df"}:
                value = "No filter in untuned hashing; column filter in tuned refit"
            where = f"{classical_cfg}#features.{name}.{key}" if key in settings else vectorizer
            design(f"{name} TF-IDF {key}", value, where)

    for name, settings in classical["models"].items():
        estimator = build_classifier(RunConfig(name, "word", "markdown", model_params=settings))
        for key in MODEL_PARAMS:
            design(f"{name} {key}", settings.get(key), f"{classical_cfg}#models.{name}.{key}")
        if name in {"logreg", "svm"}:
            inner = estimator if name == "logreg" else estimator.estimator
            design(f"{name} class_weight", inner.class_weight, classifier)
            design(f"{name} loss", getattr(inner, "loss", "log loss"), classifier,
                   "Pinned scikit-learn estimator; training/requirements.txt")
        if name == "svm":
            design("SVM calibration method", estimator.method + " (Platt scaling)", classifier,
                   f"{classical_cfg}#models.svm.calibration_folds", "Grouped by pair when enough groups")
    design("Logistic L2 regularization", "scikit-learn alpha = 1 / C; l1_ratio = 0", classifier)

    for key, value in DEFAULT_QWEN_CONFIG.items():
        design(f"Qwen {key}", value, encoder, "PLAN.md §7.2")
    budget = DEFAULT_QWEN_CONFIG["max_tokens"] - int(DEFAULT_QWEN_CONFIG["append_eos"])
    design("Qwen clip rule", f"First {budget // 2} + last {budget - budget // 2} page tokens + EOS when over budget",
           code_ref("training/qwen_encoder.py", "clip_tokens"), encoder, "Configured token budget")
    design("Qwen pooling definition", "Last-layer state at final real token (EOS); mean over page tokens and EOS",
           code_ref("training/qwen_encoder.py", "forward"), "PLAN.md §7.2", "Both poolings exclude padding")
    design("Qwen head architecture", "LayerNorm → Linear(h, width) → GELU → Dropout → Linear(width, 1)",
           head_arch, f"{head_cfg}#head", "One logit per page")
    design("Qwen logistic ablation architecture", "LayerNorm → Linear(h, 1)", head_arch,
           f"{head_cfg}#ablations.head", "One logit per page")
    design("Qwen output activation", "Sigmoid", code_ref("training/detector.py", "QwenHeadDetector"),
           "PLAN.md §7.2", "One score per page")
    design("Qwen loss", "BCEWithLogitsLoss", fit_head, "PLAN.md §7.2")
    design("Qwen pos_weight rule", "n_benign / n_injected; 1.0 fallback for a single class", fit_head,
           "PLAN.md §7.2", "Actual run weights below when logged")
    design("Qwen optimizer", "AdamW", fit_head, "PLAN.md §7.2")
    design("Qwen early stopping rule", "Strict improvement in validation PR-AUC; restore best weights",
           fit_head, f"{head_cfg}#train.patience", f"{head['train']['patience']} epochs without improvement")
    for section, keys in (("head", HEAD_PARAMS), ("train", TRAIN_PARAMS)):
        for key in keys:
            design(f"Qwen {section}.{key}", head[section].get(key), f"{head_cfg}#{section}.{key}")

    observed = set()
    for run in runs:
        if run.stage != "cv":
            if number(run.get("threshold")) is not None:
                add(run.scope, f"Threshold · {run.id}", run.get("threshold"), threshold,
                    run_ref(run, "threshold"), f"val FPR {run.get('val_fpr') or 'unavailable'}; {metric_evidence(run)}")
            for key in ("n_train", "n_val"):
                count = run.get(key)
                identity = (run.tag, key, count, run.get("augmentation"))
                if number(count) is None or identity in observed:
                    continue
                observed.add(identity)
                add(run.scope, f"{run.tag} {key} ({run.get('augmentation') or 'unspecified'})", count,
                    f"{run.log}#{key}", run_ref(run, key), "Pages")
        for section, keys in (("feature_params", FEATURE_PARAMS), ("model_params", MODEL_PARAMS),
                              ("head", HEAD_PARAMS), ("train", TRAIN_PARAMS)):
            if run.stage == "cv":
                continue
            for key in keys:
                value = mapping(run.params.get(section)).get(key)
                owner = {"feature_params": run.get("features"), "model_params": run.get("model")}.get(section, run.id)
                identity = (run.tag, owner, run.stage, section, key, repr(value))
                if value is None or identity in observed:
                    continue
                observed.add(identity)
                add(run.scope, f"{owner} / {run.stage} · {key}", value,
                    f"{run.log}#params_json.{section}.{key}", run_ref(run, f"params_json.{section}.{key}"),
                    metric_evidence(run))
        for key in ("seed", "folds", "grouping", "n_train_pairs", "base_model", "revision", "policy", "max_tokens",
                    "feature_kind", "pos_weight", "best_epoch", "epochs_run"):
            value = run.params.get(key)
            # Keep the distinct head settings for each trained variant and cohort-wide shared facts once.
            owner = run.id if is_head(run) else (run.tag, run.get("augmentation"))
            identity = (owner, key, str(value))
            if value is None or identity in observed:
                continue
            observed.add(identity)
            add(run.scope, f"{run.id if is_head(run) else run.tag} · {key}", value,
                f"{run.log}#params_json.{key}", run_ref(run, f"params_json.{key}"), metric_evidence(run))

    cv_rows = tuning_rows(runs, grid_runs(runs))
    by_id = {run.id: run for run in runs}
    for row in cv_rows:
        best = by_id.get(row.get("tuned_run_id") or row.get("best_trial_id"))
        if best is None:
            continue
        for key, value in trial_params(best).items():
            add(best.scope, f"{row['config']} · selected {key}", value, code_ref("training/tune.py", "best_trials"),
                run_ref(best, "params_json"), metric_evidence(best))

    placeholder = tables / "v0/model_card.json"
    card = read_json(placeholder)
    if card:
        metrics = mapping(card.get("val_metrics"))
        params = mapping(card.get("params"))
        where = source(placeholder)
        evidence = f"{where} / v0 @ {card.get('git_sha', 'unavailable')}"
        add("PUBLIC V0", "Threshold · v0", card.get("threshold"), f"{where}#threshold", evidence,
            f"val FPR {metrics.get('fpr', 'unavailable')}; val recall @ 1% FPR {metrics.get('recall_at_1fpr', 'unavailable')}")
        for key, value in (("n_train", params.get("n_train")), ("n_val", metrics.get("n")),
                           ("val label 0", metrics.get("n_neg")), ("val label 1", metrics.get("n_pos"))):
            add("PUBLIC V0", f"v0 {key}", value, f"{where}#val_metrics / params", evidence, "Pages")

    for path in sorted(tables.glob("laya/*/run_info.json")):
        info = read_json(path)
        run = by_id.get(info.get("run_id"))
        if not run:
            continue
        for key, label in (("n_neg", "val label 0"), ("n_pos", "val label 1")):
            add(run.scope, f"{run.tag} {label}", mapping(info.get("metrics")).get(key),
                f"{source(path)}#metrics.{key}", f"{run.id} @ {info.get('git_sha', 'unavailable')}", "Pages")
        n_benign = number(mapping(info.get("metrics")).get("n_neg"))
        if n_benign is not None:
            add(run.scope, f"{run.tag} allowed validation false positives",
                int(n_benign * Decimal(str(TARGET_FPR))), threshold, f"{source(path)}#metrics.n_neg",
                f"{n_benign} benign pages at FPR cap {TARGET_FPR:.0%}")
        for key in ("window", "stride", "batch_size", "seconds_per_window", "windows_per_page_median"):
            add(run.scope, f"{run.id} · {key}", run.params.get(key), f"{run.log}#params_json.{key}",
                run_ref(run, f"params_json.{key}"), metric_evidence(run))

    if manifest and manifest.is_file():
        payload = read_json(manifest)
        files = mapping(payload.get("files"))
        for split in ("train", "train_augmented", "val"):
            data = mapping(files.get(f"{split}.parquet"))
            for label, value in (("rows", data.get("rows")), ("pairs", data.get("pairs")),
                                 ("label 0", mapping(data.get("labels")).get("0")),
                                 ("label 1", mapping(data.get("labels")).get("1"))):
                add("MANIFEST", f"{split} {label}", value, f"{source(manifest)}#files.{split}.parquet",
                    f"{source(manifest)} @ {payload.get('git_sha', 'unavailable')}", "Aggregate split counts")

    for path in sorted(tables.glob("selection_*.json")):
        selection = read_json(path)
        winner = by_id.get(selection.get("winner"))
        if winner:
            add(winner.scope, f"Selected model · {selection.get('name', path.stem)}", winner.id,
                f"{source(path)}#winner", f"{source(path)} @ {selection.get('git_sha', 'unavailable')}",
                metric_evidence(winner))
    return facts


def git_revision() -> str:
    """Identify the commit containing the generator, ignoring snapshot-only commits."""
    try:
        result = subprocess.run(["git", "log", "-1", "--format=%H", "--", "training/factsheet.py"],
                                cwd=ROOT, check=True, capture_output=True, text=True)
        return result.stdout.strip() or "uncommitted"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def md_cell(value: Any, column: str = "") -> str:
    """Format a single Markdown cell without changing the CSV's numeric precision."""
    if value is None or value == "":
        return "—"
    if "auc" in column or "recall" in column or column in {"val_fpr", "val_precision", "val_f1", "threshold"}:
        parsed = number(value)
        if parsed is not None:
            value = parsed
    if isinstance(value, Decimal):
        value = f"{value:.6f}"
    return str(value).replace("|", "&#124;").replace("\r", "").replace("\n", " ")


def table_md(columns: tuple[str, ...], rows: list[Row]) -> str:
    """Render a Markdown table with stable column order."""
    headings = [LABELS.get(key, key.replace("_", " ").capitalize()) for key in columns]
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        cells = (md_cell(row.get(key), key) for key in columns)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_table(folder: Path, name: str, columns: tuple[str, ...], rows: list[Row], sha: str,
                caption: str) -> None:
    """Write a CSV with provenance and a Markdown companion grouped by data cohort."""
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, (*columns, *TABLE_PROVENANCE[name], "generator_git_sha"), lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, "generator_git_sha": sha} for row in rows)

    parts = [f"# {name.capitalize()}", f"Generator git SHA `{sha}`", caption]
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.get("scope", ""), row.get("data_tag", "")].append(row)
    for (scope, tag), bucket in sorted(buckets.items()):
        if scope:
            parts.append(f"## {SCOPES[scope]}" + (f" · `{tag}`" if tag else ""))
        if len(bucket) == 1 and not any(bucket[0].get(key) for key in ("run_id", "config", "contrast")):
            parts.append(bucket[0]["status"])
        else:
            shown = tuple(key for key in columns if key not in IDENTITY)
            parts.append(table_md(shown, bucket))
    (folder / f"{name}.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def write_outline(path: Path, comparison: list[Row], ablations: list[Row],
                  tuning: list[Row], sha: str) -> None:
    """Write headings and evidence/open-question bullets for the human author."""
    winners = [row for row in comparison if row.get("winner")]
    tuned = [row for row in tuning if row.get("delta_recall") is not None]
    matched_baselines = [row for row in ablations if row["ablation"] == "Outside baseline"
                         and row.get("delta_recall") is not None]
    data_gaps = [f"{scope} {name}" for scope, name in sorted({
        (row["scope"], row["ablation"]) for row in ablations if row.get("status") and row["scope"] != PILOT
    })]
    sections = [
        "# Write-up outline",
        f"- Evidence available — generator git SHA `{sha}`",
        "## Related Work",
        "- Evidence available — PLAN.md §17 references, BrowseSafe-Guard window scoring, TF-IDF baselines",
        "- Evidence available — tables/ablations.md, keyword, Sentinel-Laya and public zero-shot pilot",
        *[f"- Evidence available — {row['scope']} `{row['run_id']}` vs `{row['reference_run_id']}`, "
          f"Δ validation recall {md_cell(row['delta_recall'])}" for row in matched_baselines],
        "- Open questions — paper citations, training-domain comparability, one-pass classifier positioning",
        "## Methods",
        "- Evidence available — facts.md, input views, TF-IDF, grouped splits, Qwen token budget, head settings",
        "- Evidence available — tables/tuning.md, GroupKFold, observed ranges, CV PR-AUC, matched refits",
        *[f"- Evidence available — {row['scope']} `{row['tuned_run_id']}`, CV PR-AUC "
          f"{row['tuned_cv_pr_auc']}, Δ validation recall {md_cell(row['delta_recall'])}" for row in tuned],
        "- Open questions — final split sizes, actual head settings, selected model and threshold",
        "## CRISP-DM Modeling",
        "- Evidence available — tables/comparison.md, model × features × view × training set",
        *[f"- Evidence available — {row['scope']} `{row['run_id']}`, matrix winner, "
          f"validation recall @ 1% FPR {md_cell(row[RECALL], RECALL)}" for row in winners],
        "- Evidence available — tables/ablations.md, matched reference runs and learning-curve points",
        "- Open questions — remaining ablations, deferred alternatives, evidence for decisions",
        *([f"- Open questions — missing or unmatched observations in {', '.join(data_gaps)}"] if data_gaps else []),
        "## App design decisions",
        "- Evidence available — facts.md, parameters, validation thresholds, data sizes and metric sources",
        "- Evidence available — tables/comparison.md, p50/p95 latency; tables/tuning.md, tuned hyperparameters",
        "- Open questions — final app model, P2-08 selection log, end-to-end latency on deployment hardware",
    ]
    lines = [f"\n{line}\n" if line.startswith("## ") else line for line in sections]
    lines.insert(1, "")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Generate the local tables, facts, and outline without loading pages or models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=RESULTS / "experiments.csv",
                        help="shared CSV; optional logs are discovered beside it")
    parser.add_argument("--out", type=Path, default=RESULTS / "writeup", help="output directory")
    parser.add_argument("--manifest", type=Path,
                        help="local aggregate split manifest (train/val only; auto-detected for the shared log)")
    args = parser.parse_args(argv)
    if not args.experiments.is_file():
        parser.error(f"experiment log does not exist: {args.experiments}")

    runs = read_runs(args.experiments)
    grid = grid_runs(runs)
    log_dir = args.experiments.parent
    comparison = comparison_rows(grid)
    ablations = ablation_rows(runs, grid, log_dir / "pilot/metrics.csv")
    tuning = tuning_rows(runs, grid)
    manifest = args.manifest
    if manifest is None and args.experiments.resolve() == ROOT / RESULTS / "experiments.csv":
        manifest = ROOT / "data/processed/manifest.json"
    facts = fact_rows(runs, log_dir, manifest)
    sha = git_revision()
    folder = args.out / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    write_table(folder, "comparison", COMPARISON, comparison, sha,
                "Untuned classical grid · highest recall @ 1% FPR first, then PR-AUC, p95 latency, run ID. "
                "`none` = original training data. Producer logs and git SHAs in the CSV.")
    write_table(folder, "ablations", ABLATIONS, ablations, sha,
                "Δ recall = variant − reference (fraction scale). Baseline reference: highest-ranked classical "
                "run for the same validation cohort and text view. Learning-curve reference: matched 100% run. "
                "Producer logs and git SHAs in the CSV.")
    write_table(folder, "tuning", TUNING, tuning, sha,
                "Observed trial ranges. CV pair cap 0 = all available training pairs. Untuned CV requires a "
                "logged score or a matching full-size trial with the untuned settings. Producer logs and git SHAs in the CSV.")
    (args.out / "facts.md").write_text(
        f"# Parameter facts\n\nGenerator git SHA `{sha}`\n\n"
        "CONFIG = implementation defaults or project contract. DEV = BrowseSafe++ file 0. "
        "REAL = logged project split. MANIFEST = optional aggregate split counts.\n\n"
        + table_md(FACTS, facts) + "\n", encoding="utf-8")
    write_outline(args.out / "outline.md", comparison, ablations, tuning, sha)


if __name__ == "__main__":
    main()
