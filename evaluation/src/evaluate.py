"""Report a frozen team model on validation or test, or analyze recorded pilot predictions."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import random
import subprocess
from uuid import uuid4

import numpy as np
import pandas as pd

from .artifacts import METADATA, PRODUCER, SYNTHETIC, fingerprint_inputs, protect_inputs, staged_run, write_json
from .data_loader import load_splits, read_augmentation
from .error_analysis import analyze_errors
from .experiments import analyze_experiments
from .metrics import binary_metrics, operating_metrics, report_by_label
from .model_loader import load_model, local_path, predict_in_batches, read_detector_spec, read_manifest
from .pilot import (
    GROUPS_UNAVAILABLE, RESULT_FILES, VALIDATION_FILES, read_pilot_model, read_pilot_results, read_recorded_validation,
)
from .reporting import write_error_report, write_summary
from .robustness import ATTACK_METRICS, DOMAIN_METRICS, GROUP_FIELDS, analyze_exposure
from .tensorboard_logger import log_run
from .visualizations import Charts, plot_test_results, plot_validation

LOGGER = logging.getLogger(__name__)
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib",
            "matplotlib", "seaborn", "Pillow", "tensorboard", "tensorboardX", "pytest")
TEAM_INPUTS = {
    "train_data": "data/processed/train.parquet",
    "val_data": "data/processed/val.parquet",
    "test_data": "data/processed/test.parquet",
    "model_manifest": "training/output/model_manifest.json",
    "experiments": "training/results/experiments.csv",
}
OBSERVATION_FIELDS = ("latency_ms", "n_chars", "used_chars", "char_truncated", "n_tokens", "token_truncated", "truncated")


def parse_args(argv):
    """Select one input mode and require a freeze attestation for final test."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in TEAM_INPUTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=Path, help=f"Default for team runs: {default}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run exclusively on isolated synthetic fixtures.")
    mode.add_argument("--pilot-results", type=Path, help="Directory containing Person 2's recorded pilot CSVs and config.")
    mode.add_argument("--recorded-validation", type=Path, help="Directory containing a model card and val predictions.csv.")
    mode.add_argument("--pilot-model-dir", type=Path, help="Team-data Run A bundle for live validation.")
    parser.add_argument("--models", help="Comma-separated local model-card directories or names under models/.")
    parser.add_argument("--split", choices=("val", "test"), help="Team split to score (default: val).")
    parser.add_argument("--confirm-frozen", action="store_true",
                        help="Attest that Person 2 froze the models and thresholds before final test.")
    parser.add_argument("--augmentation-metadata", type=Path, help="Shared inventory for augmented models.")
    parser.add_argument("--output-dir", "--out", type=Path,
                        help="Default: evaluation/output/{val,test,recorded-val,pilot,demo}.")
    parser.add_argument("--batch-size", type=int, default=256, help="Raw pages per inference call (default: 256).")
    parser.add_argument("--seed", type=int, default=42, help="Python/NumPy and demo model seed (default: 42).")
    parser.add_argument("--allow-leakage", action="store_true", help="Publish flagged diagnostics for overlapping splits.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.demo or args.pilot_results is not None or args.recorded_validation is not None:
        if (any(getattr(args, key) is not None for key in TEAM_INPUTS)
                or args.augmentation_metadata is not None or args.allow_leakage
                or args.split is not None or args.confirm_frozen or args.models is not None):
            parser.error("Demo and recorded results use their own inputs, split, and fixed cutoff settings.")
        args.split = "test" if args.demo else "pilot" if args.pilot_results is not None else "val"
    else:
        args.split = args.split or "val"
        if args.models is not None and (args.model_manifest is not None or args.pilot_model_dir is not None):
            parser.error("--models supplies its own model cards. Choose one model input method.")
        if args.pilot_model_dir is not None and (args.split != "val" or args.model_manifest is not None):
            parser.error("--pilot-model-dir is a validation-only adapter and supplies its own model configuration.")
        if args.split == "test" and not args.confirm_frozen:
            parser.error("Final --split test requires --confirm-frozen after Person 2 freezes the configuration.")
        if args.split == "val" and args.confirm_frozen:
            parser.error("--confirm-frozen applies to --split test.")
    return args


def write_metrics(stage, context, results, reports, frame, predictions):
    """Write model summaries and per-page records for independent review."""
    root = stage / "metrics"
    write_json(root / "metrics.json", {**context, "models": results})
    write_json(root / "classification_reports.json", {**context, "models": reports})
    comparison, entries = [], []
    for row in results:
        values = {key: value for key, value in row.items()
                  if key not in ("confusion_matrix", "score_availability", "hyperparameters")}
        comparison.append({
            **context, **values,
            "continuous_scores_available": row["score_availability"]["available"],
            "missing_scores": row["score_availability"]["missing_scores"],
            "ranking_unavailable_reason": " ".join(row["score_availability"]["reasons"]),
        })
        prediction = predictions[row["model_name"]]
        entries.append(frame.loc[:, ["entry_id", "pair_id", "label"]].assign(
            run_id=row["model_name"], split=context["evaluation_split"], data_source=context["data_source"],
            evaluation_run_id=context["run_id"], git_sha=context["git_sha"],
            threshold=row["threshold"] if row["threshold"] is not None else np.nan,
            score=prediction.scores if prediction.scores is not None else np.nan, prediction=prediction.labels,
            **{key: prediction.page_details.get(key) for key in OBSERVATION_FIELDS},
        ))
    pd.DataFrame(comparison).to_csv(root / "model_comparison.csv", index=False)
    pd.concat(entries, ignore_index=True).to_csv(root / "predictions.csv", index=False)


def check_audit(audit, allow_leakage):
    """Report the overlap evidence and block ordinary runs on a match."""
    for split, stats in audit.splits.items():
        LOGGER.info("%s split has %d examples (%d benign, %d malicious).", split, stats["n_samples"],
                    stats["class_counts"]["0"], stats["class_counts"]["1"])
    for warning in audit.warnings:
        LOGGER.warning("%s", warning)
    scoped = [(None, check) for check in audit.leakage_checks]
    scoped.extend((item["model_name"], check) for item in audit.augmentation_checks for check in item["checks"])
    for name, check in scoped:
        if check["has_overlap"]:
            matches = ", ".join(f"{field}={count}" for field, count in check["unique_overlaps"].items() if count)
            context = f" for {name!r}" if name is not None else ""
            LOGGER.warning("Potential data leakage%s between %s (%s).", context, " and ".join(check["splits"]), matches)
    if audit.has_leakage and not allow_leakage:
        raise ValueError("Potential leakage detected. Ask Persons 1 and 2 for disjoint splits and training inputs. "
                         "--allow-leakage is available for flagged diagnostic runs.")


def split_paths_for(args):
    """Pick one layout for all default inputs and keep validation independent of test."""
    names = ("train", "val", "test") if args.split == "test" else ("train", "val")
    explicit = {name: getattr(args, f"{name}_data") for name in names}
    roots = (Path("data/processed"), Path("data"), Path("data/output"))
    default = next((root for root in roots if all(
        path is not None or (root / f"{name}.parquet").is_file() for name, path in explicit.items()
    )), roots[0])
    if len({path.parent for path in explicit.values() if path is not None}) == 1:
        default = next(path.parent for path in explicit.values() if path is not None)
    return {name: (path or default / f"{name}.parquet").resolve() for name, path in explicit.items()}


def prepare_live(args, stage, destination, display):
    """Load team inputs and run inference using the serialized preprocessing."""
    manifest_path, pilot_config = None, None
    if args.demo:
        from .demo import build_demo

        LOGGER.info("Creating isolated synthetic fixtures.")
        split_paths, manifest_path, experiments_path = build_demo(stage / "fixtures", args.seed)
    else:
        if args.split == "val" and args.test_data is not None:
            LOGGER.info("Validation leaves the supplied test path unopened.")
        split_paths = split_paths_for(args)
        experiments_path = (args.experiments or Path(TEAM_INPUTS["experiments"])).resolve()
        if args.pilot_model_dir is None and args.models is None:
            manifest_path = (args.model_manifest or Path(TEAM_INPUTS["model_manifest"])).resolve()
    input_paths = {**split_paths, "model_manifest": manifest_path, "experiments": experiments_path}
    if args.pilot_model_dir is not None:
        directory = args.pilot_model_dir.resolve()
        spec, pilot_config = read_pilot_model(directory)
        specs = [spec]
        input_paths.update({"pilot_config": directory / "config.json", "pilot_metrics": directory / "metrics.csv"})
    elif args.models is not None:
        directories = []
        for item in args.models.split(","):
            item = item.strip()
            directory = local_path(item, Path.cwd())
            directories.append(directory if directory.is_dir() or Path(item).parent != Path(".")
                               else Path("models") / item)
        specs = [read_detector_spec(directory.resolve()) for directory in directories]
        if len({spec.model_name for spec in specs}) != len(specs):
            raise ValueError("Selected model cards must have unique model names and versions.")
        for index, spec in enumerate(specs):
            for filename in ("model_card.json", "model.joblib", "head.pt", "qwen.json"):
                path = spec.model_path / filename
                if path.is_file():
                    input_paths[f"model_{index}_{filename}"] = path
    else:
        specs = read_manifest(manifest_path, allow_synthetic=args.demo)
    if args.split == "test" and not args.demo and any(spec.hyperparameters.get("placeholder") for spec in specs):
        raise ValueError("Use the public placeholder for validation. Final test requires the frozen team models.")

    shared_inventory = args.augmentation_metadata.resolve() if args.augmentation_metadata else None
    input_paths["shared_augmentation_metadata"] = shared_inventory
    inventory_paths = {spec.model_name: spec.augmentation_metadata_path or shared_inventory
                       for spec in specs if spec.augmentation == "augmented"}
    input_files = [*input_paths.values(), *inventory_paths.values(), *(spec.model_path for spec in specs)]
    if not args.demo:
        protect_inputs(input_files, destination)
    inventory_cache = {
        path: read_augmentation(path, allow_synthetic=args.demo)
        for path in set(inventory_paths.values()) if path is not None and path.is_file()
    }
    inventories = {name: inventory_cache.get(path) for name, path in inventory_paths.items()}
    fingerprints = fingerprint_inputs(input_files, display)
    splits, audit = load_splits(
        split_paths, allow_synthetic=args.demo, text_columns=tuple(dict.fromkeys(spec.input_column for spec in specs)),
        require_metadata=pilot_config is None,
        augmentation_inputs=[(name, display(path), inventories[name]) for name, path in inventory_paths.items()],
        clip_limits=[(pilot_config["view"], pilot_config["max_chars"])] if pilot_config else (),
    )
    check_audit(audit, args.allow_leakage)
    if pilot_config:
        used = {value.strip() for value in pilot_config["train_ids"]}
        if not used <= set(splits["train"]["entry_id"]):
            raise ValueError("Pilot train_ids are missing from the supplied team train split.")
        # The pilot selects a subset of training pages. Use only those for exposure claims.
        splits["train"] = splits["train"].loc[splits["train"]["entry_id"].isin(used)]

    target = splits[args.split]
    predictions, model_config = {}, {}
    for spec in specs:
        name = spec.model_name
        inventory = inventories.get(name)
        model_config[name] = {
            **spec.as_dict(display),
            "effective_augmentation_metadata_path": display(inventory_paths.get(name)),
            "augmentation_metadata_rows": inventory.rows if inventory is not None else None,
        }
        LOGGER.info("Evaluating %r on %s with %s input.", name, args.split, spec.input_column)
        estimator = load_model(spec, allow_synthetic=args.demo)
        predictions[name] = predict_in_batches(estimator, spec, target, args.batch_size)
    return specs, target, predictions, model_config, splits, inventories, audit, {
        "input_paths": {name: display(path) for name, path in input_paths.items()},
        "input_fingerprints": fingerprints, "pilot_config": pilot_config,
    }


def evaluation_commit():
    """Record the repository revision when running from a Git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_evaluation(args):
    """Publish one scope-specific evaluation and its artifact completion marker."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    timestamp = datetime.now(timezone.utc)
    source = SYNTHETIC if args.demo else "real"
    run_id = f"{source}-{args.split}-{timestamp:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output_dir or Path("evaluation/output")
    recorded = args.pilot_results is not None or args.recorded_validation is not None
    prediction_source = "recorded" if recorded else "live"
    default_folder = "demo" if args.demo else "recorded-val" if args.recorded_validation is not None else args.split
    destination = (output / default_folder
                   if args.output_dir is None or args.demo else output).resolve()
    if not args.demo and destination.is_relative_to(Path("evaluation/output/demo").resolve()):
        raise ValueError("evaluation/output/demo is reserved for synthetic runs.")
    experiments_path = None
    with staged_run(destination, source, evaluation_split=args.split, prediction_source=prediction_source) as stage:
        def display(path):
            if path is None:
                return None
            if args.demo and path.is_relative_to(stage):
                return str(destination / path.relative_to(stage))
            return str(path)

        if recorded:
            directory = (args.pilot_results or args.recorded_validation).resolve()
            filenames = RESULT_FILES if args.split == "pilot" else VALIDATION_FILES
            files = [directory / name for name in filenames]
            protect_inputs(files, destination)
            pilot = read_pilot_results(directory) if args.split == "pilot" else read_recorded_validation(directory)
            specs, target, predictions, audit = pilot.specs, pilot.frame, pilot.predictions, pilot.audit
            check_audit(audit, False)
            model_config = {spec.model_name: spec.as_dict() for spec in specs}
            splits, inventories = {}, {}
            provenance = {"input_paths": dict(zip(filenames, map(str, files))),
                          "input_fingerprints": fingerprint_inputs(files, display), "pilot_config": pilot.config}
        else:
            specs, target, predictions, model_config, splits, inventories, audit, provenance = prepare_live(
                args, stage, destination, display,
            )
            path = Path(provenance["input_paths"]["experiments"])
            experiments_path = stage / path.relative_to(destination) if args.demo else path

        actual = target["label"].to_numpy()
        results, reports, domain_rows, attack_rows, overview = [], {}, [], [], {}
        for spec in specs:
            name = spec.model_name
            prediction = predictions[name]
            stats = binary_metrics(actual, prediction.labels, prediction.scores)
            operating = operating_metrics(target, prediction, stats, threshold_policy=spec.threshold_policy)
            results.append({**model_config[name], **stats, **operating,
                            "inference_time_seconds": prediction.inference_time_seconds})
            reports[name] = report_by_label(actual, prediction.labels)
            overview[name] = {}
            for kind, column, all_rows in (("domains", "domain", domain_rows),
                                           ("attack_types", "attack_type", attack_rows)):
                if not splits or any(frame[column].notna().sum() == 0 for frame in splits.values()):
                    reason = GROUPS_UNAVAILABLE if not splits else f"{column} metadata is unavailable in a required split."
                    overview[name][kind] = {"status": "unavailable", "reason": reason}
                    continue
                rows, analysis = analyze_exposure(
                    target, prediction, spec, splits["train"], splits["val"], column, inventories.get(name),
                )
                all_rows.extend(rows)
                overview[name][kind] = analysis

        context = {
            "schema_version": 1, "run_id": run_id, "data_source": source, "evaluation_split": args.split,
            "prediction_source": prediction_source,
            "git_sha": evaluation_commit(),
            "is_final_test": source == "real" and args.split == "test" and args.confirm_frozen and not audit.has_leakage,
            "has_leakage": audit.has_leakage,
        }
        write_metrics(stage, context, results, reports, target, predictions)
        write_json(stage / "metrics" / "data_validation.json", {**context, **audit.as_dict()})
        write_json(stage / "robustness" / "generalization_summary.json", {**context, "models": overview})
        pd.DataFrame(domain_rows, columns=[*GROUP_FIELDS, *DOMAIN_METRICS]).to_csv(
            stage / "robustness" / "domain_analysis.csv", index=False,
        )
        pd.DataFrame(attack_rows, columns=[*GROUP_FIELDS, *ATTACK_METRICS]).to_csv(
            stage / "robustness" / "attack_type_analysis.csv", index=False,
        )
        errors = analyze_errors(specs, target, predictions, domain_rows, attack_rows, stage / "errors")

        ablation = stage / "charts" / "ablation"
        ablation.mkdir()
        experiment, pairs, sweeps = analyze_experiments(experiments_path, ablation, allow_synthetic=args.demo)
        if experiment["reason"]:
            LOGGER.warning("%s", experiment["reason"])
        for warning in experiment["warnings"]:
            LOGGER.warning("%s", warning)
        write_json(stage / "metrics" / "experiment_analysis.json", {**context, **experiment})

        LOGGER.info("Rendering charts and TensorBoard logs.")
        charts = Charts(stage, args.demo, audit.has_leakage, [spec.model_name for spec in specs], args.split, recorded=recorded)
        plot_test_results(charts, results, predictions, actual, attack_rows, overview)
        plot_validation(charts, experiment, pairs, sweeps)
        write_json(stage / "charts" / "chart_status.json", {**context, "charts": charts.status})

        pilot_config = provenance["pilot_config"]
        if pilot_config is not None:
            provenance["pilot_config"] = {key: value for key, value in pilot_config.items() if key != "train_ids"}
        run = {
            **context, **provenance, "producer": PRODUCER, "evaluation_timestamp_utc": timestamp.isoformat(),
            "output_dir": str(destination), "models_by_name": model_config, "n_evaluated": len(target),
            "test_samples": len(target) if args.split == "test" else None, "split_statistics": audit.splits,
            "seed": pilot_config.get("seed") if recorded else args.seed,
            "batch_size": 1 if recorded else args.batch_size, "allow_leakage": args.allow_leakage,
            "latency_protocol": ("recorded_warmed_batch_one" if recorded
                                 else "live_batch_one" if args.batch_size == 1 else "live_batched_total"),
            "python_version": platform.python_version(),
            "dependency_versions": {name: version(name) for name in PACKAGES},
        }
        write_error_report(stage / "reports" / "error_analysis.md", run, results, errors)
        write_summary(stage / "reports" / "evaluation_summary.md", run, results, audit, overview, experiment, charts.status)
        log_run(stage, run, results, overview, charts.status)
        write_json(stage / METADATA, run)
    LOGGER.info("Evaluation %s published to %s.", run_id, destination)
    return destination


def main(argv=None):
    """Run the CLI and surface valid failure messages with nonzero exits."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    try:
        run_evaluation(args)
    except (ValueError, OSError, RuntimeError) as exc:
        LOGGER.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
