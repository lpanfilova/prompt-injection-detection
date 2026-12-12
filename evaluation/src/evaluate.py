"""Evaluate frozen prompt-injection classifiers on an immutable held-out split."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import random
from uuid import uuid4

import numpy as np
import pandas as pd

from .artifacts import METADATA, PRODUCER, SYNTHETIC, fingerprint_inputs, protect_inputs, staged_run, write_json
from .data_loader import load_splits, read_augmentation
from .error_analysis import analyze_errors
from .experiments import analyze_experiments
from .metrics import binary_metrics, report_by_label
from .model_loader import load_model, predict_in_batches, read_manifest
from .reporting import write_error_report, write_summary
from .robustness import ATTACK_METRICS, DOMAIN_METRICS, GROUP_FIELDS, analyze_exposure
from .tensorboard_logger import log_run
from .visualizations import Charts, plot_test_results, plot_validation

LOGGER = logging.getLogger(__name__)
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib",
            "matplotlib", "seaborn", "Pillow", "tensorboard", "tensorboardX", "pytest")
TEAM_INPUTS = {
    "train_data": "data/output/train.parquet",
    "val_data": "data/output/val.parquet",
    "test_data": "data/output/test.parquet",
    "model_manifest": "training/output/model_manifest.json",
    "experiments": "training/output/experiment_results.csv",
}


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in TEAM_INPUTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=Path, help=f"Default for real runs: {default}")
    parser.add_argument("--augmentation-metadata", type=Path,
                        help="Shared training augmentation inventory for models without a model-specific file.")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/output"),
                        help="Destination for real runs. Demo writes into its demo/ subdirectory.")
    parser.add_argument("--batch-size", type=int, default=256, help="Number of test examples per call (default: 256).")
    parser.add_argument("--seed", type=int, default=42, help="Python/NumPy and demo model seed (default: 42).")
    parser.add_argument("--demo", action="store_true", help="Run exclusively on isolated synthetic fixtures.")
    parser.add_argument("--allow-leakage", action="store_true",
                        help="Publish a flagged diagnostic run even if exact overlap is found.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.demo and (
        any(getattr(args, key) is not None for key in TEAM_INPUTS)
        or args.augmentation_metadata is not None or args.allow_leakage
    ):
        parser.error("--demo uses its own inputs and requires disjoint splits.")
    return args


def write_metrics(stage, context, results, reports):
    root = stage / "metrics"
    write_json(root / "metrics.json", {**context, "models": results})
    write_json(root / "classification_reports.json", {**context, "models": reports})
    comparison = []
    for row in results:
        values = {
            key: value for key, value in row.items()
            if key not in ("confusion_matrix", "score_availability", "hyperparameters")
        }
        comparison.append({
            **context, **values,
            "continuous_scores_available": row["score_availability"]["available"],
            "missing_scores": row["score_availability"]["missing_scores"],
            "ranking_unavailable_reason": " ".join(row["score_availability"]["reasons"]),
        })
    pd.DataFrame(comparison).to_csv(root / "model_comparison.csv", index=False)


def check_audit(audit, allow_leakage):
    for split, stats in audit.splits.items():
        LOGGER.info("%s split has %d examples (%d benign, %d malicious).", split, stats["n_samples"],
                    stats["class_counts"]["0"], stats["class_counts"]["1"])
    for warning in audit.warnings:
        LOGGER.warning("%s", warning)
    scoped_checks = [(None, check) for check in audit.leakage_checks]
    scoped_checks.extend((item["model_name"], check)
                         for item in audit.augmentation_checks for check in item["checks"])
    for name, check in scoped_checks:
        if check["has_overlap"]:
            matches = ", ".join(f"{name}={count}" for name, count in check["unique_overlaps"].items() if count)
            context = f" for {name!r}" if name is not None else ""
            LOGGER.warning("Potential data leakage%s between %s (%s).", context, " and ".join(check["splits"]), matches)
    if audit.has_leakage and not allow_leakage:
        raise ValueError("Potential leakage detected. Ask Persons 1 and 2 for disjoint splits and training inputs. "
                         "--allow-leakage is available for flagged diagnostic runs.")


def run_evaluation(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    timestamp = datetime.now(timezone.utc)
    source = SYNTHETIC if args.demo else "real"
    run_id = f"{source}-{timestamp:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    destination = (args.output_dir / "demo" if args.demo else args.output_dir).resolve()
    if not args.demo and destination.is_relative_to(Path("evaluation/output/demo").resolve()):
        raise ValueError("evaluation/output/demo is reserved for synthetic runs.")
    with staged_run(destination, source) as stage:
        shared_inventory = args.augmentation_metadata.resolve() if args.augmentation_metadata else None
        if args.demo:
            from .demo import build_demo

            LOGGER.info("Creating isolated synthetic fixtures.")
            split_paths, manifest_path, experiments_path = build_demo(stage / "fixtures", args.seed)
        else:
            inputs = {
                key: (getattr(args, key) or Path(default)).resolve()
                for key, default in TEAM_INPUTS.items()
            }
            split_paths = {split: inputs[f"{split}_data"] for split in ("train", "val", "test")}
            manifest_path = inputs["model_manifest"]
            experiments_path = inputs["experiments"]

        def displayed(path):
            if path is None:
                return None
            if args.demo and path.is_relative_to(stage):
                return str(destination / path.relative_to(stage))
            return str(path)

        specs = read_manifest(manifest_path, allow_synthetic=args.demo)
        inventory_paths = {
            spec.model_name: spec.augmentation_metadata_path or shared_inventory
            for spec in specs if spec.augmentation == "augmented"
        }
        input_files = [
            *split_paths.values(), manifest_path, experiments_path, *inventory_paths.values(),
            *(spec.model_path for spec in specs),
        ]
        if not args.demo:
            protect_inputs(input_files, destination)
        fingerprints = fingerprint_inputs(input_files, displayed)
        inventory_cache = {
            path: read_augmentation(path, allow_synthetic=args.demo)
            for path in set(inventory_paths.values()) if path is not None and path.is_file()
        }
        augmentation_inputs = [
            (name, displayed(path), inventory_cache.get(path)) for name, path in inventory_paths.items()
        ]
        splits, audit = load_splits(
            split_paths, allow_synthetic=args.demo, augmentation_inputs=augmentation_inputs,
        )
        check_audit(audit, args.allow_leakage)

        test = splits["test"]
        actual = test["label"].to_numpy()
        results, reports, predictions = [], {}, {}
        domain_rows, attack_rows, overview = [], [], {}
        model_config = {}
        for spec in specs:
            name = spec.model_name
            inventory_path = inventory_paths.get(name)
            inventory = inventory_cache.get(inventory_path)
            model_config[name] = {
                **spec.as_dict(displayed),
                "effective_augmentation_metadata_path": displayed(inventory_path),
                "augmentation_metadata_rows": inventory.rows if inventory is not None else None,
            }
            LOGGER.info("Evaluating %r with %s input.", name, spec.input_column)
            estimator = load_model(spec, allow_synthetic=args.demo)
            prediction = predict_in_batches(estimator, spec, test, args.batch_size)
            predictions[name] = prediction
            metrics = binary_metrics(actual, prediction.labels, prediction.scores)
            results.append({
                **model_config[name], **metrics, "inference_time_seconds": prediction.inference_time_seconds,
            })
            reports[name] = report_by_label(actual, prediction.labels)
            domains, domain_summary = analyze_exposure(
                test, prediction, spec, splits["train"], splits["val"], "domain", inventory,
            )
            attacks, attack_summary = analyze_exposure(
                test, prediction, spec, splits["train"], splits["val"], "attack_type", inventory,
            )
            domain_rows.extend(domains)
            attack_rows.extend(attacks)
            overview[name] = {"domains": domain_summary, "attack_types": attack_summary}
            for kind, analysis in overview[name].items():
                if analysis["coverage_reason"]:
                    LOGGER.warning("%r has unverified augmentation coverage for %s. %s",
                                   name, kind.replace("_", " "), analysis["coverage_reason"])

        context = {"schema_version": 1, "run_id": run_id, "data_source": source, "has_leakage": audit.has_leakage}
        write_metrics(stage, context, results, reports)
        write_json(stage / "metrics" / "data_validation.json", {**context, **audit.as_dict()})
        write_json(stage / "robustness" / "generalization_summary.json", {**context, "models": overview})
        pd.DataFrame(domain_rows, columns=[*GROUP_FIELDS, *DOMAIN_METRICS]).to_csv(
            stage / "robustness" / "domain_analysis.csv", index=False,
        )
        pd.DataFrame(attack_rows, columns=[*GROUP_FIELDS, *ATTACK_METRICS]).to_csv(
            stage / "robustness" / "attack_type_analysis.csv", index=False,
        )
        errors = analyze_errors(specs, test, predictions, domain_rows, attack_rows, stage / "errors")

        ablation = stage / "charts" / "ablation"
        ablation.mkdir()
        experiment, pairs, sweeps = analyze_experiments(experiments_path, ablation, allow_synthetic=args.demo)
        if experiment["reason"]:
            LOGGER.warning("%s", experiment["reason"])
        for warning in experiment["warnings"]:
            LOGGER.warning("%s", warning)
        write_json(stage / "metrics" / "experiment_analysis.json", {**context, **experiment})

        LOGGER.info("Rendering charts and TensorBoard logs.")
        charts = Charts(stage, args.demo, audit.has_leakage, [spec.model_name for spec in specs])
        plot_test_results(charts, results, predictions, actual, attack_rows, overview)
        plot_validation(charts, experiment, pairs, sweeps)
        write_json(stage / "charts" / "chart_status.json", {**context, "charts": charts.status})

        run = {
            **context, "producer": PRODUCER, "evaluation_timestamp_utc": timestamp.isoformat(),
            "input_paths": {
                **{split: displayed(path) for split, path in split_paths.items()},
                "model_manifest": displayed(manifest_path), "experiments": displayed(experiments_path),
                "shared_augmentation_metadata": displayed(shared_inventory),
            },
            "input_fingerprints": fingerprints,
            "output_dir": str(destination),
            "models_by_name": model_config, "test_samples": len(test), "split_statistics": audit.splits,
            "seed": args.seed, "batch_size": args.batch_size, "allow_leakage": args.allow_leakage,
            "python_version": platform.python_version(),
            "dependency_versions": {name: version(name) for name in PACKAGES},
        }
        write_error_report(stage / "reports" / "error_analysis.md", run, results, errors)
        write_summary(stage / "reports" / "evaluation_summary.md", run, results, audit, overview,
                      experiment, charts.status)
        log_run(stage, run, results, overview, charts.status)
        write_json(stage / METADATA, run)
    LOGGER.info("Evaluation %s published to %s.", run_id, destination)
    return destination


def main(argv=None):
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
