"""Report a frozen team model on validation or test, or analyze recorded pilot predictions."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import random
from shutil import copyfile, copytree
import subprocess
from uuid import uuid4

import numpy as np
import pandas as pd

from .artifacts import (
    METADATA, PRODUCER, SYNTHETIC, fingerprint_inputs, guard_final_test, protect_inputs, read_json, staged_run,
    validation_event_export, write_json,
)
from .bootstrap import complete_pairs, pair_bootstrap
from .data_loader import (
    BASE_COLUMNS, METADATA_COLUMNS, dataset_scope, load_splits, read_augmentation, read_table, require_columns,
    validate_split,
)
from .error_analysis import analyze_errors
from .experiments import analyze_experiments
from .metrics import binary_metrics, latency_by_length, operating_metrics, performance_by_length, report_by_label
from .model_loader import load_model, model_directory, model_files, predict_in_batches, read_detector_spec, read_manifest
from .pilot import (
    GROUPS_UNAVAILABLE, RESULT_FILES, PilotResults, align_recorded_validation, read_pilot_model, read_pilot_results,
    read_recorded_validation, validation_files,
)
from .provenance import training_coverage_reason, training_hashes, verify_release
from .reporting import write_error_report, write_summary
from .robustness import ATTACK_METRICS, DOMAIN_METRICS, GROUP_FIELDS, analyze_exposure
from .tensorboard_logger import log_run
from .visualizations import (
    Charts, SCOPE_LABELS, bar_comparison, plot_experiment_cost, plot_learning_curve, plot_pair_scores,
    plot_test_results, plot_validation, plot_validation_grid,
)

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib", "lxml",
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
    mode.add_argument("--recorded-validation", type=Path, action="append",
                      help="Directory of trainer validation predictions. Repeat to compare aligned exports.")
    mode.add_argument("--pilot-model-dir", type=Path, help="Team-data Run A bundle for live validation.")
    parser.add_argument("--recorded-card", type=Path, action="append",
                        help="Frozen model card for a recorded input. Supply one per --recorded-validation in order.")
    parser.add_argument("--models", help="Comma-separated trusted directories or local names under training/artifacts/models/.")
    parser.add_argument("--model-root", type=Path, help="Alternative directory for short --models names.")
    parser.add_argument("--fixture-data", action="store_true", help="Use only marked synthetic train/val Parquet splits.")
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
    if args.recorded_card and len(args.recorded_card) != len(args.recorded_validation or []):
        parser.error("Supply one --recorded-card per --recorded-validation.")
    if args.demo or args.pilot_results is not None or args.recorded_validation is not None:
        live_inputs = TEAM_INPUTS.keys() - {"val_data", "experiments"} if args.recorded_validation else TEAM_INPUTS
        if (any(getattr(args, key) is not None for key in live_inputs)
                or args.augmentation_metadata is not None or args.allow_leakage
                or args.split is not None or args.confirm_frozen or args.models is not None or args.fixture_data):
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
        if args.fixture_data and args.split != "val":
            parser.error("--fixture-data applies to validation only.")
    if args.model_root is not None and args.models is None:
        parser.error("--model-root requires --models.")
    return args


def write_metrics(stage, context, results, reports, frame, predictions, bootstrap):
    """Write model summaries and per-page records for independent review."""
    root = stage / "metrics"
    write_json(root / "metrics.json", {**context, "models": results, "bootstrap": bootstrap})
    write_json(root / "classification_reports.json", {**context, "models": reports})
    comparison, entries, latency_groups, length_groups = [], [], [], []
    for row in results:
        values = {key: value for key, value in row.items()
                  if key not in ("confusion_matrix", "score_availability", "hyperparameters", "confidence_intervals")}
        comparison.append({
            **context, **values,
            "continuous_scores_available": row["score_availability"]["available"],
            "missing_scores": row["score_availability"]["missing_scores"],
            "ranking_unavailable_reason": " ".join(row["score_availability"]["reasons"]),
        })
        prediction = predictions[row["model_name"]]
        latency_groups.extend({"model_name": row["model_name"], **group} for group in latency_by_length(prediction))
        length_groups.extend({"model_name": row["model_name"], **group}
                             for group in performance_by_length(frame["label"].to_numpy(), prediction))
        entries.append(frame.loc[:, ["entry_id", "pair_id", "label"]].assign(
            run_id=row["model_name"], split=context["evaluation_split"], data_source=context["data_source"],
            dataset_scope=context["dataset_scope"], model_family=row["model_family"], score_type=row["score_type"],
            is_final_test=context["is_final_test"],
            evaluation_run_id=context["run_id"], git_sha=context["git_sha"],
            threshold=row["threshold"] if row["threshold"] is not None else np.nan,
            score=prediction.scores if prediction.scores is not None else np.nan, prediction=prediction.labels,
            **{key: prediction.page_details.get(key) for key in OBSERVATION_FIELDS},
        ))
    pd.DataFrame(comparison).to_csv(root / "model_comparison.csv", index=False)
    pd.concat(entries, ignore_index=True).to_csv(root / "predictions.csv", index=False)
    pd.DataFrame(latency_groups, columns=("model_name", "min_chars", "max_chars", "n_pages", "n_timed_pages",
                                         "p50_latency_ms", "p95_latency_ms")).to_csv(
        root / "latency_by_page_length.csv", index=False,
    )
    write_json(root / "latency_by_page_length.json", {**context, "groups": latency_groups})
    pd.DataFrame(length_groups, columns=("model_name", "min_chars", "max_chars", "n_samples", "positives",
                                         "negatives", "recall", "false_positive_rate")).to_csv(
        root / "performance_by_page_length.csv", index=False,
    )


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


def prepare_live(args, stage, destination, display, compatibility_exports, reservations, run_id):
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
    allow_synthetic = args.demo or args.fixture_data
    split_manifest = split_paths["train"].parent / "manifest.json" if not args.demo else None
    input_paths = {**split_paths, "model_manifest": manifest_path, "experiments": experiments_path,
                   "split_manifest": split_manifest if split_manifest and split_manifest.is_file() else None}
    if args.pilot_model_dir is not None:
        directory = args.pilot_model_dir.resolve()
        spec, pilot_config = read_pilot_model(directory)
        specs = [spec]
        input_paths.update({"pilot_config": directory / "config.json", "pilot_metrics": directory / "metrics.csv"})
    elif args.models is not None:
        model_root = args.model_root.resolve() if args.model_root is not None else None
        directories = [model_directory(item.strip(), Path.cwd(), model_root) for item in args.models.split(",")]
        specs = [read_detector_spec(directory, allow_synthetic=allow_synthetic) for directory in directories]
        if len({spec.model_name for spec in specs}) != len(specs):
            raise ValueError("Selected model cards must have unique model names and versions.")
    else:
        specs = read_manifest(manifest_path, allow_synthetic=allow_synthetic)
    if args.split == "test" and not args.demo:
        if any(spec.hyperparameters.get("placeholder") for spec in specs):
            raise ValueError("Use the public placeholder for validation. Final test requires the frozen team models.")
        if any(str(spec.hyperparameters.get("data_tag", "")).split("-", 1)[0] == "sample" for spec in specs):
            raise ValueError("Use sample-trained models for validation. Final test requires the frozen full-data models.")

    shared_inventory = args.augmentation_metadata.resolve() if args.augmentation_metadata else None
    input_paths["shared_augmentation_metadata"] = shared_inventory
    inventory_paths = {spec.model_name: spec.augmentation_metadata_path or shared_inventory
                       for spec in specs if spec.augmentation == "augmented"}
    if args.pilot_model_dir is None:
        for index, spec in enumerate(specs):
            for path in model_files(spec):
                relative = path.relative_to(spec.model_path) if path != spec.model_path else path.name
                input_paths[f"model_{index}_{relative}"] = path
    input_files = [*input_paths.values(), *inventory_paths.values(), *(spec.model_path for spec in specs)]
    if not args.demo:
        protect_inputs(input_files, destination, compatibility_exports=compatibility_exports)
    # Scope the existing train/validation inputs before accessing an optional test file.
    fingerprints = fingerprint_inputs([path for path in input_files if args.demo or path != split_paths.get("test")], display)
    path_hashes = {Path(record["path"]): record["sha256"] for record in fingerprints}
    receipts = REPO_ROOT / "data"
    base_splits = {name: path for name, path in split_paths.items() if name != "test"}
    scope = "demo" if args.demo else dataset_scope(base_splits, path_hashes, receipts)
    release = verify_release(scope, base_splits, input_paths["split_manifest"], shared_inventory, path_hashes, receipts)
    if scope == "fixture" and not args.fixture_data:
        raise ValueError("These Parquet files are a synthetic evaluation fixture. Use --fixture-data or --demo.")
    if args.fixture_data and scope != "fixture":
        raise ValueError("--fixture-data requires two Parquet files with synthetic provenance markers.")
    begin_scoring = None
    if args.split == "test" and not args.demo:
        if scope == "sample":
            raise ValueError("The development sample is for validation. Final test requires the full split release.")
        test_checksum = read_json(receipts / "FULL_RELEASE.json")["files"]["test.parquet"]["sha256"]
        if scope == "full":
            if args.allow_leakage or args.seed != 42 or any(spec.threshold is None for spec in specs):
                raise ValueError("Final test requires seed 42, frozen model cutoffs, and a clean overlap audit.")
            begin_scoring = reservations.enter_context(guard_final_test(
                REPO_ROOT / "evaluation/results/.final-test", test_checksum, run_id, destination,
            ))
        test_fingerprints = fingerprint_inputs([split_paths["test"]], display)
        fingerprints.extend(test_fingerprints)
        path_hashes.update({Path(record["path"]): record["sha256"] for record in test_fingerprints})
        if scope == "full":
            release = verify_release(scope, split_paths, input_paths["split_manifest"], shared_inventory,
                                     path_hashes, receipts)
        elif path_hashes.get(split_paths["test"]) == test_checksum:
            raise ValueError("The official held-out file requires the verified full train and validation release.")
    audit_inventories = dict(inventory_paths)
    if release and release["augmentation_revision"] and shared_inventory not in audit_inventories.values():
        audit_inventories["published augmentation inventory"] = shared_inventory
    inventory_cache = {
        path: read_augmentation(path, allow_synthetic=allow_synthetic)
        for path in set(audit_inventories.values()) if path is not None and path.is_file()
    }
    inventories = {name: inventory_cache.get(path) for name, path in audit_inventories.items()}
    splits, audit = load_splits(
        split_paths, allow_synthetic=allow_synthetic, text_columns=tuple(dict.fromkeys(spec.input_column for spec in specs)),
        scoring_split=args.split,
        require_metadata=pilot_config is None,
        augmentation_inputs=[(name, display(path), inventories[name]) for name, path in audit_inventories.items()],
        clip_limits=[(pilot_config["view"], pilot_config["max_chars"])] if pilot_config else (),
    )
    eligible_training_hashes = training_hashes(split_paths["train"], input_paths["split_manifest"], path_hashes, release)
    training_coverage = {}
    for spec in specs:
        evidence = eligible_training_hashes.get(spec.train_manifest_sha)
        reason = training_coverage_reason(spec, evidence, splits["train"])
        training_coverage[spec.model_name] = reason
        if spec.train_manifest_sha and evidence is None and begin_scoring:
            raise ValueError(f"{spec.model_name}: {reason}")
        if reason:
            audit.warnings.append(f"{spec.model_name}: {reason}")
    check_audit(audit, args.allow_leakage)
    if pilot_config:
        used = {value.strip() for value in pilot_config["train_ids"]}
        if not used <= set(splits["train"]["entry_id"]):
            raise ValueError("Pilot train_ids are missing from the supplied team train split.")
        # The pilot selects a subset of training pages. Use only those for exposure claims.
        splits["train"] = splits["train"].loc[splits["train"]["entry_id"].isin(used)]

    target = splits[args.split]
    if scope == "full" and len(complete_pairs(target)) != 1000:
        raise ValueError(f"The full {args.split} release must contain 1,000 complete pairs.")
    predictions, model_config = {}, {}
    for spec in specs:
        name = spec.model_name
        inventory = inventories.get(name)
        model_config[name] = {
            **spec.as_dict(display),
            "effective_augmentation_metadata_path": display(inventory_paths.get(name)),
            "augmentation_metadata_rows": inventory.rows if inventory is not None else None,
            "training_coverage_reason": training_coverage[name],
            "training_manifest_source": eligible_training_hashes.get(spec.train_manifest_sha),
        }
        LOGGER.info("Evaluating %r on %s with %s input.", name, args.split, spec.input_column)
        estimator = load_model(spec, allow_synthetic=allow_synthetic)
        if begin_scoring is not None:
            begin_scoring()
            begin_scoring = None
        predictions[name] = predict_in_batches(estimator, spec, target, args.batch_size)
        encoder = getattr(estimator, "encoder", None)
        if spec.score_method == "detector_score":
            model_config[name]["inference_device"] = getattr(encoder, "device", "cpu")
            model_config[name]["inference_dtype"] = getattr(encoder, "dtype", None)
        del encoder, estimator
    return specs, target, predictions, model_config, splits, inventories, audit, {
        "input_paths": {name: display(path) for name, path in input_paths.items()},
        "input_fingerprints": fingerprints, "pilot_config": pilot_config, "release_verification": release,
        "dataset_scope": scope or ("validation" if args.split == "val" else "test"),
    }


def export_validation(stage):
    """Copy the canonical outputs into the issue #27 layout without recomputing results."""
    validation = stage / "val"
    validation.mkdir()
    copyfile(stage / "metrics" / "metrics.json", validation / "metrics.json")
    copyfile(stage / "metrics" / "model_comparison.csv", validation / "comparison.csv")
    copytree(stage / "charts", validation / "charts")
    copyfile(stage / "reports" / "evaluation_summary.md", stage / "summary.md")


def evaluation_commit():
    """Record the repository revision when running from a Git checkout."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare_recorded_validation(args, destination, display, compatibility_exports):
    """Verify frozen export provenance and align scores to the released validation metadata."""
    directories = [path.resolve() for path in args.recorded_validation]
    cards = [path.resolve() for path in args.recorded_card] if args.recorded_card else [None] * len(directories)
    sources = {}
    for index, (directory, card) in enumerate(zip(directories, cards)):
        model_card, predictions = validation_files(directory, card)
        sources.update({f"recorded_{index}_card": model_card, f"recorded_{index}_predictions": predictions})
        for name in ("model_card.json", "metrics.json"):
            path = directory / name
            if path.is_file() and path != model_card:
                sources[f"recorded_{index}_{name}"] = path
    val = args.val_data.resolve() if args.val_data else None
    experiments_path = args.experiments.resolve() if args.experiments else None
    if val:
        sources["val"] = val
    if experiments_path:
        sources["experiments"] = experiments_path
    protect_inputs(sources.values(), destination, compatibility_exports=compatibility_exports)
    fingerprints = fingerprint_inputs(sources.values(), display)
    release = None
    frame = None
    if val:
        receipts = REPO_ROOT / "data"
        hashes = {Path(record["path"]): record["sha256"] for record in fingerprints}
        scope = next((scope for scope in ("full", "sample")
                      if read_json(receipts / f"{scope.upper()}_RELEASE.json")["files"]["val.parquet"]["sha256"]
                      == hashes.get(val)), None)
        if scope is None or val.suffix.lower() != ".parquet":
            raise ValueError("Recorded --val-data must match Person 1's published validation Parquet checksum.")
        release = verify_release(scope, {"val": val}, None, None, hashes, receipts)
        frame = validate_split(read_table(val, columns=(*BASE_COLUMNS, *METADATA_COLUMNS)),
                               f"validation split {val}", text_columns=())
        release["scope"] = scope
        release["matched_fields"] = ["entry_id", "pair_id", "label"]
    experiments = None
    if experiments_path:
        experiments = read_table(experiments_path)
        require_columns(experiments, ("run_id", "git_sha", "view", "threshold", "n_val"), experiments_path)
    exports = [read_recorded_validation(directory, card_path=card, experiments=experiments)
               for directory, card in zip(directories, cards)]
    base = exports[0]
    frame = base.frame if frame is None else frame
    predictions = align_recorded_validation(exports, frame)
    specs = [spec for export in exports for spec in export.specs]
    model_records = {export.specs[0].model_name: export.config for export in exports}
    seeds = {record["seed"] for record in model_records.values()}
    config = {**base.config, "seed": seeds.pop() if len(seeds) == 1 else None,
              "view": ", ".join(dict.fromkeys(spec.input_column for spec in specs))}
    if release:
        config["dataset"] = f"Person 1's {release['scope']} validation release"
    metrics = {name: stats for export in exports for name, stats in export.metrics.items()}
    provenance = {"input_paths": {name: display(path) for name, path in sources.items()},
                  "input_fingerprints": fingerprints, "recorded_validation_release": release,
                  "pilot_config": config}
    return PilotResults(config, frame, specs, predictions, base.audit, metrics), model_records, provenance


def run_evaluation(args):
    """Publish one scope-specific evaluation and its artifact completion marker."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    timestamp = datetime.now(timezone.utc)
    source = SYNTHETIC if args.demo or args.fixture_data else "real"
    run_id = f"{source}-{args.split}-{timestamp:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output_dir or Path("evaluation/output")
    recorded = args.pilot_results is not None or args.recorded_validation is not None
    prediction_source = "recorded" if recorded else "live"
    default_folder = "demo" if args.demo else "recorded-val" if args.recorded_validation is not None else args.split
    destination = (output / default_folder
                   if args.output_dir is None or args.demo else output).resolve()
    if not args.demo and destination.is_relative_to(Path("evaluation/output/demo").resolve()):
        raise ValueError("evaluation/output/demo is reserved for synthetic runs.")
    compatibility_exports = args.output_dir is not None and args.split == "val"
    experiments_path = None
    recorded_metrics = {}
    with ExitStack() as reservations, ExitStack() as exports, staged_run(
        destination, source, evaluation_split=args.split, prediction_source=prediction_source,
        compatibility_exports=compatibility_exports,
    ) as stage:
        def display(path):
            if path is None:
                return None
            if args.demo and path.is_relative_to(stage):
                return str(destination / path.relative_to(stage))
            return str(path)

        if recorded:
            records = {}
            if args.split == "pilot":
                directory = args.pilot_results.resolve()
                files = [directory / name for name in RESULT_FILES]
                protect_inputs(files, destination, compatibility_exports=compatibility_exports)
                pilot = read_pilot_results(directory)
                provenance = {"input_paths": {path.name: str(path) for path in files},
                              "input_fingerprints": fingerprint_inputs(files, display), "pilot_config": pilot.config}
            else:
                pilot, records, provenance = prepare_recorded_validation(
                    args, destination, display, compatibility_exports,
                )
                experiments_path = args.experiments.resolve() if args.experiments else None
            specs, target, predictions, audit = pilot.specs, pilot.frame, pilot.predictions, pilot.audit
            recorded_metrics = pilot.metrics
            check_audit(audit, False)
            model_config = {spec.model_name: spec.as_dict() for spec in specs}
            for name, record in records.items():
                model_config[name].update(recorded_run_id=record["recorded_run_id"],
                                          model_git_sha=record["model_card"].get("git_sha"),
                                          experiment_verified=record["experiment_verified"])
            splits, inventories = {}, {}
            scope = "pilot" if args.split == "pilot" else (
                "placeholder-validation" if any(spec.hyperparameters.get("placeholder") for spec in specs)
                else "recorded-validation"
            )
            provenance["dataset_scope"] = scope
        else:
            specs, target, predictions, model_config, splits, inventories, audit, provenance = prepare_live(
                args, stage, destination, display, compatibility_exports, reservations, run_id,
            )
            path = Path(provenance["input_paths"]["experiments"])
            experiments_path = stage / path.relative_to(destination) if args.demo else path

        actual = target["label"].to_numpy()
        results, reports, domain_rows, attack_rows, overview = [], {}, [], [], {}
        for spec in specs:
            name = spec.model_name
            prediction = predictions[name]
            stats = recorded_metrics.get(name)
            if stats is None:
                stats = binary_metrics(actual, prediction.labels, prediction.scores)
                stats.update(operating_metrics(target, prediction, stats, threshold_policy=spec.threshold_policy))
            results.append({**model_config[name], **stats,
                            "inference_time_seconds": prediction.inference_time_seconds})
            reports[name] = report_by_label(actual, prediction.labels)
            overview[name] = {}
            for kind, column, all_rows in (("domains", "domain", domain_rows),
                                           ("attack_types", "attack_type", attack_rows)):
                if not target[column].notna().any() or any(not frame[column].notna().any() for frame in splits.values()):
                    reason = GROUPS_UNAVAILABLE if not splits else f"{column} metadata is unavailable in a required split."
                    overview[name][kind] = {"status": "unavailable", "reason": reason}
                    continue
                rows, analysis = analyze_exposure(
                    target, prediction, spec, splits.get("train"), splits.get("val", target),
                    column, inventories.get(name),
                    training_coverage_reason=model_config[name].get("training_coverage_reason"),
                )
                all_rows.extend(rows)
                overview[name][kind] = analysis

        context = {
            "schema_version": 1, "run_id": run_id, "data_source": source, "evaluation_split": args.split,
            "prediction_source": prediction_source,
            "dataset_scope": provenance["dataset_scope"],
            "git_sha": evaluation_commit(),
            "is_final_test": (source == "real" and args.split == "test" and provenance["dataset_scope"] == "full"
                              and args.confirm_frozen and not audit.has_leakage),
            "has_leakage": audit.has_leakage,
            "split_audit_status": ("overlap_detected" if audit.has_leakage else "recorded_ids_only" if args.split == "pilot"
                                   else "unavailable" if recorded else "checked"),
        }
        bootstrap = None
        if context["dataset_scope"] == "full" and not audit.has_leakage:
            LOGGER.info("Computing paired bootstrap intervals at the frozen cutoffs.")
            confidence, bootstrap = pair_bootstrap(
                target, predictions, {spec.model_name: spec.threshold_policy for spec in specs}, seed=args.seed,
            )
            for row in results:
                row["confidence_intervals"] = confidence[row["model_name"]]
        write_metrics(stage, context, results, reports, target, predictions, bootstrap)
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
        experiment, pairs, sweeps = analyze_experiments(experiments_path, ablation, allow_synthetic=source == SYNTHETIC)
        if experiment["reason"]:
            LOGGER.warning("%s", experiment["reason"])
        for warning in experiment["warnings"]:
            LOGGER.warning("%s", warning)
        write_json(stage / "metrics" / "experiment_analysis.json", {**context, **experiment})

        LOGGER.info("Rendering charts and TensorBoard logs.")
        scope = context["dataset_scope"]
        if scope == "full":
            scope = "full-validation" if args.split == "val" else "test"
        if context["is_final_test"]:
            scope = "final-test"
        charts = Charts(stage, source == SYNTHETIC, audit.has_leakage, predictions, args.split,
                        families={spec.model_name: spec.model_family for spec in specs}, scope_label=SCOPE_LABELS[scope])
        plot_test_results(charts, results, predictions, actual, attack_rows, overview)
        bar_comparison(
            charts, [{**row, "chart_label": f"{row['model_name']} · {row['group']}"} for row in domain_rows],
            "domain_performance.png", "Recall and false-positive rate by domain",
            (("recall", "Recall"), ("false_positive_rate", "False-positive rate")),
        )
        plot_pair_scores(charts, target, predictions)
        plot_validation(charts, experiment, pairs, sweeps)
        trials = pd.read_csv(ablation / "validation_results.csv")
        plot_validation_grid(charts, trials)
        plot_learning_curve(charts, trials)
        published_runs = {record["recorded_run_id"]: name for name, record in model_config.items()
                          if record.get("experiment_verified")}
        plot_experiment_cost(charts, trials, published_runs)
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
            "latency_protocol": ("recorded_per_page_where_available" if recorded
                                 else "live_batch_one" if args.batch_size == 1 else "live_batched_total"),
            "compatibility_exports": compatibility_exports,
            "python_version": platform.python_version(),
            "dependency_versions": {name: version(name) for name in PACKAGES},
        }
        write_error_report(stage / "reports" / "error_analysis.md", run, results, errors)
        write_summary(stage / "reports" / "evaluation_summary.md", run, results, audit, overview, experiment, charts.status)
        log_run(stage, run, results, overview, charts.status, actual, predictions)
        if compatibility_exports:
            export_validation(stage)
            run_base = Path.cwd() if (
                destination == Path("evaluation/results").resolve() and source == "real" and not recorded
                and context["dataset_scope"] != "sample"
            ) else destination
            events = run_base / "runs" / "eval-val" / run_id
            exports.enter_context(validation_event_export(stage / "tensorboard" / run_id, events))
            run["validation_events"] = str(events)
        write_json(stage / METADATA, run)
    LOGGER.info("Evaluation %s written to %s.", run_id, destination)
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
