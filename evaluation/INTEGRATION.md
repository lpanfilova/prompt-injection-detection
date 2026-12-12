# Inputs and handoff for model evaluation

The evaluator consumes frozen training artifacts and immutable Parquet splits. The paths below are relative to the repository root. Pass CLI arguments to use a different staging layout.

## Person 1 supplies data

| Deliverable | Needed for |
| --- | --- |
| `data/output/train.parquet` | Original training domain and attack category membership, plus leakage checks |
| `data/output/val.parquet` | Validation membership and overlap checks |
| `data/output/test.parquet` | Final performance, errors, and subgroup analysis on the full held-out set |
| Training-only augmentation inventory | Identifying the domains and attack categories used by each augmented model |

Use the fields `entry_id`, `pair_id`, `markdown`, `html`, `label`, `domain`, and `attack_type` in every split. Confirm the split version, the meaning of `pair_id`, and the hostname and category vocabulary. Group related examples under the same pair ID and assign the entire group to one split. Supply both original text representations on every row, numeric 0/1 labels, and an attack category for each malicious example. Record null pair IDs for unpaired rows.

Coordinate with Person 2 on the inventory for training-only augmentation. Each model needs the metadata for its actual augmented training examples. Include `domain` and `attack_type` in a CSV or Parquet file and include `label` when benign categories are blank. Include `entry_id`, `pair_id`, or exact text where available so the evaluator can check for overlap with validation and test. See the [input data contract](README.md#person-1-data-contract).

## Person 2 supplies fitted artifacts

| Deliverable | Needed for |
| --- | --- |
| `training/output/models/` | Trusted local Joblib artifacts with fitted preprocessing and classifiers |
| `training/output/model_manifest.json` | Configuration of each model to evaluate, including its text column, score method, and optional frozen cutoff |
| `training/output/experiment_results.csv` | Validation F1 for tuning, format, TF-IDF, augmentation, and matched ablation charts |
| Training dependency versions and custom estimator modules | Loading the serialized artifacts with their original Python environment |
| Validation-selected deployment configuration | The model and operating threshold Person 4 should deploy |

Use one named manifest entry per configuration. Confirm the actual training split and ensure each estimator exposes `predict()` on raw text. For continuous scores, confirm the score method and binary class labels. Freeze any threshold using training or validation evidence before the held-out evaluation and record it under the `threshold` key. A keyword model that emits hard labels uses `score_method: "none"`.

Record exact settings and the validation protocol for each trial. This lets evaluation match the two sides of a comparison. Confirm which augmentation inventory belongs to each model and record the count of actual extra training examples as `augmentation_expected_rows`. A missing or mismatching count leaves absence from augmented training unverified. The tracked templates are [model_manifest.example.json](input/model_manifest.example.json) and [experiment_results.example.csv](input/experiment_results.example.csv).

## Person 4 receives the completed run

1. Stage the inputs and run the [real evaluation command](README.md#real-evaluation) from the repository root on the Linux instance. Keep the model paths valid relative to the manifest.
2. Wait for exit code 0. For a held-out result intended for publication, verify `run_metadata.json` has `data_source` equal to `real` and `has_leakage` equal to `false`. Check `metrics/data_validation.json` for unverified augmentation overlap and preserve the scope of those checks when presenting results.
3. Upload the generated artifact directories together under one run-specific S3 prefix. Use the `run_id` from the marker and upload `run_metadata.json` after the other files so consumers can detect a complete upload.
4. Use `metrics/model_comparison.csv` for the results table and `charts/chart_status.json` to find available plot images or show a reason for a missing plot. Match each model's confusion matrix using its `artifact_id`. `metrics/metrics.json` has the counts, matrix, score availability, and model configuration.
5. Use `robustness/` for subgroup tables and `errors/` for error drill-down. Read identifier columns as strings with automatic NA-token conversion disabled for those columns. Display metadata as plain text. JSON nulls and empty numeric CSV cells can display as “unavailable.”
6. Package `reports/` with the run for review. Open `tensorboard/` in TensorBoard for event data. Use Person 2's validation-selected configuration for deployment.

The [output schema](OUTPUT_SCHEMA.md) lists the files and field conventions. The default demo lives under `evaluation/output/demo/` and can drive a clearly labeled staging preview.
