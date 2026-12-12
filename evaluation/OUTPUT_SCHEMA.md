# Evaluation output schema · version 1

Paths are relative to a completed run's output directory. The real CLI defaults to `evaluation/output/`. Demo artifacts are rooted at `evaluation/output/demo/`, with their synthetic inputs in `fixtures/`. The CLI publishes `run_metadata.json` after producing the reports. Keep a run's files together when transferring them.

JSON uses UTF-8 and standard `null` for unavailable values. CSV uses a header and blank cells for unavailable numeric values or null metadata. Read entry IDs and pair IDs as strings to preserve leading zeros. Rates and scores called probabilities are on the 0–1 scale. Model margins are unbounded. Within an artifact, join model rows by `model_name` and use `artifact_id` for filenames.

## Run metadata and metrics

| Artifact | Contents |
| --- | --- |
| `run_metadata.json` | Completion marker with `producer`, `schema_version`, unique `run_id`, UTC timestamp, `data_source` (`real` or `synthetic`), `has_leakage`, input/output paths, input fingerprints, model configurations, split statistics, test size, seed, batch size, and runtime dependency versions. |
| `metrics/metrics.json` | Run fields and a `models` array in manifest order. Each item has model configuration, test metrics, confusion counts, matrix, and continuous score availability. |
| `metrics/model_comparison.csv` | One row per model. Includes run fields, flat configuration, test metrics, confusion counts, timing, and the availability columns `continuous_scores_available`, `missing_scores`, and `ranking_unavailable_reason`. |
| `metrics/classification_reports.json` | `models` keyed by model name. Each report includes `benign` and `malicious` rows and the aggregate rows supplied by scikit-learn. Class and aggregate rows contain `precision`, `recall`, `f1-score`, and integer `support`. |
| `metrics/data_validation.json` | Split sizes, label counts, warnings, original split overlap findings, and `augmentation_checks`. Augmentation checks record the inventory path, total rows, evidence counts by field, and exact overlap findings for validation and test. Status `unavailable` indicates no ID or content evidence was supplied. |
| `metrics/experiment_analysis.json` | Status and reason, validation and excluded row counts, observed validation F1 ranges and trial counts by model family and protocol, matched and unmatched configuration counts for each comparison, variation among unmatched settings, hyperparameter sweep count, and protocol coverage warnings. |

The result metrics are `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `average_precision`, `false_positive_rate`, `false_negative_rate`, `specificity`, and `inference_time_seconds`. Counts are `n_samples`, `positives`, `negatives`, `true_positives`, `true_negatives`, `false_positives`, and `false_negatives`. JSON includes `confusion_matrix` as `[[TN, FP], [FN, TP]]` and `score_availability` with `available`, `missing_scores`, and `reasons`. For example, a predict-only model has `roc_auc: null` and a score availability reason identifying the missing continuous score.

A model's configuration includes `model_name`, `artifact_id`, `model_path`, `input_column`, `feature_type`, `augmentation`, `score_method`, `threshold`, and `hyperparameters`. It also records the configured and effective augmentation inventory paths, `augmentation_expected_rows`, and actual `augmentation_metadata_rows`. The `input_fingerprints` entries have `path`, `sha256`, and `size_bytes` for files available to the run. Chart paths are relative to the output directory for portability.

`has_leakage` reports observed overlap in the original split checks or the available augmentation evidence. The audit reports its coverage separately, including unpaired rows and unavailable augmentation checks.

## Charts

`charts/chart_status.json` maps chart filenames under `charts/` to a `status` of `written` or `skipped`, an output-relative `path` or null, and a `reason` or null. A reason on a written chart can describe omitted curves or chart size limits.

| Chart | Contents |
| --- | --- |
| `charts/model_comparison.png` | Accuracy, precision, recall, and F1 |
| `charts/confusion_matrices/<artifact_id>.png` | Counts by actual and predicted class for each model |
| `charts/roc_curves.png`, `charts/precision_recall_curves.png` | Curves for models with continuous scores and both test classes |
| `charts/error_rates.png`, `charts/f1_comparison.png` | False-positive and false-negative rates, and malicious-class F1 |
| `charts/attack_category_performance.png` | Recall and counts for malicious rows by category |
| `charts/domain_generalization.png` | Domain cohort accuracy, recall, specificity, and sample counts |
| `charts/inference_time.png` | Time to classify the held-out split in milliseconds |
| `charts/ablation/hyperparameter_tuning.png` | One-parameter validation F1 sweeps |
| `charts/ablation/markdown_vs_html.png`, `word_vs_char.png`, `augmentation.png` | Matched validation F1 pairs for each comparison axis |
| `charts/ablation/ablation_study.png` | Validation F1 change for each matched pair, second variant minus first |

`charts/ablation/matched_configurations.csv` lists every matched pair, the fixed settings, the two variant values, mean validation F1 on each side, repeated run counts, and `right_minus_left_f1`. The setting that varies in the comparison has a blank cell in the fixed settings columns. `charts/ablation/hyperparameter_sweeps.csv` lists each sweep ID, the varied parameter and its value, fixed settings, mean validation F1, and repeat count. Both CSV files retain headers when their analysis is unavailable.

## Error tables and reports

`errors/false_positives.csv`, `false_negatives.csv`, `high_confidence_errors.csv`, and `repeated_errors.csv` each have one row per eligible entry and model. Their columns are `entry_id`, `pair_id`, `domain`, `attack_type`, `actual_label`, `predicted_label`, `prediction_score`, `model_name`, and `error_type` (`false_positive` or `false_negative`). The repeated-error table adds `models_misclassifying` and `models_evaluated`. The score is the configured class-1 probability or oriented decision margin, with a blank cell when unavailable.

`errors/error_summary.csv` has one row per model and group, with `scope` (`domain` or `attack_type`), `group`, row and class counts, error counts, overall error rate, recall, FPR, and FNR. Attack rows use malicious examples, so their FPR cells are blank. The report in `reports/error_analysis.md` describes the computed patterns and their denominators. `reports/evaluation_summary.md` covers split integrity, performance, subgroup exposure, validation comparisons, and chart availability.

## Robustness

| Artifact | Contents |
| --- | --- |
| `robustness/domain_analysis.csv` | Per-model and per-hostname class counts, confusion counts, and applicable rates, plus `training_exposure` and `seen_in_validation`. |
| `robustness/attack_type_analysis.csv` | Per-model and per-category sample counts, true positives, false negatives, recall, and FNR. It also records training exposure and validation membership. |
| `robustness/generalization_summary.json` | Per-model domain and attack analyses with inventory coverage, pooled metrics for each exposure cohort, validation membership counts, unseen-minus-seen deltas, and a cohort unseen in both training and validation. Reasons accompany unavailable unseen cohorts. |

`training_exposure` is `seen`, `unseen`, or `unknown`. The JSON reports their example counts and the number of groups also seen in validation. `coverage` and `coverage_reason` explain whether an augmented model had a matching declared inventory size and complete metadata for the relevant group field. Unavailable deltas are null.

## TensorBoard and fixtures

`tensorboard/<run_id>/comparison/` contains the comparison chart images and run context. `tensorboard/<run_id>/models/<artifact_id>/` contains test scalars at step 0, a confusion matrix image, the frozen model configuration, ranking availability, and robustness scalars and text. The event files can be copied directly to a TensorBoard log directory.

Only demo runs include `fixtures/` with Parquet splits, the augmentation inventory, a Joblib model directory, a model manifest, and computed validation experiments.
