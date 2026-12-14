# Evaluation output schema · version 1

Paths are relative to a completed run's output directory. The default directories under `evaluation/output/` are `val/`, `test/`, `pilot/`, `recorded-val/`, and `demo/`. Demo inputs are in `fixtures/`. The CLI publishes `run_metadata.json` after the reports are ready. Keep a run's files together when transferring them.

JSON uses UTF-8 and standard `null` for unavailable values. CSV uses a header and blank cells for unavailable numeric values or null metadata. Read entry IDs and pair IDs as strings to preserve leading zeros. Rates and scores called probabilities are on the 0–1 scale. Model margins are unbounded. Within an artifact, join model rows by `model_name` and use `artifact_id` for filenames.

## Run metadata and metrics

| Artifact | Contents |
| --- | --- |
| `run_metadata.json` | Completion marker with `producer`, `schema_version`, unique `run_id`, UTC timestamp, `git_sha`, `data_source`, `evaluation_split`, `is_final_test`, input paths and fingerprints, model configurations, `n_evaluated`, and timing and runtime details. Recorded pilot runs also include the source configuration. |
| `metrics/metrics.json` | Run fields and a `models` array in configured order. Each item has model configuration, metrics, confusion counts and matrix, and ranking score availability. |
| `metrics/model_comparison.csv` | One row per model. Includes run scope, flat configuration, metrics, confusion counts, timing, and the availability columns `continuous_scores_available`, `missing_scores`, and `ranking_unavailable_reason`. |
| `metrics/predictions.csv` | One record per page and model with `run_id` (model run name), `evaluation_run_id`, `entry_id`, `pair_id`, `split`, `label`, `score`, `threshold`, and `prediction`. Includes model family, score semantics, dataset scope, final-test flag, and available timings and truncation fields. |
| `metrics/latency_by_page_length.csv`, `metrics/latency_by_page_length.json` | Per-model raw-character bins with `min_chars`, `max_chars`, `n_pages`, `n_timed_pages`, `p50_latency_ms`, and `p95_latency_ms`. A null `max_chars` is open-ended. Rows lacking length can contribute to the overall timing metric when timed. |
| `metrics/performance_by_page_length.csv` | The same raw-character bins with page and class counts, recall, and FPR. Pages with unknown length are outside these bins. |
| `metrics/classification_reports.json` | `models` keyed by model name. Each report includes `benign` and `malicious` rows and the aggregate rows supplied by scikit-learn. Class and aggregate rows contain `precision`, `recall`, `f1-score`, and integer `support`. |
| `metrics/data_validation.json` | Split sizes, label counts, warnings, original split overlap findings, and `augmentation_checks`. Augmentation checks record the inventory path, total rows, evidence counts by field, and exact overlap findings for validation and test. Status `unavailable` indicates no ID or content evidence was supplied. |
| `metrics/experiment_analysis.json` | Status and reason, counts of validation rows, CV trials and excluded rows, validation F1 ranges and matched comparisons, tuning sweep count, and protocol coverage warnings. |

The result metrics include `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `average_precision`, its team alias `pr_auc`, `false_positive_rate`, `false_negative_rate`, and `specificity`. `recall_at_1fpr` gives recall at a cutoff documented as selected under the validation 1% FPR policy. Read it with `false_positive_rate`. `recall_within_fpr_budget` is available when the observed FPR is at most 1%. `meets_team_target` requires both class denominators, the documented cutoff policy, measured recall of at least `target_recall` (0.90), and measured FPR at most `target_fpr` (0.01). Pair metrics include `pair_accuracy`, `pair_ranking`, `n_complete_pairs`, and `n_scored_pairs`. Timing includes `inference_time_seconds`, `n_timed_pages`, `p50_latency_ms`, and `p95_latency_ms`. Counts are `n_samples`, `positives`, `negatives`, `true_positives`, `true_negatives`, `false_positives`, and `false_negatives`. JSON includes `confusion_matrix` as `[[TN, FP], [FN, TP]]` and `score_availability` with `available`, `missing_scores`, and `reasons`.

`evaluation_split` is `val`, `test`, or `pilot`. `data_source` is `synthetic` or `real`, and `prediction_source` is `live` or `recorded`. `dataset_scope` describes `demo`, `fixture`, `pilot`, `placeholder-validation`, `recorded-validation`, `sample`, `full`, `validation`, or `test`. Use `is_final_test` to identify an attested real test run with no overlap detected by the available audit. `split_audit_status` identifies `checked`, `overlap_detected`, `recorded_ids_only`, or `unavailable`. Recorded timings use `recorded_per_page_where_available`, potentially with partial coverage. Live runs use `live_batch_one` or `live_batched_total`. Only batch-one live runs provide a timing per page.

A model's configuration includes `model_name`, `artifact_id`, `model_path`, `input_column`, `feature_type`, `augmentation`, `model_family`, `score_method`, `score_type`, `threshold`, and `hyperparameters`. It also records the configured and effective augmentation inventory paths, `augmentation_expected_rows`, actual `augmentation_metadata_rows`, and any `training_coverage_reason`. The `input_fingerprints` entries have `path`, `sha256`, and `size_bytes` for files available to the run. Chart paths are relative to the output directory for portability.

Recorded validation model records also include `recorded_run_id`, `model_git_sha`, and `experiment_verified`. With a released `--val-data` file, `recorded_validation_release` records the data receipt and the matched entry ID, pair ID, and label fields. This evidence verifies validation membership. The separate split audit still describes which train overlap checks were possible.

`has_leakage` reports observed overlap in the original split checks or the available augmentation evidence. The audit reports its coverage separately, including unpaired rows and unavailable augmentation checks.

## Charts

`charts/chart_status.json` maps chart filenames under `charts/` to a `status` of `written` or `skipped`, an output-relative `path` or null, and a `reason` or null. A reason on a written chart can describe omitted curves or chart size limits.

| Chart | Contents |
| --- | --- |
| `charts/model_comparison.png` | Accuracy, precision, recall, and F1 |
| `charts/confusion_matrices/<artifact_id>.png` | Counts by actual and predicted class for each model |
| `charts/roc_curves.png`, `charts/precision_recall_curves.png` | Curves for models with usable ranking scores and both classes |
| `charts/calibration_curves.png` | Observed malicious frequency versus predicted probability in ten equal-width bins |
| `charts/error_rates.png`, `charts/f1_comparison.png` | False-positive and false-negative rates, and malicious-class F1 |
| `charts/attack_category_performance.png` | Recall and counts for malicious rows by category |
| `charts/domain_generalization.png` | Domain cohort accuracy, recall, specificity, and sample counts |
| `charts/domain_performance.png` | Recall and FPR for observed domain categories |
| `charts/pair_rankings.png` | Binned distributions of benign and injected scores within complete pairs |
| `charts/inference_time.png`, `latency_percentiles.png`, `latency_by_page_length.png` | Total time, per-page timing percentiles, and per-page latency versus original character length |
| `charts/threshold_operating_points.png`, `score_histograms.png` | Fixed cutoff markers, score sweep diagnostics, and class score distributions |
| `charts/ablation/hyperparameter_tuning.png` | One-parameter validation F1 sweeps or CV PR-AUC sweeps when supplied |
| `charts/ablation/markdown_vs_html.png`, `word_vs_char.png`, `augmentation.png` | Matched validation F1 pairs for each comparison axis |
| `charts/ablation/ablation_study.png` | Validation F1 change for each matched pair, second variant minus first |
| `charts/ablation/validation_quality.png`, `learning_curve.png`, `cost_vs_quality.png` | PR-AUC and recall heatmaps, published training-fraction results, and reported cost against PR-AUC |

`charts/ablation/matched_configurations.csv` lists matched configurations, fixed settings, mean validation F1, repeat counts, and `right_minus_left_f1`. `hyperparameter_sweeps.csv` lists each sweep ID, fixed settings, parameter and value, the available validation F1 and CV PR-AUC, and repeat count. `validation_results.csv` retains the normalized validation rows. `cv_trials.csv` retains training cross-validation rows from Person 2's mixed experiment log. All four files retain headers when the analysis is unavailable.

## Error tables and reports

`errors/false_positives.csv`, `false_negatives.csv`, `high_confidence_errors.csv`, and `repeated_errors.csv` each have one row per eligible entry and model. Their columns are `entry_id`, `pair_id`, `domain`, `attack_type`, `actual_label`, `predicted_label`, `prediction_score`, `model_name`, and `error_type` (`false_positive` or `false_negative`). The repeated-error table adds `models_misclassifying` and `models_evaluated`. The score uses the original model units and is blank when unavailable.

`errors/error_summary.csv` has one row per model and group, with `scope` (`domain` or `attack_type`), `group`, row and class counts, error counts, overall error rate, recall, FPR, and FNR. Attack rows use malicious examples, so their FPR cells are blank. The report in `reports/error_analysis.md` describes the computed patterns and their denominators. `reports/evaluation_summary.md` covers split integrity, performance, subgroup exposure, validation comparisons, and chart availability.

`errors/score_extremes.csv` contains up to ten highest-scored benign and ten lowest-scored injected pages per model. Keep the entry IDs and scores in this file private.

## Robustness

| Artifact | Contents |
| --- | --- |
| `robustness/domain_analysis.csv` | Per-model and per-domain category or per-hostname class counts, confusion counts, and applicable rates, plus `training_exposure` and `seen_in_validation`. |
| `robustness/attack_type_analysis.csv` | Per-model and per-category sample counts, true positives, false negatives, recall, and FNR. It also records training exposure and validation membership. |
| `robustness/generalization_summary.json` | Per-model domain and attack analyses with inventory coverage, pooled metrics for each exposure cohort, validation membership counts, unseen-minus-seen deltas, and a cohort unseen in both training and validation. Reasons accompany unavailable unseen cohorts. |

`training_exposure` is `seen`, `unseen`, or `unknown`. The JSON reports their example counts and the number of groups also seen in validation. `coverage` and `coverage_reason` identify limits in training metadata. If the group fields are unavailable, the recorded outcome is `{"status": "unavailable", "reason": "..."}` and the respective CSV has headers. Unavailable deltas are null.

## TensorBoard and fixtures

`tensorboard/<run_id>/comparison/` contains comparison and calibration images and run context. `tensorboard/<run_id>/models/<artifact_id>/` contains split-specific scalars at step 0, a confusion matrix image, configuration, and robustness results. `val/precision_recall`, `test/precision_recall`, or `pilot/precision_recall` is a native PR plugin event when scores and both classes are available. The axis note states when the plugin uses normalized distinct-score ranks with ties preserved. CSV and JSON keep the original scores and cutoff.

Only demo runs include `fixtures/` with Parquet splits, the augmentation inventory, a Joblib model directory, a model manifest, and computed validation experiments.

## Issue #27 and Person 4 compatibility

An explicit `--out` for validation also produces `val/metrics.json`, `val/comparison.csv`, `val/charts/`, and `summary.md` from the canonical artifacts. Their contents come from the same run. Paths in the copied chart status are relative to `val/`. The run marker sets `compatibility_exports=true` and records the exact event-copy path in `validation_events`.

For live team validation at `evaluation/results`, event copies go to `runs/eval-val/<run_id>/`. Other explicit output locations, including the private sample path, use `<out>/runs/eval-val/<run_id>/`. Person 4's stager reads the canonical `tensorboard/` tree and the canonical aggregate files, using its existing allowlist. Per-page files and input provenance remain local. See the team handoff for the staging and app field mapping. [Person 4 integration](INTEGRATION.md#person-4-consumes-the-completed-run)
