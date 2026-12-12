# Model evaluation for prompt injection detection

This is Person 3's contribution to the CMPE255 Data Mining final project. It measures how frozen classifiers detect malicious prompt injections in webpage Markdown and HTML. The evaluator compares models against the same held-out pages, checks split integrity, analyzes mistakes and exposure to training groups, and exports artifacts for the report and Streamlit app.

## How it works

```mermaid
flowchart LR
    splits["Parquet train, validation, and test splits"] --> audit["Validate rows and audit split overlap"]
    manifest["Frozen model manifest and Joblib pipelines"] --> infer["Run batched inference on the full test split"]
    audit --> infer
    infer --> metrics["Compute metrics, curves, and errors"]
    infer --> robust["Measure performance by training exposure"]
    audit --> robust
    inventory["Training augmentation inventory"] --> robust
    trials["Validation experiment CSV"] --> ablation["Match configurations and compare validation F1"]
    metrics --> output["JSON, CSV, PNG, Markdown, and TensorBoard"]
    robust --> output
    ablation --> output
```

Each manifest entry specifies the raw text field, scoring method, and optional frozen decision threshold. The evaluator loads the fitted feature extractor together with its classifier. It preserves test order and evaluates every test row for every model. Person 2 chooses models, hyperparameters, and thresholds using validation results before the test run.

| Path | Purpose |
| --- | --- |
| `src/evaluate.py` | Command-line entry point and run orchestration |
| `src/data_loader.py`, `model_loader.py` | Split and manifest validation, leakage checks, and batched inference |
| `src/metrics.py`, `error_analysis.py`, `robustness.py` | Overall metrics, mistake tables, and training exposure analysis |
| `src/experiments.py`, `visualizations.py` | Matched validation comparisons and headless PNG rendering |
| `src/reporting.py`, `tensorboard_logger.py`, `artifacts.py` | Markdown summaries, event files, and complete run publication |
| `src/demo.py`, `tests/` | Synthetic fixtures and pytest coverage |
| `input/`, `output/` | Local staging area with tracked templates, and generated artifacts |

## Install and run

Run the commands from the repository root. The demo and test suite were exercised with Python 3.12. For a real run, use the Python and scikit-learn versions from Person 2's training environment.

```bash
python3 -m venv evaluation/.venv
source evaluation/.venv/bin/activate
python -m pip install -r evaluation/requirements.txt
```

NumPy, pandas, and PyArrow handle data and Parquet files. Scikit-learn and Joblib load classifiers and calculate metrics. Matplotlib and Seaborn render charts using the Agg backend. Pillow and TensorBoardX write chart images and evaluation values into TensorBoard event files. The TensorBoard package provides the viewer, and pytest runs the tests.

### Synthetic demo

```bash
python -m pytest evaluation/tests -q
python -m evaluation.src.evaluate --demo --seed 42 --batch-size 256
```

The demo creates disjoint Parquet splits, fits fixture-only TF-IDF pipelines on the synthetic training data, and computes validation experiment scores. It includes a keyword baseline, logistic regression, Multinomial Naive Bayes, and linear SVM. Several test pages have mismatched labels and synthetic text indicators so the error reports contain false positives, false negatives, and mistakes shared across models. The test split contains domains and attack categories with different training and validation exposure.

Results go to `evaluation/output/demo/`. Inspect the generated inputs under `fixtures/` and the results under `reports/`. Metrics, reports, charts, and TensorBoard identify the run as synthetic. The generated files also carry source markers that travel with copies of the Parquet splits, Joblib models, manifest, inventory, and experiment CSV. Real mode rejects tagged synthetic required inputs and skips tagged synthetic experiment CSVs with a status message. A custom `--output-dir` changes the parent directory of `demo/`.

### Real evaluation

```bash
python -m evaluation.src.evaluate \
    --train-data data/output/train.parquet \
    --val-data data/output/val.parquet \
    --test-data data/output/test.parquet \
    --model-manifest training/output/model_manifest.json \
    --experiments training/output/experiment_results.csv \
    --output-dir evaluation/output \
    --batch-size 256 \
    --seed 42
```

The paths above are the defaults. Supply `--augmentation-metadata path/to/inventory.csv` when the same inventory is appropriate for augmented models without a file in their manifest entry. Use a dedicated output directory. A successful rerun replaces the generated artifacts from the previous run at that destination. Use another `--output-dir` to keep both runs. Each output publishes `run_metadata.json` after the artifacts are ready. It records the SHA-256 and byte size of the available input files so runs can be compared even when filenames are reused.

## Person 1 data contract

Deliver nonempty `train.parquet`, `val.parquet`, and `test.parquet` files with the following case-sensitive columns. Any additional columns are ignored.

| Column | Accepted values |
| --- | --- |
| `entry_id` | Unique nonblank string or integer ID for each example. Leading and trailing whitespace are trimmed from string IDs. |
| `pair_id` | Nonblank string or integer ID shared by related pages. Use null for an unpaired page. |
| `markdown` | Nonblank Markdown text. Its original whitespace and contents are passed to the model. |
| `html` | Nonblank HTML text. It is processed as a string. |
| `label` | Numeric 0 for benign or 1 for malicious. |
| `domain` | Nonblank hostname or bare IPv6 address. Supply hostnames without ports, paths, query strings, or credentials. The evaluator normalizes host case, trailing DNS dots, and IPv6 notation. Subdomains count as separate hostnames. |
| `attack_type` | Nonblank category on malicious rows. Benign rows may use text or null. Categories are trimmed and case-folded, so use stable names across sources. |

### Split integrity

Duplicate entry IDs within one split, invalid values, missing columns, and empty splits cause an actionable error. A single class or unpaired rows produces a warning. The audit reports split counts and checks all three pairs of splits for shared entry IDs, pair IDs, and SHA-256 matches over exact UTF-8 Markdown or HTML. It also detects content that appears as Markdown in one split and HTML in another. Keep all variants of the same source page under one pair ID and in one split.

Potential overlap blocks publication by default. This includes overlap between a model's augmentation inventory and the validation or test split when the inventory includes matching evidence. `--allow-leakage` is available for flagged diagnostic runs. Their metrics, charts, reports, and run metadata carry the leakage status. All runs preserve the input files and the held-out sample count.

### Training augmentation inventory

For each augmented model, provide a CSV or Parquet with one row per extra training example and columns `domain` and `attack_type`. An optional numeric `label` column uses 0 and 1. With labels supplied, benign rows may have a blank attack category. Without labels, list every attack category represented in the augmented data and use an explicit category placeholder for benign rows, or supply labels when benign categories are blank.

Person 2 records the count of extra rows actually used as `augmentation_expected_rows`. The evaluator requires a matching row count and complete group fields to establish that a group was absent from augmented training. It still identifies seen groups using the entries supplied. A model-specific inventory in the manifest takes precedence over the shared CLI inventory. Original-training models use training split metadata alone.

Include `entry_id`, `pair_id`, `markdown`, or `html` where available. The evaluator compares these fields with validation and test and reports how many inventory rows supplied each field. Parquet is suitable for inventories carrying long HTML or Markdown. Group metadata alone supports exposure analysis. Exact augmentation overlap remains unverified without IDs or text.

## Person 2 model manifest

Copy the [model manifest template](input/model_manifest.example.json) into `training/output/` and fill in the delivered paths and validation-selected settings. The root object has a nonempty `models` array and optional `schema_version` of 1. Each row is one frozen model configuration.

| Field | Meaning |
| --- | --- |
| `model_name` | Unique descriptive name. Include input format, feature type, or augmentation in the name when comparing several variants of the same classifier. |
| `model_path` | Trusted local Joblib file. Relative paths resolve from the manifest directory. |
| `input_column` | `markdown` or `html`. |
| `feature_type` | Nonblank descriptor such as `keywords`, `word_tfidf`, or `char_tfidf`. |
| `augmentation` | `original` or `augmented`. JSON booleans `false` and `true` are also accepted. |
| `score_method` | `predict_proba`, `decision_function`, or `none` for prediction-only models. |
| `threshold` | Optional frozen cutoff on the configured positive-class score. A score at or above it predicts 1. Omit or use null to use the estimator's `predict()`. Probability thresholds must be in [0, 1]. |
| `hyperparameters` | Optional JSON object recording the settings used to train the fitted pipeline. |
| `augmentation_metadata_path` | Optional local CSV or Parquet path for the model's inventory. Relative paths resolve from the manifest directory. |
| `augmentation_expected_rows` | Positive integer count of extra rows actually used by an augmented model. Required for confirmed unseen cohorts for that model. |

Unknown model fields and duplicate JSON keys produce an error. Every estimator exposes `predict()` and accepts batches of raw strings. Binary estimator labels can use numeric 0 and 1 or booleans. The evaluator selects the probability or two-column margin for class 1. For a single binary margin, scikit-learn's sign points toward `classes_[1]`, so the evaluator reverses it when class 1 is first. A complete probability row must contain two values in [0, 1] summing to one within numerical tolerance. A row missing either probability has an unavailable score. Missing scores leave ranking metrics unavailable for affected subsets. An explicit threshold requires finite scores on every row.

Joblib deserialization can execute Python. Use only local files exported by Person 2 or generated by the demo. Make any custom estimator class importable at the same module path used when it was serialized. A scikit-learn version mismatch reported during loading stops the run with an actionable error. Webpage Markdown and HTML pass to the models as text.

### Validation experiment CSV

Use the [CSV header template](input/experiment_results.example.csv). The demo generates a populated CSV with computed validation scores.

| Column | Meaning |
| --- | --- |
| `split` | Use `val` or `validation` for rows included in the analysis. |
| `model_family` | Stable name such as `logistic_regression`, `naive_bayes`, or `linear_svm`. |
| `input_column` | `markdown` or `html`. |
| `feature_type` | Use `word_tfidf` and `char_tfidf` for the feature comparison. `word`, `char`, `character`, and `character_tfidf` also map to those names. Other names can appear in the other comparisons. |
| `augmentation` | `original` or `augmented`. |
| `hyperparameters` | JSON object in a quoted CSV field. Use `{}` for configurations with no tunable settings. |
| `f1` | Validation F1 for malicious examples on the 0–1 scale. |
| `comparison_group` | Optional protocol identifier for settings shared across a comparison, such as the validation split version, preprocessing, or threshold policy. |

Each ablation compares validation rows with the other recorded settings held fixed. Runs sharing the same configuration and protocol are averaged, and the CSV retains repeat counts. Hyperparameter sweeps vary one parameter while holding its peers and the other recorded settings fixed. Use separate protocol IDs when remaining settings differ. A blank protocol ID assumes shared settings, and the report flags that assumption. The comparison report counts unmatched configurations and lists which fixed fields vary among them. When a chart has more than eight sweeps or sixteen matched pairs, the CSV still contains them all. Missing, tagged synthetic, or malformed experiment data in a real run produces explicit skipped-chart entries. Quote CSV fields that contain commas, including multi-parameter JSON objects.

## Metrics and methodology

The positive class is malicious (1). TP counts flagged malicious pages, TN counts passed benign pages, FP counts benign pages incorrectly flagged, and FN counts missed malicious pages. The confusion matrix is `[[TN, FP], [FN, TP]]`, with true labels on the rows and predictions on the columns.

| Metric | Formula | Why it matters |
| --- | --- | --- |
| Accuracy | `(TP + TN) / n` | Fraction of pages classified correctly. Read alongside the class counts since one class may dominate the split. |
| Precision | `TP / (TP + FP)` | Fraction of flagged pages that really are malicious. Low precision increases the number of unnecessary reviews or blocks. |
| Recall | `TP / (TP + FN)` | Fraction of malicious pages detected. |
| F1 | `2TP / (2TP + FP + FN)` | Harmonic mean of precision and recall when both are defined. It summarizes the trade-off between false alarms and misses. |
| False-positive rate | `FP / (TN + FP)` | Fraction of benign pages incorrectly flagged. |
| False-negative rate | `FN / (TP + FN)` | Fraction of malicious pages missed. |
| Specificity | `TN / (TN + FP)` | Fraction of benign pages correctly passed. |
| ROC-AUC | Area under the curve of recall against false-positive rate as the score cutoff varies. Equivalently, `P(score_positive > score_negative) + 0.5 × P(tie)`. | Measures how well scores rank malicious pages above benign pages across cutoffs. |
| Average precision (AP) | `Σ (recall_k − recall_(k−1)) × precision_k` over successive increases in recall. | Summarizes precision across recall levels. Compare it with the malicious prevalence in the same population. |
| Inference time | Total wall-clock seconds spent producing the test labels in configured batches. | Describes classification cost under this run's hardware and batch size. |
| Sample count | `n = TP + TN + FP + FN` | Gives the denominator for overall classification results. |

Time covers the call to `predict()` or the configured scoring call and cutoff when a frozen threshold supplies the labels. Model loading, extra calls used only for ranking curves, and report generation are excluded. Timing varies across hosts and runs.

A zero denominator yields JSON `null` and an empty CSV cell. The evaluator reports ROC-AUC and AP only for subsets with both classes and a finite continuous score for every row. The same convention governs whether a model appears on the combined curves. Classification reports include both labels and use scikit-learn's per-class and aggregate reporting, with undefined values represented as null.

### Error analysis

The error exports contain the metadata needed to trace a mistake back to its test entry. They include false positives, false negatives, and entries misclassified by at least two configured models. Group tables show the number of mistakes and the eligible denominator for each rate. Attack categories are evaluated on malicious rows. The report lists domains with the highest observed error rates and categories with the most missed examples.

For models with probabilities, the high-confidence error CSV uses probability at least 0.90 for the predicted class. This is a fixed reporting rule. SVM margins have model-specific units. The probability criterion is descriptive and does not establish calibration. Raw webpage text is excluded from the error exports.

### Robustness and generalization

A group is **seen** if it appears in the training split or the model's augmentation inventory. It is **unseen** if complete training metadata establishes its absence. **Unknown** covers possible exposure when the inventory is missing, the number of rows is unverified, or the relevant group field is incomplete. Every group also has a separate `seen_in_validation` field. The JSON summary includes a cohort confirmed absent from both training and validation, and reports when that cohort is unavailable.

Cohorts pool eligible examples before computing rates, and tables report both class counts and sample counts. Differences are calculated as unseen minus seen when both rates exist. Attack categories use malicious recall and false-negative rate with their counts. Domain cohorts can include both classes and use the applicable metrics from the table above.

## TensorBoard

From the activated virtual environment, launch the viewer with the demo log directory.

```bash
tensorboard --logdir evaluation/output/demo/tensorboard --host 127.0.0.1 --port 6006
```

Open [TensorBoard on port 6006](http://127.0.0.1:6006/). For a real run, point `--logdir` at its `tensorboard/` directory. Select the run's `comparison` group for charts or a group under `models/` for test scalars, the confusion matrix, robustness metrics, and model configuration. Each scalar uses step 0 because it represents a completed evaluation.

## Run on a Linux EC2 host

Person 4 stages the repository and input files on an existing Linux EC2 instance. Keep the relative paths from the manifest valid after staging, and install the training environment dependencies in the evaluation virtual environment. Run the real command from the repository root. The charts use an off-screen backend, so the command works in a shell without a display. Check the exit code and `run_metadata.json` before uploading the run's artifacts.

For local TensorBoard inspection, Person 4 can copy the event directory from EC2 or forward port 6006 through an existing SSH connection while TensorBoard listens on `127.0.0.1` on the instance.

## Outputs and Person 4 integration

Use the [output schema](OUTPUT_SCHEMA.md) for filenames, metric keys, and examples of unavailable fields. The [team handoff](INTEGRATION.md) lists the inputs each person supplies and the files Person 4 can display directly.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| A required input is missing | Run from the repository root or pass explicit paths. Check model paths relative to the manifest. |
| Class or column validation fails | Read the error for the split, column, and zero-based row positions. Ask Person 1 to correct the source export and reissue the split. |
| The audit detects leakage | Review overlapping split names and fields. Ask Person 1 for a clean set of split files. |
| A model cannot be loaded | Verify its Joblib path, training Python and scikit-learn versions, and import path for custom estimator classes. |
| Real mode rejects a synthetic fixture | Point all inputs to the team's real artifacts. Use `--demo` for the bundled synthetic inputs. |
| Curves or validation charts are missing | Read `charts/chart_status.json` and the scope-specific reasons in `metrics/`. |
| Robustness reports unknown groups | Obtain the model-specific inventory with complete group metadata and the actual augmentation row count from Person 2. |
| An output directory belongs to another run type or has no valid completion marker | Choose a new dedicated `--output-dir`. |

## Current limitations

The overlap audit covers exact text, entry IDs, and known pair IDs. Near-duplicate pages and differently rendered variants depend on Person 1's grouping and preprocessing. The team supplies the provenance of unmarked external artifacts, the split used to fit each estimator, and the completeness of the augmentation inventory. Subgroup rates on small counts are descriptive and can vary substantially across samples. This checkout has been verified with synthetic fixtures. The real model and dataset contracts still need confirmation from Persons 1 and 2, and execution on EC2 is part of Person 4's handoff.
