# Model evaluation for prompt injection detection

This is Person 3's contribution to the CMPE255 Data Mining final project. The evaluator compares frozen classifiers on the same Markdown or HTML pages, checks split integrity, and exports results for the report and Streamlit app. It also analyzes Person 2's recorded BrowseSafe-Bench pilot and `v0` validation results while the team prepares BrowseSafe++.

## How it works

```mermaid
flowchart LR
    splits["Parquet train, validation, and test splits"] --> audit["Validate rows and audit split overlap"]
    manifest["Frozen model manifest or team model cards"] --> infer["Run batched inference on validation or confirmed final test"]
    audit --> infer
    infer --> metrics["Compute metrics, curves, and errors"]
    pilot["Recorded pilot config, metrics, and predictions"] --> metrics
    recorded["Recorded v0 model card and validation predictions"] --> metrics
    infer --> robust["Measure performance by training exposure"]
    audit --> robust
    inventory["Training augmentation inventory"] --> robust
    trials["Validation experiment CSV"] --> ablation["Match configurations and compare validation F1"]
    metrics --> output["JSON, CSV, PNG, Markdown, and TensorBoard"]
    robust --> output
    ablation --> output
```

Each model configuration specifies its raw text field and fixed decision rule. The evaluator preserves the fitted preprocessing, input row order, and evaluation sample count. Person 2 chooses models, hyperparameters, and thresholds before the final test. Validation leaves the test file unopened.

| Path | Purpose |
| --- | --- |
| `evaluate.py`, `src/evaluate.py` | Command-line entry point and run orchestration |
| `src/pilot.py` | Recorded A–C, model-card and Laya validation adapters, plus the fitted Run A adapter |
| `src/data_loader.py`, `model_loader.py` | Split and manifest validation, leakage checks, and batched inference |
| `src/metrics.py`, `error_analysis.py`, `robustness.py` | Overall metrics, mistake tables, and training exposure analysis |
| `plots.py`, `src/visualizations.py` | PLAN §6.4 chart API and shared headless rendering |
| `src/experiments.py` | Matched validation comparisons and native training CV sweeps |
| `src/reporting.py`, `tensorboard_logger.py`, `artifacts.py` | Markdown summaries, event files, and complete run publication |
| `src/demo.py`, `tests/` | Synthetic fixtures and pytest coverage |
| `input/`, `output/` | Local staging area with tracked templates, and generated artifacts |

## Install and run

Run the commands from the repository root with Python 3.12. The requirements pin the numeric, model serialization, chart, and TensorBoard dependencies to the versions used for local verification.

```bash
python3.12 -m venv evaluation/.venv
source evaluation/.venv/bin/activate
python -m pip install -r evaluation/requirements.txt
```

NumPy, pandas, and PyArrow handle data and Parquet files. Scikit-learn and Joblib load classifiers and calculate metrics. Matplotlib and Seaborn render charts using the Agg backend. Pillow and TensorBoardX write chart images and evaluation values into TensorBoard event files. The TensorBoard package provides the viewer, and pytest runs the tests.

### Synthetic demo

```bash
python -m pytest evaluation/tests -q
python -m evaluation.evaluate --demo --out evaluation/results --seed 42 --batch-size 1
```

The demo creates disjoint Parquet splits using domain categories such as `social_media`. It fits fixture-only TF-IDF pipelines and writes the team-format validation experiment table. The synthetic logistic regression uses a fitted clipping, TF-IDF, and classifier pipeline like Person 2's Run A. The fixture also includes a keyword baseline, Multinomial Naive Bayes, linear SVM, and deliberately imperfect synthetic predictions.

These results go to `evaluation/results/demo/`. The default without `--out` is `evaluation/output/demo/`. Metrics, charts, and event files mark the run as synthetic. To exercise a trusted local detector on splits derived from Person 1's tiny fixture, supply marked train and validation Parquets and add `--fixture-data`. The evaluator requires a synthetic marker on both inputs and sets the run scope to `fixture`.

### Recorded BrowseSafe-Bench pilot

Person 2 committed the same 200 public HTML pages' predictions for four runs. Run A includes a keyword rule count at threshold 1.0 and a clipped TF-IDF logistic pipeline at threshold 0.5. Run B scores the zero-shot Qwen answer tokens. Run C feeds frozen Qwen representations into a fitted logistic head. The committed configuration identifies the public dataset's `test` split as the pilot evaluation source. See [Person 2's training implementation](https://github.com/lpanfilova/prompt-injection-detection/tree/aa330e4/training).

```bash
python -m evaluation.evaluate --pilot-results training/results/pilot --seed 42
```

The evaluator checks unique IDs, equal page membership and labels across runs, disjoint recorded training IDs, and consistency with the original cutoffs and summary metrics. It uses the supplied scores and warmed batch-one timings. The output goes to `evaluation/output/pilot/` with `evaluation_split=pilot`. Pair, domain, and attack breakdowns require source metadata. Tuning and ablation charts require a separate validation experiment grid.

To generate only the eight chart types from the recorded pilot, use the public DataFrame interface.

```python
from evaluation.plots import adapt_pilot_predictions, generate_plots

pages, models = adapt_pilot_predictions("training/results/pilot")
generate_plots(pages, "evaluation/output/pilot-charts", model_info=models)
```

The same `generate_plots` function accepts native predictions using `run_id`, `entry_id`, `split`, `label`, `score`, and `prediction`. It aligns runs by entry ID and requires a common label and split for each page. `model_info` can supply `model_family`, `threshold`, and an explicit `score_type`. Latency charts use recorded `n_chars` and `latency_ms`, and calibration uses declared probability scores. The individual `plot_*` functions use the same inputs and write 150 DPI PNGs under `charts/`.

### Recorded v0 validation

The later `v0` fits balanced Logistic Regression over full-HTML word TF-IDF. Person 2 selected its threshold on a validation subset drawn from the public BrowseSafe-Bench training split. The committed directory has the model card and 2,208 validation predictions in the `training.logs` schema. Live verification requires the original fitted weights from Person 2. [Detector and v0 implementation](../training/train_v0.py)

```bash
python -m evaluation.evaluate --recorded-validation training/results/v0 --seed 42
```

Results go to `evaluation/output/recorded-val/`. The evaluator preserves the supplied predictions and accepts legacy rounding at a recorded cutoff. Newer logs retain full score precision and often time only part of the validation split. This route also accepts Laya validation directories with `run_info.json` and `predictions.csv`. The recorded exports lack the training IDs and source fields needed for an independent overlap audit.

### Live validation and final test

Stage Person 1's `train.parquet`, `val.parquet` and `manifest.json` under `data/processed/`. Stage the trusted `v1` and `qwen-head` folders under `training/artifacts/models/` and install their training runtime. Validation is the default. `--models` also accepts explicit directories, and `--model-root` changes the search root for short names. Legacy split inputs and `--model-manifest` remain supported.

```bash
python -m evaluation.evaluate --models v1,qwen-head --split val --out evaluation/results \
    --train-data data/processed/train.parquet --val-data data/processed/val.parquet \
    --experiments training/results/experiments.csv --batch-size 1 --seed 42
```

For P3-06, run the held-out command only after Person 2 confirms the final configurations and thresholds and the confidence-interval procedure is ready. Supply the actual approved model-card directories or frozen manifest. The public placeholder and development sample are validation inputs.

```bash
python -m evaluation.evaluate --split test --confirm-frozen \
    --model-manifest evaluation/input/frozen-models.json \
    --experiments training/results/experiments.csv --batch-size 1 --seed 42
```

Live outputs default to `evaluation/output/val/` and `evaluation/output/test/`. Supply `--augmentation-metadata data/processed/train_augmented.parquet` when it describes the model's augmented training. Explicit validation output adds the issue #27 copies under `val/` and `summary.md`, alongside the canonical files Person 4 reads. Live team validation at `--out evaluation/results` also copies event files to `runs/eval-val/<run_id>/`. Sample, fixture, and recorded runs keep their copies inside the chosen output directory. `run_metadata.json` is the completion marker.

### Fitted Run A pilot bundle

Once Person 2 supplies a team-data Run A directory containing `config.json`, `metrics.csv`, and `tfidf_logistic.joblib`, the evaluator can validate it directly. Make Person 2's `training.pilot_data` module importable at the revision used to save the pipeline.

```bash
python -m evaluation.evaluate --split val \
    --train-data data/processed/train.parquet --val-data data/processed/val.parquet \
    --pilot-model-dir training/artifacts/team-pilot-a --batch-size 1
```

This route loads the pipeline's clipping transformer and applies the cutoff from the Run A summary. It uses the supplied validation rows, even when the pilot originally sampled fewer pages. Training exposure uses the recorded `train_ids`. The saved Qwen head expects embeddings and requires Person 2's matching inference code. The recorded Qwen scores can already be evaluated through `--pilot-results`.

## Person 1 data contract

Deliver nonempty `train.parquet`, `val.parquet`, and `test.parquet` files with the following case-sensitive columns. A Run A pilot can use just the required identifiers, label, and selected view. Evaluation projects the required text and audit fields when loading Parquet. Only the configured raw view reaches the model.

| Column | Accepted values |
| --- | --- |
| `entry_id` | Unique nonblank string or integer ID for each example. Leading and trailing whitespace are trimmed from string IDs. |
| `pair_id` | Nonblank string or integer ID shared by related pages. Use null for an unpaired page. |
| `markdown` | Nonblank Markdown text. Its original whitespace and contents are passed to the model. |
| `html` | Nonblank HTML text. It is processed as a string. |
| `label` | Numeric 0 for benign or 1 for malicious. |
| `domain` | BrowseSafe++ category such as `workspace` or `social_media`. Hostnames and bare IPv6 addresses are also accepted for earlier fixtures and datasets. |
| `attack_type` | Named category on malicious rows. The team uses `none` on benign rows. Null is accepted for benign rows. |

### Split integrity

Duplicate entry IDs, invalid values, missing required columns, and empty splits cause an actionable error. A single class or unpaired rows produces a warning. The audit checks the splits loaded for the run for shared IDs, exact Markdown and HTML overlap, and exact `title` or `benign_task` overlap where those grouping fields are available. The live pilot also checks exact overlap after its configured character clipping. Person 1 groups related pairs before splitting.

Potential overlap blocks publication by default. This includes overlap between a model's augmentation inventory and the validation or test split when the inventory includes matching evidence. `--allow-leakage` is available for flagged diagnostic runs. Their metrics, charts, reports, and run metadata carry the leakage status. All runs preserve the input files and the held-out sample count.

### Training augmentation inventory

Provide the complete `train_augmented.parquet` or an inventory of extra examples with `domain` and `attack_type`. When `augmentation` is present, `none` identifies original rows and the count of extra rows comes from the remaining rows. The overlap audit considers the complete file and checks `source_entry_id` against held-out entry IDs. Include numeric `label` so attack exposure uses only malicious rows.

Person 2 records the count of extra rows actually used as `augmentation_expected_rows`. The evaluator requires a matching row count and complete group fields to establish that a group was absent from augmented training. It still identifies seen groups using the entries supplied. A model-specific inventory in the manifest takes precedence over the shared CLI inventory. Original-training models use training split metadata alone.

Include `entry_id`, `pair_id`, `markdown`, or `html` where available. The evaluator compares these fields with validation and test and reports how many inventory rows supplied each field. Parquet is suitable for inventories carrying long HTML or Markdown. Group metadata alone supports exposure analysis. Exact augmentation overlap remains unverified without IDs or text.

## Person 2 model interfaces

`--models` delegates to `training.detector.load_detector`, uses the card's `view`, and applies its stored `score >= threshold` rule once per page. The native sklearn loader restores the fitted preprocessing and class-1 scoring. Person 2's calibrated SVM uses `predict_proba`, and the legacy decision-function fallback uses the detector's sigmoid scale. Keyword scores are rule shares. Qwen bundles use `head.pt` and `qwen.json` with the pinned backbone and token policy. Keep the required custom modules and runtime versions from the training revision available.

For a fitted scikit-learn pipeline, use the [model manifest template](input/model_manifest.example.json) and fill in the delivered paths and validation-selected settings. The root object has a nonempty `models` array and optional `schema_version` of 1. Each row is one frozen model configuration.

| Field | Meaning |
| --- | --- |
| `model_name` | Unique descriptive name. Include input format, feature type, or augmentation in the name when comparing several variants of the same classifier. |
| `model_path` | Trusted local Joblib file. Relative paths resolve from the manifest directory. |
| `input_column` | `markdown` or `html`. |
| `feature_type` | Nonblank descriptor such as `keywords`, `word_tfidf`, or `char_tfidf`. |
| `augmentation` | `original` or `augmented`. JSON booleans `false` and `true` are also accepted. |
| `score_method` | `predict_proba`, `decision_function`, `none`, or `detector_score` for a local team detector folder. |
| `model_family`, `score_type` | Optional chart family and score semantics. Declare probability scores for calibration and high-confidence errors when supported by the model. |
| `threshold` | Optional frozen cutoff on the configured positive-class score. A score at or above it predicts 1. Omit or use null to use the estimator's `predict()`. Probability thresholds must be in [0, 1]. |
| `hyperparameters` | Optional JSON object recording the settings used to train the fitted pipeline. |
| `threshold_policy`, `train_manifest_sha` | Optional validation cutoff policy and training data provenance copied from Person 2. |
| `augmentation_metadata_path` | Optional local CSV or Parquet path for the model's inventory. Relative paths resolve from the manifest directory. |
| `augmentation_expected_rows` | Positive integer count of extra rows actually used by an augmented model. Required for confirmed unseen cohorts for that model. |

Unknown model fields and duplicate JSON keys produce an error. Every estimator exposes `predict()` and accepts batches of raw strings. Binary estimator labels can use numeric 0 and 1 or booleans. The evaluator selects the probability or two-column margin for class 1. For a single binary margin, scikit-learn's sign points toward `classes_[1]`, so the evaluator reverses it when class 1 is first. A complete probability row must contain two values in [0, 1] summing to one within numerical tolerance. A row missing either probability has an unavailable score. Missing scores leave ranking metrics unavailable for affected subsets. An explicit threshold requires finite scores on every row.

Joblib deserialization can execute Python. Use only local files exported by Person 2 or generated by the demo. Make any custom estimator class importable at the same module path used when it was serialized. A scikit-learn version mismatch reported during loading stops the run with an actionable error. Webpage Markdown and HTML pass to the models as text.

### Validation experiment CSV

Use the [CSV header template](input/experiment_results.example.csv). The demo generates a populated CSV with computed validation scores.

| Column | Meaning |
| --- | --- |
| `family`, `model` | Model group and algorithm identifier. Keep both stable across configurations of an algorithm. |
| `view` | `markdown` or `html`. |
| `features` | `word_tfidf` or `char_tfidf` for the TF-IDF comparison. `word` and `char` are accepted aliases. |
| `augmentation` | `original` or `augmented`. |
| `params_json` | JSON object in a quoted CSV field. Use `{}` when there are no tunable settings. |
| `val_f1` | Validation F1 for malicious examples on the 0–1 scale. |
| `cv_pr_auc`, `val_pr_auc`, `val_recall_at_1fpr` | Optional scores kept in the normalized table. A sweep with CV PR-AUC for every compared value uses that metric. |
| `comparison_group` | Optional validation protocol identifier. The parser uses `git_sha` and `n_val` as a fallback when both are available. |

The legacy `split,model_family,input_column,feature_type,augmentation,hyperparameters,f1` schema remains supported. In the current trainer CSV, `params_json.stage=cv` with blank validation fields identifies training-fold tuning, which feeds CV sweeps and `cv_trials.csv`. Validation rows feed matched ablations. Explicit test rows are excluded. The parser preserves `data_tag` and validation size as comparability evidence. Pilot `metrics.csv` is a separate format.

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
| PR-AUC | Same calculation as average precision, following Person 2's metric implementation. | Keeps evaluation and training tables comparable. |
| Recall at validation's 1% FPR cutoff | Recall at Person 2's fixed cutoff selected under the 1% FPR policy. | Read with the observed FPR, which can exceed 1% on another split. |
| Recall with FPR ≤ 1% | Recall at the configured rule when measured FPR is at most 0.01. | Records whether the budget was met on the evaluated split. |
| Pair accuracy and ranking | Correct complete pairs divided by complete pairs. Ranking counts scored complete pairs with a higher score for the injected page. | Shows whether the detector distinguishes a page from its injected twin. Tied scores count as a ranking miss. |
| Inference time | Total wall-clock seconds spent producing live evaluation labels or summed recorded pilot latency. | Describes classification cost under the recorded hardware and batch size. |
| Sample count | `n = TP + TN + FP + FN` | Gives the denominator for overall classification results. |

Time covers the call to `predict()` or the configured score and cutoff. Live timing includes the first scoring call, which can initialize a lazy Qwen model. Per-page percentiles use a batch-one run or finite recorded timings. The report gives the timed-page denominator overall and in fixed bins of up to 4,096, 4,097–16,384, 16,385–65,536, and over 65,536 raw characters. `meets_team_target` is evaluated at the documented validation-selected cutoff and requires observed recall of at least 90% and observed FPR of at most 1%.

A zero denominator yields JSON `null` and an empty CSV cell. The evaluator reports ROC-AUC, AP, and PR-AUC only for subsets with both classes and a finite ranking score for every row. The keyword pilot's rule counts supply ranking scores. Its counts and SVM margins are unsuitable for probability-based error confidence. Threshold sweeps visualize the supplied scores and mark the configured cutoff. The evaluator uses that cutoff for all reported decisions.

### Error analysis

The error exports contain the metadata needed to trace a mistake back to its test entry. They include false positives, false negatives, and entries misclassified by at least two configured models. Group tables show the number of mistakes and the eligible denominator for each rate. Attack categories are evaluated on malicious rows. The report lists domains with the highest observed error rates and categories with the most missed examples.

For models with probabilities, the high-confidence error CSV uses probability at least 0.90 for the predicted class. This is a fixed reporting rule. SVM margins have model-specific units. The probability criterion is descriptive and does not establish calibration. Raw webpage text is excluded from the error exports.

### Robustness and generalization

A group is **seen** if it appears in the training split or the model's augmentation inventory. It is **unseen** if complete training metadata establishes its absence. **Unknown** covers possible exposure when the inventory is missing, the number of rows is unverified, or the relevant group field is incomplete. Every group also has a separate `seen_in_validation` field. The JSON summary includes a cohort confirmed absent from both training and validation, and reports when that cohort is unavailable.

Cohorts pool eligible examples before computing rates, and tables report both class counts and sample counts. Differences are calculated as unseen minus seen when both rates exist. Attack categories use malicious recall and false-negative rate with their counts. Domain cohorts can include both classes and use the applicable metrics from the table above.

A model-card training-manifest mismatch or a different training-pair count makes exposure unknown for that model. The cohort analysis describes the supplied models and splits. Controlled leave-one-group-out experiments require separate fits and validation cutoffs for each excluded category.

## TensorBoard

From the activated virtual environment, launch the viewer with the demo log directory.

```bash
tensorboard --logdir evaluation/results/demo/tensorboard --host 127.0.0.1 --port 6006
```

For an explicit output, point `--logdir` at its `tensorboard/` directory or the issue #27 `runs/eval-val/` copy. Select `comparison` for model comparisons and calibration. Each model run contains its scalars, confusion matrix, configuration, and a native PR curve if ranking scores are available. Its PR-axis note explains when the plugin uses normalized distinct-score ranks. The actual cutoffs and exported scores stay in their original units. [TensorBoard on port 6006](http://127.0.0.1:6006/)

## Run on a Linux EC2 host

Person 4 can stage the same local inputs on a Linux EC2 instance or a Linux CI runner. Keep the relative model paths valid and install the matching training runtime. Run from the repository root. The charts use an off-screen backend. Check the exit code and `run_metadata.json` before publishing the run. The recorded pilot and standard scikit-learn route run without PyTorch.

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

Local verification covered the public recorded pilot and placeholder, recorded Laya, the standalone demo, and live classical detectors fitted only on Person 1's synthetic fixture. The real sample and full validations require authorized splits and the fitted bundles. Person 4's staging and dashboard contracts were exercised locally. GitHub Actions, hosted TensorBoard, and EC2 execution remain to be verified with team inputs. See the handoff for later experiment and reporting work. [Team integration](INTEGRATION.md)
