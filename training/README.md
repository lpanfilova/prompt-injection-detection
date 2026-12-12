# Prompt-injection detection pilot

The pilot compares keyword matching and TF-IDF Logistic Regression (A), a zero-shot Qwen3.5-0.8B next-token readout (B), and Qwen3.5-0.8B-Base with a trained head over frozen final-token representations (C). Both Qwen paths use one forward pass per page and generate zero tokens. Run C saves the fitted head separately from the pinned Qwen checkpoint.

## Run

From the repository root with Python 3.12:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r training/requirements.txt

.venv/bin/python -m training.run_pilot --output training/artifacts/browsesafe-plus-plus-markdown
```

The default run reads `data/train.parquet` and `data/val.parquet` and samples complete pairs. Use `--train`, `--validation`, and `--view` to set the sources and view explicitly. For an independent pilot on the public BrowseSafe-Bench HTML data:

```sh
.venv/bin/python -m training.run_pilot --public-proxy \
  --output training/artifacts/browsesafe-bench-html
```

The public pilot samples balanced subsets from the published train and test splits, using the latter as a held-out check at fixed score thresholds. It excludes exact post-clipping text matches across those splits. The public export lacks pair IDs, so its pair accuracy field is empty. The two datasets and text views should be identified separately when reporting results.

## Outputs

- `config.json` records the source, sample IDs, model revisions, limits, devices, and package versions.
- `predictions.csv` records labels, scores, binary predictions, truncation, and warmed batch-one latency per held-out page.
- `metrics.csv` reports F1, precision, recall, false-positive rate, ROC-AUC, and latency percentiles. Pair accuracy is included for paired input.
- `tfidf_logistic.joblib` contains text clipping, vectorization, and the fitted classifier. `frozen_qwen_head.joblib` maps the base model's final-token representation to an injection score.

By default, each model sees up to 4,096 page characters. Long pages keep the beginning and end. Qwen also has a 1,536-token limit including any prompt tokens. Device selection is automatic and can be overridden with `--device`. Run C fit time includes training embedding extraction and head fitting. Latency excludes model loading. The zero-shot score is the softmax over its two allowed answer tokens.

## Committed pilot results

The BrowseSafe-Bench HTML pilot's `metrics.csv`, `predictions.csv` and `config.json` are committed in `training/results/pilot/`, so evaluation code can be built before the BrowseSafe++ splits are ready. The predictions hold page IDs, labels, scores and latencies only, with no page text. Fitted models stay in the ignored `training/artifacts/` folder.
