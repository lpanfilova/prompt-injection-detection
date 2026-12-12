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

# Detector interface and the v0 model (P2-03)

Every trained model is a folder that loads through one function (PLAN section 6.3):

```python
from training.detector import load_detector

det = load_detector("training/artifacts/models/v0")  # or "hf://<org>/pid-detector/v0[@revision]"
det.score(["<html>...</html>"])   # np.ndarray of floats in [0, 1]
det.predict(texts)                # np.ndarray of 0/1, 1 when score >= det.threshold
det.threshold, det.view, det.card # threshold fixed on validation, "html"/"markdown", model_card.json
```

`model_card.json`'s `family` picks the loader:

- `sklearn`: `model.joblib`, a full scikit-learn pipeline on raw text. It needs scikit-learn and joblib only, never torch.
- `qwen-head`: `head.pt` (the PLAN 7.2 head) and `qwen.json` (base model, pinned revision, `clip` policy, token limit, pooling). Qwen loads at the pinned revision the first time `score` is called.

Feed each model the text view in `det.view`. v0 reads raw HTML.

| Module | Purpose |
|---|---|
| `detector.py` | `load_detector`, both detector classes, `hf://` parsing, `save_sklearn_model` |
| `model_card.py` | `write_model_card` / `read_model_card` with the PLAN 6.3 fields, `git_sha`, `file_sha256` |
| `metrics.py` | `threshold_at_fpr` (PLAN 6.5 policy) and `compute_metrics` (recall at 1% FPR, ROC-AUC, PR-AUC, F1, pair metrics, latency percentiles) |
| `logs.py` | `predictions.csv` and `experiments.csv` writers with the PLAN 6.4 columns |
| `head.py`, `qwen_encoder.py` | The Qwen head and the frozen-Qwen feature extractor used by `qwen-head` models |
| `train_v0.py` | Trains the placeholder `v0` |
| `publish.py` | Uploads a model folder to an existing model repo (not run yet) |

## v0

`v0` is a placeholder: word TF-IDF (1–2 grams) and Logistic Regression (`class_weight="balanced"`, seed 42), trained on the public BrowseSafe-Bench `train` split (HTML). 20% of those pages are held out for validation, grouped by a hash of the page text, and the threshold is fixed there at 1% FPR. It is not trained on BrowseSafe++, so its numbers are not comparable with `v1`.

```sh
.venv/bin/python -m training.train_v0          # about 2 minutes on a laptop
```

It writes the model folder to `training/artifacts/models/v0/`, which git ignores, and `predictions.csv` plus a copy of the card to `training/results/v0/`.

## Tests

```sh
.venv/bin/python -m pytest training/tests -q
```

The tests use synthetic pages (or `data/fixtures/tiny.parquet` once it exists), a mocked Hub download and a fake Qwen encoder, so they need no network. The `v0` test runs only when the local folder exists.
