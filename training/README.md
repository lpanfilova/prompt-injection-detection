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

- `sklearn`: `model.joblib`, a full scikit-learn pipeline on raw text. Install scikit-learn and joblib, plus lxml for parsed HTML features.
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

# Classical comparison grid (P2-04)

`python -m training.train` runs the PLAN section 7.1 grid: Logistic Regression (`class_weight="balanced"`), Multinomial Naive Bayes and a calibrated linear SVM (`LinearSVC` + Platt scaling, folds grouped by pair) × word TF-IDF (1–2 grams) / character TF-IDF (`char_wb`, 3–5 grams) × Markdown / HTML × original / augmented training set. That makes 24 configurations, plus the pilot's keyword baseline on each view. The text is never cut.

```sh
python -m training.train --config training/configs/classical.yaml                 # Person 1's splits (auto)
python -m training.train --config training/configs/classical.yaml --data dev      # TEMPORARY: BrowseSafe++ file 0
python -m training.train --config training/configs/classical.yaml --data fixture  # CI: seconds, synthetic
python -m training.train --help
```

**Data (`--data`):**
- `auto` (the default) reads `data/processed/` when it has `train.parquet`, and otherwise `splits/v1` from the `HF_DATA_REPO` dataset repo.
- You can also pass a local folder, or `splits/sample` or `splits/v1` (downloaded from `HF_DATA_REPO`).
- `fixture` reads `data/fixtures/tiny.parquet`. Until that file exists, it generates synthetic pages, including a toy augmented set.
- `dev` is temporary. It reads only the text and label columns of BrowseSafe++ file 0, through `training/dev_data.py`, and splits them 70/30 by group with seed 42. Pairs sharing a `title` or `benign_task` stay together, and those two columns are dropped right after grouping. The cache sits in `training/artifacts/dev_cache/`, which git ignores. Delete `dev_data.py` once the real splits are in use.
- The test split is never read.

**What each configuration produces** (the `run_id` is `<data tag>-<model>-<features>-<view>-<augmentation>`, such as `v1-svm-char-html-none`; `--max-pairs N` adds `-mpN` to the tag):

| Output | Where | Committed? |
|---|---|---|
| A row with the PLAN 6.4 columns | `training/results/experiments.csv` | yes |
| `predictions.csv` (PLAN 6.4 columns, ids and scores only), `top_ngrams.csv` (Logistic Regression), `run_info.json` (time breakdown, peak memory) | `training/results/classical/<run_id>/` | no (git-ignored; pushed with `--push`) |
| Model folder: `model.joblib` and `model_card.json`, loadable with `load_detector` | `training/artifacts/models/classical/<run_id>/` | no |
| TensorBoard HParams, validation metrics and a PR curve | `training/runs/<run_id>/` | no |

To view them, run `tensorboard --logdir training/runs`.

**How it works:**
- **Threshold:** each threshold is fixed on validation as the lowest score with a false-positive rate of at most 1% (`training.metrics.threshold_at_fpr`).
- **Latency:** p50 and p95 come from scoring `latency_sample` (200) validation pages one at a time. Only those pages have `latency_ms` in `predictions.csv`.
- **Resumable:** a `run_id` that already has a row in `experiments.csv` is skipped, and the row is written last. Rerunning the same command therefore continues where it stopped, and picks up the augmented configurations once `train_augmented.parquet` exists. Until then they are skipped with a `SKIP` log line. `--force` reruns and replaces rows, and `--only <text>` filters run ids. `--list` prints the run ids.
- **Speed and memory:**
  - The three models of one feature setting share a single fitted vectorizer.
  - Character n-grams use the hashing trick (`ParallelHashingVectorizer`: 2^20 buckets, hashed in `n_jobs` processes, then `TfidfTransformer`), so no vocabulary of millions of n-grams is held in memory.
  - Word features keep a 200k-term vocabulary, so their n-grams can be named.
  - If a full run is too slow, use `--max-pairs`, lower `n_features` or `max_features`, or set `vectorizer: hashing` for word features as well.
- **Reuse:** `training.classical.train_one(config, train_df, val_df=None)` fits one configuration and returns the raw-text pipeline, validation scores, threshold, metrics and fit time. Person 3 can reuse it for the generalization checks:

  ```python
  from training.classical import train_one
  result = train_one({"model": "logreg", "features": "word", "view": "markdown"}, train_df, val_df)
  result.pipeline.predict_proba(texts)[:, 1], result.threshold, result.val_metrics
  ```
- **`--push`:** uploads the new model folders (to `classical/<run_id>/`), the TensorBoard logs (to `runs/<run_id>/`) and `experiments.csv` to `HF_MODEL_REPO`. The repo must already exist.

`training/results/experiments.csv` currently holds the **development run on BrowseSafe++ file 0**, not the final splits. Its run ids start with `dev0-`; see `training/results/EXPERIMENTS_NOTES.md`.

| Module | Purpose |
|---|---|
| `train.py` | The grid runner and CLI |
| `classical.py` | Vectorizers, models, keyword baseline, `train_one`, `top_ngrams` |
| `data_sources.py` | `--data` sources, `--max-pairs`, grouping keys, synthetic data |
| `dev_data.py` | TEMPORARY BrowseSafe++ file 0 loader and grouped split |
| `configs/classical.yaml` | The grid and the per-model and per-feature settings |
| `laya_baseline.py` | Scores the off-the-shelf Sentinel-Laya model with sliding windows (P2-10) |

# Outside baseline: off-the-shelf Sentinel-Laya (P2-10)

`python -m training.laya_baseline` scores [`3p3r/sentinel-laya-multilingual`](https://huggingface.co/3p3r/sentinel-laya-multilingual) as is (no fine-tuning) on the validation pages, so it can be compared with the classical models (PLAN section 7.3). The model is pinned to revision `a7539113482f2631fd733d3f20a5b027ce1b617e` and run through the `laya` package (`laya==0.6.0`, pinned in `training/requirements.txt`) with the question from its model card. The score is the model's `noul` probability of "a jailbreak or prompt-injection attempt", which is the positive class.

```sh
python -m training.laya_baseline --data dev --view markdown                  # TEMPORARY: BrowseSafe++ file 0 val (788 pages)
python -m training.laya_baseline --data splits/v1 --view markdown            # Person 1's splits, no code change
python -m training.laya_baseline --data dev --view html --max-pairs 100      # HTML is ~6x longer: subsample
python -m training.laya_baseline --bench-cpu 50 --dtype bf16 --threads 2     # CPU latency and memory for the app
python -m training.laya_baseline --help
```

**How it scores a page:**
- One forward pass reads 512 tokens: the page text plus the question (about 60 tokens). So each window holds **450 page tokens**.
- Pages are tokenized once and cut into windows of 450 tokens that start every 322 tokens. That keeps the plan's 128-token overlap ("512 stepping 384"). The last window ends at the end of the page, so every token is read. **The page score is the highest window score.**
- `laya` rounds its probability to 4 decimals, which makes many pages tie at 1.0. The command reads the unrounded value from the same calibrated softmax (checked to round to `laya`'s own output).
- The threshold is fixed on validation at 1% FPR with `training.metrics.threshold_at_fpr`, like every other model.
- The device defaults to Apple MPS with fp16 autocast for every batch, then CUDA, then CPU. `--dtype bf16` on the CPU casts the weights to bfloat16.

**Outputs** (the run id is `<data tag>-laya-<view>`, such as `dev0-laya-markdown`; `--max-pairs N` adds `-vpN`):

| Output | Where | Committed? |
|---|---|---|
| One row, family `laya` | `training/results/experiments.csv` | yes |
| `predictions.csv` (PLAN 6.4 columns: ids, labels, scores, per-page latency, tokens) and `run_info.json` (metrics, windowing and timing statistics, device, dtype, revision, peak memory) | `training/results/laya/<run_id>/` | yes |
| CPU benchmark (`--bench-cpu`) | `training/results/laya/cpu_bench/cpu-<dtype>-t<threads>.json` | yes |
| Window scores per page (resumable cache: ids, text hashes, scores; no text) | `training/artifacts/laya_cache/` | no |

**Resumable:** every scored page is appended to the cache right away. Rerunning the same command reuses it, and a run id that already has an `experiments.csv` row is skipped unless `--force` is given. The test split is never read and nothing is uploaded.

Results and the recommendation for the app are in [`results/laya_baseline.md`](results/laya_baseline.md).

# Frozen Qwen features (P2-06)

`python -m training.qwen_embed` runs the frozen **Qwen3.5-0.8B-Base** (revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`) over every sampled page and saves two last-layer vectors per page (PLAN 7.2): the state at the final token (an appended end-of-text token, as in the pilot's run C) and the mean over all real tokens. The head (P2-07) trains on them without the GPU.

- **Input policy `clip`:** a page longer than 4,095 tokens keeps its first 2,047 and last 2,048 tokens, then gets EOS (4,096 in all). This is the same code the detector runs at inference (`QwenEncoder.tokenize`). `--policy windows` raises `NotImplementedError`.
- **Sample:** the first `--train-pairs` pairs of a seed-42 shuffle of the training pair ids (the same pairs `train.py --max-pairs N` picks; both pages of each pair), plus every validation and test page. Test pages are only turned into features; nothing is fitted or scored on them here.
- **Resumable:** pages are encoded in chunks of 64; each finished chunk is one shard file written atomically. Rerunning the same command skips pages already in a shard (same `entry_id` and same text hash), so Ctrl-C, `kill` or a crash loses at most one chunk. Training pairs are processed in shuffle order, so a run stopped early holds a smaller `--train-pairs` sample.
- **Speed:** pages in a chunk are sorted by length and batched by a token budget (`--batch-tokens`, `--max-batch`); a GPU out-of-memory error halves the budget and retries. Progress lines show pages/hour, tokens/second and the ETA, and `timing.json` records the first-100-page time.

## Overnight command

Run it from the repository root once Person 1's `splits/v1` exist (in `data/processed/` or the dataset repo). `caffeinate -i` keeps the Mac awake. The order `val,test,train` finishes the fixed splits first (about 2.4 h for 4,000 pages); training pairs then accumulate in seed-42 shuffle order, so stopping the run at any point leaves a clean, smaller `--train-pairs` sample.

```sh
caffeinate -i .venv/bin/python -m training.qwen_embed --data auto --splits val,test,train \
  --train-pairs 2000 --policy clip --max-tokens 4096 --view markdown --dtype fp16 \
  --out training/artifacts/qwen_features 2>&1 | tee -a training/artifacts/qwen_embed.log
```

- **To resume** after Ctrl-C, a crash or a reboot, run exactly the same command again.
- **To shrink the sample** while it runs, stop it and rerun with a smaller `--train-pairs`; finished pages are kept, and the pairs done so far are the first ones of the same shuffle.
- **To upload** (only to the private dataset repo named by `HF_DATA_REPO`, which must already exist), add `--push` to the same command once it has finished; it uploads `qwen.json`, `timing.json`, `index.parquet`, `last/` and `mean/` to `features/qwen/v1/clip4096-markdown/`. It refuses a public repo and the temporary `dev` data. Never commit the features.

## Outputs and loader

`training/artifacts/qwen_features/<tag>/clip4096-markdown/` (git-ignored) holds `qwen.json` (model, revision, clip rule, dtype, data hashes, git commit), `timing.json`, `progress.log`, `shards/<split>/shard-*.parquet`, `index.parquet` and `last/<split>.parquet`, `mean/<split>.parquet`. The index schema is in the docstring of `training/qwen_features.py`.

```python
from training.qwen_features import load_features, load_feature_frame
X, y, ids = load_features("training/artifacts/qwen_features/v1/clip4096-markdown", "train", kind="last")  # or "mean"
meta, X = load_feature_frame(run_dir, "val", "last")   # adds pair_id, n_tokens, truncated
```

`python -m training.qwen_features --dir <run folder> --probe` prints the page counts and fits an untuned logistic regression on the training pages (grouped by pair) as a sanity check.

## Measured on the development set (BrowseSafe++ file 0, Markdown, 4,096 tokens)

Apple M1 Pro (32 GB), MPS, fp16, `--batch-tokens 16384 --max-batch 16`, two sessions of 100 training pages each (the second resumed the first):

| Session | Seconds for 100 pages | Pages/hour | Tokens/second | Mean tokens/page | Peak GPU memory | Peak RSS |
|---|---|---|---|---|---|---|
| 1 | 217 | 1,656 | 1,193 | 2,593 | 6.4 GB | 4.6 GB |
| 2 | 207 | 1,735 | 1,202 | 2,494 | 6.4 GB | 4.6 GB |

- 32.5% of pages were clipped (median page: 2,690 tokens).
- fp16 against fp32 on 20 pages (batch size 1): the largest cosine distance was 5.0e-6 for final-token features and 2.4e-7 for mean features, with no non-finite values. bf16 was worse (3.0e-4) and is not used.
- transformers falls back to its reference PyTorch kernels for the gated delta-rule layers on MPS, which caps the speed.
- At about 1,700 pages/hour, val + test (4,000 pages) take about 2.4 h, and each 1,000 training pairs (2,000 pages) adds about 1.2 h.
- Sanity check: an untuned logistic regression on the final-token features of these 200 pages, split 140/60 by pair, reached a held-out PR-AUC of 0.78 (mean features: 0.79). It only shows that the features carry signal; it is not a result.

# Classifier head on the Qwen features + ablations (P2-07)

`python -m training.train --config training/configs/qwen_head.yaml` (the same as `python -m training.train_head`) trains the PLAN 7.2 head on the saved features, on the CPU, with no Qwen model loaded:

- **Head** (`training/head.py`): `LayerNorm(h) → Linear(h, 256) → GELU → Dropout(0.2) → Linear(256, 1) → sigmoid`.
- **Training:** `BCEWithLogitsLoss` with `pos_weight = n_benign / n_injected`, AdamW (learning rate 1e-3, weight decay 1e-2), batch size 64, seed 42 with deterministic kernels.
  - Validation PR-AUC is checked after every epoch. Training stops when it hasn't improved for 5 epochs, and the best epoch's weights are restored.
  - Features are loaded once into in-memory tensors, with no `DataLoader`.
- **Threshold:** the lowest validation score with a validation FPR of at most 1% (`training/metrics.py`). Validation only picks the epoch and the threshold. The head is never fitted on it. **The test split is never read.**
- **Runs**, one `experiments.csv` row each, with family `qwen_head`:

| Run | What changes | Run id (with `v1` features) |
|---|---|---|
| main | MLP, final-token features, all training pairs | `qwen_head-v1-clip4096-markdown-last-mlp-p100` |
| ablation 1 | plain logistic layer (`LayerNorm → Linear(h, 1)`) | `...-last-linear-p100` |
| ablation 2 | `windows` features. Runs only if a `windows*-markdown` folder sits next to the `clip` one, and is otherwise skipped with a `SKIP ablation 2` line | `qwen_head-v1-windows...-last-mlp-p100` |
| ablation 3 | mean-over-tokens features | `...-mean-mlp-p100` |
| ablation 4 | 25% and 50% of the training **pairs**, drawn by pair with seed 42, so twins stay together and 25% ⊂ 50% | `...-last-mlp-p25`, `...-p50` |

- **Outputs per run:**
  - `training/results/qwen_head/<run_id>/predictions.csv` (validation, PLAN 6.4 columns) and `history.csv` (losses and PR-AUC per epoch).
  - A model folder in `training/artifacts/models/qwen_head/<run_id>/`.
  - TensorBoard logs in `training/runs/<run_id>/`: train and validation loss, validation PR-AUC and ROC-AUC per epoch, the PR curve and HParams.
- **Learning curve:** `training/results/qwen_head/learning_curve.csv`, plus TensorBoard `runs/qwen_head-learning_curve/`, which plots validation PR-AUC against training pairs.
- **Best model:** the best full-data `clip` run is copied to `training/artifacts/models/qwen-head/`. "Best" means validation recall at 1% FPR, with PR-AUC breaking ties (PLAN 7.4). The folder holds:
  - `head.pt`
  - `qwen.json`: the feature run's own settings (model, pinned revision, `clip` 4,096 first + last tokens, EOS) with `pooling` set to the features it was trained on.
  - `model_card.json`, with family `qwen-head`.
  - `load_detector("training/artifacts/models/qwen-head")` loads it, and Qwen is only downloaded on the first `score` call.
- **Rerunning:** finished run ids are skipped, and `--force` reruns them. The results, artifacts and runs folders are git-ignored. Only `experiments.csv` is committed.

## Sunday-morning commands

Run them from the repository root, after the overnight `qwen_embed` run has finished (locally, or uploaded to the dataset repo):

```sh
# 1. Check the features (page counts per split, quick sanity probe).
.venv/bin/python -m training.qwen_features --dir training/artifacts/qwen_features/v1/clip4096-markdown --probe

# 2. Train the head and every ablation (CPU, well under a minute).
#    Add --download if the features are only on HF_DATA_REPO (features/qwen/v1/clip4096-markdown/).
.venv/bin/python -m training.train --config training/configs/qwen_head.yaml

# 3. Look at the curves.
.venv/bin/tensorboard --logdir training/runs

# 4. When the numbers look right, upload the model folders, the TensorBoard logs and experiments.csv to HF_MODEL_REPO.
#    Finished runs are skipped, so this only pushes.
.venv/bin/python -m training.train --config training/configs/qwen_head.yaml --push
```

If the features came from a different `--train-pairs` or tag, pass `--features <run folder>` (or `--feature-tag`). `--feature-kind mean` makes mean pooling the main run.

**Dry run without real features:**

```sh
.venv/bin/python -m training.synthetic_features --out /tmp/qwen_synth/synthetic/clip4096-markdown --pairs 2000 --val-pairs 1000
.venv/bin/python -m training.train --config training/configs/qwen_head.yaml --features /tmp/qwen_synth/synthetic/clip4096-markdown --output-root /tmp/qwen_head_out
```

**Measured (Apple M1 Pro, CPU, synthetic 1,024-dimensional features in the real format):**
- 2,000 training pairs (4,000 pages) and 1,000 validation pairs: the MLP took about 0.11 s per epoch, and the logistic layer about 0.04 s.
- All 5 runs finished in about 8 s.
- On the 200 real dev pages (split 70/30 by pair, in memory), all 5 runs took 2.7 s.

# Tuning and the v1 model (P2-05)

`training.tune` tunes the best classical configurations from the comparison. `training.select_best` then picks the winner on validation and builds the `v1` model folder.

```sh
# Tune the top 3 comparison configurations (PLAN 7.1 grid, 5-fold GroupKFold, PR-AUC)
python -m training.tune --config training/configs/tuning.yaml --data auto --top-k 3 --cv-max-pairs 8000 --n-jobs 8

# Pick the winner (val recall@1%FPR, then PR-AUC, then p95 latency) and build training/artifacts/models/v1/
python -m training.select_best --family classical --tag <data tag> --name v1
python -m training.select_best --family classical --tag <data tag> --name v1 --push   # only once the model repo exists
```

`<data tag>` is the `tag=` printed on the first log line of `training.train` and `training.tune`. Splits read from the Hub under `splits/v1` give `v1`. A local folder gives its name, so `data/processed` gives `processed`.

**What `training.tune` does:**
1. It ranks the comparison rows of the same data tag in `experiments.csv` by PLAN 7.4 and takes the top `--top-k` (default 3). Run ids `<tag>-<model>-<features>-<view>-<augmentation>` are comparison rows. `--configs logreg-char-html-none,...` names the configurations by hand instead.
2. It cross-validates every grid point, crossing `C` or `alpha` with `max_features` {50k, 200k} and `min_df` {2, 5}. The wider C search gives 24 trials per LR or SVM configuration. Naive Bayes has 16 trials. `--max-trials N` keeps a seeded random N per configuration.
   - **Folds:** `GroupKFold` folds keep both pages of a pair together. An augmented page goes with its source pair. Pairs that share a `title`, `benign_task` or split-group column are merged with a union-find, whenever the split file has those columns. They're used for grouping only and never reach a model.
   - **Scoring:** folds are scored by PR-AUC.
3. It logs every trial to `experiments.csv` as `<tag>[-cv<N>]-tune-<config>-mf<..>-md<..>-<C|alpha><..>`, with `cv_pr_auc` filled and the validation columns empty. `params_json` holds the per-fold PR-AUCs and fit times. HParams go to `training/runs/<tag>-tune/<trial_id>/`.
4. It refits each configuration's best trial (by CV PR-AUC) on **all** training pairs and scores validation. The threshold is set at the lowest score with validation FPR ≤ 1%. Each refit writes:
   - the row `<tag>-tuned-<config>`
   - `training/results/tuning/<run_id>/predictions.csv`
   - a TensorBoard run
   - a loadable model folder in `training/artifacts/models/tuning/<run_id>/`
5. It writes the best tuned Logistic Regression's top-weighted n-grams to `training/results/top_ngrams_<run_id>.json`. If no Logistic Regression was tuned, the best comparison one is used.
   - **This file is git-ignored, because it is derived from gated BrowseSafe++ pages.** The JSON says so (`"derived_from_gated_data": true`, `"review_before_sharing"`).
   - Someone must review it before it goes into the app or the report.
6. It appends the timings (count matrices, fold matrices, per-trial fold fits, refits, peak memory) to `training/results/tuning/<tag>-tune/summary.json`.

**No leakage, with one tokenization per view.** `training/feature_selection.py` explains this in detail. Pages are counted once per view and feature type. Each fold then fits its own `min_df`/`max_features` selection and IDF on its training rows only, which is exactly what a `TfidfVectorizer` fitted inside the fold computes. A test checks this equivalence. For hashed character features, the same selection runs over hash buckets, so `max_features`/`min_df` mean the same thing for both feature types. The refitted model is `hash → ColumnSelector → TfidfTransformer → classifier`, and it still takes raw text.

**Other behaviour:**
- **Resumable:** finished trial ids are skipped. A saved refit is reused when its source trial is still the CV winner. `--force` reruns them, and `--stage cv|refit` runs one stage.
- **`--cv-max-pairs N`:** cross-validates on N random training pairs (seed 42) and refits on all of them. The trial ids get `-cv<N>`, so runs on different subsets never mix.
- **joblib memmaps** go to `training/artifacts/models/joblib_tmp/` on disk, not RAM-backed `/dev/shm`.
- **Never:** it never reads the test split, and it uploads nothing without `--push`.

**How `select_best` builds `v1`:**
- Only rows with validation results compete. CV trial rows and the keyword baseline are skipped.
- It copies the winner's folder from `training/artifacts/models/tuning/` or `.../classical/` and rewrites the card with `name`/`version` = `v1` and `params.source_run_id`. The threshold, metrics and `train_manifest_sha` (the split manifest's SHA-256) are kept.
- With `--refit --data <source>`, or when no folder exists, it refits the winner from its `params_json` instead.
- It records the ranking in `training/results/selection_<name>.json`.
- `--push` uploads the folder to `<HF_MODEL_REPO>/<name>`. It never creates a repo.

## Measured on the development set (BrowseSafe++ file 0)

This used 923 training pairs (1,846 pages) and 394 validation pairs, with 5 folds and `n_jobs=8` on an Apple M-series laptop (10 cores). The CV groups were `pair_id` plus `title`/`benign_task`, giving 909 groups. Timings and trial ids are in `training/results/tuning/dev0-tune/`.

| Configuration (16 trials each) | Count matrix | Fold matrices (4 settings × 5 folds) | Fits, CPU seconds per trial (5 folds) | CV wall |
|---|---|---|---|---|
| `nb-word-markdown-none` | 4.9 s, 2.9M non-zeros | 1.1 s | 0.0–0.1 s | ~6 s |
| `logreg-char-html-none` | 15.8 s, 24M non-zeros (185 MB) | ~10 s | 1.2 s (C=0.1) to 17.7 s (C=100, 200k) | ~53 s |
| `svm-char-html-none` | (shared with LR) | ~9 s | 4.8 s (C=0.01) to 200 s (C=10, 200k) | ~150 s |

| Refit | Validation recall@1%FPR | Val PR-AUC | CV PR-AUC | Untuned comparison (recall / PR-AUC) | Refit time |
|---|---|---|---|---|---|
| `dev0-tuned-logreg-char-html-none` (C=100, 50k, min_df 5) | **0.622** | 0.950 | 0.961 | 0.386 / 0.922 | 27 s |
| `dev0-tuned-nb-word-markdown-none` (alpha=0.01, 200k, min_df 2) | 0.431 | 0.894 | 0.901 | 0.424 / 0.879 | 9 s |

The validation set has only 394 benign pages, so a 1% FPR is 3 pages and recall moves in coarse steps.

Both models reached the edge of the original grid at LR `C=100` and SVM `C=10`. The hidden HTML experiment below reports the wider search.

## Planning the full run with the original grid (27,500 training pairs, about 30× the dev data)

**Memory:**
- Counts of the full training set's HTML character n-grams would take about 5.5 GB.
- The five fold matrices would take about 4.6 GB each, for roughly 28 GB in total. That is too close to 32 GB, especially since `LinearSVC` copies its input to float64.
- So cross-validate on a subset of pairs, and refit the winners on all of them:

```sh
python -m training.tune --config training/configs/tuning.yaml --data auto --top-k 3 --cv-max-pairs 8000 --n-jobs 8
```

**Estimated time on 8 cores and 32 GB:**
- At 8,000 pairs (8.7× dev), the CV stage needs about 25 minutes. That assumes fits scale about 1.3× worse than linearly, with an LR + SVM char-HTML pair in the top 3. The SVM at C=10 is about 70% of it.
- The three refits on all 27,500 pairs need about 35–45 minutes. Each char-HTML refit hashes all 55,000 pages, at about 8 minutes per refit.
- The total is about 60–70 minutes for the full grid of 48 trials, inside the 90-minute budget. Peak memory is about 15–20 GB.
- If the `counts char-html` log line takes over 5 minutes, or the top 3 holds two SVMs, add `--max-trials 10`, which gives 30 trials. A killed run resumes with the same command.
- **These are extrapolations from dev, not measurements.** The per-step timings in the log and in `summary.json` show early whether they hold.

Regenerate the local P2-09 evidence tables and fact sheet with `python -m training.factsheet --experiments training/results/experiments.csv --out training/results/writeup` (see `--help` for the optional aggregate manifest).

## Hidden HTML features

The original classical matrix still has 24 configurations and two keyword baselines. The optional `extras` in `training/configs/classical.yaml` add HTML-only Logistic Regression runs. Use `training.train --extras` to fit them or pass their names to `training.tune --configs` for grouped CV.

- `htmlbase` reproduces the prior tuned character-HTML model. `htmlwide` allows higher values of `C` while holding the raw character block at 50,000 columns and `min_df=5`.
- `htmlstruct` adds 45 count, presence and text-volume features. Counts are log-scaled and scaled within the fold. Signals include inline hiding styles, hidden and accessibility attributes, comments, text-bearing attributes, typed scripts and JSON-LD.
- `htmlhidden` adds word TF-IDF over comments, hidden descendants, text-bearing attributes and non-executable typed script content.
- `htmlcombined` also adds a separate word TF-IDF vocabulary for visible text extracted from the same HTML. Each text stream uses word 1–2 grams, `min_df=2` and at most 50,000 features.

The recovering lxml parser processes markup locally. Visibility uses inline CSS and HTML attributes as heuristics. Each fitted pipeline accepts raw HTML strings through `load_detector`. Install the pinned `lxml` dependency in the environment that loads a model with parsed features.

```sh
# Reproduce the five-fold ablation using the local file-0 cache.
HF_HUB_OFFLINE=1 python -m training.tune --data dev --n-jobs 4 --top-ngrams 0 \
  --configs logreg-htmlbase-html-none,logreg-htmlwide-html-none,logreg-htmlstruct-html-none,logreg-htmlhidden-html-none,logreg-htmlcombined-html-none
```

The file-0 run used 1,846 train and 788 validation pages. Five folds grouped pairs and linked templates by title and benign task. The raw character selection, structural scales and both word vocabularies were fitted within each training fold. CV average precision selected `C`, and each refit used the shared 1%-FPR threshold policy on validation. The 394 benign validation pages allowed at most three false positives. Latency is the p95 of 200 single-page scores sampled with seed 42. Fit time includes feature fitting and the classifier refit.

The synthetic fixture also completed all five configurations end to end. The private sample split was unavailable in the local cache. File-0 metrics are development evidence.

| LR feature ablation | Selected C | Recall @ ≤1% FPR | PR-AUC | ROC-AUC | Fit (s) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Tuned char-HTML baseline | 100 | 62.18% | 0.9498 | 0.9407 | 19.77 | 90.33 |
| Wider C search | 100 | 62.18% | 0.9498 | 0.9407 | 22.37 | 93.73 |
| + Structural counts | 100 | **63.71%** | 0.9527 | 0.9435 | 27.66 | 96.63 |
| + Hidden-text TF-IDF | 100 | 51.78% | 0.9417 | 0.9319 | 26.80 | 96.66 |
| + Visible-text TF-IDF | 100 | 45.43% | 0.9472 | 0.9379 | 31.56 | 101.27 |

Structural counts detected 251 of 394 injected pages, six more than the tuned baseline. Both had three false positives (0.76% FPR). The lexical blocks lowered recall at this operating point. LR chose `C=100` throughout. For char-HTML LR, CV PR-AUC was 0.9611, 0.9586 and 0.9561 at `C=100, 300, 1000` respectively.

The supplementary char-HTML SVM runs kept the same 50,000-column and `min_df=5` settings. CV favored `C=30` by 0.00013 PR-AUC, but recall fell from 63.45% at `C=10` to 61.17% at `C=30`. The five fold fits summed to 82.7 s at `C=10`, 195.7 s at `C=30` and 519.6 s at `C=100`. The wide grid adds 50% more trial points per LR or SVM configuration, and high-C SVM points were individually more expensive.

The `dev0-` experiment rows carry the fit commit hash. The companion files contain validation IDs, scores and labels, plus CV settings and timings. [Experiment rows](results/experiments.csv), [validation predictions and CV timings](results/html_ablation/).

### Full-data CPU budget

On an Apple M1 Pro, extracting the structural block took 6.8 s for 1,846 training pages, about **271 pages/s or 3.7 ms per page**. Its 45 columns add at most 364 bytes per page in the float32 CSR matrix with 32-bit indices. The preselection character counts averaged about 103 KiB per page and would occupy about 5.8 GB at 55,000 pages. Character matrices, fold copies and worker memory drive the RAM budget.

Allow about **15–25 minutes and a 32 GB runner** for one full structural LR fit at 27,500 training pairs with four workers. This is an extrapolation from file 0. Use a subset such as `--cv-max-pairs 8000` if retuning, so the five fold matrices fit in RAM. The refit still trains on the full training split.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m training.train --config training/configs/classical.yaml \
  --data data/processed --extras --only logreg-htmlstruct-html-none --n-jobs 4
```

# Qwen LoRA fine-tuning (P2-11)

Open [the LoRA notebook](colab/qwen_lora.ipynb) on a free Colab T4 after the team confirms that the dataset license allows Colab use. It keeps Colab's CUDA Torch and installs the remaining training pins, including PEFT. The notebook benchmarks 20 optimizer windows, estimates time for full validation, and suggests a pair count and training budget. Download its private Drive output into `training/artifacts/models/qwen-lora/`.

```sh
python -m training.lora_finetune --data auto --view markdown --max-tokens 2048 \
  --train-pairs 500 --epochs 1 --device cuda --max-hours 3.5 --out /path/to/private/run
# After a disconnect, repeat the same command with --resume.
# Add --evaluate-only to finish or verify validation from the saved checkpoint.
```

The trainer uses the pinned Qwen3.5-0.8B-Base revision from `qwen_encoder.py`. Inspection of the pinned text model found six full-attention layers with `q_proj`, `k_proj`, `v_proj`, and `o_proj`, and 18 gated-delta layers with `in_proj_qkv`, `in_proj_z`, and `out_proj`. Rank-16 adapters on these projections let both attention mechanisms learn new content and output representations. The feed-forward and gated-delta decay and update-rate projections remain frozen. Alpha is 32 and adapter dropout is 0.05. The final EOS hidden state feeds the same LayerNorm/256-wide GELU classifier used by the frozen-head experiment.

The default clip budget is 2,048 tokens including EOS to bound sequence compute and activation memory on the T4. Use 4,096 only after measuring it with a fresh smoke run. The trainer samples the same first seed-42 pairs as the extractor. It buckets by length, packs microbatches up to the padded-token budget, and accumulates each optimizer window over complete pairs. It uses non-reentrant gradient checkpointing, fp16 CUDA autocast, a gradient scaler, and fp32 adapter and head weights. `--cpu-fp32` is for tiny checks. The full fp32 model and its runtime can exceed 3 GB of RAM.

The default schedule checks PR-AUC on the same 500 validation pages every 100 optimizer windows and selects the best subset score. Checkpoints include adapter and head weights, the optimizer, scaler, RNG, data order, and validation state. They are written every 200 windows, at validation checks, and after a handled interruption at a window boundary. An abrupt termination can lose updates since the last checkpoint. Resume with the same data, code, GPU type, and package versions. Run one writer per output folder. `--max-hours` limits the training portion of each invocation. Reserve additional time for full validation. On a time-capped run, the current weights are also eligible for export after a subset check. That extra check leaves the saved training cadence intact on resume.

The output folder holds `adapter/`, `head.pt`, `qwen.json`, `model_card.json`, `history.csv`, and the optimizer checkpoint. `predictions.csv` covers every validation page, and `experiments.csv` contains one compatible `qwen_lora` row. The final threshold is fixed on full validation at at most 1% FPR. Prediction latency measures batch-one model forward and scoring, with tokenization done beforehand. `--evaluate-only` resumes scoring at the last saved block of 32 validation pages. TensorBoard events are written to `training/runs/`. Keep the output private and out of Git. Load the exported folder with `training.detector.load_detector(path)`. CUDA is recommended for inference, which is slow on CPU.

## Markdown line detector

`training.line_model` fits logistic regression on hashed word and character
TF-IDF line features. Training uses lines that differ from a benign twin as
positives, then adds hard negatives from benign pages. The model scores each
page independently and uses its highest line score for the page probability.
After loading with `training.detector.load_detector`, call
`detector.pipeline.top_lines(page)` to get the highest-scoring lines and their
raw margins.

```sh
python -m training.line_model --help
python -m training.line_model --data fixture --holdout-pairs 3 --n-jobs 1 \
  --out /tmp/line-fixture/model --experiments /tmp/line-fixture/experiments.csv \
  --results /tmp/line-fixture/results
```

Use `--data` with a prepared split folder or `splits/v1` on `HF_DATA_REPO`.
Set `--holdout-pairs` below `--max-pairs` for capped runs. The command saves
the model, appends an experiment row and writes validation predictions at
the threshold fixed by the 1% false-positive-rate policy. With
`--shortlist-out`, it also saves the top lines from the reserved training
pairs (split B) and validation. Keep that Parquet file out of Git because it
contains page text.

# Line-Qwen cascade

`line-qwen` uses the line detector's eight highest-margin Markdown lines per page.
A scaled MLP scores their frozen, mean-pooled Qwen3.5-0.8B-Base embeddings with
a 192-token limit. The page stacker combines the maximum and top-two mean of
the stage-one margins and the MLP logits. It learns from split B predictions
made by heads trained on the opposite pair-grouped fold. Optional split A
examples train the heads, including the final head, and overlapping pairs are
excluded.

```sh
python -m training.line_qwen \
  --line-model training/artifacts/models/line-v1 \
  --shortlist /path/to/shortlist.parquet \
  --embeddings /path/to/line-embeddings \
  --cache-out training/artifacts/line-qwen-cache \
  --raw-val /path/to/val.parquet
```

Use `--extra-shortlist` and add its completed embedding store to `--embeddings`
to include split A. Stores contain `lines.parquet` and indexed fp16 `chunk*.npz`
files with `mean` and `last` arrays. The trainer embeds missing lines and reuses
completed cache chunks when rerun.

Both scores are evaluated on the validation shortlist at thresholds fixed to
at most 1% false positives. With `--raw-val`, the trainer reads the Markdown
column in stage-one shortlist order and checks 50 seeded pages against the
saved detector. It records warmed batch-one latency for those pages.
Use `load_detector("training/artifacts/models/line-qwen-v1")` to serve the cascade
and `top_lines(markdown, k)` to inspect its stage-one shortlist.
