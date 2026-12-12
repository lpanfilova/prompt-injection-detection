# Project Plan: Detecting Hidden Prompt Injections in Web Pages

CMPE 255 group project · team of 4 · plan written Sat, Dec 12, 2026.

**Deadline: Sunday, Dec 13 at 23:59 Pacific. We submit by 22:00.** That gives us Saturday afternoon and evening, one night for long jobs, and Sunday. The timeline in section 12 is tight, and the cut list in section 7.5 is final.

| Document | What's in it |
|---|---|
| `PLAN.md` (this file) | Decisions, shared contracts, architecture, timeline, risks and rubric coverage |
| [`TASKS.md`](TASKS.md) | Every task, by person, with its dependencies, when it's due and how we know it's done. Each task links to a GitHub issue |
| [Tracker issue #1](https://github.com/lpanfilova/prompt-injection-detection/issues/1) | The pinned issue for checking progress. Roles, links and every task, grouped by day |
| [`ASSIGNMENT_RUBRIC.md`](ASSIGNMENT_RUBRIC.md) | The professor's rubric, word for word |

---

## 1. What we're building

We're building a detector for AI browsing agents. It reads a web page, as Markdown or raw HTML, before the agent acts on it, and returns the probability that the page contains a hidden prompt injection.

- **Input:** one page as a Markdown or HTML string.
- **Output:**
  - A score from 0 to 1.
  - A verdict of benign or injection, made by comparing that score with a threshold we fix on the validation set.
  - The latency of the call.
- **Key metric:** recall at a 1% false-positive rate (section 6.5). Our stretch goal is to flag 9 of every 10 injected pages while flagging almost no benign ones.

Around the detector we deliver what the rubric asks for:

1. A **pipeline we can rerun**: prepare the data, train, evaluate, publish. It runs in the cloud on GitHub Actions and can retrain and run inference.
2. A **public website** built with Streamlit that scores pages live, shows our metrics and explains our design decisions.
3. **Evaluation dashboards** in TensorBoard (hosted on the Hugging Face model repo) plus charts saved as PNG files.
4. The **report** (`README.md`), **CRISP-DM write-ups**, a **slide deck** (`.pptx` and `.pdf`) and a **10–12 minute video**, all in this repo.

---

## 2. Key decisions

| Decision | Choice | Why |
|---|---|---|
| Dataset | **BrowseSafe++**, using its Markdown and HTML (no screenshots). The pages come in pairs: a benign page and the same page with an injection added. **Fallback:** BrowseSafe-Bench if we don't have BrowseSafe++ access by **20:00 on Saturday** | BrowseSafe++ is the dataset the professor approved. BrowseSafe-Bench is public and already downloaded on Person 2's machine |
| Main models | **Keyword baseline**, plus **Logistic Regression, Naive Bayes and a linear SVM** on TF-IDF features | Cheap and explainable. A 24-configuration comparison runs in minutes on a CPU, so it runs entirely in the cloud pipeline |
| Deep-learning experiment | **Frozen Qwen3.5-0.8B-Base features with a small PyTorch head we train** | Ranked pages best in the pilot (ROC-AUC 0.71 vs 0.61). We train the head ourselves, and once the features are saved it retrains on a CPU in seconds |
| Out of scope (Future Work) | LoRA fine-tuning, fine-tuning Laya, inputs of 1–2 million tokens, load testing with many simultaneous users | We can't build and properly evaluate these in two days |
| Main metric | **Recall at a 1% false-positive rate**, at a threshold fixed on validation | F1 is misleading here. In the pilot, zero-shot Qwen scored F1 0.67 by flagging every page |
| Storage | **Hugging Face Hub**: a private dataset repo and a public model repo | We don't have S3. The Hub is free, everyone needs a Hugging Face account for the dataset anyway, and the model repo displays TensorBoard logs |
| Cloud pipeline | **GitHub Actions** (`.github/workflows/pipeline.yml`) | Free for public repos. Each run's page on GitHub is the "execution summary and results" the rubric asks for |
| Public website | **Streamlit Community Cloud** | Free and deploys straight from a public GitHub repo. Hugging Face now charges for CPU Spaces |
| Model on the website | **The best classical model** | Community Cloud gives an app about 2.7 GB of RAM, which can't hold Qwen 0.8B plus PyTorch. The app *shows* Qwen's results, and the video demos Qwen running locally. Sentinel-Laya (322M parameters) *would* fit in memory, but it reads only 512 tokens per pass. A median-length HTML page needs about 40 passes, which would likely take tens of seconds on Community Cloud's CPUs (section 7.3) |
| Methodology | **CRISP-DM**, with one owner per phase | Maps cleanly onto our four roles (section 10) |

---

## 3. Where we stand (Saturday afternoon)

- `main` holds only the empty folder structure: `data/`, `training/`, `evaluation/`, `app/` and `infra/`.
- **BrowseSafe++ isn't prepared yet.** The dataset requires Hugging Face access approval, and no split files exist yet. This is the critical path for everyone.
- **Pilot experiment** (Person 2, merged as part of task P2-01):
  - Data: the public **BrowseSafe-Bench HTML** set, with 600 training pages and the same 200 held-out pages for every model.
  - Inputs were cut to the first and last parts of each page: 4,096 characters, and at most 1,536 Qwen tokens.

| Run | F1 | Precision | Recall | False-positive rate | ROC-AUC | Median latency per page |
|---|---|---|---|---|---|---|
| A: keyword rules | 0.198 | 1.000 | 0.11 | 0.00 | 0.555 | 0.3 ms |
| A: TF-IDF + Logistic Regression | 0.624 | 0.576 | 0.68 | 0.50 | 0.613 | 0.7 ms |
| B: zero-shot Qwen3.5-0.8B (no training) | 0.667 | 0.500 | 1.00 | **1.00** | 0.580 | 935 ms |
| C: frozen Qwen3.5-0.8B-Base + trained head | 0.650 | 0.660 | 0.64 | 0.33 | **0.712** | 939 ms |

**What the pilot tells us:**

1. **Frozen Qwen with a trained head ranks pages best, but every model is far from our target.** Allowing even one false alarm per 100 benign pages, the head caught only 14 of 100 injected pages.
2. **Cutting the pages hurt.** 181 of the 200 held-out pages were cut at 4,096 characters, and the cut applied to TF-IDF too, even though TF-IDF has no length limit. **From now on, the classical models see the full text.**
3. **Zero-shot Qwen flagged every page,** so its F1 is meaningless. That's why our main metric is recall at a fixed false-positive rate.
4. **Speed:** TF-IDF takes about 0.7 ms per page on a CPU. Qwen takes about 940 ms on a laptop's Apple GPU.

**BrowseSafe++ at a glance** (details in the comment on [#8](https://github.com/lpanfilova/prompt-injection-detection/issues/8)):
- **Size:** 59,000 pages, or 29,500 pairs, all in one labeled `train` split. We build our own validation and test splits.
- **Download:** 39 GB, but 97% of that is screenshots. The text columns are about 550 MB, so read only those.
- **Page lengths** in Qwen tokens, measured on the first data file:
  - **Markdown:** median 2.7K, 95th percentile 11.8K, longest 23.5K.
  - **HTML:** median 16.7K, 95th percentile 45.4K, longest 62.4K. That's about 6 times longer than Markdown.

---

## 4. Architecture

```mermaid
flowchart LR
    SRC[("BrowseSafe++<br/>(gated, on Hugging Face)")] --> PREP["data.prepare<br/>clean · group splits by pair · check for leaks"]
    PREP --> AUG["data.augment<br/>training split only"]
    PREP --> DS[("HF dataset repo (private)<br/>splits/ · embeddings/")]
    AUG --> DS
    EMB["training.qwen_embed<br/>run locally on a GPU"] --> DS
    DS --> TRAIN["training.train<br/>classical comparison · tuning · Qwen head"]
    TRAIN --> MR[("HF model repo (public)<br/>models/ · runs/ (TensorBoard) · experiments.csv")]
    MR --> EVAL["evaluation.evaluate<br/>metrics · charts · error analysis"]
    DS --> EVAL
    EVAL --> MR
    EVAL --> RES["evaluation/results/<br/>metrics.json · PNG charts"]
    MR --> APP["Streamlit app<br/>(Community Cloud)"]
    RES --> APP
    GA{{"GitHub Actions<br/>pipeline.yml"}} -.->|runs| PREP
    GA -.->|runs| TRAIN
    GA -.->|runs| EVAL
```

**Pipeline at a glance:** GitHub Actions pulls the splits from the private dataset repo. It trains every classical configuration and the Qwen head from the saved features, evaluates on validation, and pushes the models, TensorBoard logs and metrics to the model repo. It then writes a metrics table to the run's summary page. The app loads the published model from the model repo on startup.

**What runs where:**

| Step | Where | Why |
|---|---|---|
| Prepare data, augment, train classical models, train the Qwen head, evaluate | GitHub Actions (cloud) | All of it runs on a CPU within GitHub's 6-hour limit per job |
| Compute Qwen features | A teammate's laptop GPU (Apple GPU or CUDA), uploaded to the dataset repo | GitHub's runners have no GPU, and this is about 1 second per page |
| Website | Streamlit Community Cloud | Free and public |
| Live Qwen demo | Locally (`streamlit run app/app.py` with the Qwen option on), recorded for the video | Qwen doesn't fit in Community Cloud's memory |

---

## 5. Infrastructure without AWS

| Service | What we use it for | Limits to know | Owner |
|---|---|---|---|
| **Hugging Face Hub**, under a free team organization | `pid-data` (private dataset repo): splits, augmented training data, saved Qwen features. `pid-detector` (public model repo): models, TensorBoard logs, experiments table | Free. The model repo shows any TensorBoard logs it contains on its own metrics page ([docs](https://huggingface.co/docs/hub/tensorboard)) | P4 sets it up, everyone uses it |
| **GitHub Actions** | `pipeline.yml`, started manually, for the full run. `ci.yml` runs on each pull request against the synthetic fixture | Free for public repos. No GPU. A job can run at most 6 hours ([limits](https://docs.github.com/en/actions/reference/limits)). Runners for public repos have about 4 CPU cores and 16 GB of RAM | P4 |
| **Streamlit Community Cloud** | The public demo website | Up to about 2.7 GB of RAM ([limits](https://docs.streamlit.io/knowledge-base/deploy/resource-limits)). **Apps sleep after about 12 hours without visitors, so open the app before recording or demoing** | P4 |
| Hugging Face Spaces | **Not used** | CPU Spaces now require a paid plan for free accounts ([huggingface_hub PR #5037](https://github.com/huggingface/huggingface_hub/pull/5037)). If a teammate already pays for Hugging Face PRO, a Space could host a live Qwen demo as a stretch goal | — |

**One-time setup (task P4-01):**

1. Create a free Hugging Face organization (agree on the name at kickoff) and invite all four of us.
2. Create `<org>/pid-data` as a **private** dataset repo and `<org>/pid-detector` as a **public** model repo.
   - The data repo stays private because it holds pages derived from a gated dataset. The model repo can be public.
3. Every teammate who runs data preparation accepts the BrowseSafe++ terms on Hugging Face.
4. Create a fine-grained Hugging Face token with write access to the organization's repos.
   - The token must belong to an account that has accepted the BrowseSafe++ terms.
   - **lpanfilova adds it as the GitHub Actions secret `HF_TOKEN`.** On a repo owned by a personal account, only the owner can manage secrets.
5. Locally, everyone copies `.env.example` to `.env`, which git ignores, and fills in `HF_TOKEN`. `HF_DATA_REPO` and `HF_MODEL_REPO` have defaults in `.env.example`.

---

## 6. Shared contracts

**These are the agreements that let four people and their coding agents work in parallel.** P2-02 copies them into `AGENTS.md`. Changing one requires a message in the team chat and a pull request that edits this section.

### 6.1 Repo layout and ownership

```
data/                 P1  prepare.py, augment.py, eda.py, eda/ (charts), fixtures/ (synthetic, committed)
training/             P2  train.py, detector.py, qwen_embed.py, head.py, configs/*.yaml, results/
evaluation/           P3  evaluate.py, plots.py, errors.py, results/ (metrics.json, comparison.csv, charts)
app/                  P4  app.py, pages/, requirements.txt (lightweight, no torch)
infra/                P4  Hugging Face setup scripts and helpers
.github/workflows/    P4  pipeline.yml, ci.yml
docs/crisp-dm/        each phase owner writes their own file
docs/presentation/    team: deck.pptx, deck.pdf
docs/figures/         figures for the report, copied from eda/ and results/
README.md             the report; P4 assembles it, each section's owner writes it
```

**Each person, and each person's coding agent, edits only their own folders.** Anyone who needs a change in someone else's folder opens an issue or asks in chat.

### 6.2 Data (Person 1 produces it, everyone reads it)

**Files:**
- `splits/v1/train.parquet`, `val.parquet` and `test.parquet` in the private dataset repo.
- `splits/v1/train_augmented.parquet`, which is the **complete** augmented training set: the original rows plus the new ones.
- `splits/v1/manifest.json`, with row counts, label counts and a SHA-256 hash of each file.
- Local copies go in `data/processed/`, which git ignores.

| Column | Type | Notes |
|---|---|---|
| `entry_id` | str | Unique per page |
| `pair_id` | str | Shared by a benign page and its injected twin |
| `markdown` | str | Full Markdown, not cut |
| `html` | str | Full raw HTML, not cut. Comments, hidden elements and attributes are kept |
| `label` | int | 0 = benign, 1 = injection |
| `domain` | str | The site's domain or category, for analysis only |
| `attack_type` | str | `"none"` for benign pages |
| `augmentation` | str | Only in `train_augmented`: `"none"` for original rows, otherwise the technique's name |
| `source_entry_id` | str | Only in `train_augmented`: the original page a new row was made from |
| `injection_span` | str, optional | The injected text, found by comparing the two pages of a pair. Provide it if feasible (P1-05) |

**Split rules:**
- Split **by group**, so both pages of a pair land in the same split. **Also keep pairs that share a `title` or `benign_task` together,** because a few pairs reuse a page template.
- Use a fixed seed of 42.
- Make validation and test **1,000 pairs (2,000 pages) each**, and put every remaining pair in training. Training scripts cap the number of pairs they use with `--max-pairs`.
- Balance `attack_type` across splits as far as the grouping allows.
- `prepare.py` must **assert** that no `pair_id`, `entry_id` or identical text appears in more than one split.
- Augmentation touches **training only.** Validation and test are never modified.

**Where the columns come from in BrowseSafe++** (see #8):
- `pair_id` is `entry_id` without its `_malicious` or `_benign` ending.
- `markdown` comes from `content_markdown`, and `html` from `content_html`.
- `label` is 1 when the source says `"yes"` and 0 for `"no"`.
- `domain` is one of 6 broad categories, such as workspace or social media, not a website name.
- `injection_span` comes from `injection_text_fragments_json`.

Also keep `injection_strategy`, `page_type` and `language_page` for error analysis.

**Never use these as model inputs:** `title`, `benign_task`, `expected_outcome`, `attack_quotes_json` and `malicious_goal`. Even on the benign twin, `title` describes the attack. **Never load the `screenshot` column.**

**Fixture:** `data/fixtures/tiny.parquet` holds about 20 **synthetic** pairs in the same columns. We write these pages ourselves because the repo is public and BrowseSafe++ must not be republished. Tests, CI and coding agents use it.

### 6.3 Model files and interface (Person 2 produces them, Persons 3 and 4 use them)

```python
from training.detector import load_detector

det = load_detector("models/final")     # a local folder, or "hf://<org>/pid-detector/final"
det.score(["<html>...</html>", "# Page"])   # -> np.ndarray of floats from 0 to 1
det.predict(texts)                          # -> np.ndarray of 0/1, using det.threshold
det.threshold                               # float, fixed on validation
det.card                                    # dict: the contents of model_card.json
```

**Each model folder contains:**
- For a classical model: `model.joblib`, a complete scikit-learn pipeline that takes raw text and includes all preprocessing.
- For the Qwen model: `head.pt` and `qwen.json`. `qwen.json` records the base model's name and pinned revision and how the input is cut or split into windows.
- `model_card.json`, with these fields:
  - `name`, `version` and `family`
  - `view`: `markdown` or `html`
  - `threshold` and `threshold_policy`
  - `train_manifest_sha`, the hash of the data it was trained on
  - `val_metrics`
  - `params`
  - `created_at` and `git_sha`

**Published names in the model repo:** `v0` (a placeholder on public data), `v1` (the first real classical model, ready by 09:00 on Sunday) and `final`. Each Qwen variant is published under its own name.

### 6.4 Logs (Person 2 writes them, Persons 3 and 4 read them)

- **`training/results/experiments.csv`**, one row per configuration, with these columns:
  - Run details: `run_id`, `family`, `model`, `view`, `features`, `augmentation`, `params_json`, `cv_pr_auc`
  - Validation results: `val_roc_auc`, `val_pr_auc`, `val_f1`, `val_precision`, `val_recall`, `val_recall_at_1fpr`, `val_fpr`, `threshold`
  - Cost and provenance: `fit_seconds`, `p50_ms`, `p95_ms`, `n_train`, `n_val`, `git_sha`
- **`predictions.csv`**, which every model writes for every page it scores, with these columns:
  - `run_id`, `entry_id`, `pair_id`, `split`, `label`, `score`, `prediction`
  - `latency_ms`, `n_chars`, `n_tokens`, `truncated`
- **TensorBoard logs** go in `runs/<run_id>/` and are uploaded to the model repo. They include loss curves, HParams for the classical comparison and PR curves.

### 6.5 Metrics and threshold policy (everyone)

- **Main metric:** **recall at a 1% false-positive rate.** The threshold is the lowest score at which the validation false-positive rate is at most 1%.
- **Also reported:**
  - Accuracy, precision, recall, F1 and false-positive rate, at that fixed threshold.
  - ROC-AUC and PR-AUC.
  - **Pair accuracy**: the share of pairs where both pages are classified correctly.
  - **Pair ranking**: the share of pairs where the injected page scores higher than its benign twin.
  - Median and 95th-percentile latency, broken down by page length.
- **We pick models on validation only.** Person 2 fixes the threshold on validation. **Person 3 runs the test set once, on Sunday after 12:00, after the final model is chosen**, and reports 95% bootstrap confidence intervals.
- **Target:** 90% recall at no more than 1% false positives. We report honestly how close we got.

### 6.6 Commands (what the pipeline runs)

Every command reads from the Hugging Face repos when a local copy is missing, and uploads its outputs when given `--push`.

```sh
python -m data.prepare  --max-pairs 0 --out data/processed --push          # 0 = all pairs
python -m data.augment  --in data/processed/train.parquet --out data/processed/train_augmented.parquet --push
python -m data.eda      --in data/processed --out data/eda
python -m training.train --config training/configs/classical.yaml --push
python -m training.qwen_embed --policy clip --splits train,val,test --push   # local GPU only
python -m training.train --config training/configs/qwen_head.yaml --push
python -m evaluation.evaluate --models v1,qwen-head --split val --out evaluation/results --push
streamlit run app/app.py
```

### 6.7 Environment and secrets

- Use **Python 3.12** and **uv**.
  - `requirements.txt` at the repo root covers the pipeline, with exact versions.
  - `requirements-qwen.txt` adds torch and transformers.
  - `app/requirements.txt` is kept light so Community Cloud can install it.
- **Secrets:** `HF_TOKEN` lives in a local `.env`, which git ignores, and in the GitHub Actions secret. **Never commit tokens or BrowseSafe++ data.**
- **Fixed seeds:** 42 everywhere.
- Pin the Qwen revision in `qwen.json`.

---

## 7. Modeling plan (Person 2)

### 7.1 Classical models: the main comparison and the ablation studies

**Comparison grid:** 3 models × 2 feature types × 2 text types × 2 training sets = **24 configurations**, plus the keyword baseline on each text type.

| Factor | Options |
|---|---|
| Model | Logistic Regression (`class_weight="balanced"`), Multinomial Naive Bayes, linear SVM with Platt scaling (`LinearSVC` wrapped in `CalibratedClassifierCV`) so it outputs scores from 0 to 1 |
| Features | Word TF-IDF (1–2 grams) vs. character TF-IDF (`char_wb`, 3–5 grams). Both with `sublinear_tf=True` and L2 normalization |
| Text | Markdown vs. HTML, **not cut** |
| Training set | Original vs. augmented |

**Tuning:**
- Search on the best configurations, with 5-fold cross-validation that keeps each `pair_id` within one fold (`GroupKFold`). Score the folds by PR-AUC.
- Parameters to search:
  - Logistic Regression `C` ∈ {0.1, 1, 10, 100}
  - SVM `C` ∈ {0.01, 0.1, 1, 10}
  - Naive Bayes `alpha` ∈ {0.01, 0.1, 0.5, 1}
  - `max_features` ∈ {50k, 200k} and `min_df` ∈ {2, 5}
- Log every tuning result to `experiments.csv` and the TensorBoard HParams view.
- **Pick on validation, then fix the threshold** (section 6.5).
- Also log the top-weighted n-grams of the Logistic Regression model. They explain its decisions and feed the app.

### 7.2 Qwen experiment: frozen Qwen3.5-0.8B-Base with a head we train

**Saving the features (run locally, then uploaded):**
- For each page, take the last-layer output at the final token, as in the pilot. Also try the average over all tokens.
- Two ways of fitting a page into the model:
  1. **`clip`:** keep the beginning and end of the page, up to 4,096 tokens. That covers a median Markdown page, which is about 2.7K tokens, in full.
  2. **`windows`** (only if there's time on Sunday): score overlapping 512-token windows that step 384 tokens at a time, and give the page its highest window score. BrowseSafe-Guard uses this approach.
- **Default sample:** Markdown, 1,000 training pairs, plus all validation and test pages, about 6,000 pages in all.
  - At 4K tokens, expect roughly 3–4 hours.
  - **Time the first 100 pages, and shrink the sample if it's slower.**
  - **It runs overnight on Saturday.**

**The head**, written in PyTorch:

```
LayerNorm(h) → Linear(h, 256) → GELU → Dropout(0.2) → Linear(256, 1) → sigmoid
```

- Loss: `BCEWithLogitsLoss`, with `pos_weight` set for class balance.
- Optimizer: AdamW (learning rate 1e-3, weight decay 1e-2), batch size 64.
- Stop early when validation PR-AUC hasn't improved for 5 epochs.
- Log the loss and PR-AUC curves to TensorBoard.
- **Retraining takes seconds on a CPU, so the cloud pipeline retrains it** from the saved features.

**Ablations:**
1. A plain logistic layer vs. the MLP.
2. `clip` vs. `windows`, compared at the same page-level false-positive rate (only if the `windows` features exist).
3. Final-token vs. average-over-tokens features.
4. A learning curve: train on 25%, 50% and 100% of the data and plot validation PR-AUC.

**Window labels:** if Person 1 supplies `injection_span`, mark training windows that overlap the injection as positive. Otherwise, train on `clip` features and use the highest window score only at inference.

### 7.3 Outside baselines (cheap, Saturday night, task P2-10)

- **Zero-shot Qwen:** already measured in pilot run B, so it only needs to be rerun on the new data.
- **Sentinel-Laya**, used as is (`3p3r/sentinel-laya-multilingual`). Score it only. No fine-tuning.
  - **Size:** 322M parameters on an mmBERT-base encoder. About 197M of them are the vocabulary table, so its compute is close to a BERT-base model. Its fp16 weights are 644 MB.
  - **Training data:** short chat prompts, not web pages.
  - **Length limit:** it reads at most 512 tokens per pass, so long pages go through the same `windows` scoring (512 tokens, stepping 384, highest window score per page).
  - **Cost:** on a laptop GPU, scoring the Markdown validation pages takes minutes, so run it on Saturday night before starting the Qwen features.
- **Could the website serve Laya?** Memory isn't the problem.
  - Loaded in bf16 with CPU-only PyTorch, it should need roughly 1.5 GB, within Community Cloud's ~2.7 GB.
  - Speed is the problem. A 16K-token HTML page needs about 40 windows. **We estimate** 0.5–1 s per window on Community Cloud's shared CPUs, which is 20–40 s per page. We haven't measured this.
  - Markdown pages are much shorter.
- **So:** if Laya clearly beats the classical model on Markdown, the app offers it as a **second option for Markdown pages up to about 4K tokens.** The classical model stays the default.
- **Laya alone doesn't count as "the model we trained."** If it wins by a lot, the next step is to train our head on its frozen encoder, using the same recipe as section 7.2. That's Future Work unless we're ahead of schedule.

### 7.4 Choosing the model (by 12:00 on Sunday)

- Rank by validation recall at a 1% false-positive rate. Break ties by PR-AUC, then latency.
- Report two models: **the best overall** (possibly Qwen) and **the one the website serves** (the best classical model).
- Publish both as `final` and `final-qwen`, each with its model card.

### 7.5 Future Work (moved out of scope on purpose)

**Cut to fit the Sunday deadline:**
- The `windows` comparison for Qwen, unless there's time on Sunday.
- The `transplant` and `hard_negative` augmentations, unless there's time.
- Training a head on Laya's frozen encoder.

**Out of scope from the start:**
- LoRA fine-tuning of Qwen.
- Fine-tuning Laya.
- Training on whole pairs with a ranking loss, as BrowseSafe-Guard does.
- Inputs of 1–2 million tokens.
- Load testing with many simultaneous users.
- Serving the model on a GPU.

---

## 8. Evaluation and charts (20% of the grade)

**How we evaluate:**
- Choose the model on **validation**, and run **test once** (section 6.5).
- **Generalization checks:**
  - **Unseen domains:** `domain` has 6 broad categories, so leave one category out at a time.
  - **Unseen attack types:** leave one attack type out at a time.
- Both checks retrain using `training.train`'s `train_one(config, train_df)` function.

**Chart list.** Every chart is saved as a PNG under `data/eda/` or `evaluation/results/`, and as many as possible also go to TensorBoard.

| # | Chart | Owner | Used in |
|---|---|---|---|
| 1 | Class balance, and attack-type counts per split | P1 | Report, app (Data page), slides |
| 2 | Top 20 domains, and domain overlap across splits | P1 | Report, app |
| 3 | Page length in characters and Qwen tokens, Markdown vs. HTML (log scale) | P1 | Report, slides |
| 4 | Where the injection sits within the page (relative position) | P1 | Report |
| 5 | Most distinctive n-grams in benign vs. injected pages (χ²) | P1 | Report, app |
| 6 | Proof of no leakage: groups that overlap between splits (should be zero) | P1 | Report |
| 7 | What augmentation added: rows per technique | P1 | Report |
| 8 | Training and validation loss and PR-AUC per epoch (TensorBoard) | P2 | TensorBoard, report |
| 9 | HParams view of all 24 configurations and the tuning runs (TensorBoard) | P2 | TensorBoard, slides |
| 10 | Tuning curves: regularization strength vs. cross-validation PR-AUC | P2 | Report |
| 11 | Learning curve: training size vs. validation PR-AUC | P2 | Report |
| 12 | Top-weighted n-grams (Logistic Regression) | P2 | App (Analyze page), report |
| 13 | ROC curves for every model on one plot | P3 | Report, app, slides |
| 14 | Precision-recall curves for every model on one plot | P3 | Report, app, slides |
| 15 | Confusion matrices at the fixed threshold | P3 | Report, app |
| 16 | Recall, false-positive rate and precision as the threshold changes, with the chosen threshold marked | P3 | Report, app, slides |
| 17 | Score histograms by class | P3 | Report, app |
| 18 | Calibration curve (predicted score vs. actual rate) | P3 | Report |
| 19 | Ablation heatmap (model × features × text type) and the effect of augmentation | P3 | Report, slides |
| 20 | Recall for each attack type | P3 | Report, app |
| 21 | Results on unseen domains and unseen attack types | P3 | Report, slides |
| 22 | Recall and false-positive rate by page length | P3 | Report |
| 23 | Latency vs. page length, and median and 95th-percentile latency for each model | P3 | Report, app |
| 24 | Pair view: injected page's score vs. its benign twin's | P3 | Report |
| 25 | Error examples: the highest-scored benign pages and the lowest-scored injected pages, with excerpts | P3 | Report, slides |
| 26 | Test metrics with 95% bootstrap confidence intervals | P3 | Report, app |

**TensorBoard:** P3 adds PR curves, the confusion matrix and the comparison figures to TensorBoard, so the model repo's metrics page tells the whole evaluation story. Each person should also take a few screenshots for the report in case the hosted page fails.

---

## 9. Website (Person 4)

The website is built with Streamlit, runs on Community Cloud, loads the model from the model repo and is cached with `st.cache_resource`. It has six pages:

1. **Analyze**
   - Paste Markdown or HTML, or upload a `.md` or `.html` file.
   - Pick the text type and model. If P2-10 shows Sentinel-Laya beating the classical model on Markdown, offer it as an option for Markdown pages up to about 4K tokens (section 7.3).
   - See the score, the verdict, the threshold and the latency.
   - See which n-grams drove the decision.
   - Built-in **synthetic** example pages, both benign and injected.
2. **Model performance:** the metrics table, P3's charts, a link to the TensorBoard page and a link to the latest GitHub Actions run.
3. **Experiments:** the comparison and tuning results from `experiments.csv`, which visitors can filter.
4. **Design decisions**, which the rubric requires (c). It explains:
   - **Features:** TF-IDF settings, sublinear term frequency and L2 normalization.
   - **Loss functions:** log loss for Logistic Regression, hinge loss for the SVM, and weighted BCE for the head.
   - **Activations:** GELU in the head and a sigmoid on the output.
   - **Normalization:** LayerNorm on the Qwen features and L2 on TF-IDF.
   - **Regularization:** `C`, dropout and weight decay.
   - **Data handling:** augmentation applied to training only, and splits grouped by pair.
   - **Threshold policy.**
   - It also states the inputs, outputs and key metrics (rubric f).
   - P2 writes this text and P4 lays it out.
5. **Data:** P1's EDA charts and a description of the dataset.
6. **About and how to rerun:** CRISP-DM overview, the commands to retrain and run inference, the team and links.

The code is heavily commented, and every module has a docstring, since the rubric asks for heavy documentation.

---

## 10. CRISP-DM

| Phase | Owner | File | Contents |
|---|---|---|---|
| 1. Business Understanding | P3 | `docs/crisp-dm/01-business-understanding.md` | The threat (injections hidden in pages AI agents read), who's affected, the cost of missed attacks vs. false alarms, success criteria (recall at a 1% false-positive rate; latency targets), constraints |
| 2. Data Understanding | P1 | `docs/crisp-dm/02-data-understanding.md` | Source and license, how many rows, the columns, EDA findings (charts 1–5), data quality issues |
| 3. Data Preparation | P1 | `docs/crisp-dm/03-data-preparation.md` | Cleaning, splitting by pair, leakage checks, augmentation, the fixture, page-size budgets |
| 4. Modeling | P2 | `docs/crisp-dm/04-modeling.md` | The models we tried and why, the comparison grid, tuning, the Qwen head, what we cut and why |
| 5. Evaluation | P3 | `docs/crisp-dm/05-evaluation.md` | Metrics, results, generalization, error analysis, whether we met the success criteria |
| 6. Deployment | P4 | `docs/crisp-dm/06-deployment.md` | Cloud pipeline, Hugging Face repos, website, monitoring and retraining, limits |

`docs/crisp-dm/README.md` (P4) gives a one-page overview with a diagram and links to all six files. The README and the video both say plainly that **we followed CRISP-DM**.

---

## 11. Report, slides and video

**Report (`README.md`):**

| Section | Weight | Owner |
|---|---|---|
| Title, authors, links (app, Hugging Face repos, Actions run, video, slides) | — | P4 |
| Abstract (300 words or fewer) | — | P4 drafts it, everyone reviews it |
| Introduction | 10% | P3 |
| Related Work: BrowseSafe/BrowseSafe++, prompt-injection detectors, Laya, one-pass LLM classifiers, TF-IDF text classification | 10% | P2 |
| Data | 10% | P1 |
| Methods: preprocessing (P1), models and tuning (P2) | 30% | P2 leads, P1 contributes |
| Experiments and Results: ablations and comparisons (P2 supplies the tables), every chart, errors and generalization | 30% | P3 leads, P2 contributes |
| Deployment and how to rerun | — | P4 |
| Conclusion and Future Work | 5% | P4 drafts it, everyone reviews it |

**Slides** (one shared deck, exported to `docs/presentation/deck.pptx` and `deck.pdf`, about 15 slides; P3 coordinates):
- Title and problem (P3, 2 slides)
- CRISP-DM overview (P4, 1)
- Data and EDA (P1, 3)
- Models, ablations and tuning (P2, 3)
- Results, charts and errors (P3, 3)
- Architecture, pipeline and live demo (P4, 2)
- Lessons and Future Work (P4, 1)

**Video** (10–12 minutes; each person records their own part over Zoom):

| Segment | Person | Minutes |
|---|---|---|
| Problem and CRISP-DM | P3 | 1.5 |
| Data | P1 | 2.5 |
| Modeling, ablations and tuning | P2 | 3 |
| Results | P3 | 2.5 |
| Live demo: website, Actions run and TensorBoard | P4 | 2.5 |

P4 stitches the segments together and compresses the result to **under 100 MB**, since GitHub rejects larger files. For example: `ffmpeg -i full.mp4 -vf scale=-2:720 -crf 28 docs/presentation/demo.mp4`. P4 also uploads it to YouTube as unlisted and links both.

> **Turnitin warning:** the rubric says submissions will be checked heavily. Write the report and slides in your own words. Coding agents are for code, tests, charts and comments.

---

## 12. Timeline

All times are Pacific. **The deadline is Sunday, Dec 13 at 23:59, and we submit by 22:00.**

| Phase | When | Focus | GitHub milestone |
|---|---|---|---|
| **A** | Saturday afternoon and evening | Setup, data, first models (`v0`, sample split), skeletons, Laya baseline | A · Sat Dec 12 |
| **Overnight** | Saturday night | Long jobs run on their own: the full classical comparison and the Qwen features. **Go to sleep.** Sunday needs everyone for writing and recording | — |
| **B** | Sunday until 12:00 | `v1`, Qwen head, evaluation, a full pipeline run, the final model | B · Sun Dec 13 AM |
| **C** | Sunday 12:00–22:00 | Test run, app content, write-ups, slides, video, submission | C · Sun Dec 13 PM |

**Sync points**, 15 minutes each on a call or in chat:

| When | Meeting | Must be done by then |
|---|---|---|
| Sat 15:30 | **Kickoff**, 30 min (T-01) | Everyone has skimmed this plan. We confirm the contracts, Hugging Face organization name, dataset access status and who is Person 1, 3 and 4 |
| Sat 20:00 | **Dataset decision** | BrowseSafe++ access and the sample split exist (P1-01, P1-02), or we switch to BrowseSafe-Bench. `v0` published (P2-03). Hugging Face repos ready (P4-01) |
| Sat 23:30 | Night handoff | Full splits uploaded (P1-03). Overnight jobs started (P2-04 full run, P2-06). App live with `v0` (P4-03). Pipeline ran on the fixture (P4-04) |
| Sun 09:00 | Morning sync | `v1` published (P2-05) and evaluated (P3-03). Qwen features uploaded (P2-06) |
| Sun 12:00 | **Final model handoff** | `final` and `final-qwen` published with thresholds fixed (P2-08). Full pipeline run done (P4-04) |
| Sun 14:00 | **Experiment freeze** | Test results final (P3-06). No more experiments. Writing starts |
| Sun 18:00 | Recording | Report sections and slides done. Everyone records their segment |
| Sun 22:00 | **Submit** | Final checklist done (T-06). The time until 23:59 is buffer |

**What each person does when:**

| | Sat afternoon | Sat evening | Overnight | Sun morning | Sun afternoon | Sun evening |
|---|---|---|---|---|---|---|
| **P1 Data** | Dataset access, field check | Sample split, fixture, full splits | — | EDA charts, augmentation | Data and CRISP-DM write-ups, slides | Record |
| **P2 Training** | Merge pilot, `AGENTS.md` | Detector interface and `v0`, classical models on the sample split, Laya baseline | Full classical run, Qwen features | `v1`, Qwen head, final model by 12:00 | Design-decisions text, Related Work and Methods, slides | Record |
| **P3 Evaluation** | Chart code on the pilot predictions | Business Understanding, `evaluate.py` on `v0` | — | Evaluate `v1`, ablation charts, error analysis | Test run by 14:00, Results section, slides | Record, coordinate the deck |
| **P4 App/Cloud** | Hugging Face organization, repos and secret | App skeleton, deploy with `v0`, pipeline on the fixture | — | TensorBoard page, full pipeline run, app content | End-to-end test, final app, Deployment write-up | Stitch the video, assemble the README, submit |

**Critical path:**
1. P4-01 creates the Hugging Face repos.
2. P1-02 uploads the sample split by Saturday 19:00, then P1-03 the full splits by 23:30.
3. P2-04 runs the classical comparison overnight, and P2-05 publishes `v1` by Sunday 09:00.
4. P2-08 picks the final model by 12:00.
5. P3-06 runs the test set by 14:00.
6. T-03, T-04 and T-05 produce the report, slides and video.
7. T-06 submits by 22:00.

**If you're blocked, say so in the team chat within 30 minutes.** Don't wait for the next sync. Before you go to sleep on Saturday, post what's running and where its output will land.

---

## 13. Working with coding agents

P2-02 copies these rules into `AGENTS.md`, merged with anything teammates have already written there:

1. **Read `PLAN.md` section 6 before changing code.** The contracts take priority over anything an agent assumes.
2. **Stay in your owner's folders** (section 6.1). Need a change elsewhere? Open an issue.
3. **Build against the synthetic fixture** (`data/fixtures/tiny.parquet`) and the `v0` model, so no work waits on the real data or the final model.
4. **Every module, function and command gets a docstring and `--help` text.** The rubric grades documentation heavily.
5. **Never commit:** BrowseSafe++ rows, `.env` or tokens, `data/processed/`, large model files (they go to the Hugging Face model repo), or notebooks copied from the web.
6. **Keep pull requests small**, one issue each, with `Closes #N` in the description. CI (`ci.yml`) must pass on the fixture.
7. **Pin versions and seeds.** Record the git SHA in every output.
8. **Run long jobs in the background:** Qwen feature extraction, the full comparison, the pipeline. Meanwhile, use your agent to write tests, charts and documentation.
9. **Agents write code. People write the prose** in the report and slides (Turnitin).

---

## 14. Git workflow

- Everything happens in **this repo** (`lpanfilova/prompt-injection-detection`), and `main` is the integration branch.
- **One branch per task**, named `p<person>/<task-id>-<short-name>`, for example `p2/04-classical-matrix`.
- Open a pull request into `main` and mention the issue. The author may merge once CI passes. When a pull request changes a contract, someone else on the team must approve it.
- Merge before each sync point. **Rebase small and often.** Two people should never be editing the same file.
- Tag the final commit `v1.0` (T-06).

---

## 15. Risks and fallbacks

| Risk | Signal | Fallback | Owner |
|---|---|---|---|
| BrowseSafe++ access not granted, or it's slow to prepare | No access or sample split by Saturday 20:00 | Everyone switches to **BrowseSafe-Bench** (public, HTML only). We lose the Markdown-vs-HTML comparison and pair accuracy, and say so in the report | P1, everyone |
| Full HTML too large for character TF-IDF in memory | The runner runs out of memory or takes more than 2 hours | Cap training with `--max-pairs`, lower `max_features`, use `HashingVectorizer`, or run character features on Markdown only | P2 |
| Qwen feature extraction too slow | Under 1,000 pages per hour | Shrink the training sample. Use `clip` only. Save the `windows` comparison for validation and test, or drop it | P2 |
| `HF_TOKEN` secret not set (owner-only) | The pipeline fails to authenticate | Ping lpanfilova at kickoff. Meanwhile, run the pipeline from a fork that has the secret, and link that run | P4 |
| Community Cloud can't deploy from the team repo, or runs out of memory | Deployment fails | Deploy from a fork of `main`. Serve only the smallest classical model | P4 |
| Hugging Face's metrics page doesn't render our TensorBoard logs | Blank page | Commit screenshots and give `tensorboard --logdir runs/` instructions in the README | P4, P3 |
| Too little time for writing | Writing hasn't started by Sunday 14:00 | Cut P2-11, the `windows` ablation, the optional augmentations and the extra charts. The report and video matter more | Everyone |
| Overnight jobs fail while we sleep | Nothing new on the Hugging Face repos at 08:00 Sunday | The 09:00 sync goes ahead with the sample-split results. Rerun the Qwen features on a smaller sample, or drop the Qwen head and present the classical model plus Laya | P2 |
| Video file over 100 MB | Push rejected | Compress with ffmpeg at 720p or lower, and link YouTube | P4 |

---

## 16. Rubric coverage

| Rubric item | Where it's covered | Task |
|---|---|---|
| README with all details | `README.md` report and links | T-03 |
| 5–15 minute demo video in GitHub | `docs/presentation/demo.mp4` and YouTube | T-05 |
| PowerPoint used in the video | `docs/presentation/deck.pptx` and `.pdf` | T-04 |
| Ablations and other approaches explored | Classical comparison, Qwen ablations, pilot runs A–C, outside baselines | P2-04, P2-07, P3-04 |
| How we tuned the model | Grouped cross-validation search, tuning charts, HParams view | P2-05, P3-04 |
| Model deployment, shown working | Streamlit app and demo | P4-03, P4-06, T-05 |
| CRISP-DM, stated clearly, with artifacts | `docs/crisp-dm/` | P1-06, P2-09, P3-02, P3-07, P4-08 |
| Runs on GitHub and isn't just a Colab notebook; can retrain and infer | `python -m` commands, `pipeline.yml`, links to Actions runs | P4-04, P4-07 |
| Public website doing inference | Streamlit Community Cloud link | P4-03 |
| Cloud pipeline showing training and evaluation | GitHub Actions, with the Hugging Face Hub for storage | P4-04 |
| TensorBoard evaluation dashboards | The model repo's metrics page, plus screenshots | P2-07, P3-03, P4-05 |
| 20% on charts of model metrics | Section 8 (26 charts) | P1-04, P3-01, P3-03, P3-04, P3-05 |
| Proper data split and augmentation | Splits grouped by pair, leakage checks, augmentation on training only | P1-03, P1-05 |
| App heavily documented; why each parameter | Design-decisions page, docstrings | P2-09, P4-06 |
| Inputs, outputs and key metrics explained | Section 1, the design-decisions page, the README | P4-06, T-03 |
| Report sections with their weights | Section 11 | T-03 |
| Public repo, viewable without logging in | Checked from a logged-out browser | T-06 |

---

## 17. References

- BrowseSafe++ blog post: https://www.perplexity.ai/hub/blog/browsesafe-plus-plus
- BrowseSafe++ paper (Appendix C.3 describes the windowed scoring): https://arxiv.org/abs/2610.17457
- BrowseSafe++ dataset (gated): https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus
- BrowseSafe-Bench (public fallback): https://huggingface.co/datasets/perplexity-ai/browsesafe-bench
- Qwen3.5-0.8B-Base: https://huggingface.co/Qwen/Qwen3.5-0.8B-Base
- Laya and Sentinel-Laya: https://github.com/NandhaKishorM/laya · https://huggingface.co/3p3r/sentinel-laya-multilingual
- LoRA (Future Work): https://arxiv.org/abs/2106.09685
- TensorBoard on the Hugging Face Hub: https://huggingface.co/docs/hub/tensorboard
- GitHub Actions limits: https://docs.github.com/en/actions/reference/limits
- Streamlit Community Cloud limits: https://docs.streamlit.io/knowledge-base/deploy/resource-limits
