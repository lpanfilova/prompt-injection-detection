# Rules for coding agents in this repo

This is a CMPE 255 team project. It detects hidden prompt injections in web pages using the BrowseSafe++ dataset. **The deadline is Sunday, Dec 13 at 23:59 Pacific.**

**Before you change code, read [`PLAN.md`](PLAN.md) section 6, the shared contracts.** They take priority over anything you'd otherwise assume. Your task's GitHub issue (listed in [`TASKS.md`](TASKS.md)) says what counts as done.

## Who owns what

| Folder | Owner |
|---|---|
| `data/` | Person 1: data preparation |
| `training/` | Person 2: model training |
| `evaluation/` | Person 3: evaluation |
| `app/`, `infra/`, `.github/workflows/` | Person 4: app and cloud |
| `docs/crisp-dm/` | Each phase's owner writes their own file |
| `README.md` | Person 4 assembles it, and each section's owner writes their section |

**Edit only the folders your person owns.** If you need a change somewhere else, open an issue or ask in the team chat instead.

## Contracts in brief

`PLAN.md` section 6 is the full version. If this summary disagrees with it, `PLAN.md` wins.

- **Data columns:** `entry_id`, `pair_id`, `markdown`, `html`, `label` (0 = benign, 1 = injection), `domain`, `attack_type`.
  - `train_augmented` also has `augmentation` and `source_entry_id`.
  - `injection_span` is optional.
- **Data files:** the splits live in the Hugging Face dataset repo under `splits/v1/`, with local copies in `data/processed/`, which git ignores.
- **Data rules:**
  - Never load the BrowseSafe++ `screenshot` column.
  - **Never use `title`, `benign_task`, `expected_outcome`, `attack_quotes_json` or `malicious_goal` as model inputs.** They reveal the label.
- **Splits** are grouped: both pages of a pair, plus any pairs sharing a `title` or `benign_task`, stay in one split. Validation and test are never modified or augmented.
- **Models** are loaded with `training.detector.load_detector(path_or_hf_uri)`, which returns an object with:
  - `.score(texts)`: floats from 0 to 1.
  - `.predict(texts)`: 0 or 1, using the stored threshold.
  - `.threshold` and `.card`.
- **Logs:** `training/results/experiments.csv` and each model's `predictions.csv` use the columns in `PLAN.md` section 6.4.
- **Metrics:**
  - The main metric is recall at a 1% false-positive rate, with the threshold fixed on validation.
  - **Only task P3-06 touches the test split.**

## Commands

```sh
python -m data.prepare  --max-pairs 0 --out data/processed --push
python -m data.augment  --in data/processed/train.parquet --out data/processed/train_augmented.parquet --push
python -m data.eda      --in data/processed --out data/eda
python -m training.train --config training/configs/classical.yaml --push
python -m training.qwen_embed --policy clip --splits train,val,test --push   # local GPU only
python -m training.train --config training/configs/qwen_head.yaml --push
python -m evaluation.evaluate --models v1,qwen-head --split val --out evaluation/results --push
streamlit run app/app.py
```

Every command needs `--help` text. It reads from the Hugging Face repos when a local copy is missing, and uploads only when given `--push`.

## Rules

1. **Build against the synthetic fixture** (`data/fixtures/tiny.parquet`) and the `v0` model, so nothing waits on the real data or the final model.
2. **Give every module, function and command a docstring.** The rubric grades documentation heavily.
3. **Never commit:**
   - BrowseSafe++ rows. The repo is public and the dataset is gated.
   - `.env` files or tokens.
   - `data/processed/`.
   - Large model files. They go to the Hugging Face model repo.
   - Code or notebooks copied from the web. Turnitin is used.
4. **Pin versions and use seed 42.** Record the git commit hash in every output.
5. **Run long jobs in the background,** and work on tests, charts and documentation meanwhile.
6. **Agents write code. People write the prose** in the report and slides.

## Environment and git

- **Setup:**
  - Use Python 3.12 with `uv venv --python 3.12`, then `uv pip install -r requirements.txt`. The training pilot pins its versions in `training/requirements.txt`.
  - `HF_TOKEN`, `HF_DATA_REPO` and `HF_MODEL_REPO` go in `.env`, which git ignores. Copy `.env.example` to start.
- **Branches:** name each one `p<person>/<task-id>-<short-name>`, for example `p2/04-classical-matrix`.
- **Pull requests:** one task each, with `Closes #<issue>` in the description.
  - CI (`ci.yml`) must pass on the fixture once it exists.
  - A pull request that changes a contract in `PLAN.md` section 6 needs a teammate's approval.
