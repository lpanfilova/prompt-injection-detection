# Team handoff for model evaluation

## Compatibility assessment

The evaluation branch already had split audits, frozen scoring, binary and pair metrics, validation comparisons, error exports, cohort analysis, and headless PNG and TensorBoard export. Person 4's existing artifact reader consumed its canonical structure. The gaps were the public DataFrame chart API, calibration figures, per-length timing summaries, native TensorBoard PR curves, the issue #27 paths, and several newer producer schemas.

| Producer | Verified handoff |
| --- | --- |
| Person 1 | The full preparation branch is in `main`. It groups pairs and exact text templates, writes full raw Markdown and HTML into split Parquets, and commits the checksums for the private sample and full releases. `data/fixtures/tiny.parquet` is a marked synthetic file with 20 pairs. |
| Person 2 on `main` | The public HTML pilot contains four runs on a common 200-page cohort. The `v0` placeholder publishes a card and 2,208 BrowseSafe-Bench validation predictions. The local detector loader supports sklearn and Qwen head bundles. |
| Person 2 on `p2/integration` at `1a18420` | The branch adds the classical training grid, keyword rule shares, grouped SVM calibration, richer HTML features, CV tuning and `v1` refit recipes, Qwen feature extraction and heads, and Laya's standalone baseline. Native logs include the experiment grid, rounded per-page timings for pages sampled for timing, and a separate CV stage. |
| Person 4 | `ci.yml` runs fixture suites and Ruff. The fixture, sample, and real modes in `pipeline.yml` use existing CLI options. `infra/pipeline_artifacts.py` stages aggregates and events. `app/reports.py` displays metrics and chart links from a completed run. |

The evaluator recognizes the native nested `params.augmentation` values, delegates the card's `view` and cutoff to the detector interface, and keeps the P4 paths plus the issue #27 copies. Probability, margin, keyword rule, and other ranking scores have distinct metadata. Recorded predictions can confirm a reported score table, while a live fixture run checks inference and preprocessing. [Person 1 release manifests](../data) · [Person 2 integration tree](https://github.com/sjsu-prompt-injection-detection/prompt-injection-detection/tree/1a18420/training) · [Shared contracts](../PLAN.md#6-shared-contracts)

## Person 1 supplies the prepared splits

| Input | What Person 3 needs |
| --- | --- |
| `splits/sample/{train.parquet,val.parquet,manifest.json}` | Authorized copy for the private 200-page rehearsal. Keep it separate from the full release. |
| `splits/v1/{train.parquet,val.parquet,manifest.json}` | Authorized copy for real validation. Preserve the published pair groups, order, and hashes. Stage it under `data/processed/`. |
| `splits/v1/train_augmented.parquet` | Complete augmentation handoff with `augmentation`, `source_entry_id`, group metadata and label. Confirm the augmentation code and the exact rows used by each augmented model. |
| `splits/v1/test.parquet` | Reserved for P3-06 after Person 2 freezes the configuration. Validation requires only train and validation. |

The private releases and their revisions are documented in `data/SAMPLE_RELEASE.json` and `data/FULL_RELEASE.json`. An authorized operator can stage only the current validation inputs with the command below. The pinned full release SHA-256 values are in `data/FULL_RELEASE.json`.

```bash
hf download sjsu-prompt-injection-detection/pid-data --repo-type dataset \
    --revision 78554c701e757731619ff89640aa55d3258cfb81 \
    splits/v1/train.parquet splits/v1/val.parquet splits/v1/manifest.json \
    --local-dir evaluation/input/team-release
```

Pass the downloaded train and validation paths explicitly or stage all three files in `data/processed/`. Arm the optional augmentation input once the matching inventory is available. The evaluator projects only the analysis fields and raw text views. It uses `title` and `benign_task` solely as optional overlap evidence. Inference receives one raw `markdown` or `html` string per page.

## Person 2 supplies detector bundles and experiment provenance

| Artifact | Delivery and verification |
| --- | --- |
| `training/results/pilot/{config.json,metrics.csv,predictions.csv}` | Committed. Use `--pilot-results training/results/pilot`. |
| `training/results/v0/{model_card.json,predictions.csv}` | Committed. Use `--recorded-validation training/results/v0`. `model.joblib` is a separate fitted artifact. |
| `training/artifacts/models/v0/{model.joblib,model_card.json}` | Ask Person 2 for the existing trusted bundle from the v0 training run, or its pinned model Hub revision. The public model repository at `ad7837cc54cc619bfd1496140a5be7d4d136fc3d` contained only `.gitattributes` when checked. |
| `training/artifacts/models/v1/{model.joblib,model_card.json}` | Ask Person 2 for the fitted full-data classical bundle and its validation experiment row. Recover the training source revision and verify the `train_manifest_sha` against Person 1's release. |
| `training/artifacts/models/qwen-head/{model_card.json,head.pt,qwen.json}` | Ask Person 2 for the selected head and config. Install that training revision's Torch and Transformers pins, and make the pinned Qwen backbone available to the host. Saved features are needed for training and ablations. |
| `training/results/experiments.csv` and Qwen learning curves | The unmerged branch contains native validation and CV logs from development runs. Use the corresponding full-release logs and head learning curves when Person 2 delivers them. |
| `training/artifacts/team-pilot-a/` | Optional paired Run A archive with `config.json`, `metrics.csv`, and `tfidf_logistic.joblib`. Live use requires the matching `training.pilot_data` module. |

Use Person 2's exported files without replacing the vectorizer, input clipping, tokenization, score scale or threshold. A model's positive decision is `score >= threshold`. Confirm whether its training used the full manifest, a capped subset, or augmented examples. Supply the exact augmentation inventory and total extra training rows for confirmed unseen-cohort analysis. This work did not fit production models. [Team model repository](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector) · [Model card loader](../training/detector.py)

### Verify the unmerged trainer in an isolated checkout

The main checkout already contains the public recorded artifacts. For a bundle serialized with a newer `training` module, run from an isolated checkout where that module is importable. `repo` is the project root.

```bash
repo="$PWD"
git fetch origin p2/integration
git worktree add --detach evaluation/input/p2-contract origin/p2/integration
cd evaluation/input/p2-contract
PYTHONPATH="$repo" "$repo/evaluation/.venv/bin/python" -m evaluation.evaluate \
    --models "$repo/training/artifacts/models/v1,$repo/training/artifacts/models/qwen-head" \
    --split val --train-data "$repo/data/processed/train.parquet" \
    --val-data "$repo/data/processed/val.parquet" --experiments training/results/experiments.csv \
    --out "$repo/evaluation/results" --batch-size 1 --seed 42
```

Locally the same import path was exercised with 14 classical fixture bundles and 12 marked validation pages. The newer `training/results/experiments.csv` parsed as 23 validation rows and 17 training CV trials. Laya's committed Markdown export used the recorded adapter. Laya has a standalone scoring command and a `run_info.json` handoff. It has no native `load_detector` family in the inspected revision.

## Person 4 consumes the completed run

1. The fixture workflow calls `--demo --out evaluation/results --seed 42` and stages `evaluation/results/demo`. The private sample path passes absolute model and split paths and keeps compatibility exports under its own output. The live validation workflow passes `--split val --models ... --train-data ... --val-data ... --augmentation-metadata ... --experiments ... --out evaluation/results --batch-size 1 --seed 42`.
2. Consume only a completed run. Open `run_metadata.json`, `metrics/model_comparison.csv`, `metrics/metrics.json`, `charts/chart_status.json`, and the relative PNGs under `charts/`. The staged table already contains `model_name`, `recall_at_1fpr`, `false_positive_rate`, `precision`, `f1` and `roc_auc`. Read the observed FPR beside recall at the frozen validation cutoff.
3. `infra/pipeline_artifacts.py` accepts the synthetic demo in fixture mode and live `real/val` in real mode. It reads the workflow SHA, copies the configured experiment CSV, and stages training and evaluation events separately. It leaves per-page predictions, error tables, and fixtures in the originating run. The Streamlit app reads the staged report. Set `EVAL_RESULTS_DIR` to the completed directory or set the Hub results path and revision for published aggregates.
4. When P4 wants these fields in the published provenance and app header, extend `public_fields` in `infra/pipeline_artifacts.py` with `dataset_scope`, `prediction_source`, and `split_audit_status`, then surface them in `app/reports.py`. Keep the private sample on its current workflow path. If enabling more validation sources in the future, require `prediction_source=live` and the approved full dataset scope before public real staging.

Ruff 0.14.10 and the fixture suite were run locally. The simulated real staging path and headless Streamlit view used the current consumers. The Actions workflow still needs the P2 trainer/config merge and, for real mode, Person 1's `data.augment` entry point. Hosted TensorBoard and EC2 remain external checks. The shared layout and required fields are documented in the output schema. [Output schema](OUTPUT_SCHEMA.md) · [Workflow](../.github/workflows/pipeline.yml)

## Remaining Person 3 tasks

| Task | Implemented and locally verified | Remaining work |
| --- | --- | --- |
| P3-01 (#25) | Eight chart types, 150 DPI, aligned native data and an explicit pilot adapter. | Attach approved pilot figures to the team issue when the team is ready for review. |
| P3-02 (#26) | The CLI and summary report the 90% recall and 1% FPR success criteria. | Write the CRISP-DM business context and explain false alarms, missed injections, and measurement scope. |
| P3-03 (#27) | Frozen metrics, pair and latency reports, TensorBoard PR/scalars/images, and both output layouts. | Verify the trusted `v0` bundle if supplied, real `v1` and Qwen validation, CI, and published TensorBoard. |
| P3-04 (#28) | Matched validation F1 ablations and CV tuning sweeps from native logs. | Use the shared full-data validation logs to complete the PR-AUC and recall heatmaps, augmentation plots, Qwen learning curve, cost-quality charts, and HParams figures. |
| P3-05 (#29) | Metadata-based error and attack reports, aligned cohorts, and training coverage diagnostics. | Finish page-length error rates, the paired-score plot, and approved error examples. Run controlled leave-one-domain-category-out and leave-one-attack-type-out experiments. |
| P3-06 (#30) | The final-test CLI checks the freeze attestation and split flags. | Freeze models and thresholds with P2. Add 95% intervals by resampling whole test pairs, then run the real test split once and preserve that run's metadata. |
| P3-07 (#31) | The outputs supply aggregate tables and figures. | Write the assigned report sections and assemble approved figures for the slides and presentation after P3-02 and P3-04 through P3-06 finish. |

For P3-05 use `training.train.train_one`, which imports the function from `training.classical` on `p2/integration`. For each excluded category, remove its entire pair or connected group and derived augmented pages from training. Select the threshold on validation groups that exclude the reserved category. Report the simulated target cohort with denominators and suitable benign counterparts. This requires a new fit per holdout and an agreed protocol. The current `training_exposure` labels describe existing model cohorts.

## Split the review into task branches

Keep `feature/model-evaluation` as the complete integration backup. Use a fresh chart branch from `origin/main` and a stacked evaluator branch to keep each PR reviewable.

```bash
git branch backup/person3-evaluation feature/model-evaluation
git worktree add -b p3/01-charts ../pid-p3-01 origin/main
git diff --binary origin/main backup/person3-evaluation -- \
    evaluation/.gitignore evaluation/requirements.txt evaluation/plots.py \
    evaluation/src/{__init__,artifacts,data_loader,experiments,metrics,model_loader,pilot,visualizations}.py \
    evaluation/tests/test_plots.py | git -C ../pid-p3-01 apply --index
```

Review the shared support changes and run the chart tests before committing the #25 branch. Then stage the remaining evaluation changes on top of that branch for #27.

```bash
git worktree add -b p3/03-evaluation ../pid-p3-03 p3/01-charts
git diff --binary p3/01-charts backup/person3-evaluation -- evaluation/ \
    | git -C ../pid-p3-03 apply --index
```

Review the remainder, rerun the evaluator and P4 tests, and commit #27. Target #25 at `main` and #27 at #25 until the first PR is merged. Keep #28 through #30 in subsequent branches once their inputs and protocols are ready. Generated results, weights and private inputs stay in the local staging directories.
