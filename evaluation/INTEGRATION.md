# Team handoff for model evaluation

Person 2's pilot, detector loader, and v0 validation export are in `training/` on `main`. The committed BrowseSafe-Bench HTML results verify the reporting path for four pilot runs and the later v0 validation run. The final team-data experiment needs prepared splits, fitted model files, and validation-selected decision rules. [Training implementation](https://github.com/lpanfilova/prompt-injection-detection/tree/ec91ab2/training) · [Shared contracts](https://github.com/lpanfilova/prompt-injection-detection/blob/ec91ab2/PLAN.md#6-shared-contracts)

## Person 1 supplies the prepared splits

| Local input | Needed for |
| --- | --- |
| `data/processed/train.parquet` | Audit the original training inputs and determine training exposure |
| `data/processed/val.parquet` | Validate model compatibility and measure validation exposure |
| `data/processed/test.parquet` | Final held-out evaluation after Person 2 confirms the freeze |
| `data/processed/train_augmented.parquet` and the split manifest | Verify augmentation provenance and identify the exact dataset revision |

Stage the team's authorized copy of `splits/v1/` from the private dataset repository after Person 1 publishes it. The source BrowseSafe++ pages have their own access requirements. The pilot's public BrowseSafe-Bench experiment uses a different source.

Supply `entry_id`, `pair_id`, both text views, numeric `label`, `domain`, and `attack_type`. BrowseSafe++ domain values describe categories such as `social_media`. Keep related pairs and shared `title` or `benign_task` groups together. The evaluator can audit those fields when included. Keep Qwen features, screenshots, and label-bearing metadata outside the classical model input.

For augmentation, include `augmentation` and `source_entry_id` in the complete training file. Person 2 confirms the actual rows used if training caps or samples the available data. Supply a matching model-specific inventory for those runs. Compare the split manifest hashes with `run_metadata.json` before final publication.

## Person 2 supplies model and validation artifacts

| Deliverable | Current use |
| --- | --- |
| `training/results/pilot/{config.json,metrics.csv,predictions.csv}` | Available. The evaluator verifies and reports the public HTML pilot's saved scores. |
| `training/results/v0/{model_card.json,predictions.csv}` | Available. `--recorded-validation` reports the public HTML v0 validation results. |
| `training/artifacts/models/v0/{model.joblib,model_card.json}` | Saved locally by Person 2. A trusted copy is needed to score with the fitted v0 binary. |
| Team-data `training/artifacts/team-pilot-a/` | Requested. `--pilot-model-dir` reads its `config.json`, `metrics.csv`, and fitted `tfidf_logistic.joblib` for live validation. |
| `training/results/experiments.csv` | Requested. The evaluator recognizes the team validation schema for tuning and matched ablations. |
| `training.detector` and local model-card folders such as `models/v1` and `models/final` | The detector is available and verified with a synthetic fitted pipeline. The team-model weights and cards are requested. |
| Frozen models, exact training provenance, threshold policy, and deployment decision | Required for the final held-out experiment and the app. |

When Person 1 provides the paired splits, Person 2 can export a Run A bundle from the training environment.

```bash
python -m training.run_pilot --runs A --view markdown \
    --train data/processed/train.parquet --validation data/processed/val.parquet \
    --output training/artifacts/team-pilot-a
```

Run A's Joblib artifact references `training.pilot_data.clip_documents`. Supply the source revision and matching dependency versions. The evaluator uses the whole saved pipeline, including clipping, and uses the configured score cutoff. The public B and C records can be analyzed without the checkpoint. Live Qwen inference needs the matching tokenizer, backbone revision, and head or detector that supplies the embeddings.

For production, confirm the score scale and threshold in each model card. A card's threshold applies to `detector.score()`. For a direct scikit-learn manifest, specify which native score the threshold applies to. Confirm the exact training variant, the actual count of extra training rows, and the validation protocol shared by each ablation. [Model template](input/model_manifest.example.json) · [Experiments header](input/experiment_results.example.csv)

## Person 4 consumes the completed run

1. Stage the data and trusted models locally on the Linux runner. Run [validation first](README.md#live-validation-and-final-test). Person 2 confirms the final model and thresholds before Person 3 runs `--split test --confirm-frozen`.
2. Wait for exit code 0 and check the completion marker. A final result has `data_source=real`, `evaluation_split=test`, `is_final_test=true`, and `has_leakage=false`. Label validation, synthetic, and recorded pilot results with their respective scopes. Read `metrics/data_validation.json` for the limits of the overlap checks.
3. Use `metrics/model_comparison.csv` or `metrics/metrics.json` for the results table and `charts/chart_status.json` for available plots and skip reasons. The confusion-matrix filename uses `artifact_id`. Display the measured recall and false-positive rate together. Display null metrics as unavailable.
4. For review, `metrics/predictions.csv`, `errors/`, and `robustness/` provide IDs, scores, and subgroup results. Load identifier columns as strings with automatic NA-token conversion disabled. Keep private per-page artifacts with the authorized team and publish approved aggregate metrics and figures.
5. Keep the approved files under one run identifier in the team's artifact storage. Upload `run_metadata.json` after the other files. Open `tensorboard/` with TensorBoard or publish the event files through the team's approved hosting workflow. The app uses Person 2's frozen deployment model.

The [output schema](OUTPUT_SCHEMA.md) describes the files. A pilot or synthetic run can populate a clearly labeled preview while final metrics are pending.
