#!/usr/bin/env bash
# Coordinate team CLIs on a fresh Actions checkout and score only validation.
set -euo pipefail
: "${HF_TOKEN:?Set the HF_TOKEN Actions secret}"
: "${HF_DATA_REPO:?Set the HF_DATA_REPO Actions variable}"
: "${HF_MODEL_REPO:?Set the HF_MODEL_REPO Actions variable}"
py=.venv/bin/python
data=data/processed
if [[ "$PREPARE" == true ]]; then
  # Prepare the canonical splits in full; max_pairs caps training only.
  "$py" -m data.prepare --max-pairs 0 --out "$data" --push
  "$py" -m data.augment --in "$data/train.parquet" --out "$data/train_augmented.parquet" --push
else
  # Reuse one verified release, including augmentation; never fetch real test data.
  "$py" -m data.fetch_release --repo "$HF_DATA_REPO" --out "$data"
fi
if [[ "$CONFIGS" == line ]]; then
  .venv/bin/hf download "$HF_MODEL_REPO" --revision 96309729d4e21bac08ff22de216f89ce93794a60 \
    final/model.joblib final/model_card.json v1/model.joblib v1/model_card.json --local-dir "$RUNNER_TEMP/frozen"
  # Match the published line detector recipe, projecting only Markdown.
  "$py" -m training.line_model --data "$data" --out training/artifacts/models/cloud-line \
    --n-jobs 1 --max-pairs "$MAX_PAIRS" --experiments "$PIPELINE_EXPERIMENTS"
  "$py" -m infra.line_events "$PIPELINE_EXPERIMENTS"
elif [[ "$CONFIGS" != qwen ]]; then
  "$py" -m training.train --config training/configs/classical.yaml --data "$data" --max-pairs "$MAX_PAIRS" --experiments "$PIPELINE_EXPERIMENTS" --force
fi
if [[ "$CONFIGS" == *qwen ]]; then
  "$py" -m training.train --config training/configs/qwen_head.yaml --download --experiments "$PIPELINE_EXPERIMENTS"
fi
# Discover only fresh training outputs before adding the two pinned comparisons.
models=()
while IFS= read -r card; do models+=("${card%/model_card.json}"); done < <(
  find training/artifacts/models -name model_card.json | sort
)
(( ${#models[@]} )) || { echo "::error::Training produced no model-card folders"; exit 1; }
if [[ "$CONFIGS" == *qwen ]] && ! find training/artifacts/models -name head.pt -print -quit | grep -q .; then
  echo "::error::Qwen training produced no head.pt"; exit 1
fi
model_list=$(IFS=,; echo "${models[*]}")
if [[ "$CONFIGS" == line ]]; then
  # Compare fresh training to immutable releases without republishing either.
  model_list+=",$RUNNER_TEMP/frozen/final,$RUNNER_TEMP/frozen/v1"
fi
.eval-venv/bin/python -m evaluation.evaluate --split val --models "$model_list" \
  --train-data "$data/train.parquet" --val-data "$data/val.parquet" \
  --augmentation-metadata "$data/train_augmented.parquet" --experiments "$PIPELINE_EXPERIMENTS" \
  --out evaluation/results --batch-size 1 --seed 42
