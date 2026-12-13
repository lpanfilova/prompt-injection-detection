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
else
  .venv/bin/hf download "$HF_DATA_REPO" --repo-type dataset \
    splits/v1/train.parquet splits/v1/val.parquet splits/v1/manifest.json --local-dir "$RUNNER_TEMP/splits"
  mkdir -p "$data"
  cp "$RUNNER_TEMP/splits/splits/v1/"* "$data/"
fi
"$py" -m data.augment --in "$data/train.parquet" --out "$data/train_augmented.parquet" --push
if [[ "$CONFIGS" != qwen ]]; then
  "$py" -m training.train --config training/configs/classical.yaml --data "$data" --max-pairs "$MAX_PAIRS" --experiments "$PIPELINE_EXPERIMENTS" --force
fi
if [[ "$CONFIGS" != classical ]]; then
  "$py" -m training.train --config training/configs/qwen_head.yaml --max-pairs "$MAX_PAIRS" --experiments "$PIPELINE_EXPERIMENTS"
fi
# Only the models produced in this job are eligible for its validation report.
models=()
while IFS= read -r card; do models+=("${card%/model_card.json}"); done < <(
  find training/artifacts/models -name model_card.json | sort
)
(( ${#models[@]} )) || { echo "::error::Training produced no model-card folders"; exit 1; }
if [[ "$CONFIGS" != classical ]] && ! find training/artifacts/models -name head.pt -print -quit | grep -q .; then
  echo "::error::Qwen training produced no head.pt"; exit 1
fi
model_list=$(IFS=,; echo "${models[*]}")
.eval-venv/bin/python -m evaluation.evaluate --split val --models "$model_list" \
  --train-data "$data/train.parquet" --val-data "$data/val.parquet" \
  --augmentation-metadata "$data/train_augmented.parquet" --experiments "$PIPELINE_EXPERIMENTS" \
  --out evaluation/results --batch-size 1 --seed 42
