#!/usr/bin/env bash
# Set up P1/P2 and P3 separately. Their pandas requirements currently differ.
set -euo pipefail
uv venv --python 3.12 .venv
uv venv --python 3.12 .eval-venv
train=(-r training/requirements.txt -r data/requirements-inspection.txt)
if [[ -f requirements.txt ]]; then train+=(-r requirements.txt); fi
if [[ "$MODE" == real && "$CONFIGS" != classical && -f requirements-qwen.txt ]]; then
  train+=(-r requirements-qwen.txt)
fi
# Use PyTorch's CPU wheels on the hosted Linux runner.
export UV_TORCH_BACKEND=cpu
uv pip install --python .venv/bin/python "${train[@]}"
# The evaluator loads P2's serialized models and therefore uses the same
# scikit-learn, numpy and joblib versions. Keep P3's own pandas constraints.
grep -E '^(numpy|scikit-learn|joblib|huggingface-hub|pyarrow|pyyaml)==' training/requirements.txt > "$RUNNER_TEMP/eval-model-pins.txt"
if [[ "$MODE" == real && "$CONFIGS" != classical ]]; then
  grep -E '^(torch|transformers)==' training/requirements.txt >> "$RUNNER_TEMP/eval-model-pins.txt"
fi
uv pip install --python .eval-venv/bin/python -r evaluation/requirements.txt -r "$RUNNER_TEMP/eval-model-pins.txt"
