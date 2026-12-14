# Streamlit deployment

Use Python 3.12. From the repository root, run:

```sh
uv venv --python 3.12
uv pip install -r app/requirements.txt
.venv/bin/streamlit run app/app.py
```

With no model configured, Analyze uses the labeled synthetic placeholder. To score with a local classical model, start Streamlit with its trusted model folder:

```sh
MODEL_URI=training/artifacts/models/v0 .venv/bin/streamlit run app/app.py
```

## Streamlit Community Cloud

Select the team GitHub repository, branch `main` and entry point `app/app.py`. Choose Python 3.12 in the advanced settings. The dependency file sits beside the entry point. Configure these operator settings as environment variables or top-level Streamlit secrets:

| Setting | Purpose |
| --- | --- |
| `HF_MODEL_REPO` | Team's public model repository, in the form `organization/pid-detector`. |
| `MODEL_VERSION` | Published model subfolder, initially `v0`, followed by `v1` and `final`. Append `@revision` to pin a specific Hub commit. |
| `MODEL_URI` | Optional explicit model folder or trusted `hf://organization/repo/subfolder@revision`. Takes priority over the two settings above. |
| `HF_RESULTS_PATH` | Published evaluation run folder, such as `results/val` or `results/test`. Set once P3 publishes the run. |
| `HF_RESULTS_REVISION` | Optional revision used for the results folder and experiment table. |
| `ACTIONS_RUN_URL`, `TENSORBOARD_URL` | Links to the executed cloud workflow and dashboard. |
| `EVAL_RESULTS_DIR`, `EXPERIMENTS_CSV`, `EDA_DIR`, `DESIGN_NOTES` | Local overrides for completed evaluation output, training experiments, EDA charts and P2's Markdown design notes. |
| `LOCAL_QWEN_MODEL` | Optional second model in a local environment with P2's Qwen dependencies installed. |

The public app needs read access to public model and aggregate result files only. Keep the pipeline's write token in the GitHub Actions secret. Make a real prediction on the public URL after switching versions. Check the reported model name and add the verified URL to the project tracker and README.

## Reproduce the public demo

The public detector uses the Markdown model named `line-v1`. Set the following in Streamlit or export the same values in the local shell.

```toml
HF_MODEL_REPO = "sjsu-prompt-injection-detection/pid-detector"
MODEL_VERSION = "final"
MODEL_URI = "hf://sjsu-prompt-injection-detection/pid-detector/final@96309729d4e21bac08ff22de216f89ce93794a60"
```

For the local comparison only, install the pinned torch and transformers versions from training/requirements.txt and set `LOCAL_QWEN_MODEL=hf://sjsu-prompt-injection-detection/pid-detector/final-qwen@96309729d4e21bac08ff22de216f89ce93794a60`. The local cascade uses a frozen encoder and three fitted joblib files. The separate page-level Qwen head trainer requires cached feature files.

In Train and evaluate, use mode `real`, configs `line`, max_pairs `0`, run_prepare `false`. This trains on the published Markdown split with the trainer’s 3,000-pair reserve, then compares the new model against the frozen final and v1 models on validation. The new model is saved separately as cloud-line. Use the run-specific validation path from the summary for HF_RESULTS_PATH. Set ACTIONS_RUN_URL to the completed run. Leave the real test split to the evaluation owner.

Run the deployed checks with a fresh output path. Timing includes the visible scan replay.

```sh
uv run --script infra/verify_app.py --url https://sjsu-prompt-injection-detection.streamlit.app/ --model line-v1 --view Markdown --channel chrome --out /tmp/pid-live-evidence
```
