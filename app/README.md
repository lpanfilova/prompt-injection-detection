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
