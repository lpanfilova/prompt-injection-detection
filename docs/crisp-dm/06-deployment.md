# Deployment

Working evidence sheet for Person 4. Use the completed entries to write the deployment section and demo in your own words.

| Evidence | Value to record after verification |
| --- | --- |
| Cloud training and validation | Successful full Actions run URL, checkout SHA, workflow inputs and summary |
| Published model | Hugging Face model repo, folder, immutable revision and threshold from the card |
| Public inference | Streamlit URL, deployed app commit and verified model name |
| Synthetic page checks | Expected and observed verdicts for five benign and five toy instruction examples |
| Deployed latency | Measurement date, 20 click-to-result samples, median and nearest-rank p95 in milliseconds |
| Evaluation | P3’s final held-out evaluation revision, metrics link and TensorBoard URL or screenshots |
| Local Qwen | Verified model revision, command and screenshot of a local inference |
| Rerun and maintenance | Actual workflow inputs, version switch, retraining trigger, observed constraints and fallback |

## Collect end-to-end evidence

1. Run the full training and validation workflow from a clean runner. Save its Actions URL, git SHA, metrics summary and artifact revisions. Confirm that the app is configured for the published final model.
2. Open the team's public Analyze page and confirm the model name and supported input format. Run the command below with that URL, exact displayed model name and view. Choose a fresh output directory.
3. Compare the expected and observed verdicts in `measurements.json`. Report disagreements. The set contains ten synthetic cases submitted at two lengths. Browser timings include submission through display of the new verdict, after the initial page load. The output SHA identifies the checkout running the measurement. Record the deployed commit separately.
4. Follow the [app setup steps](../../app/README.md), install the training dependencies locally and set `LOCAL_QWEN_MODEL` to Person 2’s trusted final Qwen model folder. Start `streamlit run app/app.py`, select **Local Qwen**, submit a synthetic page, and record the actual model, verdict and screenshot. Use the cloud workflow, website, TensorBoard and this local demonstration for the 2.5-minute video segment.

```sh
uv run --script infra/verify_app.py \
  --url "https://sjsu-prompt-injection-detection.streamlit.app" \
  --model "line-v1" --view Markdown \
  --channel chrome --out /tmp/pid-deployed-evidence
```

The command uses installed Google Chrome. To use managed Chromium, install it with `uvx --from playwright==1.58.0 playwright install chromium` and choose `--channel chromium`.

**Author prompts.** Use the [project architecture diagram](../../PLAN.md#4-architecture) to trace one prediction from published model to rendered verdict. Describe what the cloud run retrained, how you verified publication, and how to rerun inference. Identify the measured limit that matters most for the live demo.
