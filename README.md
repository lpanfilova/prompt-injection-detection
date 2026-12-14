# Prompt Injection Detection in Web Pages

**CMPE 255 · Final project**

Oleg Mrynskyi · Isaac Kim · Liliya Panfilova · Michael Pham-Tran

**Submission:** [Report (PDF)](Prompt_Injection_Report.pdf) · [Slides (PowerPoint)](Prompt_Injection_Presentation_Slides.pptx) · [Slides (PDF)](Prompt_Injection_Presentation_Slides.pdf) · [Presentation video](https://www.youtube.com/watch?v=XPZQoYophf8)

**Demo and evidence:** [Live application](https://sjsu-prompt-injection-detection.streamlit.app/) · [Successful cloud training and validation](https://github.com/sjsu-prompt-injection-detection/prompt-injection-detection/actions/runs/49209543434) · [TensorBoard](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector/tensorboard) · [Published models](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector)

## What the project does

A web page can contain instructions that try to divert an AI browsing agent from
the user's task. We built a detector that reads page text, assigns an injection
score, and flags suspicious pages. The public app accepts Markdown and highlights
lines that contributed to its decision. A low score does not guarantee that a
page is safe.

Our goal was to detect as many injected pages as possible while flagging no more
than 1% of benign pages on validation. The [full report](Prompt_Injection_Report.pdf)
describes the background, methods, experiments, limitations and future work.

## Data and preparation

We prepared **59,000 BrowseSafe++ pages in benign–injected pairs**, using 55,000
for training and 2,000 each for validation and testing. Related pairs stayed in
the same split, and augmentation modified training data only.

See the [data guide](data/README.md) and [EDA charts](data/eda/) for preparation
details and findings.

## Models and recorded results

We compared keyword rules, text classifiers and Qwen-based models, including
whole-page and line-level approaches. The public app uses the **line-v1** detector.

| Model | Recall: share of injected pages detected |
| --- | ---: |
| Tuned page-level classifier | 64.8% |
| Line detector used by the app | 82.2% |
| Line detector with Qwen | 88.5% |

These are **recorded validation results**, not final test results. Each model's
threshold was selected on validation, where it flagged 1% of benign pages.

See the [validated results table](evaluation/validation_summary.csv) for metrics
and the [full report](Prompt_Injection_Report.pdf) for comparisons and error analysis.

## Methodology: CRISP-DM

We followed **CRISP-DM**, from defining the detection objective through data
understanding, preparation, modeling, evaluation and deployment. The
[CRISP-DM artifact map](docs/crisp-dm/README.md) explains each phase and links to
the supporting work.

## Run the application or repeat the workflow

The public application uses a published model and does not need the private
training dataset. To run the same detector locally, use Python 3.12 and `uv`:

```sh
uv venv --python 3.12
uv pip install -r app/requirements.txt
MODEL_URI=hf://sjsu-prompt-injection-detection/pid-detector/final@96309729d4e21bac08ff22de216f89ce93794a60 \
  .venv/bin/streamlit run app/app.py
```

Cloud retraining requires access to the private prepared dataset and configured
GitHub Actions credentials. See the [deployment guide](app/README.md) for workflow
settings, the [training guide](training/README.md) for model choices and logs, and
the [evaluation guide](evaluation/README.md) for metrics and charts.
