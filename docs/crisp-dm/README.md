# CRISP-DM: methodology and supporting artifacts

We followed **CRISP-DM** to organize the project. The table links each phase to
supporting artifacts; the [report](../../Prompt_Injection_Report.pdf) provides the
full discussion.

```mermaid
flowchart LR
    B[Business understanding] --> U[Data understanding]
    U --> P[Data preparation]
    P --> M[Modeling]
    M --> E[Evaluation]
    E --> D[Deployment]
    E --> M
    E --> B
```

| Phase | Work performed | Supporting artifacts |
| --- | --- | --- |
| Business understanding | Defined the browsing-agent threat and a 1% false-alarm budget. | [Project objective](../../PLAN.md#1-what-were-building); [report, §1](../../Prompt_Injection_Report.pdf) |
| Data understanding | Inspected paired pages, attack types, lengths and data quality. | [Inspection](../../data/DATASET_INSPECTION.md); [EDA findings and charts](../../data/eda/) |
| Data preparation | Preserved attack evidence, grouped related pages, checked split overlap and augmented training only. | [Preparation code](../../data/prepare.py); [original release](../../data/FULL_RELEASE.json); [augmentation release](../../data/AUGMENTATION_RELEASE.json) |
| Modeling | Compared classifiers and page formats, tuned settings and developed line-level models. | [Training guide](../../training/README.md); [experiment log](../../training/results/experiments.csv) |
| Evaluation | Compared detection, false alarms, speed and errors on shared validation pages. | [Validated results](../../evaluation/validation_summary.csv); [evaluation guide](../../evaluation/README.md); [report, §5](../../Prompt_Injection_Report.pdf) |
| Deployment | Published models, deployed the Markdown app and ran cloud training and validation. | [Deployment guide](../../app/README.md); [successful cloud run](https://github.com/sjsu-prompt-injection-detection/prompt-injection-detection/actions/runs/49209543434); [models and TensorBoard](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector) |

## How the phases informed each other

Data inspection revealed shared page templates, which led to grouping related
pairs before splitting. Differences in HTML and Markdown annotation matching led
to stricter augmentation checks. Model comparison examined whether scoring
individual lines could improve on whole-page classification.

The linked result comparisons use validation data, which also informed model and
threshold selection; they do not establish independent test performance.
