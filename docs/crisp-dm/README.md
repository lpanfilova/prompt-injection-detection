# CRISP-DM overview

Working outline for the team’s project report. Replace each issue link with its phase write-up when the owner merges it.

```mermaid
flowchart LR
    B[Business understanding] --> U[Data understanding]
    U --> P[Data preparation]
    P --> M[Modeling]
    M --> E[Evaluation]
    E --> D[Deployment]
    E --> B
```

| Phase | Owner | Evidence for the overview |
| --- | --- | --- |
| [Business understanding](https://github.com/lpanfilova/prompt-injection-detection/issues/26) | P3 | Intended users, false-alarm budget and detection objective |
| [Data understanding](https://github.com/lpanfilova/prompt-injection-detection/issues/13) | P1 | Data source, paired examples, coverage and EDA findings |
| [Data preparation](https://github.com/lpanfilova/prompt-injection-detection/issues/13) | P1 | Split manifest, grouping checks and training-only augmentation |
| [Modeling](https://github.com/lpanfilova/prompt-injection-detection/issues/22) | P2 | Selected model, ablations and validation-fixed threshold |
| [Evaluation](https://github.com/lpanfilova/prompt-injection-detection/issues/31) | P3 | Held-out results, error analysis and decision on deployment |
| [Deployment](06-deployment.md) | P4 | Cloud run, public inference and measured response times |

**Author prompt.** In your own words, describe how the team followed CRISP-DM. Connect a specific evaluation finding to a modeling or deployment decision.
