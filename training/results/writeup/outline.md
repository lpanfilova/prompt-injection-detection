# Write-up outline

- Evidence available — generator git SHA `5a786cdd051cd0ab1cae704eddd78019f7656455`

## Related Work

- Evidence available — PLAN.md §17 references, BrowseSafe-Guard window scoring, TF-IDF baselines
- Evidence available — tables/ablations.md, keyword, Sentinel-Laya and public zero-shot pilot
- Evidence available — DEV `dev0-keyword-rules-html-none` vs `dev0-tuned-logreg-char-html-none`, Δ validation recall -0.279188
- Evidence available — DEV `dev0-keyword-rules-markdown-none` vs `dev0-tuned-nb-word-markdown-none`, Δ validation recall -0.088832
- Evidence available — DEV `dev0-laya-markdown` vs `dev0-tuned-nb-word-markdown-none`, Δ validation recall -0.406091
- Open questions — paper citations, training-domain comparability, one-pass classifier positioning

## Methods

- Evidence available — facts.md, input views, TF-IDF, grouped splits, Qwen token budget, head settings
- Evidence available — tables/tuning.md, GroupKFold, observed ranges, CV PR-AUC, matched refits
- Evidence available — DEV `dev0-tuned-logreg-char-html-none`, CV PR-AUC 0.961113, Δ validation recall 0.236041
- Evidence available — DEV `dev0-tuned-nb-word-markdown-none`, CV PR-AUC 0.900494, Δ validation recall 0.007614
- Open questions — final split sizes, actual head settings, selected model and threshold

## CRISP-DM Modeling

- Evidence available — tables/comparison.md, model × features × view × training set
- Evidence available — DEV `dev0-nb-word-markdown-none`, matrix winner, validation recall @ 1% FPR 0.423858
- Evidence available — tables/ablations.md, matched reference runs and learning-curve points
- Open questions — remaining ablations, deferred alternatives, evidence for decisions
- Open questions — missing or unmatched observations in DEV Head, DEV Learning curve, DEV Outside baseline, DEV Pooling, DEV Training set, REAL Features, REAL Head, REAL Learning curve, REAL Outside baseline, REAL Pooling, REAL Training set, REAL View

## App design decisions

- Evidence available — facts.md, parameters, validation thresholds, data sizes and metric sources
- Evidence available — tables/comparison.md, p50/p95 latency; tables/tuning.md, tuned hyperparameters
- Open questions — final app model, P2-08 selection log, end-to-end latency on deployment hardware
