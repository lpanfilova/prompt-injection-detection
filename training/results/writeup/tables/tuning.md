# Tuning

Generator git SHA `5a786cdd051cd0ab1cae704eddd78019f7656455`

Observed trial ranges. CV pair cap 0 = all available training pairs. Untuned CV requires a logged score or a matching full-size trial with the untuned settings. Producer logs and git SHAs in the CSV.

## DEV — BrowseSafe++ file 0 development split · `dev0`

| Config | CV pair cap | Folds | Untuned run id | Untuned trial id | Untuned CV PR-AUC | Best trial id | Tuned run id | Tuned CV PR-AUC | Untuned val recall | Tuned val recall | Δ recall | Untuned val PR-AUC | Tuned val PR-AUC | Best parameters | Tried ranges | N trials | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logreg-char-html-none | 0 | 5 | dev0-logreg-char-html-none | — | — | dev0-tune-logreg-char-html-none-mf50k-md5-C100 | dev0-tuned-logreg-char-html-none | 0.961113 | 0.385787 | 0.621827 | 0.236041 | 0.921834 | 0.949798 | C=100.0, max_features=50000, min_df=5 | C=[0.1, 1.0, 10.0, 100.0], max_features=[50000, 200000], min_df=[2, 5] | 16 | — |
| nb-word-markdown-none | 0 | 5 | dev0-nb-word-markdown-none | dev0-tune-nb-word-markdown-none-mf200k-md2-alpha0.1 | 0.888781 | dev0-tune-nb-word-markdown-none-mf200k-md2-alpha0.01 | dev0-tuned-nb-word-markdown-none | 0.900494 | 0.423858 | 0.431472 | 0.007614 | 0.879351 | 0.893669 | alpha=0.01, max_features=200000, min_df=2 | alpha=[0.01, 0.1, 0.5, 1.0], max_features=[50000, 200000], min_df=[2, 5] | 16 | — |
| svm-char-html-none | 0 | 5 | dev0-svm-char-html-none | — | — | dev0-tune-svm-char-html-none-mf50k-md5-C10 | — | 0.960961 | 0.360406 | — | — | 0.901851 | — | C=10.0, max_features=50000, min_df=5 | C=[0.01, 0.1, 1.0, 10.0], max_features=[50000, 200000], min_df=[2, 5] | 16 | CV only; no validation refit logged |

## Real splits

No tuning trials or validation refits logged
