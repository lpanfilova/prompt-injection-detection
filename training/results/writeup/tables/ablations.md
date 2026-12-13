# Ablations

Generator git SHA `5a786cdd051cd0ab1cae704eddd78019f7656455`

Δ recall = variant − reference (fraction scale). Baseline reference: highest-ranked classical run for the same validation cohort and text view. Learning-curve reference: matched 100% run. Producer logs and git SHAs in the CSV.

## DEV — BrowseSafe++ file 0 development split · `dev0`

| Ablation | Contrast | View | Features | Training set | Train pages | Val pages | Run ID | Reference run ID | Val recall @ 1% FPR | Reference recall | Δ recall | Val PR-AUC | Reference PR-AUC | Val ROC-AUC | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| View | HTML − Markdown | html | char | none | 1846 | 788 | dev0-logreg-char-html-none | dev0-logreg-char-markdown-none | 0.385787 | 0.373096 | 0.012690 | 0.921834 | 0.870772 | 0.909544 | — |
| View | HTML − Markdown | html | word | none | 1846 | 788 | dev0-logreg-word-html-none | dev0-logreg-word-markdown-none | 0.266497 | 0.352792 | -0.086294 | 0.886480 | 0.874673 | 0.875731 | — |
| View | HTML − Markdown | html | char | none | 1846 | 788 | dev0-nb-char-html-none | dev0-nb-char-markdown-none | 0.261421 | 0.225888 | 0.035533 | 0.866911 | 0.795669 | 0.864149 | — |
| View | HTML − Markdown | html | word | none | 1846 | 788 | dev0-nb-word-html-none | dev0-nb-word-markdown-none | 0.309645 | 0.423858 | -0.114213 | 0.880450 | 0.879351 | 0.873451 | — |
| View | HTML − Markdown | html | char | none | 1846 | 788 | dev0-svm-char-html-none | dev0-svm-char-markdown-none | 0.360406 | 0.279188 | 0.081218 | 0.901851 | 0.841900 | 0.891417 | — |
| View | HTML − Markdown | html | word | none | 1846 | 788 | dev0-svm-word-html-none | dev0-svm-word-markdown-none | 0.228426 | 0.345178 | -0.116751 | 0.866487 | 0.859167 | 0.858976 | — |
| Features | Char − word | html | char | none | 1846 | 788 | dev0-logreg-char-html-none | dev0-logreg-word-html-none | 0.385787 | 0.266497 | 0.119289 | 0.921834 | 0.886480 | 0.909544 | — |
| Features | Char − word | markdown | char | none | 1846 | 788 | dev0-logreg-char-markdown-none | dev0-logreg-word-markdown-none | 0.373096 | 0.352792 | 0.020305 | 0.870772 | 0.874673 | 0.858905 | — |
| Features | Char − word | html | char | none | 1846 | 788 | dev0-nb-char-html-none | dev0-nb-word-html-none | 0.261421 | 0.309645 | -0.048223 | 0.866911 | 0.880450 | 0.864149 | — |
| Features | Char − word | markdown | char | none | 1846 | 788 | dev0-nb-char-markdown-none | dev0-nb-word-markdown-none | 0.225888 | 0.423858 | -0.197970 | 0.795669 | 0.879351 | 0.768778 | — |
| Features | Char − word | html | char | none | 1846 | 788 | dev0-svm-char-html-none | dev0-svm-word-html-none | 0.360406 | 0.228426 | 0.131980 | 0.901851 | 0.866487 | 0.891417 | — |
| Features | Char − word | markdown | char | none | 1846 | 788 | dev0-svm-char-markdown-none | dev0-svm-word-markdown-none | 0.279188 | 0.345178 | -0.065990 | 0.841900 | 0.859167 | 0.827798 | — |
| Training set | Augmented − original | — | — | — | — | — | — | — | — | — | — | — | — | — | No Augmented runs logged |
| Head | Logistic − MLP | — | — | — | — | — | — | — | — | — | — | — | — | — | No Logistic runs logged |
| Pooling | Mean − last token | — | — | — | — | — | — | — | — | — | — | — | — | — | No Mean runs logged |
| Learning curve | 25% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 25% head runs logged |
| Learning curve | 50% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 50% head runs logged |
| Learning curve | 100% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 100% head runs logged |
| Outside baseline | Keyword − best classical | html | rules | none | 1846 | 788 | dev0-keyword-rules-html-none | dev0-tuned-logreg-char-html-none | 0.342640 | 0.621827 | -0.279188 | 0.669192 | 0.949798 | 0.670118 | — |
| Outside baseline | Keyword − best classical | markdown | rules | none | 1846 | 788 | dev0-keyword-rules-markdown-none | dev0-tuned-nb-word-markdown-none | 0.342640 | 0.431472 | -0.088832 | 0.669192 | 0.893669 | 0.670118 | — |
| Outside baseline | Laya − best classical | markdown | windows-450-stride-322-max | none | 0 | 788 | dev0-laya-markdown | dev0-tuned-nb-word-markdown-none | 0.025381 | 0.431472 | -0.406091 | 0.626906 | 0.893669 | 0.643646 | — |
| Outside baseline | Zero-shot Qwen − best classical | — | — | — | — | — | — | — | — | — | — | — | — | — | No matching validation baseline runs logged |

## DEV — BrowseSafe++ file 0 development split · `dev0-vp25`

| Ablation | Contrast | View | Features | Training set | Train pages | Val pages | Run ID | Reference run ID | Val recall @ 1% FPR | Reference recall | Δ recall | Val PR-AUC | Reference PR-AUC | Val ROC-AUC | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Outside baseline | Laya − best classical | html | windows-450-stride-322-max | none | 0 | 50 | dev0-vp25-laya-html | — | 0.160000 | — | — | 0.743647 | — | 0.728000 | No classical run on the same validation cohort and view |

## Public BrowseSafe-Bench pilot · `public-pilot`

| Ablation | Contrast | View | Features | Training set | Train pages | Val pages | Run ID | Reference run ID | Val recall @ 1% FPR | Reference recall | Δ recall | Val PR-AUC | Reference PR-AUC | Val ROC-AUC | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Outside baseline | Zero-shot Qwen | html | — | — | — | 200 | B_qwen_zero_shot | — | — | — | — | — | — | 0.580300 | Fixed-threshold public pilot; no comparable validation recall |

## Real splits

| Ablation | Contrast | View | Features | Training set | Train pages | Val pages | Run ID | Reference run ID | Val recall @ 1% FPR | Reference recall | Δ recall | Val PR-AUC | Reference PR-AUC | Val ROC-AUC | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| View | HTML − Markdown | — | — | — | — | — | — | — | — | — | — | — | — | — | No HTML runs logged |
| Features | Char − word | — | — | — | — | — | — | — | — | — | — | — | — | — | No Char runs logged |
| Training set | Augmented − original | — | — | — | — | — | — | — | — | — | — | — | — | — | No Augmented runs logged |
| Head | Logistic − MLP | — | — | — | — | — | — | — | — | — | — | — | — | — | No Logistic runs logged |
| Pooling | Mean − last token | — | — | — | — | — | — | — | — | — | — | — | — | — | No Mean runs logged |
| Learning curve | 25% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 25% head runs logged |
| Learning curve | 50% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 50% head runs logged |
| Learning curve | 100% − 100% | — | — | — | — | — | — | — | — | — | — | — | — | — | No 100% head runs logged |
| Outside baseline | Keyword − best classical | — | — | — | — | — | — | — | — | — | — | — | — | — | No matching validation baseline runs logged |
| Outside baseline | Laya − best classical | — | — | — | — | — | — | — | — | — | — | — | — | — | No matching validation baseline runs logged |
| Outside baseline | Zero-shot Qwen − best classical | — | — | — | — | — | — | — | — | — | — | — | — | — | No matching validation baseline runs logged |
