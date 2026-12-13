# Comparison

Generator git SHA `5a786cdd051cd0ab1cae704eddd78019f7656455`

Untuned classical grid · highest recall @ 1% FPR first, then PR-AUC, p95 latency, run ID. `none` = original training data. Producer logs and git SHAs in the CSV.

## DEV — BrowseSafe++ file 0 development split · `dev0`

| Winner | Run ID | Model | Features | View | Training set | Val recall @ 1% FPR | Val PR-AUC | Val ROC-AUC | Val F1 | Val precision | Val FPR | Threshold | Fit (s) | p50 (ms) | p95 (ms) | Train pages | Val pages | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Winner | dev0-nb-word-markdown-none | nb | word | markdown | none | 0.423858 | 0.879351 | 0.858045 | 0.592199 | 0.982353 | 0.007614 | 0.910396 | 5.013 | 2.255 | 5.691 | 1846 | 788 | — |
| — | dev0-logreg-char-html-none | logreg | char | html | none | 0.385787 | 0.921834 | 0.909544 | 0.553734 | 0.980645 | 0.007614 | 0.578199 | 22.583 | 32.042 | 91.393 | 1846 | 788 | — |
| — | dev0-logreg-char-markdown-none | logreg | char | markdown | none | 0.373096 | 0.870772 | 0.858905 | 0.540441 | 0.980000 | 0.007614 | 0.582069 | 7.272 | 5.595 | 23.522 | 1846 | 788 | — |
| — | dev0-svm-char-html-none | svm | char | html | none | 0.360406 | 0.901851 | 0.891417 | 0.526902 | 0.979310 | 0.007614 | 0.898571 | 26.167 | 32.49 | 95.765 | 1846 | 788 | — |
| — | dev0-logreg-word-markdown-none | logreg | word | markdown | none | 0.352792 | 0.874673 | 0.861962 | 0.518657 | 0.978873 | 0.007614 | 0.670623 | 5.172 | 1.527 | 4.954 | 1846 | 788 | — |
| — | dev0-svm-word-markdown-none | svm | word | markdown | none | 0.345178 | 0.859167 | 0.844447 | 0.510319 | 0.978417 | 0.007614 | 0.970867 | 7.091 | 2.338 | 5.912 | 1846 | 788 | — |
| — | dev0-nb-word-html-none | nb | word | html | none | 0.309645 | 0.880450 | 0.873451 | 0.470135 | 0.976000 | 0.007614 | 0.805966 | 12.483 | 6.165 | 16.275 | 1846 | 788 | — |
| — | dev0-svm-char-markdown-none | svm | char | markdown | none | 0.279188 | 0.841900 | 0.827798 | 0.433925 | 0.973451 | 0.007614 | 0.888631 | 10.671 | 6.667 | 24.554 | 1846 | 788 | — |
| — | dev0-logreg-word-html-none | logreg | word | html | none | 0.266497 | 0.886480 | 0.875731 | 0.418327 | 0.972222 | 0.007614 | 0.599851 | 12.599 | 5.549 | 15.927 | 1846 | 788 | — |
| — | dev0-nb-char-html-none | nb | char | html | none | 0.261421 | 0.866911 | 0.864149 | 0.412000 | 0.971698 | 0.007614 | 0.942978 | 21.25 | 36.525 | 99.109 | 1846 | 788 | — |
| — | dev0-svm-word-html-none | svm | word | html | none | 0.228426 | 0.866487 | 0.858976 | 0.369610 | 0.967742 | 0.007614 | 0.961447 | 12.786 | 6.464 | 17.038 | 1846 | 788 | — |
| — | dev0-nb-char-markdown-none | nb | char | markdown | none | 0.225888 | 0.795669 | 0.768778 | 0.366255 | 0.967391 | 0.007614 | 0.987119 | 6.495 | 9.331 | 27.36 | 1846 | 788 | — |

## Real splits

No classical comparison runs logged
