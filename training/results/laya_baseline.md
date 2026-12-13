# Sentinel-Laya baseline (P2-10): numbers and verdict

Off-the-shelf `3p3r/sentinel-laya-multilingual` at revision `a7539113482f2631fd733d3f20a5b027ce1b617e` (`laya==0.6.0`, `torch==2.15.0`). There was no fine-tuning. Command: `python -m training.laya_baseline`. Details are in `training/README.md`.

**Data:** the TEMPORARY development split, `--data dev`. It is the BrowseSafe++ file 0 validation set that `train.py --data dev` uses: 394 pairs, 788 pages. So these numbers line up with the `dev0-` classical rows, but they aren't the final results. With 394 benign pages, a 1% FPR allows at most 3 false positives, so recall at 1% FPR moves in coarse steps.

**Setup:**
- Each window holds 450 page tokens, and the windows start every 322 tokens. One 512-token pass holds the window plus the roughly 60-token question, and consecutive windows overlap by 128 tokens.
- The page score is the highest window score.
- The threshold is the lowest score with a validation FPR of at most 1%.
- Device: Apple M-series GPU (MPS), fp16 autocast, 32 windows per batch.
- Timings are on a shared laptop: a Unity editor was using about 1 CPU core during the runs.

## Validation results

| Run | Pages | Recall @ 1% FPR | PR-AUC | ROC-AUC | Threshold | Pair ranking | p50 / p95 per page (MPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev0-laya-markdown` | 788 | **0.025** | 0.627 | 0.644 | 0.99805 | 0.673 | 0.71 s / 2.90 s |
| `dev0-vp25-laya-html` (25-pair subsample) | 50 | 0.160 | 0.744 | 0.728 | 0.97624 | 0.680 | 4.26 s / 12.49 s |
| Best classical Markdown: `dev0-nb-word-markdown-none` | 788 | **0.424** | 0.879 | 0.858 | 0.910 | n/a | 2.3 ms / 5.7 ms |
| Best classical PR-AUC: `dev0-logreg-char-html-none` | 788 | 0.386 | 0.922 | 0.910 | 0.578 | n/a | 32 ms / 91 ms |

- The HTML subsample has only 25 benign pages, so the threshold there allows zero false positives. Its recall is very noisy. HTML pages are about 6 times longer (63 windows per page at the median), which is why it was capped.
- **Why Laya fails here:**
  - It scores almost every page as an injection.
  - On Markdown, the median benign page scores 0.936 and the median injected page scores 0.962.
  - 98% of benign pages score above Laya's own 0.5 threshold, and 64% score above 0.9.
  - Web pages are full of imperative text ("click here", "sign in", "follow us"), which a model trained on short chat prompts reads as instructions.
- **Other ways of combining the cached window scores:**
  - Mean over windows: recall 0.028, PR-AUC 0.549.
  - First window only: recall 0.020, PR-AUC 0.547.
  - So the max over windows is not the cause. It is the best of the three.

## Windowing and speed

| | Markdown (788 pages) | HTML (50 pages) |
|---|---:|---:|
| Tokens per page, median / p95 (mmBERT tokenizer) | 2,891 / 13,655 | 20,136 / 58,134 |
| Windows per page, median / p95 / max | 9 / 42.6 / 75 | 63 / 180.6 / 200 |
| Total windows | 11,360 | 3,402 |
| Seconds per window (MPS, fp16, batched) | 0.072 | 0.075 |
| Windows per second (MPS) | 13.8 | 13.3 |
| Seconds per page, median / p95 (MPS) | 0.71 / 2.90 | 4.26 / 12.49 |
| Total scoring time | 820 s (13.7 min) | 256 s |

Model load (cached weights): 4–7 s. Peak RSS of the MPS run: 3.3 GB.

## Could Streamlit Community Cloud serve it? (CPU only)

These are 50 windows of 450 tokens, taken from real validation pages, using `--bench-cpu 50`. The results are in `laya/cpu_bench/`.

| CPU setting (this laptop: Apple M-series, 10 cores) | Seconds per window, batched | Seconds per window, one at a time | RSS after load | Peak RSS |
|---|---:|---:|---:|---:|
| fp32, 8 threads | 0.143 | 0.176 | 2.04 GB | 4.0 GB |
| fp32, 2 threads | 0.169 | 0.206 | 2.05 GB | 3.7 GB |
| bf16 weights, 2 threads | 4.93 | 4.45 | n/a | 3.7 GB |
| bf16 weights, 8 threads (3 windows, run alongside the HTML job) | 1.55 | 1.67 | 1.65 GB, or 1.15 GB after scoring | 2.6 GB |

- **This laptop is a best case.** Apple's matrix units make fp32 fast even on 2 threads. Its CPU has no fast bf16 path, which is why bf16 is 10–30 times slower here.
- **A shared Community Cloud CPU would be several times slower.** Taking the plan's 0.5–1 s per window:
  - A median Markdown page (9 windows) would take about 5–9 s.
  - A p95 page (43 windows) would take 20–40 s.
  - Capping input at 4K tokens (13 windows) would bound it at about 7–13 s.
  - A median HTML page (63 windows) would take 30–60 s.
- **Memory:**
  - In fp32, the process holds about 2.0 GB after loading and peaks at 3.7–4.0 GB while scoring a batch of 50. That is above Community Cloud's roughly 2.7 GB. Scoring one window at a time would lower the peak, but this wasn't measured.
  - With bf16 weights, it settles at 1.2–1.7 GB. But loading still peaks at about 2.6 GB, because `laya` loads fp32 weights before the cast.

## Verdict

- **Laya does not beat the best classical Markdown model at 1% FPR on the dev validation set.** Its recall is 0.025, against 0.424 for Naive Bayes on word TF-IDF.
- It is also behind on threshold-free metrics: PR-AUC 0.627 against 0.879, and ROC-AUC 0.644 against 0.858. On top of that, it is about 300 times slower per page on a GPU.
- **The app should not offer it as a second option for Markdown pages.** The plan's condition, "clearly beats the classical model", is not met. On a cloud CPU it would also cost several seconds per page and come close to the memory limit.
- Training our own head on Laya's frozen encoder (PLAN 7.3) remains Future Work. These scores give no sign that its off-the-shelf head transfers to web pages.
