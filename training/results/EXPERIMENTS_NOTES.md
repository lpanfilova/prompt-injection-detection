# Notes on `experiments.csv`

**The rows whose run ids start with `dev0-` are a development run, not the final comparison.**

- **Data:** BrowseSafe++ file 0 only (`members-train-0000.parquet`, 1,317 pairs). `training/dev_data.py` split it by group with seed 42. Pairs sharing a `title` or `benign_task` stay together.
  - Train: 923 pairs (1,846 pages).
  - Validation: 394 pairs (788 pages).
- **What ran:** the 12 configurations on the original training set, plus the keyword baseline on each view. The 12 augmented configurations were skipped because `train_augmented` didn't exist yet.
- **Command:** `python -m training.train --config training/configs/classical.yaml --data dev`, at git commit `69924f4` on an Apple M-series laptop with `n_jobs=4`.
- **How to read the numbers:** validation has only 394 benign pages, so a 1% false-positive rate allows at most 3 of them. Recall at 1% FPR moves in coarse steps and is noisy. Use these numbers to check that the pipeline works and to estimate cost. They aren't the results we report.

The final rows will come from Person 1's splits, with run ids starting `v1-` (or `sample-`). Delete the `dev0-` rows once those exist.
