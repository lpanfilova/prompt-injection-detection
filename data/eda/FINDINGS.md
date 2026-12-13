# Data findings

- The prepared corpus contains 59,000 pages, with exactly balanced benign/injected labels in each split.
- There are 24 attack types overall; 24 occur in every split. Rare classes still have small holdout counts.
- The domain field represents 6 broad categories, not websites; 6 appear in every split.
- Median full-page Qwen lengths are 3,770 tokens for Markdown and 14,170 for HTML; their 95th percentiles are 12,884.05 and 43,739.05 tokens. No pages were truncated.
- Exact annotation fragments match 3,130/29,500 injected markdown pages; unmatched/missing annotations are excluded from the position histogram, not assigned a position.
- Exact annotation fragments match 29,500/29,500 injected html pages; unmatched/missing annotations are excluded from the position histogram, not assigned a position.
- Injection position is the first exact annotated-fragment occurrence, not a verified unique span; repeated fragments can make it ambiguous.
- Training-only chi-squared analysis uses 55,000 Markdown pages and min_df=50. The largest injected association score is 2,905.30, versus 1.01 for benign terms. Plot panels use separate scales; these are descriptive associations, not model performance or causal evidence.
- Recomputed entry-ID, pair-ID, title, task, exact-text and transitive-group overlaps are zero for all split pairs. Domain-category overlap is intentional.
- Augmentation counts (chart 7) follow issue #12; this run analyzes original prepared pages only.

Code: `c03d6d170b717f0a40f8897f628f0f57b26a57f4`. Source: `7674843074bf3b36c0a0209dfd06e03cf47743dd`. Charts are 150 dpi; summary.json records aggregate counts and methods. No page rows are included.
