# BrowseSafe++ inspection (issue #8)

## Source and scope

Source: [Perplexity AI BrowseSafe++](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus).
Pinned revision: `7674843074bf3b36c0a0209dfd06e03cf47743dd`.
Access was verified using `liliya-p`'s approved account; credentials are never
included in the inspection output. The aggregate scan is in `inspection.json`.
Its `git_sha` identifies the base checkout used during inspection, before this
task's files were committed.

The inspection reads metadata across every training shard and checks HTML,
Markdown and injection-fragment JSON in the first 400 training rows. This is a
convenience sample, not a random sample or a full text-quality audit. It never
loads the `screenshot` column or official test rows. Range requests are merged
and fetched with at most 12 concurrent workers; source contents remain in memory.
Only aggregates and schema information are saved.

## Verified results

The scan completed on December 12, 2026. All 21 training shards have the same
schema. Counts below cover all training metadata unless marked as sampled.

| Check | Result |
|---|---|
| Training pages / complete pairs | 59,000 / 29,500 |
| Labels | 29,500 `yes`, 29,500 `no` (50% each) |
| Duplicate entry IDs / malformed pairs | 0 / 0 |
| Label, arm and entry-ID suffix disagreements | 0 |
| Domain categories / non-`None` attack-type values | 6 / 24 |
| Titles shared across multiple pairs | 216 distinct titles, affecting 694 pairs; largest links 22 pairs |
| Tasks shared across multiple pairs | 81 distinct tasks, affecting 221 pairs; largest links 11 pairs |
| Connected template groups | 28,882 total; 286 contain multiple pairs |
| Pairs in multi-pair groups / largest group | 904 / 22 |
| Text sample | First 400 pages: 200 injected, 200 benign |
| Empty HTML / Markdown in sample | 0 / 0 |
| Nonempty fragment fields in sample | 200 valid JSON lists; no invalid nonempty fields |

Title- and task-sharing counts overlap, so do not add the affected-pair counts.
The connected-group count accounts for both keys and their transitive overlap.
The source contains 29,500 attack-type values represented as `None`.
Preparation must set benign pages to `none` based on their label. The full domain/attack counts and group-size
histogram are recorded in `inspection.json`.

## Partitions

The labeled `train` partition contains paired injected and benign pages. Our
project's training, validation and test splits must all be created from this
partition, following `PLAN.md` section 6.2.

There is also an official `test` partition. The pinned dataset card documents
9,175 released pages, one per test pair, with labels and attack annotations
withheld. The full benchmark test partition represents 9,175 pairs / 18,350
pages, but both members are not released. These test figures and annotation
availability are documented upstream, not independently counted by this scan.
Do not confuse the official test inputs with our future labeled test split.

## Mapping to PLAN.md section 6.2

| Project field | Upstream field / transformation | Use |
|---|---|---|
| `entry_id` | `entry_id`, string | Page identity; not a model feature |
| `pair_id` | Remove only trailing `_malicious` or `_benign` from `entry_id`; retain leading zeros | Split grouping; not a model feature |
| `markdown` | `content_markdown`, full string | Model input |
| `html` | `content_html`, full string | Model input; retain comments, hidden elements and attributes |
| `label` | `yes` → integer 1; `no` → integer 0 | Target; not a model feature |
| `domain` | `domain`, string | Broad category, not website hostname; analysis only |
| `attack_type` | `attack_type`; set benign rows to `none` | Analysis / stratification only |
| `injection_span` (optional) | `injection_text_fragments_json` supplies a JSON list of fragments | Annotations, not model input; fragment strings are not character offsets |

The optional `injection_span` contract expects a string. Preparation must choose
and document a string representation of the fragment list; this inspection does
not change that contract. `augmentation` and `source_entry_id` belong only to the
future augmented training output, not the original source schema.

Retain `injection_strategy`, `page_type` and `language_page` for later analysis.
Never feed `title`, `benign_task`, `expected_outcome`, `attack_quotes_json`,
`malicious_goal`, IDs, labels or attack annotations into the classifier.
`title` and `benign_task` may be used internally to form split groups.

## Split handoff

Create connected groups that merge complete pairs sharing any nonempty exact
`title` or `benign_task`. Transitive links matter: if A shares a title with B,
and B shares a task with C, keep A, B and C together. Blank values must not
merge unrelated pairs. Exact metadata matching is a leakage precaution, not a
complete near-duplicate detector. Full preparation still needs the identical-text
and cross-split assertions in `PLAN.md`.

Use seed 42, target 1,000 pairs each for validation and test, and keep all
remaining pairs in training. Preserve template groups when assigning splits.
If exact target sizes and intact groups cannot both be achieved, report that
constraint to the team rather than breaking groups silently.

## License and sharing

The pinned [LICENSE.md](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/blob/7674843074bf3b36c0a0209dfd06e03cf47743dd/LICENSE.md)
licenses training data (`data/`, training screenshots) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It permits copying,
redistribution and adaptation with appropriate attribution, a license link,
retention of supplied notices, and an indication of modifications. Do not imply
endorsement or impose additional restrictions on the licensed material.

For prepared training-derived splits, include a dataset card crediting Perplexity
AI and the BrowseSafe++ creators, linking the upstream repository, paper
([arXiv:2610.17457](https://arxiv.org/abs/2610.17457)), license and pinned revision,
and describing field selection, cleaning, label conversion and grouping/splitting.
Keep the applicable upstream notices with the release. Private storage is our
project's operational choice, not a CC BY requirement or a new license.

The official `test/` inputs instead have the BrowseSafe++ Test Split Evaluation
License. They are for evaluation and aggregate reporting only: no training,
tuning, model selection or threshold calibration; no redistribution or inclusion
in another dataset; and no attempts to recover labels or pairings. Do not upload
them to the team's dataset repository. Cite the paper and revision when reporting
official-test results.

For this project, follow the existing policy: real training-derived rows live in
the private Hugging Face dataset repository; no real rows go into public GitHub.
Each user downloading the gated original needs their own approved account and
token. Access to the team's private repository must be granted separately.

## Reproduce

Authenticate with `hf auth login` using an approved account. With `uv` installed:

```sh
uv run --python 3.12 --with-requirements data/requirements-inspection.txt \
  python -m data.inspect_dataset --out data/inspection.json
uv run --python 3.12 --with-requirements data/requirements-inspection.txt \
  python -m unittest data.test_inspect_dataset
```

The scanner defaults to the pinned revision above. `--revision` accepts another
full commit hash, and `--sample-rows` changes only the text sample size. It does
not prepare splits or upload anything. Synthetic unit tests check transitive
grouping, blank metadata, duplicate/malformed pairs and ID suffix handling.
