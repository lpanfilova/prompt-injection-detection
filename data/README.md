# Data preparation

Issue #9 produces a development sample and an invented offline fixture. Full
corpus preparation and token-length statistics are tracked in issue #10.

## Offline development

The committed `fixtures/tiny.parquet` contains 20 synthetic pairs (40 pages),
written for this project without copying upstream rows. It includes HTML-comment,
hidden-div, white-on-white and Markdown-tail injection examples. Each twin keeps
the same benign content. Fixture metadata records its generation commit and
marks it as synthetic. Regenerate it with `python -m data.make_fixture`.

Run the tests and prepare fixture splits without a Hugging Face login:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt python -m pytest data -q
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --fixture data/fixtures/tiny.parquet \
  --max-pairs 20 --val-pairs 2 --test-pairs 2 --out /tmp/pid-fixture-splits
```

## Real development sample

Published release: [private sample files](https://huggingface.co/datasets/sjsu-prompt-injection-detection/pid-data/tree/ae2a7f85b7d3e15fdb90a2d27ecaf2860c3569e6/splits/sample).
`SAMPLE_RELEASE.json` records the immutable Hub revision, code commit, counts and
hashes verified by downloading the published files. This release has 800/100/100
train/validation/test pairs, with balanced labels in each split.

Authenticate with `hf auth login` using an account approved for BrowseSafe++.
The token needs gated-data read access and write permission on the destination
organization for uploads. The existing destination must be private.

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --max-pairs 1000 --val-pairs 100 --test-pairs 100
```

This writes `data/processed/sample/{train,val,test}.parquet` and `manifest.json`.
`data/.gitignore` excludes all local processed data. Never commit real source or
prepared rows. Only `--push` uploads artifacts, to
`sjsu-prompt-injection-detection/pid-data` under `splits/sample/`:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --max-pairs 1000 --val-pairs 100 --test-pairs 100 --push
```

The publisher refuses public destinations or an already populated sample path.
The upload is one atomic Hub commit, with attribution, upstream notices and
checksums. It does not change membership, secrets, or the public model repo.

## Selection and leakage checks

- Source is pinned to the same revision as issue #8. Read only projected columns
  from sorted labeled training shards until the sample budget can be met; never
  read screenshots or official upstream test data.
- The 1,000-pair sample comes from the first sufficient shard(s), then selects
  whole groups with seed 42. It is **not** a uniform full-corpus sample or final
  evaluation dataset. Exact attack-type stratification is deferred to #10;
  sample manifests report the actual distributions.
- Map source names to the required seven columns, keeping `injection_strategy`,
  `page_type` and `language_page` for analysis. Optional injection spans are not
  needed for this task. Export no grouping titles or task descriptions.
- Drop empty pages and their twins. An exact page duplicate requires matching
  label and both text views; remove its entire pair. Sharing only one view can
  represent a meaningful hidden attack, so retain those pairs and group them.
- Transitively merge pairs sharing a nonempty exact title or task, or identical
  HTML/Markdown. Never cut a group to meet a budget; fail if exact budgets cannot
  be achieved. Default sample sizes are 800/100/100 pairs.
- Assert complete pairs and disjoint IDs, metadata grouping keys and exact text
  across splits before writing. Parquet outputs have explicit types and source,
  seed and Git commit metadata. The manifest records file hashes, pair/label
  counts, injected attack-type counts and cleaning counts.

Only `html` or `markdown` is a model input. Other fields are identity, targets or
analysis metadata. Preserve all source text, including comments, hidden elements
and attributes; do not strip HTML or cut long pages.

Treat sample results as integration checks. Discard sample-trained models before
final-split experiments: the sample and future full splits can contain overlapping
pages, and their train/validation/test assignments need not match. The final
1,000-pair validation and 1,000-pair test budgets apply to issue #10, not this sample.

See `DATASET_INSPECTION.md` for the source mapping and the distinction between
CC BY 4.0 training data and restricted official test inputs. The publisher includes
attribution, a description of modifications and the upstream license with the
training-derived sample. Private hosting does not introduce a new data license.
