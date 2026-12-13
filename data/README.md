# Data preparation

## Download the shared sample

The [private dataset repo](https://huggingface.co/datasets/sjsu-prompt-injection-detection/pid-data) contains 800 training, 100 validation and 100 test pairs under `splits/sample/`.
Accept your project organization invitation, then run from the project root:

```sh
hf auth login
hf download sjsu-prompt-injection-detection/pid-data --repo-type dataset \
  --revision ae2a7f85b7d3e15fdb90a2d27ecaf2860c3569e6 \
  --include "splits/sample/*" --local-dir data/processed
```

Files are saved in `data/processed/splits/sample/`, which Git ignores.
Use this sample to test your code. Final experiments must use the full splits
and newly trained models; sample and final split assignments can differ.
[SAMPLE_RELEASE.json](SAMPLE_RELEASE.json) records this release's counts and hashes.

## Test with synthetic data

`fixtures/tiny.parquet` contains 20 invented pairs (40 pages), including injections
in HTML comments, hidden elements, white-on-white text and Markdown endings.
No Hugging Face login is needed for these commands; use Python 3.12 through `uv`:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt python -m pytest data -q
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --fixture data/fixtures/tiny.parquet \
  --max-pairs 20 --val-pairs 2 --test-pairs 2 --out /tmp/pid-fixture-splits
```

## Prepare a real sample

This requires approved BrowseSafe++ access and a token with gated-data read permission:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --max-pairs 1000 --val-pairs 100 --test-pairs 100
```

Outputs go to `data/processed/sample/`. Never commit real dataset rows.
`--push` is for initial publication to an empty `splits/sample/` path in a private
repo and requires write permission. Our sample is already published, so it cannot
be republished with that flag. See [DATASET_INSPECTION.md](DATASET_INSPECTION.md)
for field mappings and license details, or `python -m data.prepare --help` for options.
