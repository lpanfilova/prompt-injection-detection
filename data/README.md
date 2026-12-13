# Data preparation

## Download the full prepared data

The [private dataset repo](https://huggingface.co/datasets/sjsu-prompt-injection-detection/pid-data)
contains 27,500 training, 1,000 validation and 1,000 test pairs under `splits/v1/`.
Accept your project organization invitation, then run from the project root:

```sh
hf auth login
hf download sjsu-prompt-injection-detection/pid-data --repo-type dataset \
  --revision 78554c701e757731619ff89640aa55d3258cfb81 \
  --include "splits/v1/*" --local-dir data/processed
```

Files are saved in `data/processed/splits/v1/`, which Git ignores.
[FULL_RELEASE.json](FULL_RELEASE.json) records the pinned release, counts and hashes.
The earlier `splits/sample/` release is for integration only; train fresh models
on the full splits. Their assignments can differ from the sample's.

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

The augmentation integration check also runs directly on the invented fixture:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.augment --in data/fixtures/tiny.parquet \
  --out /tmp/pid-fixture-augmentation/train_augmented.parquet
```

This treats all 40 fixture pages as training input and adds 10 injected variants
with 10 benign companions by default. Annotations come from the known invented
pages; nothing is fetched from Hugging Face. Temporary empty synthetic holdouts
exercise the same integrity checks. The fixture directory is unchanged, and the
output, receipts and chart go beside the requested output. `--push` is rejected
for synthetic input. Use a fresh output directory when repeating the command.

## Reuse published data in the validation pipeline

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.fetch_release --out /tmp/pid-released-data
```

This requires read access to the private project dataset. It fetches the exact
revision in `AUGMENTATION_RELEASE.json`, verifies the manifest and file checksums,
and saves training, validation and augmented training files. It never downloads
test data or publishes anything. Matching local files are reused; conflicting
files are refused. Normal `infra/run_validation.sh` runs use this command.
The explicit `PREPARE=true` path remains a prepare-and-publish operation for a new
release; existing releases remain protected against overwrite.

## Prepare the full dataset

This requires approved BrowseSafe++ access and a token with gated-data read permission:

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.prepare --max-pairs 0 --out data/processed
```

Outputs go to `data/processed/`, including `manifest.json` and `length_stats.json`.
Verified text-column caches and Qwen token counts are reused on subsequent runs.
No screenshots or model weights are loaded. Never commit real dataset rows.
For a development sample, use `--max-pairs 1000` (outputs: `data/processed/sample/`).
`--push` publishes to a private repo only if the destination release path is empty;
it cannot overwrite the existing sample or full release. See
[DATASET_INSPECTION.md](DATASET_INSPECTION.md) for field mappings and license details,
or `python -m data.prepare --help` for options.

## Explore the data

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.eda --in data/processed --out data/eda
```

This writes six PNG charts and `FINDINGS.md`, reusing length/source caches and
fetching missing fragment annotations. N-gram discovery uses training pages only.

## Build an augmentation comparison candidate

```sh
uv run --python 3.12 --with-requirements data/requirements.txt \
  python -m data.augment --in data/processed/train.parquet \
  --out data/processed/train_augmented.parquet --added-pairs 5000
```

The output contains **every original training row**, plus up to 5,000 injected
variants and 5,000 copied benign companions. Half the requested injected variants
use relocation and half use zero-width text obfuscation. Without `--added-pairs`,
the default requests 50% more injected pages. Unsafe cases are skipped and any
shortfall is recorded, rather than filled with uncertain examples.

Eligibility requires removing one annotated inserted block to reproduce the
entire benign twin exactly in **both** HTML and Markdown. All HTML annotations
must occur inside that block, and their decoded text must match its Markdown
counterpart. HTML is never rendered back into Markdown. Relocation uses balanced
HTML fragments at body boundaries and Markdown document boundaries; obfuscation
preserves tags, attributes, URLs and code. Originals and held-out files are checked
against their release hashes before and after generation.

Added rows have derived pair IDs, technique tags and `source_entry_id`; original
rows use `augmentation="none"` and their own source ID. `injection_span` is a JSON
list of upstream HTML fragments, updated for obfuscation. These are annotation
hints, **not Markdown offsets** or ready-made Qwen window labels. In cross-validation,
keep source pairs, their variants and any shared template groups in the same fold.
Copied benign companions balance labels; they add no new benign information.

The command writes a separate `.manifest.json` and `.report.json` beside its output,
and chart `eda/07_augmentation.png`. It refuses to overwrite an existing output.
Missing prepared files are fetched from the pinned full release; annotation reads
project only IDs and fragments. `--push` adds the candidate under `splits/v1/` and
atomically extends the Hub manifest, preserving original split bytes. It requires
a private destination, matching base manifest and split hashes, and an unused
augmentation destination. Nothing is uploaded without `--push`.

Treat this as an experiment: compare original and augmented training with identical
model settings, seed and validation split. Choose each threshold by the same
validation rule and compare recall at 1% FPR, PR-AUC and fit time. Keep test reserved
for final evaluation. Generating variants does not establish a performance gain.

The published candidate has 64,986 pages (32,493 per class).
[AUGMENTATION_RELEASE.json](AUGMENTATION_RELEASE.json) records its pinned revision,
checksums and checks. Download the additional training file with:

```sh
hf download sjsu-prompt-injection-detection/pid-data --repo-type dataset \
  --revision bea5723eacc2443e8cb5ba90447e8947d1a91449 \
  --include "splits/v1/train_augmented.parquet" --local-dir data/processed
```
