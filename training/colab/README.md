# Qwen features on Google Colab

Open [qwen_features.ipynb](qwen_features.ipynb) in Colab and select **Runtime → Change runtime type → T4 GPU**. Run the cells in order. Confirm the team has cleared the BrowseSafe++ license for Colab and private Drive storage. Set `HF_TOKEN` in Colab Secrets to a read token for the private `sjsu-prompt-injection-detection/pid-data` dataset and grant notebook access.

The 100-page benchmark estimates a train-pair count for a six-hour budget. Use that estimate to adjust the default of 3,000 in the run cell. The T4 runs fp16 with reference linear attention. The notebook keeps Colab's CUDA torch and pins transformers to the repository version.

**After a disconnect, rerun setup and the same extraction command with the same Drive path and settings.** Skip the benchmark on resume. Keep the Git and dataset revisions printed by setup so you can pin them if the branches advance. Finished shards live in `MyDrive/pid-qwen-features/v1/clip4096-markdown/`. Source splits stay on the temporary Colab VM. Hub uploads have not been approved.

## Copy to the laptop

When extraction stops, download the `clip4096-markdown` folder from Drive as a ZIP. Move the existing laptop run with 576 val pages to a separate backup. Unzip the Colab folder into `training/artifacts/qwen_features/v1/clip4096-markdown/` so `qwen.json` and `shards/` are directly inside it. Keep the ZIP and run private and out of git. If Colab completed validation, use the Colab run as a whole to keep all vectors from the same runtime.

### Merge a partial Colab run

Work on a copy of the Colab folder named `clip4096-markdown-merged`. Keep the original Colab folder and the laptop backup for provenance. Run this from the repo root in the training environment, updating the two paths to match your folders. It requires resumable shards in both folders, verifies the encoder settings and validation file hash, and adds only laptop val IDs missing from Colab. It keeps Colab's vectors for overlaps. A merged run can contain small numerical differences across devices.

```sh
python - training/artifacts/qwen_features/v1/clip4096-markdown-laptop \
    training/artifacts/qwen_features/v1/clip4096-markdown-merged <<'PY'
"""Fill a staged Colab run with missing validation features from compatible laptop shards."""
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from training.qwen_embed import COMPATIBLE_KEYS, next_shard_path
from training.qwen_features import consolidate, read_index, shard_paths, write_parquet_atomic

laptop, merged = (Path(arg).resolve() for arg in sys.argv[1:])
if laptop == merged or not shard_paths(laptop, "val") or not shard_paths(merged):
    raise SystemExit("Use two separate run folders with finished shards.")

local_config, colab_config = (json.loads((run / "qwen.json").read_text()) for run in (laptop, merged))
for key in (*COMPATIBLE_KEYS, "hidden_size", "transformers_version"):
    if local_config[key] != colab_config[key]:
        raise SystemExit(f"Incompatible encoder setting: {key}")
if local_config["data"]["file_sha256"]["val"] != colab_config["data"]["file_sha256"]["val"]:
    raise SystemExit("The validation files differ.")

local_val = read_index(laptop).query("split == 'val'").set_index("entry_id")
colab_index = read_index(merged).set_index("entry_id")
overlap = local_val.index.intersection(colab_index.index)
metadata = ["split", "pair_id", "label", "text_sha"]
if not local_val.loc[overlap, metadata].equals(colab_index.loc[overlap, metadata]):
    raise SystemExit("Overlapping entry IDs have different page metadata.")

missing = local_val.loc[~local_val.index.isin(colab_index.index)]
for shard, rows in missing.groupby("shard"):
    table = pq.read_table(laptop / shard)
    ids = pa.array(rows.index.tolist(), type=table["entry_id"].type)
    selected = table.filter(pc.is_in(table["entry_id"], value_set=ids))
    write_parquet_atomic(selected, next_shard_path(merged, "val"))

consolidate(merged)
print(f"Added {len(missing)} validation pages. Pages by split:")
print(read_index(merged)["split"].value_counts().to_string())
PY
```

The script appends new numbered `shards/val/shard-*.parquet` files and rebuilds `index.parquet`, `last/`, and `mean/`. The loader indexes rows by `entry_id`. The original Colab `qwen.json` and `timing.json` describe its settings and session. Move the checked staging folder to the standard laptop path when ready. Use `python -m training.qwen_features --dir training/artifacts/qwen_features/v1/clip4096-markdown/ --probe` after train features are available.

## Developer check

From the repository root in the training environment, install the optional schema validator and run the notebook tests on CPU.

```sh
uv pip install nbformat==5.10.4
python -m pytest training/tests/test_colab_notebook.py
```
