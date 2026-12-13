"""Count complete-page characters and Qwen tokens without loading model weights."""

import json
import math
import os
from pathlib import Path

import pyarrow.parquet as pq

from data.full import TOKENIZER_REPO, TOKENIZER_REVISION, file_hash
from data.prepare import map_source


def make_tokenizer(revision):
    """Load pinned tokenizer JSON; disable padding, truncation and special parsing."""
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    from tokenizers import Tokenizer

    path = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=revision)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    # Same content-token policy as training/qwen_encoder.py: delimiters in a
    # page are text, not trusted control tokens. No extra EOS or chat template.
    tokenizer.encode_special_tokens = True
    return tokenizer, file_hash(path)


def summarize(values):
    """Return median, linearly interpolated p95 and maximum over all observations."""
    if not values:
        raise ValueError("Cannot summarize an empty population")
    ordered = sorted(values)

    def percentile(fraction):
        """Use the linear (n-1)*q convention, including even-sized medians."""
        position = (len(ordered) - 1) * fraction
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    return {"count": len(ordered), "median": percentile(0.5),
            "p95": percentile(0.95), "max": ordered[-1]}


def count_rows(rows, tokenizer, max_batch_chars=262144):
    """Tokenize small complete-page batches, never truncating an individual page."""
    result = {view: {"chars": [], "tokens": []} for view in ("markdown", "html")}
    for view in result:
        batch, size = [], 0

        def flush():
            """Count encodings and discard them immediately to bound memory."""
            if batch:
                encodings = tokenizer.encode_batch(batch, add_special_tokens=False)
                result[view]["chars"].extend(map(len, batch))
                result[view]["tokens"].extend(len(encoding) for encoding in encodings)

        for row in rows:
            text = row[view]
            if batch and size + len(text) > max_batch_chars:
                flush()
                batch, size = [], 0
            batch.append(text)
            size += len(text)
        flush()
    return result


def measure(paths, retained_ids, revision=TOKENIZER_REVISION):
    """Cache per-shard counts and summarize only the cleaned retained population."""
    tokenizer, tokenizer_hash = make_tokenizer(revision)
    totals = {v: {"chars": [], "tokens": []} for v in ("markdown", "html")}
    for path in paths:
        cache = path.with_suffix(f".lengths-{revision}.json")
        key = {"source_sha256": file_hash(path), "tokenizer_revision": revision,
               "tokenizer_sha256": tokenizer_hash, "policy": "strict_utf8_no_special_tokens_v1"}
        record = json.loads(cache.read_text()) if cache.exists() else None
        if record and record.get("key") == key:
            print(f"Using cached token counts: {path.name}", flush=True)
        else:
            rows = map_source(pq.read_table(path).to_pylist())
            record = {"key": key, "entry_ids": [r["entry_id"] for r in rows], "counts": count_rows(rows, tokenizer)}
            temporary = cache.with_suffix(".partial")
            temporary.write_text(json.dumps(record) + "\n")
            temporary.replace(cache)
            del rows
            print(f"Counted full-page Qwen tokens: {path.name}", flush=True)
        keep = [i for i, entry in enumerate(record["entry_ids"]) if entry in retained_ids]
        for view in totals:
            for unit in totals[view]:
                totals[view][unit].extend(record["counts"][view][unit][i] for i in keep)
    return {"tokenizer": TOKENIZER_REPO, "tokenizer_revision": revision,
            "tokenizer_sha256": tokenizer_hash, "population": "all cleaned retained training-source pages, across all project splits",
            "policy": "no truncation/padding/chat template/added special tokens; split_special_tokens=True; Unicode code-point characters",
            "percentile_method": "linear (n-1)*q", "views": {
                v: {unit: summarize(values) for unit, values in units.items()} for v, units in totals.items()}}
