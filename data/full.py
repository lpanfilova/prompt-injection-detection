"""Prepare the full training corpus with disk caches and bounded text batches."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data.inspect_dataset import REPO
from data.prepare import SOURCE_COLUMNS, map_source, text_hash


TOKENIZER_REPO = "Qwen/Qwen3.5-0.8B-Base"
TOKENIZER_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"


def file_hash(path):
    """Compute SHA-256 without reading an entire data file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_source(revision, cache_dir):
    """Download only projected training columns, reusing verified per-shard caches."""
    from huggingface_hub import HfApi, get_token
    from data.hub import RangeFileSystem, read_columns

    token = get_token()
    if not token:
        raise ValueError("Authenticate with hf auth login first")
    info = HfApi(token=token).dataset_info(REPO, revision=revision)
    files = sorted(s.rfilename for s in info.siblings if
                   s.rfilename.startswith("data/members-train-") and s.rfilename.endswith(".parquet"))
    if not files:
        raise ValueError("No labeled training shards found")
    folder = Path(cache_dir) / revision
    folder.mkdir(parents=True, exist_ok=True)
    fs = RangeFileSystem(token=token)
    cached = []
    for filename in files:
        path = folder / Path(filename).name
        receipt = path.with_suffix(".json")
        expected = {"repo": REPO, "revision": revision, "file": filename, "columns": SOURCE_COLUMNS}
        valid = False
        if path.exists() and receipt.exists():
            record = json.loads(receipt.read_text())
            valid = all(record.get(k) == v for k, v in expected.items()) and record.get("sha256") == file_hash(path)
        if valid:
            print(f"Using verified cache: {filename}", flush=True)
        else:
            print(f"Caching text columns: {filename}", flush=True)
            table = read_columns(fs, f"datasets/{REPO}@{revision}/{filename}", SOURCE_COLUMNS)
            temporary = path.with_suffix(".partial")
            pq.write_table(table, temporary, compression="zstd")
            temporary.replace(path)
            receipt.write_text(json.dumps({**expected, "sha256": file_hash(path)}, sort_keys=True) + "\n")
            del table
        cached.append(path)
    return cached, {"repo": REPO, "revision": info.sha, "partition": "train", "shards": files,
                    "selection": "all labeled training shards"}


def compact_rows(rows):
    """Retain only identity, stratification and digest fields for global grouping."""
    result = []
    for row in rows:
        result.append({"entry_id": row["entry_id"], "pair_id": row["pair_id"],
                       "label": row["label"], "attack_type": row["attack_type"],
                       "_html_hash": text_hash(row["html"]),
                       "_markdown_hash": text_hash(row["markdown"]),
                       "_empty": any(not row[v].strip() for v in ("html", "markdown")),
                       "title": text_hash(row["title"]) if row.get("title") and row["title"].strip() else None,
                       "benign_task": text_hash(row["benign_task"]) if row.get("benign_task") and row["benign_task"].strip() else None})
    return result


def build_index(paths):
    """Index full-corpus metadata while keeping only one shard's text in memory."""
    index = []
    for path in paths:
        rows = map_source(pq.read_table(path).to_pylist())
        index.extend(compact_rows(rows))
        print(f"Indexed {path.name}: {len(rows)} pages", flush=True)
        del rows
    return index


def write_full_splits(paths, splits, out, source, seed, dropped, grouping):
    """Write a shard at a time, preserving assignment and excluding grouping fields."""
    from data.prepare import SCHEMA, git_sha, validate_splits

    validate_splits(splits)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    metadata = {b"git_sha": sha.encode(), b"seed": str(seed).encode(),
                b"source": json.dumps(source, sort_keys=True).encode()}
    schema = SCHEMA.with_metadata(metadata)
    assignment = {r["entry_id"]: name for name, rows in splits.items() for r in rows}
    writers = {name: pq.ParquetWriter(out / f"{name}.parquet", schema, compression="zstd") for name in splits}
    totals = Counter()
    try:
        for path in paths:
            rows = map_source(pq.read_table(path).to_pylist())
            buckets = defaultdict(list)
            for row in rows:
                name = assignment.get(row["entry_id"])
                if name:
                    buckets[name].append(row)
            for name, pages in buckets.items():
                writers[name].write_table(pa.Table.from_pylist(pages, schema=schema))
                totals[name] += len(pages)
            del rows, buckets
    finally:
        for writer in writers.values():
            writer.close()
    if any(totals[name] != len(rows) for name, rows in splits.items()):
        raise ValueError("Exported counts do not match the validated assignment")
    manifest = {"git_sha": sha, "seed": seed, "source": source, "dropped_pairs": dropped,
                "columns": SCHEMA.names, "grouping": grouping, "files": {},
                "normalization": "strict UTF-8 decode/Unicode validation; no stripping, Unicode folding, HTML cleaning or truncation",
                "stratification": "seeded approximate attack-type quotas with whole groups; actual distributions reported per split",
                "checks": {"complete_pairs": True, "no_cross_split_ids": True,
                           "no_cross_split_exact_text": True, "no_cross_split_templates": True}}
    for name, rows in splits.items():
        manifest["files"][f"{name}.parquet"] = {
            "rows": len(rows), "pairs": len(rows) // 2,
            "labels": dict(Counter(str(r["label"]) for r in rows)),
            "attack_types_injected": dict(sorted(Counter(r["attack_type"] for r in rows if r["label"]).items())),
            "sha256": file_hash(out / f"{name}.parquet")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def prepare_full(args):
    """Run full cleaning, group-safe stratification, export and length measurement."""
    from data.prepare import clean_pairs, connected_groups, git_sha, split_rows
    from data.lengths import measure

    paths, source = cache_source(args.revision, args.cache_dir)
    index = build_index(paths)
    original_pages = len(index)
    index, dropped = clean_pairs(index)
    groups = connected_groups(index)
    grouping = {"groups": len(groups), "multi_pair_groups": sum(len(g) > 2 for g in groups),
                "largest_group_pairs": max(len(g) // 2 for g in groups)}
    print(f"Cleaned {original_pages} pages to {len(index)}; grouping: {grouping}", flush=True)
    splits = split_rows(index, 0, args.val_pairs, args.test_pairs, args.seed, stratify=True)
    manifest = write_full_splits(paths, splits, args.out, source, args.seed, dropped, grouping)
    stats = measure(paths, {r["entry_id"] for r in index}, args.tokenizer_revision)
    if any(stats["views"][view][unit]["count"] != len(index)
           for view in ("markdown", "html") for unit in ("chars", "tokens")):
        raise ValueError("Length measurements do not cover every retained page")
    stats["git_sha"] = git_sha()
    stats["source_revision"] = source["revision"]
    stats_path = args.out / "length_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    manifest["source_pages_before_cleaning"] = original_pages
    manifest["length_stats"] = {"file": "length_stats.json", "sha256": file_hash(stats_path),
                                "tokenizer_revision": args.tokenizer_revision}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"files": manifest["files"], "dropped_pairs": dropped, "lengths": stats}, indent=2), flush=True)
    return manifest
