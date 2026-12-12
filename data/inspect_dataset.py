"""Inspect pinned BrowseSafe++ training data; save aggregates, never source rows.

Run with Python 3.12 after installing data/requirements-inspection.txt and
authenticating with ``hf auth login``. Screenshots and official test rows are
never loaded. The output contains counts and schemas, not page contents.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


REPO = "perplexity-ai/browsesafe-plus-plus"
REVISION = "7674843074bf3b36c0a0209dfd06e03cf47743dd"
METADATA_COLUMNS = ["entry_id", "label", "arm", "split", "domain", "attack_type",
                    "title", "benign_task"]
SAMPLE_COLUMNS = ["content_html", "content_markdown", "injection_text_fragments_json"]


def pair_id(entry_id):
    """Remove only a recognized training-member suffix, retaining leading zeros."""
    for suffix in ("_malicious", "_benign"):
        if isinstance(entry_id, str) and entry_id.endswith(suffix):
            return entry_id[:-len(suffix)]
    raise ValueError("Unexpected training entry_id format")


def summarize(rows):
    """Count labels and exact template matches and merge their transitive groups.

    Empty grouping fields are ignored. Nonempty title/task values are matched
    exactly, without claiming that equality proves identical page content.
    """
    pairs = defaultdict(Counter)
    entries = Counter()
    titles, tasks = defaultdict(set), defaultdict(set)
    labels, domains, attacks, splits = Counter(), Counter(), Counter(), Counter()
    disagreements = 0
    for row in rows:
        entry = row["entry_id"]
        pid = pair_id(entry)
        entries[entry] += 1
        label = row["label"]
        pairs[pid][label] += 1
        labels[label] += 1
        domains[str(row["domain"])] += 1
        attacks[str(row["attack_type"])] += 1
        splits[str(row["split"])] += 1
        expected = ("yes", "attack") if entry.endswith("_malicious") else ("no", "control")
        disagreements += (label, row["arm"]) != expected
        for field, index in (("title", titles), ("benign_task", tasks)):
            value = row[field]
            if isinstance(value, str) and value.strip():
                index[value].add(pid)

    parents = {pid: pid for pid in pairs}

    def find(pid):
        """Find and compress a template component's representative."""
        while parents[pid] != pid:
            parents[pid] = parents[parents[pid]]
            pid = parents[pid]
        return pid

    def shared_stats(index):
        """Count distinct values that link multiple pairs, without exposing text."""
        shared = [ids for ids in index.values() if len(ids) > 1]
        affected = set().union(*shared) if shared else set()
        return {"values_shared_by_multiple_pairs": len(shared),
                "pairs_affected": len(affected),
                "max_pairs_per_value": max(map(len, index.values()), default=0)}

    for index in (titles, tasks):
        for ids in index.values():
            ordered = sorted(ids)
            for pid in ordered[1:]:
                parents[find(pid)] = find(ordered[0])
    groups = Counter(find(pid) for pid in pairs)
    invalid = sum(counts != Counter({"yes": 1, "no": 1}) for counts in pairs.values())
    return {
        "pages": sum(entries.values()), "pairs": len(pairs),
        "labels": dict(sorted(labels.items())), "source_split_values": dict(splits),
        "domains": dict(sorted(domains.items())), "attack_types": dict(sorted(attacks.items())),
        "duplicate_entry_ids": sum(n - 1 for n in entries.values()),
        "invalid_pairs": invalid, "label_arm_suffix_disagreements": disagreements,
        "title_sharing": shared_stats(titles), "benign_task_sharing": shared_stats(tasks),
        "template_groups": {"total": len(groups),
                            "groups_with_multiple_pairs": sum(n > 1 for n in groups.values()),
                            "pairs_in_multi_pair_groups": sum(n for n in groups.values() if n > 1),
                            "largest_group_pairs": max(groups.values(), default=0),
                            "group_size_histogram": dict(sorted(Counter(groups.values()).items()))},
    }


def main():
    """Read training metadata and a bounded text sample; write aggregate JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="Immutable upstream commit hash")
    parser.add_argument("--sample-rows", type=int, default=400, help="Text rows to inspect")
    parser.add_argument("--out", type=Path, required=True, help="Aggregate JSON destination")
    args = parser.parse_args()
    if args.sample_rows < 1:
        parser.error("--sample-rows must be positive")
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        parser.error("--revision must be a full lowercase commit hash")

    import pyarrow.parquet as pq
    from fsspec.parquet import open_parquet_file
    from huggingface_hub import HfApi, HfFileSystem, get_token

    class RangeFileSystem(HfFileSystem):
        """Fetch planned independent ranges concurrently, avoiding serial latency."""

        def cat_ranges(self, paths, starts, ends, max_gap=None, on_error="return", **kwargs):
            """Honor fsspec's ordered range API with bounded network concurrency."""
            if max_gap is not None:
                raise NotImplementedError("Ranges must be merged by the Parquet planner")
            starts = starts if isinstance(starts, list) else [starts] * len(paths)
            ends = ends if isinstance(ends, list) else [ends] * len(paths)

            def read_range(item):
                """Return a range or follow the caller's error policy."""
                try:
                    path, start, end = item
                    return self.cat_file(path, start=start, end=end, **kwargs)
                except Exception as exc:
                    if on_error == "return":
                        return exc
                    raise

            with ThreadPoolExecutor(max_workers=12) as pool:
                return list(pool.map(read_range, zip(paths, starts, ends)))

    token = get_token()
    if not token:
        parser.error("Authenticate locally with hf auth login first")
    api = HfApi(token=token)
    info = api.dataset_info(REPO, revision=args.revision)
    fs = RangeFileSystem(token=token)
    license_path = f"datasets/{REPO}@{args.revision}/LICENSE.md"
    license_text = fs.read_text(license_path)
    card_text = fs.read_text(f"datasets/{REPO}@{args.revision}/README.md")
    files = sorted(x.rfilename for x in info.siblings
                   if x.rfilename.startswith("data/members-train-") and x.rfilename.endswith(".parquet"))
    if not files:
        raise RuntimeError("No training shards found")
    rows, file_counts, schemas = [], [], {}
    sample = {"rows": 0, "empty_html": 0, "empty_markdown": 0,
              "fragment_json_invalid": 0, "fragment_json_lists": 0}
    sample_labels = Counter()
    for filename in files:
        print(f"Opening {filename}", flush=True)
        path = f"datasets/{REPO}@{args.revision}/{filename}"
        columns = METADATA_COLUMNS + (SAMPLE_COLUMNS if sample["rows"] < args.sample_rows else [])
        with open_parquet_file(path, fs=fs, columns=columns, engine="pyarrow",
                               max_gap=64_000, strict=True) as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=False)
            print(f"  {parquet.metadata.num_rows} rows, {parquet.metadata.num_row_groups} row groups", flush=True)
            schemas[filename] = {f.name: str(f.type) for f in parquet.schema_arrow}
            metadata = parquet.read(columns=METADATA_COLUMNS, use_threads=False).to_pylist()
            if len(metadata) != parquet.metadata.num_rows:
                raise RuntimeError("Metadata row count mismatch")
            rows.extend(metadata)
            file_counts.append({"file": filename, "pages": len(metadata)})
            if sample["rows"] < args.sample_rows:
                # Batches bound decoded sample size; projection excludes screenshots.
                for batch in parquet.iter_batches(batch_size=min(400, args.sample_rows),
                                                   columns=SAMPLE_COLUMNS + ["label"],
                                                   use_threads=False):
                    for row in batch.to_pylist()[:args.sample_rows - sample["rows"]]:
                        sample["rows"] += 1
                        sample_labels[row["label"]] += 1
                        sample["empty_html"] += not bool(row["content_html"])
                        sample["empty_markdown"] += not bool(row["content_markdown"])
                        fragments = row["injection_text_fragments_json"]
                        if fragments:
                            try:
                                if isinstance(json.loads(fragments), list):
                                    sample["fragment_json_lists"] += 1
                                else:
                                    sample["fragment_json_invalid"] += 1
                            except (ValueError, TypeError):
                                sample["fragment_json_invalid"] += 1
                    if sample["rows"] >= args.sample_rows:
                        break
        print(f"Inspected {filename}: {len(metadata)} metadata rows", flush=True)
    summary = summarize(rows)
    summary.update({"repo": REPO, "revision": info.sha,
                    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                    "files": file_counts, "schemas": schemas,
                    "metadata_columns_read": METADATA_COLUMNS,
                    "text_sample": {**sample, "labels": dict(sample_labels),
                                    "selection": "first rows in sorted training shards; not random"},
                    "license_sha256": hashlib.sha256(license_text.encode()).hexdigest(),
                    "card_sha256": hashlib.sha256(card_text.encode()).hexdigest(),
                    "official_test_parquet_files": sum(x.rfilename.startswith("test/data/") and
                                                       x.rfilename.endswith(".parquet") for x in info.siblings)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("schemas", "files")}, indent=2))
    if any(summary[k] for k in ("duplicate_entry_ids", "invalid_pairs", "label_arm_suffix_disagreements")):
        raise SystemExit("Training identity/label checks failed; inspect aggregate report")


if __name__ == "__main__":
    main()
