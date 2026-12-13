"""Prepare reproducible, group-safe full, sample or synthetic BrowseSafe++ splits.

Only the labeled upstream training partition is read. No screenshots, official
test inputs or annotation fields are exported as model inputs. Uploads require
--push and an existing private destination repository.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

from data.inspect_dataset import REPO, REVISION, pair_id


DATA_REPO = "sjsu-prompt-injection-detection/pid-data"
SCHEMA = pa.schema([
    ("entry_id", pa.string()), ("pair_id", pa.string()),
    ("markdown", pa.string()), ("html", pa.string()), ("label", pa.int64()),
    ("domain", pa.string()), ("attack_type", pa.string()),
    ("injection_strategy", pa.string()), ("page_type", pa.string()),
    ("language_page", pa.list_(pa.string())),
])
SOURCE_COLUMNS = ["entry_id", "label", "content_markdown", "content_html", "domain",
                  "attack_type", "title", "benign_task", "injection_strategy",
                  "page_type", "language_page"]


def git_sha():
    """Return the checkout commit used to generate an artifact."""
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def text_hash(text):
    """Hash full UTF-8 text without stripping or modifying hidden content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(value):
    """Decode strict UTF-8 and validate Unicode without altering hidden content."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8-sig")
    if not isinstance(value, str):
        raise ValueError("Page content must be Unicode or UTF-8 bytes")
    value.encode("utf-8", errors="strict")
    return value


def row_hash(row, view):
    """Use a compact index digest or hash the actual text for the requested view."""
    key = f"_{view}_hash"
    return row[key] if key in row else text_hash(row[view])


def load_source(max_pairs, revision):
    """Read sorted training shards until enough complete pairs are available.

    This deliberately bounded development sample is not a uniform full-corpus
    sample. With max_pairs=0 all training shards are read.
    """
    from huggingface_hub import HfApi, get_token
    from data.hub import RangeFileSystem, read_columns

    token = get_token()
    if not token:
        raise ValueError("Run hf auth login with an approved account first")
    api = HfApi(token=token)
    info = api.dataset_info(REPO, revision=revision)
    fs = RangeFileSystem(token=token)
    files = sorted(s.rfilename for s in info.siblings if
                   s.rfilename.startswith("data/members-train-") and s.rfilename.endswith(".parquet"))
    rows, used = [], []
    for filename in files:
        path = f"datasets/{REPO}@{revision}/{filename}"
        print(f"Reading text columns from {filename}", flush=True)
        rows.extend(read_columns(fs, path, SOURCE_COLUMNS).to_pylist())
        used.append(filename)
        counts = defaultdict(list)
        for row in rows:
            counts[pair_id(row["entry_id"])].append(row["label"])
        complete = sum(sorted(labels) == ["no", "yes"] for labels in counts.values())
        if max_pairs and complete >= max_pairs:
            break
    if not used:
        raise ValueError("No upstream training shards found")
    return rows, {"repo": REPO, "revision": info.sha, "partition": "train", "shards": used,
                  "selection": "seeded whole-group selection from first sufficient sorted training shards"}


def map_source(rows):
    """Map source fields and validate identities; preserve full page text."""
    mapped = []
    for row in rows:
        if row["label"] not in ("yes", "no"):
            raise ValueError("Missing or unknown upstream label")
        label = int(row["label"] == "yes")
        if row["entry_id"].endswith("_malicious") != bool(label):
            raise ValueError("Label and entry-ID suffix disagree")
        mapped.append({
            "entry_id": row["entry_id"], "pair_id": pair_id(row["entry_id"]),
            "markdown": normalize_text(row["content_markdown"]), "html": normalize_text(row["content_html"]),
            "label": label, "domain": row["domain"] or "unknown",
            "attack_type": (row["attack_type"] or "unknown") if label else "none",
            "injection_strategy": row["injection_strategy"] or "none",
            "page_type": row["page_type"] or "unknown",
            "language_page": row["language_page"] or [],
            "title": row["title"], "benign_task": row["benign_task"],
        })
    return mapped


def clean_pairs(rows):
    """Drop empty or exact duplicate pages with their whole pair, never one twin.

    A duplicate requires equal label and BOTH views. Equality of one view alone
    can be meaningful (e.g. an HTML-only injection), so those pages are retained
    and their pairs grouped together instead.
    """
    pairs = defaultdict(list)
    seen_ids = set()
    for row in rows:
        if row["entry_id"] in seen_ids:
            raise ValueError("Duplicate entry_id in input")
        seen_ids.add(row["entry_id"])
        pairs[row["pair_id"]].append(row)
    retained, seen_pages, dropped = [], set(), Counter()
    for pid in sorted(pairs):
        pages = pairs[pid]
        if len(pages) != 2 or sorted(r["label"] for r in pages) != [0, 1]:
            raise ValueError("Input contains an incomplete or malformed pair")
        if any(r["_empty"] if "_empty" in r else any(not r[v].strip() for v in ("html", "markdown")) for r in pages):
            dropped["empty_pairs"] += 1
            continue
        keys = {(r["label"], row_hash(r, "html"), row_hash(r, "markdown")) for r in pages}
        if keys & seen_pages:
            dropped["duplicate_pairs"] += 1
            continue
        seen_pages.update(keys)
        retained.extend(pages)
    return retained, dict(dropped)


def connected_groups(rows):
    """Merge pairs sharing nonempty exact metadata or identical text in either view."""
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair_id"]].append(row)
    parents = {pid: pid for pid in pairs}

    def find(pid):
        """Find the representative while compressing the path."""
        while parents[pid] != pid:
            parents[pid] = parents[parents[pid]]
            pid = parents[pid]
        return pid

    owners = {}
    for row in rows:
        keys = [(view, row_hash(row, view)) for view in ("html", "markdown")]
        keys += [(field, row.get(field)) for field in ("title", "benign_task")
                 if isinstance(row.get(field), str) and row[field].strip()]
        for key in keys:
            pid = row["pair_id"]
            if key in owners:
                parents[find(pid)] = find(owners[key])
            else:
                owners[key] = pid
    groups = defaultdict(list)
    for pid in sorted(pairs):
        groups[find(pid)].extend(pairs[pid])
    return sorted(groups.values(), key=lambda group: min(r["pair_id"] for r in group))


def take_groups(groups, target, rng):
    """Select exactly target pairs via seeded subset sum, never cutting a group."""
    order = list(range(len(groups)))
    rng.shuffle(order)
    paths = {0: None}
    for index in order:
        size = len(groups[index]) // 2
        for count in list(paths):
            total = count + size
            if total <= target and total not in paths:
                paths[total] = (count, index)
        if target in paths:
            break
    if target not in paths:
        raise ValueError(f"Cannot allocate exactly {target} pairs without breaking groups")
    chosen, remaining = set(), target
    while remaining:
        remaining, index = paths[remaining]
        chosen.add(index)
    return ([g for i, g in enumerate(groups) if i in chosen],
            [g for i, g in enumerate(groups) if i not in chosen])


def split_rows(rows, max_pairs, val_pairs, test_pairs, seed=42, stratify=False):
    """Choose a whole-group sample and allocate pair-disjoint train/val/test sets."""
    groups = connected_groups(rows)
    rng = random.Random(seed)
    if max_pairs:
        groups, _ = take_groups(groups, max_pairs, rng)
    if sum(len(g) // 2 for g in groups) <= val_pairs + test_pairs:
        raise ValueError("Not enough pairs for nonempty training, validation and test")
    if stratify:
        from data.stratify import take_balanced_groups
        val, groups = take_balanced_groups(groups, val_pairs, rng)
        test, train = take_balanced_groups(groups, test_pairs, rng)
    else:
        val, groups = take_groups(groups, val_pairs, rng)
        test, train = take_groups(groups, test_pairs, rng)
    result = {name: sorted([r for g in bucket for r in g], key=lambda r: r["entry_id"])
              for name, bucket in (("train", train), ("val", val), ("test", test))}
    validate_splits(result)
    return result


def validate_splits(splits):
    """Fail on malformed pairs or shared IDs, grouping keys, or text across splits."""
    owners = {}
    for name, rows in splits.items():
        pairs = defaultdict(list)
        if not rows:
            raise ValueError("Every split must be nonempty")
        for row in rows:
            pairs[row["pair_id"]].append(row["label"])
            keys = [(field, row[field]) for field in ("entry_id", "pair_id")]
            keys += [(view, row_hash(row, view)) for view in ("html", "markdown")]
            keys += [(field, row[field]) for field in ("title", "benign_task")
                     if isinstance(row.get(field), str) and row[field].strip()]
            for key in keys:
                if key in owners and owners[key] != name:
                    raise ValueError(f"Cross-split leakage in {key[0]}")
                owners[key] = name
        if any(sorted(labels) != [0, 1] for labels in pairs.values()):
            raise ValueError("A split contains an incomplete or malformed pair")


def write_splits(splits, out, source, seed, dropped):
    """Write projected Parquet files plus an aggregate integrity/provenance manifest."""
    out.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    metadata = {b"git_sha": sha.encode(), b"source": json.dumps(source, sort_keys=True).encode(),
                b"seed": str(seed).encode()}
    manifest = {"git_sha": sha, "seed": seed, "source": source, "dropped_pairs": dropped,
                "columns": SCHEMA.names, "files": {}, "checks": {
                    "complete_pairs": True, "no_cross_split_ids": True,
                    "no_cross_split_exact_text": True, "no_cross_split_templates": True}}
    for name, rows in splits.items():
        path = out / f"{name}.parquet"
        table = pa.Table.from_pylist(rows, schema=SCHEMA.with_metadata(metadata))
        pq.write_table(table, path, compression="zstd")
        manifest["files"][path.name] = {
            "rows": len(rows), "pairs": len(rows) // 2,
            "labels": dict(Counter(str(r["label"]) for r in rows)),
            "attack_types_injected": dict(sorted(Counter(r["attack_type"] for r in rows if r["label"]).items())),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def publish(out, repo, prefix, source):
    """Upload only explicit artifacts and attribution to an existing private repo."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    info = api.repo_info(repo, repo_type="dataset")
    if not info.private:
        raise ValueError("Refusing to publish real rows to a public dataset repository")
    if prefix not in ("splits/sample", "splits/v1"):
        raise ValueError("Publish only under splits/sample or splits/v1")
    if source.get("synthetic"):
        raise ValueError("Do not publish synthetic fixtures as real splits")
    if any(name.startswith(prefix + "/") for name in api.list_repo_files(repo, repo_type="dataset")):
        raise ValueError("Destination already exists; refusing to overwrite it")
    full = prefix == "splits/v1"
    if full and not (out / "length_stats.json").is_file():
        raise ValueError("Full publication requires length_stats.json")
    label = "full release" if full else "development sample"
    attribution = (
        f"# BrowseSafe++ training-derived {label}\n\n"
        "Source: Perplexity AI and BrowseSafe++ creators, "
        "https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus\n\n"
        f"Upstream revision: {source['revision']}. Paper: https://arxiv.org/abs/2610.17457\n\n"
        "License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. "
        "The training-derived material retains that license; private hosting does not change those rights.\n\n"
        "Changes: select text/analysis columns from labeled training shards; map labels "
        "to 0/1 and benign attack types to none; remove empty/duplicate pairs; select "
        "whole groups and partition with seed 42. Full HTML and Markdown retained. "
        + ("All labeled training shards are used, with approximately stratified whole-group splits. "
           "Holdout sizes and attack-type counts are recorded in manifest.json. Length counts use the pinned Qwen tokenizer "
           "without padding or truncation. Discard sample-trained models before final-split experiments. " if full else
           "This first-shard development sample is not representative of the whole corpus "
           "and is not the final benchmark split. Do not compare its metrics with final results. "
           "Discard sample-trained models before final-split experiments. ")
        + "No upstream official test data included.\n"
    )
    from huggingface_hub import hf_hub_download
    license_path = hf_hub_download(REPO, "LICENSE.md", repo_type="dataset", revision=source["revision"])
    artifacts = [CommitOperationAdd(path_in_repo=f"{prefix}/{name}", path_or_fileobj=out / name)
                 for name in ("train.parquet", "val.parquet", "test.parquet", "manifest.json")]
    artifacts += [CommitOperationAdd(path_in_repo=f"{prefix}/README.md", path_or_fileobj=attribution.encode()),
                  CommitOperationAdd(path_in_repo=f"{prefix}/UPSTREAM_LICENSE.md", path_or_fileobj=license_path)]
    if full:
        artifacts.append(CommitOperationAdd(path_in_repo=f"{prefix}/length_stats.json", path_or_fileobj=out / "length_stats.json"))
    root_exists = "README.md" in api.list_repo_files(repo, repo_type="dataset")
    if not root_exists:
        card = ("---\nlicense: cc-by-4.0\nconfigs:\n- config_name: sample\n  data_files:\n"
                "  - split: train\n    path: splits/sample/train.parquet\n"
                "  - split: val\n    path: splits/sample/val.parquet\n"
                "  - split: test\n    path: splits/sample/test.parquet\n---\n\n" + attribution)
        if full:
            card = card.replace("config_name: sample", "config_name: v1").replace("splits/sample/", "splits/v1/")
        artifacts.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
    elif full:
        import yaml
        card_path = hf_hub_download(repo, "README.md", repo_type="dataset", revision=info.sha)
        card = Path(card_path).read_text()
        if not card.startswith("---\n") or "\n---\n" not in card[4:]:
            raise ValueError("Existing dataset card has no YAML header; refusing to replace it")
        front, body = card[4:].split("\n---\n", 1)
        config = yaml.safe_load(front)
        configs = config.setdefault("configs", [])
        if any(c.get("config_name") == "v1" for c in configs):
            raise ValueError("Dataset card already has a v1 configuration")
        configs.append({"config_name": "v1", "data_files": [
            {"split": name, "path": f"splits/v1/{name}.parquet"} for name in ("train", "val", "test")]})
        updated = "---\n" + yaml.safe_dump(config, sort_keys=False) + "---\n" + body
        updated += "\n## Full prepared release\n\nSee [splits/v1/README.md](splits/v1/README.md) for the full release and its manifest.\n"
        artifacts.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=updated.encode()))
    commit = api.create_commit(repo, repo_type="dataset", operations=artifacts,
                               commit_message=f"Publish group-safe BrowseSafe++ {label}",
                               parent_commit=info.sha)
    print(f"Published {label} revision: {commit.oid}")
    return commit.oid


def main():
    """Prepare full or sample splits; uploading is an explicit opt-in operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pairs", type=int, default=1000, help="0 prepares the full corpus; positive values set a sample pair budget")
    parser.add_argument("--val-pairs", type=int, help="Validation pairs (full: 1000; sample: 100)")
    parser.add_argument("--test-pairs", type=int, help="Test pairs (full: 1000; sample: 100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=REVISION, help="Full upstream commit hash")
    parser.add_argument("--fixture", type=Path, help="Use a local synthetic fixture instead of upstream data")
    parser.add_argument("--out", type=Path, help="Full default: data/processed; sample: data/processed/sample")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/cache"), help="Resumable, projected source caches (full run)")
    parser.add_argument("--tokenizer-revision", default="dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", help="Pinned Qwen tokenizer commit for full-page length counts")
    parser.add_argument("--push", action="store_true", help="Upload explicit artifacts to splits/v1 (full) or splits/sample")
    parser.add_argument("--repo", default=os.environ.get("HF_DATA_REPO", DATA_REPO))
    args = parser.parse_args()
    full = args.max_pairs == 0
    args.val_pairs = args.val_pairs if args.val_pairs is not None else (1000 if full else 100)
    args.test_pairs = args.test_pairs if args.test_pairs is not None else (1000 if full else 100)
    args.out = args.out or Path("data/processed" if full else "data/processed/sample")
    if args.max_pairs < 0 or args.val_pairs < 1 or args.test_pairs < 1:
        parser.error("Use nonnegative max-pairs and positive validation/test budgets")
    if args.max_pairs and args.max_pairs <= args.val_pairs + args.test_pairs:
        parser.error("The sample budget must leave a nonempty training split")
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        parser.error("--revision must be a full lowercase commit hash")
    if len(args.tokenizer_revision) != 40 or any(c not in "0123456789abcdef" for c in args.tokenizer_revision):
        parser.error("--tokenizer-revision must be a full lowercase commit hash")
    if full and not args.fixture:
        from data.full import prepare_full
        manifest = prepare_full(args)
        if args.push:
            publish(args.out, args.repo, "splits/v1", manifest["source"])
        return
    if args.fixture:
        rows = pq.read_table(args.fixture).to_pylist()
        source = {"synthetic": True, "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest()}
    else:
        raw, source = load_source(args.max_pairs, args.revision)
        rows = map_source(raw)
        del raw
    rows, dropped = clean_pairs(rows)
    splits = split_rows(rows, args.max_pairs, args.val_pairs, args.test_pairs, args.seed, stratify=full)
    manifest = write_splits(splits, args.out, source, args.seed, dropped)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.push:
        publish(args.out, args.repo, "splits/sample", source)


if __name__ == "__main__":
    main()
