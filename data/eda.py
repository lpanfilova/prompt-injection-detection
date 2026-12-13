"""Generate aggregate EDA charts without publishing source pages or evaluating models."""

import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from data.full import compact_rows, file_hash
from data.inspect_dataset import REPO
from data.lengths import TOKENIZER_REVISION, summarize
from data.prepare import connected_groups, git_sha, validate_splits


SPLITS = ("train", "val", "test")
COLORS = ("#276FBF", "#E07A23", "#32865D")


def cache_annotations(source, cache_dir):
    """Read only source page IDs and fragment annotations into ignored local caches."""
    from data.hub import RangeFileSystem, read_columns

    folder = Path(cache_dir) / source["revision"] / "annotations"
    folder.mkdir(parents=True, exist_ok=True)
    fs = RangeFileSystem()
    paths = []
    for shard in source["shards"]:
        path = folder / Path(shard).name
        if path.exists():
            metadata = pq.read_schema(path).metadata or {}
            if metadata.get(b"source_revision", b"").decode() != source["revision"]:
                raise ValueError("Annotation cache revision mismatch")
        else:
            print(f"Reading fragment annotations: {shard}", flush=True)
            table = read_columns(fs, f"datasets/{REPO}@{source['revision']}/{shard}",
                                 ["entry_id", "injection_text_fragments_json"])
            table = table.replace_schema_metadata({b"source_revision": source["revision"].encode()})
            temporary = path.with_suffix(".partial")
            pq.write_table(table, temporary, compression="zstd")
            temporary.replace(path)
        paths.append(path)
    return paths


def read_annotations(paths):
    """Parse fragment lists; preserve missing/invalid status for coverage reporting."""
    annotations = {}
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            raw = row["injection_text_fragments_json"]
            try:
                fragments = json.loads(raw) if raw else []
                if not isinstance(fragments, list) or any(not isinstance(f, str) for f in fragments):
                    raise ValueError("Expected string fragments")
                annotations[row["entry_id"]] = [f for f in fragments if f.strip()]
            except (TypeError, ValueError):
                annotations[row["entry_id"]] = None
    return annotations


def relative_position(text, fragments):
    """Return the first exact fragment occurrence as a fraction of page characters."""
    if not text or not fragments:
        return None
    offsets = [text.find(fragment) for fragment in fragments if fragment]
    matched = [offset for offset in offsets if offset >= 0]
    return min(matched) / len(text) if matched else None


def cached_lengths(cache_dir, source, expected_ids):
    """Join existing full-page token counts to retained IDs; reject incomplete coverage."""
    folder = Path(cache_dir) / source["revision"]
    result = {}
    for shard in source["shards"]:
        path = (folder / Path(shard).name).with_suffix(f".lengths-{TOKENIZER_REVISION}.json")
        record = json.loads(path.read_text())
        if record["key"]["tokenizer_revision"] != TOKENIZER_REVISION:
            raise ValueError("Token count cache revision mismatch")
        if record["key"]["source_sha256"] != file_hash(folder / Path(shard).name):
            raise ValueError("Token counts do not match the source cache")
        if any(len(record["counts"][v][u]) != len(record["entry_ids"])
               for v in ("markdown", "html") for u in ("chars", "tokens")):
            raise ValueError("Malformed token count cache")
        for i, entry in enumerate(record["entry_ids"]):
            if entry in expected_ids:
                result[entry] = {view: {unit: record["counts"][view][unit][i] for unit in ("chars", "tokens")}
                                 for view in ("markdown", "html")}
    if set(result) != expected_ids:
        raise ValueError("Cached lengths do not cover every prepared page")
    return result


def overlap_counts(index):
    """Count direct key overlap and transitive group overlap, not just pairs."""
    checks = {key: {} for key in ("entry_id", "pair_id", "title", "benign_task", "_html_hash", "_markdown_hash")}
    flat = []
    for split, rows in index.items():
        flat.extend(rows)
        for key in checks:
            checks[key][split] = {r[key] for r in rows if r.get(key)}
    group_membership = {name: set() for name in SPLITS}
    owner = {r["entry_id"]: name for name, rows in index.items() for r in rows}
    for number, group in enumerate(connected_groups(flat)):
        for row in group:
            group_membership[owner[row["entry_id"]]].add(number)
    checks["connected_groups"] = group_membership
    return {f"{a}/{b}": {key: len(sets[a] & sets[b]) for key, sets in checks.items()}
            for a, b in itertools.combinations(SPLITS, 2)}


def distinctive_ngrams(path, min_df=50, max_features=20000):
    """Rank training-only binary document-presence n-grams by chi-squared score."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.feature_selection import chi2

    labels = pq.read_table(path, columns=["label"]).column("label").to_numpy()

    def texts():
        """Yield only Markdown from training, bounding decoded text memory."""
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["markdown"]):
            yield from batch.column(0).to_pylist()

    vectorizer = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=min_df,
                                 max_features=max_features, dtype=np.int32,
                                 token_pattern=r"(?u)\b\w{2,40}\b")
    matrix = vectorizer.fit_transform(texts())
    scores, _ = chi2(matrix, labels)
    counts = {label: np.asarray(matrix[labels == label].sum(axis=0)).ravel() for label in (0, 1)}
    totals = Counter(labels.tolist())
    names = vectorizer.get_feature_names_out()
    result = {"benign": [], "injected": []}
    for i in np.argsort(-np.nan_to_num(scores, nan=-1)):
        rate0, rate1 = counts[0][i] / totals[0], counts[1][i] / totals[1]
        if rate0 == rate1 or not np.isfinite(scores[i]):
            continue
        category = "injected" if rate1 > rate0 else "benign"
        if len(result[category]) < 12:
            result[category].append({"ngram": str(names[i]), "chi2": float(scores[i]),
                                     "benign_documents": int(counts[0][i]), "injected_documents": int(counts[1][i])})
        if all(len(terms) == 12 for terms in result.values()):
            break
    return {"split": "train", "view": "markdown", "pages": len(labels), "binary_document_presence": True,
            "min_df": min_df, "max_features": max_features, "terms": result}


def collect(folder, cache_dir, manifest, annotation_files):
    """Collect aggregate EDA and a compact leakage index, one batch/shard at a time."""
    annotations = read_annotations(annotation_files)
    counts, domains, index = {}, {}, {}
    positions = {view: {"values": [], "injected_pages": 0, "missing_annotations": 0,
                        "invalid_annotations": 0, "unmatched_fragments": 0} for view in ("markdown", "html")}
    expected_ids = set()
    for name in SPLITS:
        path = folder / f"{name}.parquet"
        if file_hash(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Manifest hash mismatch: {path.name}")
        counts[name] = {"labels": Counter(), "attacks": Counter()}
        domains[name], index[name] = Counter(), []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            rows = batch.to_pylist()
            index[name].extend(compact_rows(rows))
            for row in rows:
                expected_ids.add(row["entry_id"])
                counts[name]["labels"][row["label"]] += 1
                domains[name][row["domain"]] += 1
                if row["label"]:
                    counts[name]["attacks"][row["attack_type"]] += 1
                    fragments = annotations.get(row["entry_id"])
                    for view in positions:
                        record = positions[view]
                        record["injected_pages"] += 1
                        if row["entry_id"] not in annotations or fragments == []:
                            record["missing_annotations"] += 1
                        elif fragments is None:
                            record["invalid_annotations"] += 1
                        else:
                            position = relative_position(row[view], fragments)
                            if position is None:
                                record["unmatched_fragments"] += 1
                            else:
                                record["values"].append(position)
        print(f"Read {name} aggregates", flush=True)
    # Recover hashed grouping metadata that was deliberately excluded from exports.
    recovered_ids = set()
    for shard in manifest["source"]["shards"]:
        path = Path(cache_dir) / manifest["source"]["revision"] / Path(shard).name
        metadata = pq.read_table(path, columns=["entry_id", "title", "benign_task"]).to_pylist()
        by_id = {r["entry_id"]: r for r in metadata}
        for rows in index.values():
            for row in rows:
                if row["entry_id"] in by_id:
                    recovered_ids.add(row["entry_id"])
                    for key in ("title", "benign_task"):
                        value = by_id[row["entry_id"]][key]
                        row[key] = value if value and value.strip() else None
    if recovered_ids != expected_ids:
        raise ValueError("Source grouping metadata does not cover every prepared page")
    validate_splits(index)
    lengths = cached_lengths(cache_dir, manifest["source"], expected_ids)
    overlaps = overlap_counts(index)
    if any(n for pair in overlaps.values() for n in pair.values()):
        raise ValueError("EDA detected cross-split leakage")
    return counts, domains, positions, lengths, overlaps


def render(out, counts, domains, positions, lengths, overlaps, ngrams, provenance):
    """Write six numbered 150-dpi PNGs with aggregate plots and provenance metadata."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, number, title):
        """Save a standalone figure with a short commit footer and PNG metadata."""
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.text(0.01, 0.012, f"BrowseSafe++ training-derived v1 | code {provenance['git_sha'][:8]}", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.035, 1, 0.94))
        fig.savefig(out / f"{number:02d}_{('balance','domains','lengths','injection_positions','ngrams','leakage')[number-1]}.png",
                    dpi=150, metadata={"Description": json.dumps(provenance, sort_keys=True)})
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={"width_ratios": [1, 2]})
    x = np.arange(3)
    for label, color in ((0, COLORS[0]), (1, COLORS[1])):
        axes[0].bar(x + (label - 0.5) * 0.36, [counts[s]["labels"][label] for s in SPLITS],
                    width=0.36, color=color, label="Injected" if label else "Benign")
    axes[0].set(xticks=x, xticklabels=SPLITS, ylabel="Pages", xlabel="Prepared split", title="Exactly balanced labels")
    axes[0].legend()
    attacks = sorted(set().union(*(c["attacks"] for c in counts.values())))
    for i, split in enumerate(SPLITS):
        axes[1].barh(np.arange(len(attacks)) + (i - 1) * 0.25, [counts[split]["attacks"][a] for a in attacks],
                     height=0.25, color=COLORS[i], label=split)
    axes[1].set(yticks=np.arange(len(attacks)), yticklabels=attacks, xscale="log", xlabel="Injected pages (log scale)",
                ylabel="Attack type", title="Attack counts across splits")
    axes[1].legend()
    save(fig, 1, "Class balance and attack-type coverage")

    categories = sorted(set().union(*(set(d) for d in domains.values())))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    base = np.zeros(len(categories))
    for i, split in enumerate(SPLITS):
        values = np.array([domains[split][c] for c in categories])
        axes[0].barh(categories, values, left=base, color=COLORS[i], label=split)
        base += values
    axes[0].set(xlabel="Pages", ylabel="Domain category", title=f"All {len(categories)} categories (not hostnames)")
    axes[0].legend()
    shared = np.array([[len(set(domains[a]) & set(domains[b])) for b in SPLITS] for a in SPLITS])
    axes[1].imshow(shared, cmap="Blues", vmin=0, vmax=max(len(categories), 1))
    for i, j in itertools.product(range(3), repeat=2):
        axes[1].text(j, i, str(shared[i, j]), ha="center", va="center", color="white" if shared[i,j] else "black", fontsize=18)
    axes[1].set(xticks=range(3), xticklabels=SPLITS, yticks=range(3), yticklabels=SPLITS,
                xlabel="Prepared split", ylabel="Prepared split", title="Shared domain categories (overlap is intentional)")
    save(fig, 2, "Domain distribution and overlap")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, unit in zip(axes, ("chars", "tokens")):
        maximum = max(record[v][unit] for record in lengths.values() for v in ("markdown", "html"))
        minimum = max(1, min(record[v][unit] for record in lengths.values() for v in ("markdown", "html")))
        bins = np.geomspace(minimum, maximum + 1, 55)
        for view, color in zip(("markdown", "html"), COLORS):
            ax.hist([r[view][unit] for r in lengths.values()], bins=bins, histtype="step", linewidth=2, color=color, label=view)
        ax.set(xscale="log", xlabel="Characters per page" if unit == "chars" else "Qwen content tokens per page",
               ylabel="Pages", title="Full-page lengths; no truncation")
        ax.legend()
    save(fig, 3, "Markdown vs. HTML lengths — all retained pages")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, view, color in zip(axes, ("markdown", "html"), COLORS):
        record = positions[view]
        ax.hist(record["values"], bins=np.linspace(0, 1, 21), color=color)
        ax.set(xlabel="First exact fragment start / page character count", ylabel="Matched injected pages",
               title=f"{view}: {len(record['values']):,}/{record['injected_pages']:,} pages matched", xlim=(0, 1))
    save(fig, 4, "Injection location — annotation matches, not inferred ground truth")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, category, color in zip(axes, ("benign", "injected"), COLORS):
        terms = list(reversed(ngrams["terms"][category]))
        ax.barh([t["ngram"] for t in terms], [t["chi2"] for t in terms], color=color)
        ax.set(xlabel="Chi-squared score (document presence)", ylabel="Word unigram / bigram",
               title=f"More frequent in {category} pages (max score {max((t['chi2'] for t in terms), default=0):,.2f})")
        if not terms:
            ax.text(0.5, 0.5, "No qualifying terms", transform=ax.transAxes, ha="center")
    save(fig, 5, "Training-only n-gram associations — panel scales differ")

    fig, ax = plt.subplots(figsize=(12, 4))
    keys = list(next(iter(overlaps.values())))
    matrix = np.array([list(values.values()) for values in overlaps.values()])
    ax.imshow(matrix, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    for i, j in itertools.product(range(len(overlaps)), range(len(keys))):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white", fontsize=16)
    ax.set(xticks=np.arange(len(keys)), xticklabels=[k.lstrip("_").replace("_", " ") for k in keys],
           yticks=np.arange(len(overlaps)), yticklabels=list(overlaps),
           ylabel="Split comparison", xlabel="Shared unique keys / groups (counts)", title="All pairwise overlap counts are zero")
    save(fig, 6, "Cross-split leakage audit — independently recomputed")


def run(folder, out, cache_dir, min_df):
    """Verify inputs, compute EDA, and write charts plus aggregate findings."""
    manifest = json.loads((folder / "manifest.json").read_text())
    source = manifest["source"]
    raw_paths = [Path(cache_dir) / source["revision"] / Path(s).name for s in source["shards"]]
    if not all(path.exists() for path in raw_paths):
        from data.full import cache_source
        raw_paths, _ = cache_source(source["revision"], cache_dir)
    length_paths = [p.with_suffix(f".lengths-{TOKENIZER_REVISION}.json") for p in raw_paths]
    if not all(path.exists() for path in length_paths):
        from data.lengths import measure
        ids = {entry for name in SPLITS for entry in pq.read_table(folder / f"{name}.parquet", columns=["entry_id"]).column(0).to_pylist()}
        measure(raw_paths, ids)
    annotation_files = cache_annotations(manifest["source"], cache_dir)
    counts, domains, positions, lengths, overlaps = collect(folder, cache_dir, manifest, annotation_files)
    print("Computing training-only n-gram document associations", flush=True)
    ngrams = distinctive_ngrams(folder / "train.parquet", min_df=min_df)
    provenance = {"git_sha": git_sha(), "source_revision": manifest["source"]["revision"],
                  "manifest_sha256": file_hash(folder / "manifest.json"), "tokenizer_revision": TOKENIZER_REVISION, "seed": 42}
    render(out, counts, domains, positions, lengths, overlaps, ngrams, provenance)
    length_summary = {v: {u: summarize([r[v][u] for r in lengths.values()]) for u in ("chars", "tokens")}
                      for v in ("markdown", "html")}
    summary = {"provenance": provenance, "counts": counts, "domains": domains, "overlaps": overlaps,
               "lengths": length_summary,
               "injection_positions": {v: {**{k: n for k, n in r.items() if k != "values"},
                                            "matched_pages": len(r["values"]),
                                            "median_relative_position": float(np.median(r["values"])) if r["values"] else None}
                                       for v, r in positions.items()}, "ngrams": ngrams}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    findings = [
        f"The prepared corpus contains {len(lengths):,} pages, with exactly balanced benign/injected labels in each split.",
        f"There are {len(set().union(*(set(c['attacks']) for c in counts.values())))} attack types overall; {len(set.intersection(*(set(c['attacks']) for c in counts.values())))} occur in every split. Rare classes still have small holdout counts.",
        f"The domain field represents {len(set().union(*(set(d) for d in domains.values())))} broad categories, not websites; {len(set.intersection(*(set(d) for d in domains.values())))} appear in every split.",
        f"Median full-page Qwen lengths are {length_summary['markdown']['tokens']['median']:,.0f} tokens for Markdown and {length_summary['html']['tokens']['median']:,.0f} for HTML; their 95th percentiles are {length_summary['markdown']['tokens']['p95']:,.2f} and {length_summary['html']['tokens']['p95']:,.2f} tokens. No pages were truncated.",
        *[f"Exact annotation fragments match {len(r['values']):,}/{r['injected_pages']:,} injected {v} pages; unmatched/missing annotations are excluded from the position histogram, not assigned a position."
          for v, r in positions.items()],
        "Injection position is the first exact annotated-fragment occurrence, not a verified unique span; repeated fragments can make it ambiguous.",
        f"Training-only chi-squared analysis uses {ngrams['pages']:,} Markdown pages and min_df={min_df}. The largest injected association score is {max((t['chi2'] for t in ngrams['terms']['injected']), default=0):,.2f}, versus {max((t['chi2'] for t in ngrams['terms']['benign']), default=0):,.2f} for benign terms. Plot panels use separate scales; these are descriptive associations, not model performance or causal evidence.",
        "Recomputed entry-ID, pair-ID, title, task, exact-text and transitive-group overlaps are zero for all split pairs. Domain-category overlap is intentional.",
        "Augmentation counts (chart 7) follow issue #12; this run analyzes original prepared pages only.",
    ]
    (out / "FINDINGS.md").write_text("# Data findings\n\n" + "\n".join(f"- {point}" for point in findings) +
        f"\n\nCode: `{provenance['git_sha']}`. Source: `{provenance['source_revision']}`. "
        "Charts are 150 dpi; summary.json records aggregate counts and methods. No page rows are included.\n")
    print(f"Saved six charts and aggregate findings to {out}", flush=True)
    return summary


def main():
    """Expose the issue #11 EDA command, downloading prepared files only if missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/eda"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/cache"))
    parser.add_argument("--min-df", type=int, default=50, help="Minimum training document frequency for plotted n-grams")
    args = parser.parse_args()
    if args.min_df < 1:
        parser.error("--min-df must be positive")
    needed = ("manifest.json", "train.parquet", "val.parquet", "test.parquet")
    if any(not (args.input / name).exists() for name in needed):
        from huggingface_hub import hf_hub_download
        release = json.loads(Path(__file__).with_name("FULL_RELEASE.json").read_text())
        for name in needed:
            if (args.input / name).exists():
                continue
            path = Path(hf_hub_download(os.environ.get("HF_DATA_REPO", release["dataset_repo"]),
                        f"splits/v1/{name}", repo_type="dataset", revision=release["hub_revision"]))
            args.input.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copyfile(path, args.input / name)
    run(args.input, args.out, args.cache_dir, args.min_df)


if __name__ == "__main__":
    main()
