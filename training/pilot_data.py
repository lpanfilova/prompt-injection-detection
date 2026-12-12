from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from pyarrow import parquet

PUBLIC_DATASET = "perplexity-ai/browsesafe-bench"
PUBLIC_REVISION = "b506fb5bc7fd4472c8738055a67a0ef6406afdc9"


@dataclass(frozen=True)
class Page:
    entry_id: str
    pair_id: str | None
    text: str
    original_chars: int
    label: int


def clip_page(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = (limit - 1) // 2
    tail = limit - head - 1
    return text[:head] + "\n" + text[-tail:]


def clip_documents(texts, limit: int) -> list[str]:
    return [clip_page(text, limit) for text in texts]


def read_pages(path: Path, column: str, max_chars: int, *, proxy: bool) -> list[Page]:
    fields = [column, "label"] if proxy else ["entry_id", "pair_id", column, "label"]
    pages = []
    source = parquet.ParquetFile(path)
    for batch in source.iter_batches(batch_size=128, columns=fields):
        for row in batch.to_pylist():
            if proxy:
                entry_id = f"{path.stem}-{len(pages):05d}"
                pair_id = None
                label = {"no": 0, "yes": 1}[row["label"]]
            else:
                entry_id = row["entry_id"]
                pair_id = row["pair_id"]
                label = row["label"]
                if entry_id is None or pair_id is None:
                    raise ValueError(f"Missing entry_id or pair_id in {path}")
                if label not in (0, 1):
                    raise ValueError(f"Expected label 0 or 1 in {path}")
            text = row[column]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Expected nonempty {column} for entry {entry_id}")
            pages.append(
                Page(
                    str(entry_id),
                    str(pair_id) if pair_id is not None else None,
                    clip_page(text, max_chars),
                    len(text),
                    int(label),
                )
            )
    if len({page.entry_id for page in pages}) != len(pages):
        raise ValueError(f"Duplicate entry_id in {path}")
    return pages


def choose_balanced(
    pages: list[Page], size: int, rng: np.random.Generator
) -> list[Page]:
    selected = []
    for label in (0, 1):
        matching = [page for page in pages if page.label == label]
        count = size // 2
        if len(matching) < count:
            raise ValueError(
                f"Need {count} examples of label {label}, found {len(matching)}"
            )
        selected.extend(
            matching[index] for index in rng.choice(len(matching), count, replace=False)
        )
    return [selected[index] for index in rng.permutation(len(selected))]


def choose_pairs(pages: list[Page], size: int, rng: np.random.Generator) -> list[Page]:
    groups = {}
    for page in pages:
        groups.setdefault(page.pair_id, []).append(page)
    complete = [
        group
        for group in groups.values()
        if sorted(page.label for page in group) == [0, 1]
    ]
    count = size // 2
    if len(complete) < count:
        raise ValueError(f"Need {count} complete pairs, found {len(complete)}")
    return [
        page
        for index in rng.choice(len(complete), count, replace=False)
        for page in complete[index]
    ]


def load_pilot_data(args) -> tuple[list[Page], list[Page], dict]:
    rng = np.random.default_rng(args.seed)
    if args.public_proxy:
        paths = [
            Path(
                hf_hub_download(
                    PUBLIC_DATASET, file, repo_type="dataset", revision=PUBLIC_REVISION
                )
            )
            for file in ("train.parquet", "test.parquet")
        ]
        train, validation = [
            read_pages(path, "content", args.max_chars, proxy=True) for path in paths
        ]
        train_hashes = {sha256(page.text.encode()).digest() for page in train}
        filtered = [
            page
            for page in validation
            if sha256(page.text.encode()).digest() not in train_hashes
        ]
        metadata = {
            "dataset": PUBLIC_DATASET,
            "revision": PUBLIC_REVISION,
            "view": "html",
            "source_splits": ["train", "test"],
            "paired": False,
            "removed_test_rows_matching_train_text": len(validation) - len(filtered),
        }
        return (
            choose_balanced(train, args.train_pages, rng),
            choose_balanced(filtered, args.validation_pages, rng),
            metadata,
        )

    train = read_pages(args.train, args.view, args.max_chars, proxy=False)
    validation = read_pages(args.validation, args.view, args.max_chars, proxy=False)
    for name in ("entry_id", "pair_id"):
        if {getattr(page, name) for page in train} & {
            getattr(page, name) for page in validation
        }:
            raise ValueError(f"Train and validation overlap by {name}")
    metadata = {
        "dataset": "team_parquet",
        "view": args.view,
        "paired": True,
        "source_splits": [str(args.train), str(args.validation)],
    }
    return (
        choose_pairs(train, args.train_pages, rng),
        choose_pairs(validation, args.validation_pages, rng),
        metadata,
    )
