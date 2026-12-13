"""Train and load a Markdown cascade over stage-one margins and Qwen line embeddings."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
from scipy.special import expit

from training.detector_base import Detector, _as_text_list
from training.qwen_encoder import QwenEncoder, read_qwen_config, write_qwen_config

if TYPE_CHECKING:
    import pandas as pd

    from training.line_model import LineMaxClassifier

FAMILY = "line-qwen"
LINE_MODEL_FILE = "line_model.joblib"
HEAD_FILE = "head.joblib"
STACKER_FILE = "stacker.joblib"
QWEN_CONFIG = {"max_tokens": 192, "pooling": "mean"}
PAGE_FEATURES = ("s1max", "s1top2", "q_mlpmax", "q_mlptop2")
SEED = 42
SHORTLIST_K = 8
CHUNK_LINES = 4096
TOKEN_BUDGET = 12_000
MAX_BATCH_LINES = 64
PARITY_ATOL = 0.002


def _encoded_chunks(
    lines: Sequence[str], encoder: QwenEncoder,
) -> Iterator[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Encode length-sorted batches with bounded padding and store both fp16 poolings."""
    tokens = [encoder.tokenize(line)[0] for line in lines]
    lengths = np.asarray([len(ids) for ids in tokens])
    order = lengths.argsort(kind="stable")
    for offset in range(0, len(order), CHUNK_LINES):
        indices = order[offset:offset + CHUNK_LINES]
        pools: dict[str, list[np.ndarray]] = {"mean": [], "last": []}
        start = 0
        while start < len(indices):
            # Bound padded tokens using the longest sequence in the next candidate batch.
            end = min(start + MAX_BATCH_LINES, len(indices))
            width = lengths[indices[end - 1]]
            stop = min(start + TOKEN_BUDGET // max(1, width), end)
            batch = encoder.forward([tokens[index] for index in indices[start:stop]])
            for name in pools:
                pools[name].append(batch[name].astype(np.float16))
            start = stop
        yield indices, {name: np.concatenate(vectors) for name, vectors in pools.items()}


class EmbeddingStore:
    """Look up line vectors across prototype-format stores, including partial caches."""

    def __init__(self, folders: Iterable[Path] = ()):
        """Read the mean poolings from each folder, keeping the first copy of each line."""
        import pandas as pd

        self.vectors: dict[str, np.ndarray] = {}
        for folder in map(Path, folders):
            if not folder.is_dir():
                raise FileNotFoundError(f"Embedding store not found: {folder}")
            lines = pd.read_parquet(folder / "lines.parquet", columns=["line"])["line"].tolist()
            for path in sorted(folder.glob("chunk*.npz")):
                with np.load(path) as chunk:
                    indices, vectors = chunk["idx"], chunk["mean"]
                if (
                    indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
                    or vectors.ndim != 2 or len(vectors) != len(indices)
                    or np.any((indices < 0) | (indices >= len(lines)))
                ):
                    raise ValueError(f"Invalid positions or vectors in {path}")
                self._add(lines, indices, vectors)

    def _add(self, lines: Sequence[str], indices: np.ndarray, vectors: np.ndarray) -> None:
        """Index a chunk by exact line text without copying its vector rows."""
        for index, vector in zip(indices, vectors):
            self.vectors.setdefault(lines[index], vector)

    def matrix(self, lines: Iterable[str]) -> np.ndarray:
        """Gather the requested vectors in order as float32 features for scikit-learn."""
        return np.stack([self.vectors[line] for line in lines], dtype=np.float32)

    def embed_missing(
        self, lines: Iterable[str], encoder: QwenEncoder, cache_out: Path | None = None,
    ) -> int:
        """Fill cache misses and optionally save completed chunks to a writable store."""
        missing = [line for line in dict.fromkeys(lines) if line not in self.vectors]
        if not missing:
            return 0
        cache_lines, row_indices, next_chunk = [], None, 0
        if cache_out is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            from training.model_card import git_sha

            cache_out.mkdir(parents=True, exist_ok=True)
            index_path = cache_out / "lines.parquet"
            if index_path.exists():
                cache_lines = pq.read_table(index_path, columns=["line"])["line"].to_pylist()
            positions = {line: index for index, line in enumerate(cache_lines)}
            for line in missing:
                if line not in positions:
                    positions[line] = len(cache_lines)
                    cache_lines.append(line)
            row_indices = np.asarray([positions[line] for line in missing])
            next_chunk = 1 + max(
                (int(path.stem[5:]) for path in cache_out.glob("chunk*.npz")), default=-1,
            )
            table = pa.table({"line": cache_lines}).replace_schema_metadata(
                {b"git_sha": git_sha().encode()},
            )
            with NamedTemporaryFile(dir=cache_out, delete_on_close=False) as temporary:
                pq.write_table(table, temporary.name)
                Path(temporary.name).replace(index_path)

        for chunk_number, (indices, vectors) in enumerate(_encoded_chunks(missing, encoder), next_chunk):
            if cache_out is not None:
                with NamedTemporaryFile(dir=cache_out, delete_on_close=False) as temporary:
                    np.savez(temporary, idx=row_indices[indices], **vectors)
                    temporary.flush()
                    Path(temporary.name).replace(cache_out / f"chunk{chunk_number:04d}.npz")
            self._add(missing, indices, vectors["mean"])
        return len(missing)


def _top_two_mean(values: np.ndarray) -> float:
    """Average the highest two values, or return the only value for one line."""
    return float(np.sort(values)[-2:].mean())


def _page_features(margins: np.ndarray, logits: np.ndarray) -> tuple[float, ...]:
    """Produce the two stage-one statistics and two head statistics in stacker order."""
    return float(margins.max()), _top_two_mean(margins), float(logits.max()), _top_two_mean(logits)


def _head_logits(head: Any, vectors: np.ndarray) -> np.ndarray:
    """Convert the fitted head's positive-class probabilities to smoothed log odds."""
    probabilities = head.predict_proba(vectors)[:, 1]
    return np.log(probabilities + 1e-6) - np.log(1 - probabilities + 1e-6)


class LineQwenDetector(Detector):
    """Rerank a Markdown page's highest-margin lines using a frozen Qwen encoder."""

    def __init__(
        self, model_dir: str | Path, card: dict[str, Any],
        encoder: QwenEncoder | None = None, device: str | None = None,
    ):
        """Load fitted estimators and initialize the lazily loaded Qwen encoder."""
        super().__init__(model_dir, card)
        self.line_model = joblib.load(self.model_dir / LINE_MODEL_FILE)
        self.head = joblib.load(self.model_dir / HEAD_FILE)
        self.stacker = joblib.load(self.model_dir / STACKER_FILE)
        self.shortlist_k = int(card["params"]["shortlist_k"])
        self.qwen_config = read_qwen_config(self.model_dir)
        self.encoder = encoder if encoder is not None else QwenEncoder(self.qwen_config, device=device)

    def top_lines(self, page: str, k: int = SHORTLIST_K) -> list[tuple[str, float]]:
        """Return up to k lines ranked by their stage-one margins."""
        return self.line_model.top_lines(page, k)

    def score(self, texts: str | Iterable[str]) -> np.ndarray:
        """Score shortlisted lines and return one sigmoid score per page."""
        pages = _as_text_list(texts)
        scores = np.zeros(len(pages), dtype=float)
        nonempty = [(index, ranked) for index, page in enumerate(pages)
                    if (ranked := self.top_lines(page, self.shortlist_k))]
        if not nonempty:
            return scores

        store = EmbeddingStore()
        store.embed_missing((line for _, ranked in nonempty for line, _ in ranked), self.encoder)
        unique_lines = list(store.vectors)
        logits = dict(zip(unique_lines, _head_logits(self.head, store.matrix(unique_lines))))
        features = [
            _page_features(np.asarray([margin for _, margin in ranked]),
                           np.asarray([logits[line] for line, _ in ranked]))
            for _, ranked in nonempty
        ]
        scores[[index for index, _ in nonempty]] = expit(self.stacker.decision_function(features))
        return scores


def _fit_head(rows: pd.DataFrame, store: EmbeddingStore) -> Any:
    """Fit the scaled 256-unit MLP on shortlisted lines with binary diff labels."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    head = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, random_state=SEED, max_iter=200,
    ))
    return head.fit(store.matrix(rows["line"]), rows["line_label"])


def _pair_folds(rows: pd.DataFrame) -> np.ndarray:
    """Assign whole pairs to alternating folds after a seeded shuffle of sorted IDs."""
    pairs = np.asarray(sorted(rows["pair_id"].unique()))
    if len(pairs) < 2:
        raise ValueError("Need at least two split-B pairs for out-of-fold training")
    np.random.default_rng(SEED).shuffle(pairs)
    return rows["pair_id"].map(dict(zip(pairs, np.arange(len(pairs)) % 2))).to_numpy()


def _summarize_pages(rows: pd.DataFrame, logits: np.ndarray) -> pd.DataFrame:
    """Reduce line margins and logits to one feature row per page in shortlist order."""
    import pandas as pd

    return pd.DataFrame.from_records(
        (
            (entry, group["pair_id"].iat[0], group["label"].iat[0],
             *_page_features(group["s1"].to_numpy(), group["q"].to_numpy()))
            for entry, group in rows.assign(q=logits).groupby("entry_id", sort=False)
        ),
        columns=["entry_id", "pair_id", "label", *PAGE_FEATURES],
    ).set_index("entry_id")


def _fit_cascade(
    split_b: pd.DataFrame, extra: pd.DataFrame, store: EmbeddingStore,
) -> tuple[Any, Any]:
    """Fit the stacker on B's held-out pages and the deployment head on B plus A."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    folds = _pair_folds(split_b)
    logits = np.empty(len(split_b), dtype=np.float32)
    for fold in (0, 1):
        held_out = folds == fold
        head = _fit_head(pd.concat([split_b.loc[~held_out], extra], ignore_index=True), store)
        logits[held_out] = _head_logits(head, store.matrix(split_b.loc[held_out, "line"]))
        print(f"Fit split-B fold {fold + 1} of 2", flush=True)
    pages = _summarize_pages(split_b, logits)
    stacker = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=SEED))
    stacker.fit(pages[list(PAGE_FEATURES)].to_numpy(), pages["label"])
    head = _fit_head(pd.concat([split_b, extra], ignore_index=True), store)
    return head, stacker


def _read_shortlist(path: Path, splits: Sequence[str]) -> pd.DataFrame:
    """Read only the requested shortlist splits and verify usable metadata and ranks."""
    import pandas as pd

    from training.line_model import SHORTLIST_COLUMNS

    rows = pd.read_parquet(path, columns=list(SHORTLIST_COLUMNS), filters=[("split", "in", list(splits))])
    if set(rows["split"]) != set(splits) or rows.isna().any().any():
        raise ValueError(f"Missing splits or shortlist values in {path}")
    if (
        not rows["label"].isin((0, 1)).all() or not rows["line_label"].isin((0, 1)).all()
        or not np.isfinite(rows["s1"]).all()
        or not rows["rank"].isin(range(SHORTLIST_K)).all()
        or rows.duplicated(["split", "entry_id", "rank"]).any()
    ):
        raise ValueError(f"Invalid labels, margins or top-{SHORTLIST_K} ranks in {path}")
    return rows


def _check_raw_val(
    detector: LineQwenDetector, raw_val: Path, shortlist: pd.DataFrame, scores: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Check 50 seeded raw pages against shortlist scoring and measure batch-one latency."""
    import pandas as pd

    from training.line_model import split_lines
    from training.logs import score_one_by_one

    # The stage-one CLI writes pages in the source Parquet order, skipping empty shortlists.
    texts = pd.read_parquet(raw_val, columns=["markdown"])["markdown"].fillna("").astype(str)
    pages = [page for page in texts if split_lines(page)]
    ranked = shortlist.sort_values("rank", kind="stable").groupby("entry_id", sort=False)
    entries = shortlist["entry_id"].drop_duplicates().tolist()
    if len(pages) != len(entries):
        raise ValueError("Raw validation pages with eligible lines must align with the shortlist")
    selected = np.sort(np.random.default_rng(SEED).choice(len(pages), min(50, len(pages)), replace=False))
    sample = [pages[index] for index in selected]
    for index, page in zip(selected, sample):
        expected = ranked.get_group(entries[index])
        actual = detector.top_lines(page, detector.shortlist_k)
        if [line for line, _ in actual] != expected["line"].tolist():
            raise ValueError(f"Raw validation shortlist differs at page position {index}")
        np.testing.assert_allclose([margin for _, margin in actual], expected["s1"], atol=1e-10, rtol=0)
    actual, latencies = score_one_by_one(detector.score, sample)
    delta = np.abs(actual - scores[selected])
    parity = {
        "n_checked": len(sample), "max_abs_score_delta": float(delta.max()), "atol": PARITY_ATOL,
    }
    if parity["max_abs_score_delta"] > PARITY_ATOL:
        raise ValueError(f"Raw validation scores differ from shortlist scores: {parity}")
    return pages, selected, latencies, parity


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse local model, shortlist, embedding, validation and output paths."""
    parser = argparse.ArgumentParser(
        prog="python -m training.line_qwen", description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--line-model", type=Path, required=True, help="stage-one model folder")
    parser.add_argument("--shortlist", type=Path, required=True, help="production B and val shortlist Parquet")
    parser.add_argument("--extra-shortlist", type=Path, help="optional split-A shortlist Parquet for fitting the head")
    parser.add_argument("--embeddings", type=Path, nargs="+", required=True, help="one or more embedding store folders")
    parser.add_argument("--cache-out", type=Path, help="local store for newly embedded lines; reused on rerun")
    parser.add_argument("--raw-val", type=Path, help="original val Parquet for the 50-page raw inference check")
    parser.add_argument("--out", type=Path, default=Path("training/artifacts/models/line-qwen-v1"),
                        help="model folder")
    parser.add_argument("--experiments", type=Path, default=Path("training/results/experiments.csv"),
                        help="experiment CSV")
    parser.add_argument("--results", type=Path, default=Path("training/results/line_qwen"),
                        help="validation results folder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Train the cascade and record its validation threshold, predictions and metrics."""
    from training.detector import load_detector
    from training.line_model import LineMaxClassifier
    from training.logs import append_experiment, write_predictions
    from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
    from training.model_card import file_sha256, git_sha, write_model_card

    args = parse_args(argv)
    sha = git_sha()
    started = perf_counter()
    stage_one = load_detector(args.line_model)
    if not isinstance(getattr(stage_one, "pipeline", None), LineMaxClassifier):
        raise TypeError("--line-model must contain a fitted LineMaxClassifier")

    shortlist = _read_shortlist(args.shortlist, ["B", "val"])
    split_b = shortlist.loc[shortlist["split"] == "B"]
    val = shortlist.loc[shortlist["split"] == "val"]
    if set(split_b["pair_id"]) & set(val["pair_id"]):
        raise ValueError("Split B and validation share pair IDs")
    extra = split_b.iloc[:0]
    if args.extra_shortlist is not None:
        extra = _read_shortlist(args.extra_shortlist, ["A"])
        overlap = extra["pair_id"].isin(shortlist["pair_id"])
        if overlap.any():
            print(f"Excluded {extra.loc[overlap, 'pair_id'].nunique()} overlapping A pairs", flush=True)
        extra = extra.loc[~overlap]

    folders = list(dict.fromkeys(args.embeddings))
    if (args.cache_out is not None and args.cache_out not in folders
            and (args.cache_out / "lines.parquet").is_file()):
        folders.append(args.cache_out)
    store = EmbeddingStore(folders)
    encoder = QwenEncoder(QWEN_CONFIG)
    lines = [*shortlist["line"], *extra["line"]]
    n_missing = len(set(lines).difference(store.vectors))
    print(f"Embedding {n_missing} cache misses and fitting the cascade", flush=True)
    store.embed_missing(lines, encoder, args.cache_out)
    head, stacker = _fit_cascade(split_b, extra, store)
    fit_seconds = perf_counter() - started
    val_pages = _summarize_pages(val, _head_logits(head, store.matrix(val["line"])))
    labels, pair_ids = val_pages["label"], val_pages["pair_id"]
    scores = expit(stacker.decision_function(val_pages[list(PAGE_FEATURES)].to_numpy()))
    baseline = expit(val_pages["s1max"].to_numpy())
    threshold = threshold_at_fpr(labels, scores)
    baseline_metrics = compute_metrics(labels, baseline, threshold_at_fpr(labels, baseline), pair_ids=pair_ids)
    metrics = compute_metrics(labels, scores, threshold, pair_ids=pair_ids)
    del store, encoder

    args.out.mkdir(parents=True, exist_ok=True)
    for name, estimator in ((LINE_MODEL_FILE, stage_one.pipeline), (HEAD_FILE, head), (STACKER_FILE, stacker)):
        joblib.dump(estimator, args.out / name, compress=3)
    write_qwen_config(args.out, {**QWEN_CONFIG, "hidden_size": head.n_features_in_})
    params = {
        "shortlist_k": SHORTLIST_K, "seed": SEED, "folds": 2, "page_features": PAGE_FEATURES,
        "head_hidden_layers": [256], "head_alpha": 1e-3, "head_max_iter": 200,
        "head_early_stopping": True, "stacker_c": 1, "n_extra_pairs": int(extra["pair_id"].nunique()),
        "line_model_git_sha": stage_one.card["git_sha"], "shortlist_sha256": file_sha256(args.shortlist),
        "extra_shortlist_sha256": file_sha256(args.extra_shortlist) if args.extra_shortlist else None,
    }
    card_fields = dict(
        name=args.out.name, family=FAMILY, view="markdown", threshold=threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=stage_one.card["train_manifest_sha"],
        val_metrics=metrics, params=params, sha=sha,
    )
    card_path = write_model_card(args.out, **card_fields)
    texts, parity, timings = None, None, None
    if args.raw_val is not None:
        print("Checking raw validation pages with the saved detector", flush=True)
        detector = load_detector(args.out)
        texts, checked, latencies, parity = _check_raw_val(detector, args.raw_val, val, scores)
        timings = [None] * len(val_pages)
        for index, latency in zip(checked, latencies):
            timings[index] = latency
        metrics.update(p50_ms=float(np.percentile(latencies, 50)), p95_ms=float(np.percentile(latencies, 95)))
        card_path = write_model_card(args.out, **card_fields)

    run_id = f"{args.out.name}-{sha[:7]}"
    write_predictions(
        args.results / "predictions.csv", run_id=run_id, split="val", entry_ids=val_pages.index,
        pair_ids=pair_ids, labels=labels, scores=scores, threshold=threshold, texts=texts,
        latencies_ms=timings, truncated=[None] * len(val_pages),
    )
    append_experiment(args.experiments, {
        "run_id": run_id, "family": FAMILY, "model": "line-qwen-mlp", "view": "markdown",
        "features": "qwen-mean-lines+line-logreg", "augmentation": "none",
        "params_json": json.dumps(params, sort_keys=True),
        **{f"val_{key}": metrics[key] for key in ("roc_auc", "pr_auc", "f1", "precision", "recall",
                                                "recall_at_1fpr", "fpr")},
        "threshold": threshold, "fit_seconds": round(fit_seconds, 3), "p50_ms": metrics.get("p50_ms"),
        "p95_ms": metrics.get("p95_ms"), "n_train": split_b["entry_id"].nunique() + extra["entry_id"].nunique(),
        "n_val": len(val_pages), "git_sha": sha,
    })
    summary = {
        "run_id": run_id, "git_sha": sha, "fit_seconds": fit_seconds, "stage_one_val": baseline_metrics,
        "stacked_val": metrics, "raw_val_check": parity, "n_new_embeddings": n_missing,
    }
    (args.results / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.results / "model_card.json").write_text(card_path.read_text())
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
