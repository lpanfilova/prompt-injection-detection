"""Train ``v0``, the placeholder TF-IDF + Logistic Regression model on public BrowseSafe-Bench.

``v0`` exists so evaluation (Person 3) and the app (Person 4) can be built
before the BrowseSafe++ splits and the real ``v1`` model are ready. It reads the
**HTML** view, because BrowseSafe-Bench only publishes raw HTML (``content``)
and a yes/no label, and it trains only on the Bench ``train`` split.

Validation: 20% of the Bench training pages are held out. The public export has
no pair ids, so pages are grouped by a SHA-256 hash of their text, which keeps
exact duplicates in the same part. The threshold is then fixed on that
validation part with the PLAN section 6.5 policy (lowest score with FPR <= 1%).

Outputs (both paths configurable):

* ``training/artifacts/models/v0/``: ``model.joblib`` and ``model_card.json``
  (git-ignored; never commit model files).
* ``training/results/v0/``: ``predictions.csv`` (ids, labels and scores only,
  no page text) and a copy of ``model_card.json``.

Nothing is uploaded. Example::

    python -m training.train_v0 --out training/artifacts/models/v0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from huggingface_hub import hf_hub_download
from pyarrow import parquet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from training.detector import load_detector, save_sklearn_model
from training.logs import score_one_by_one, write_predictions
from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
from training.model_card import file_sha256, git_sha, write_model_card
from training.pilot_data import PUBLIC_DATASET, PUBLIC_REVISION

SEED = 42


def build_tfidf_lr(
    c: float = 1.0, max_features: int = 200_000, min_df: int = 2, seed: int = SEED
) -> Pipeline:
    """Build the raw-text pipeline: word TF-IDF (1-2 grams) then balanced Logistic Regression.

    Args:
        c: inverse regularization strength of the Logistic Regression.
        max_features: vocabulary size cap.
        min_df: minimum number of pages a term must appear in.
        seed: random seed for the solver.

    Returns:
        An unfitted ``sklearn.pipeline.Pipeline`` that takes a list of strings.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=min_df,
            max_features=max_features, dtype=np.float32,
        )),
        ("classifier", LogisticRegression(
            # scikit-learn 1.10 renamed C to alpha = 1 / C; same model.
            alpha=1.0 / c, class_weight="balanced", max_iter=2000, random_state=seed,
        )),
    ])


def load_bench_train(max_rows: int = 0) -> tuple[list[str], np.ndarray, list[str], Path]:
    """Read the BrowseSafe-Bench ``train`` split (HTML ``content`` and ``label`` only).

    The file comes from the local Hugging Face cache when present (pinned
    revision), otherwise it is downloaded once.

    Args:
        max_rows: keep only the first ``max_rows`` pages (0 = all), for quick runs.

    Returns:
        ``(texts, labels, entry_ids, parquet_path)``; ids are ``train-00000`` style
        row numbers, as in the pilot.
    """
    path = Path(hf_hub_download(
        PUBLIC_DATASET, "train.parquet", repo_type="dataset", revision=PUBLIC_REVISION,
    ))
    table = parquet.read_table(path, columns=["content", "label"])
    texts = table.column("content").to_pylist()
    labels = np.array([{"no": 0, "yes": 1}[value] for value in table.column("label").to_pylist()])
    entry_ids = [f"train-{index:05d}" for index in range(len(texts))]
    if max_rows:
        texts, labels, entry_ids = texts[:max_rows], labels[:max_rows], entry_ids[:max_rows]
    return texts, labels, entry_ids, path


def grouped_holdout(texts: list[str], fraction: float, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split page indices into train and validation, keeping identical pages together.

    Returns:
        ``(train_index, val_index)`` arrays.
    """
    groups = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    return next(splitter.split(texts, groups=groups))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.train_v0",
        description="Train the placeholder v0 model (TF-IDF + Logistic Regression, HTML view) "
        "on public BrowseSafe-Bench, fix its threshold at 1%% validation FPR, and save the "
        "model folder locally. Nothing is uploaded.",
    )
    parser.add_argument("--out", type=Path, default=Path("training/artifacts/models/v0"),
                        help="model folder to write (default: %(default)s; git-ignored)")
    parser.add_argument("--results", type=Path, default=Path("training/results/v0"),
                        help="where predictions.csv and a card copy go (default: %(default)s)")
    parser.add_argument("--name", default="v0", help="model name in the card (default: %(default)s)")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="share of Bench train pages held out for validation (default: %(default)s)")
    parser.add_argument("--C", dest="c", type=float, default=1.0,
                        help="Logistic Regression C (default: %(default)s)")
    parser.add_argument("--max-features", type=int, default=200_000,
                        help="TF-IDF vocabulary cap (default: %(default)s)")
    parser.add_argument("--min-df", type=int, default=2, help="TF-IDF min_df (default: %(default)s)")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="use only the first N Bench pages, 0 = all (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Train, threshold, save and log ``v0``; return its model card."""
    args = parse_args(argv)
    texts, labels, entry_ids, path = load_bench_train(args.max_rows)
    train_index, val_index = grouped_holdout(texts, args.val_fraction, args.seed)
    train_texts = [texts[i] for i in train_index]
    val_texts = [texts[i] for i in val_index]
    print(f"Bench train: {len(texts)} pages -> {len(train_index)} train / {len(val_index)} val",
          flush=True)

    pipeline = build_tfidf_lr(args.c, args.max_features, args.min_df, args.seed)
    start = perf_counter()
    pipeline.fit(train_texts, labels[train_index])
    fit_seconds = perf_counter() - start
    print(f"Fitted in {fit_seconds:.1f}s", flush=True)

    val_scores = pipeline.predict_proba(val_texts)[:, 1]
    threshold = threshold_at_fpr(labels[val_index], val_scores)
    metrics = compute_metrics(labels[val_index], val_scores, threshold)
    params = {
        "model": "LogisticRegression",
        "features": "word TF-IDF 1-2 grams, sublinear_tf",
        "C": args.c, "class_weight": "balanced", "max_features": args.max_features,
        "min_df": args.min_df, "seed": args.seed, "input": "full page, not cut",
        "train_data": f"{PUBLIC_DATASET}@{PUBLIC_REVISION} train.parquet (column content)",
        "validation": f"{args.val_fraction:.0%} of Bench train, GroupShuffleSplit on text SHA-256",
        "n_train": int(len(train_index)), "n_val": int(len(val_index)),
        "max_rows": args.max_rows, "fit_seconds": round(fit_seconds, 2),
        "placeholder": True,
    }
    sha = git_sha()
    save_sklearn_model(
        args.out, pipeline, name=args.name, view="html", threshold=threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=file_sha256(path),
        val_metrics=metrics, params=params, sha=sha,
    )

    # Reload through the public interface to log batch-one latency exactly as users see it.
    detector = load_detector(args.out)
    scores, latencies = score_one_by_one(detector.score, val_texts)
    metrics = compute_metrics(labels[val_index], scores, threshold, latencies_ms=latencies)
    write_model_card(
        args.out, family="sklearn", name=args.name, view="html", threshold=threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=file_sha256(path),
        val_metrics=metrics, params=params, sha=sha,
    )
    write_predictions(
        args.results / "predictions.csv", run_id=args.name, split="val",
        entry_ids=[entry_ids[i] for i in val_index], labels=labels[val_index],
        scores=scores, threshold=threshold, texts=val_texts, latencies_ms=latencies,
    )
    shutil.copy(args.out / "model_card.json", args.results / "model_card.json")
    card = json.loads((args.out / "model_card.json").read_text())
    print(json.dumps({k: card["val_metrics"][k] for k in
                      ("threshold", "recall_at_1fpr", "fpr", "pr_auc", "roc_auc", "f1", "p50_ms", "p95_ms")},
                     indent=2))
    print(f"Saved {args.out} and {args.results}")
    return card


if __name__ == "__main__":
    main()
