"""Train a Markdown line classifier and score each page by its highest line margin."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

LINE_BATCH_SIZE = 50_000
MAX_LINE_CHARS = 1500
EMPTY_PAGE_MARGIN = -50.0
SHORTLIST_COLUMNS = ("split", "entry_id", "pair_id", "label", "rank", "line", "s1", "line_label")


def split_lines(text: str, min_chars: int = 15, max_chars: int = MAX_LINE_CHARS) -> list[str]:
    """Strip Markdown lines, drop short ones and clip the rest to the character limit."""
    return [line[:max_chars] for raw in text.split("\n") if len(line := raw.strip()) >= min_chars]


def pair_diff_lines(benign_text: str, injected_text: str) -> list[str]:
    """Return eligible injected lines missing from the benign twin, in page order."""
    benign_lines = set(split_lines(benign_text))
    return [line for line in split_lines(injected_text) if line not in benign_lines]


def _hash_lines(
    lines: Sequence[str], word: HashingVectorizer, char: HashingVectorizer,
) -> csr_matrix:
    """Hash one batch of lines into a sparse matrix with word and character blocks."""
    return hstack((word.transform(lines), char.transform(lines)), format="csr")


class LineMaxClassifier(ClassifierMixin, BaseEstimator):
    """Fit logistic regression to labeled lines and predict from whole Markdown pages.

    A line score is a raw logistic-regression margin. A page's margin is its
    highest line score, or -50 when no eligible lines remain. The persisted
    detector applies its validation threshold to the sigmoid of that margin.
    """

    def __init__(self, n_jobs: int = 2):
        """Store the requested number of hashing workers (one or two)."""
        self.n_jobs = n_jobs

    def _hash_batches(self, lines: Sequence[str]) -> Iterator[csr_matrix]:
        """Yield sparse count batches in order, using at most two worker processes."""
        batches = (lines[start:start + LINE_BATCH_SIZE]
                   for start in range(0, len(lines), LINE_BATCH_SIZE))
        if self.n_jobs == 1 or len(lines) <= LINE_BATCH_SIZE:
            for batch in batches:
                yield _hash_lines(batch, self.word_, self.char_)
            return
        with Parallel(n_jobs=self.n_jobs, return_as="generator", pre_dispatch="n_jobs") as parallel:
            yield from parallel(delayed(_hash_lines)(batch, self.word_, self.char_) for batch in batches)

    def _counts(self, lines: Sequence[str]) -> csr_matrix:
        """Join hashed batches into the count matrix used for fitting."""
        if len(lines) <= LINE_BATCH_SIZE:
            return next(self._hash_batches(lines))
        return vstack(list(self._hash_batches(lines)), format="csr")

    def _fit_regression(self, features: csr_matrix, labels: np.ndarray) -> None:
        """Refit logistic regression on the current feature matrix and labels."""
        self.classifier_ = LogisticRegression(C=10, max_iter=400, class_weight="balanced")
        self.classifier_.fit(features, labels)
        self.classes_ = self.classifier_.classes_

    def _fit_initial(self, lines: Sequence[str], labels: np.ndarray) -> csr_matrix:
        """Fit the hash/TF-IDF model on seed lines and return features for mining."""
        if self.n_jobs not in (1, 2):
            raise ValueError("n_jobs must be 1 or 2")
        if labels.shape != (len(lines),) or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Fitting requires one label per line and both classes, 0 and 1")
        hashing = {"n_features": 2**20, "alternate_sign": False, "norm": None}
        self.word_ = HashingVectorizer(ngram_range=(1, 2), **hashing)
        self.char_ = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), **hashing)
        counts = self._counts(lines)
        self.tfidf_ = TfidfTransformer(sublinear_tf=True).fit(counts)
        features = self.tfidf_.transform(counts, copy=False)
        self._fit_regression(features, labels)
        return features

    def fit(self, lines: Iterable[str], labels: Iterable[int]) -> LineMaxClassifier:
        """Fit the model from lines and their binary labels."""
        self._fit_initial(list(lines), np.asarray(list(labels)))
        return self

    def line_scores(self, lines: Iterable[str]) -> np.ndarray:
        """Return one raw log-odds margin per preprocessed line, in input order."""
        check_is_fitted(self, "classes_")
        lines = list(lines)
        scores = np.empty(len(lines), dtype=float)
        offset = 0
        for counts in self._hash_batches(lines):
            features = self.tfidf_.transform(counts, copy=False)
            stop = offset + features.shape[0]
            scores[offset:stop] = self.classifier_.decision_function(features)
            offset = stop
        return scores

    def _page_lines_and_scores(self, pages: Iterable[str]) -> Iterator[tuple[list[str], np.ndarray]]:
        """Score a batch of pages while preserving each line's page and position."""
        split = [split_lines(page) for page in pages]
        scores = self.line_scores(line for lines in split for line in lines)
        offset = 0
        for lines in split:
            stop = offset + len(lines)
            yield lines, scores[offset:stop]
            offset = stop

    def decision_function(self, pages: Iterable[str]) -> np.ndarray:
        """Return one margin per page by taking the maximum over eligible lines."""
        return np.asarray([
            float(scores.max()) if len(scores) else EMPTY_PAGE_MARGIN
            for _, scores in self._page_lines_and_scores(pages)
        ])

    def predict_proba(self, pages: Iterable[str]) -> np.ndarray:
        """Return the benign and injected probabilities in class order."""
        injected = expit(self.decision_function(pages))
        return np.column_stack((1 - injected, injected))

    def predict(self, pages: Iterable[str]) -> np.ndarray:
        """Predict by the sign of the margin for standard scikit-learn callers."""
        return self.classes_[(self.decision_function(pages) > 0).astype(int)]

    def top_lines(self, page: str, k: int = 3) -> list[tuple[str, float]]:
        """Return up to k eligible lines and raw margins, highest first."""
        lines = split_lines(page)
        return _rank_lines(lines, self.line_scores(lines), k)


def _rank_lines(lines: list[str], scores: np.ndarray, k: int) -> list[tuple[str, float]]:
    """Rank the highest margins, using the original page order to break ties."""
    order = np.argsort(-scores, kind="stable")[:max(0, k)]
    return [(lines[index], float(scores[index])) for index in order]


def _complete_pair_ids(frame: pd.DataFrame) -> np.ndarray:
    """Return sorted IDs for groups with exactly one benign and one injected page."""
    by_pair = frame.groupby("pair_id", sort=True)["label"].agg(list)
    complete = by_pair.map(lambda labels: len(labels) == 2 and set(labels) == {0, 1}).astype(bool)
    return by_pair.index[complete].to_numpy(copy=True)


def _split_pair_ids(frame: pd.DataFrame, seed: int, holdout_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle complete pairs once and return the stage A and stage B IDs."""
    pair_ids = _complete_pair_ids(frame)
    if not 0 <= holdout_pairs < len(pair_ids):
        raise ValueError(
            f"Need at least one split A pair after holding out {holdout_pairs} of "
            f"{len(pair_ids)} complete pairs. Set a smaller --holdout-pairs for capped runs."
        )
    np.random.default_rng(seed).shuffle(pair_ids)
    return pair_ids[holdout_pairs:], pair_ids[:holdout_pairs]


def train_line_model(
    train_df: pd.DataFrame, seed: int = 42, holdout_pairs: int = 3000,
    max_pos: int = 20, neg_per_page: int = 40, random_neg_pages: int = 12000,
    rounds: int = 4, mine_pages: int = 7000, mine_top: int = 50000,
    mine_min: float = -1.5, n_jobs: int = 2,
) -> LineMaxClassifier:
    """Train on split A using pair diffs, sampled benign lines and hard-negative mining.

    Split B is reserved for training a downstream re-ranker. The first fit uses
    all diff lines from pairs with 1 to max_pos differences. The TF-IDF weights
    stay fixed during mining, while each logistic regression fit uses the
    accumulated negatives. Mining samples the same remaining benign-page pool
    independently each round.
    """
    stage_a, _ = _split_pair_ids(train_df, seed, holdout_pairs)
    frame = train_df.loc[train_df["pair_id"].isin(stage_a), ["pair_id", "markdown", "label"]]
    benign = frame.loc[frame["label"] == 0].set_index("pair_id")["markdown"]
    injected = frame.loc[frame["label"] == 1].set_index("pair_id")["markdown"]

    positives = []
    for benign_page, injected_page in zip(benign.loc[stage_a], injected.loc[stage_a]):
        diff = pair_diff_lines(benign_page, injected_page)
        if 1 <= len(diff) <= max_pos:
            positives.extend(diff)

    benign = benign.sample(frac=1, random_state=seed)
    rng = random.Random(seed)
    negatives = []
    for page in benign.iloc[:random_neg_pages]:
        lines = split_lines(page)
        negatives.extend(rng.sample(lines, min(neg_per_page, len(lines))))
    if not positives or not negatives:
        raise ValueError("Split A needs eligible pair-diff positives and sampled benign negatives")

    estimator = LineMaxClassifier(n_jobs=n_jobs)
    labels = np.repeat([1, 0], [len(positives), len(negatives)])
    features = estimator._fit_initial(positives + negatives, labels)
    estimator.n_train_pages_ = len(frame)

    pool = benign.iloc[random_neg_pages:]
    for round_index in range(rounds):
        if pool.empty or mine_pages == 0 or mine_top == 0:
            break
        sampled = pool.sample(n=min(mine_pages, len(pool)), random_state=round_index)
        candidates = [line for page in sampled for line in split_lines(page)]
        scores = estimator.line_scores(candidates)
        hardest = np.argsort(-scores)[:mine_top]
        hardest = hardest[scores[hardest] > mine_min]
        if not hardest.size:
            continue
        # Rehash the selected rows so the full mining matrix never needs to stay in memory.
        counts = estimator._counts([candidates[index] for index in hardest])
        hard_features = estimator.tfidf_.transform(counts, copy=False)
        features = vstack((features, hard_features), format="csr")
        labels = np.concatenate((labels, np.zeros(len(hardest), dtype=labels.dtype)))
        estimator._fit_regression(features, labels)
    return estimator


def _shortlist_rows(
    model: LineMaxClassifier, frame: pd.DataFrame, split: str, k: int,
) -> Iterator[tuple]:
    """Yield each page's top lines and annotate them with post-scoring pair diffs."""
    paired = frame[frame["pair_id"].isin(_complete_pair_ids(frame))]
    benign = paired.loc[paired["label"] == 0].set_index("pair_id")["markdown"].to_dict()
    columns = ["entry_id", "pair_id", "label", "markdown"]
    for entry_id, pair_id, label, markdown in frame[columns].itertuples(index=False, name=None):
        ranked = model.top_lines(markdown, k=k)
        diff = set(pair_diff_lines(benign[pair_id], markdown)) if label == 1 and pair_id in benign else set()
        for rank, (line, score) in enumerate(ranked):
            yield split, entry_id, pair_id, label, rank, line, score, int(line in diff)


def _write_shortlist(
    path: Path, model: LineMaxClassifier, stage_b: pd.DataFrame, val: pd.DataFrame,
    k: int, sha: str,
) -> None:
    """Write the re-ranking candidates and store the producing commit in Parquet metadata."""
    from itertools import chain

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = chain(_shortlist_rows(model, stage_b, "B", k), _shortlist_rows(model, val, "val", k))
    schema = pa.schema(zip(SHORTLIST_COLUMNS, (
        pa.string(), pa.string(), pa.string(), pa.int64(), pa.int64(), pa.string(),
        pa.float64(), pa.int64(),
    )), metadata={b"git_sha": sha.encode()})
    frame = pd.DataFrame.from_records(rows, columns=SHORTLIST_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False), path)


def _nonnegative_int(value: str) -> int:
    """Parse a nonnegative CLI integer."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse options for the line detector's training and validation command."""
    parser = argparse.ArgumentParser(
        prog="python -m training.line_model",
        description="Train a Markdown line detector and fix its threshold at 1% validation FPR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default="auto", help="local split folder, fixture, splits/<name> on HF_DATA_REPO, "
                        "or hf://datasets/<owner>/<repo>/<split-folder>")
    parser.add_argument("--out", type=Path, default=Path("training/artifacts/models/line-v1"), help="model folder")
    parser.add_argument("--max-pairs", type=_nonnegative_int, default=0, help="cap training pairs (0 uses all)")
    parser.add_argument("--rounds", type=_nonnegative_int, default=4, help="hard-negative mining rounds")
    parser.add_argument("--holdout-pairs", type=_nonnegative_int, default=3000, help="training pairs reserved for split B")
    parser.add_argument("--n-jobs", type=int, choices=(1, 2), default=2, help="maximum hashing workers")
    parser.add_argument("--experiments", type=Path, default=Path("training/results/experiments.csv"), help="experiment log")
    parser.add_argument("--results", type=Path, default=Path("training/results/line_model"), help="validation results folder")
    parser.add_argument("--shortlist-out", type=Path, help="optional split B and validation shortlist Parquet path")
    parser.add_argument("--shortlist-k", type=_nonnegative_int, default=8, help="top lines per page in the shortlist")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Train from original pairs, calibrate on validation, and save the local outputs."""
    from training.data_sources import load_splits
    from training.detector import save_sklearn_model
    from training.logs import append_experiment, score_one_by_one, write_predictions
    from training.metrics import THRESHOLD_POLICY, compute_metrics, threshold_at_fpr
    from training.model_card import git_sha
    from training.train import load_dotenv

    args = parse_args(argv)
    load_dotenv()
    seed = 42
    split = load_splits(args.data, max_pairs=args.max_pairs, seed=seed, markdown_only=True)
    sha = git_sha()
    run_id = f"{split.tag}-line-logreg-r{args.rounds}-b{args.holdout_pairs}-{sha[:7]}"
    print(f"{run_id}: {len(split.train)} training pages, {len(split.val)} validation pages", flush=True)

    train_params = {"seed": seed, "holdout_pairs": args.holdout_pairs, "rounds": args.rounds, "n_jobs": args.n_jobs}
    start = perf_counter()
    model = train_line_model(split.train, **train_params)
    fit_seconds = perf_counter() - start
    val = split.val
    texts = val["markdown"].tolist()
    labels = val["label"].tolist()
    pair_ids = val["pair_id"].tolist()
    scores, latencies = score_one_by_one(lambda pages: model.predict_proba(pages)[:, 1], texts)
    threshold = threshold_at_fpr(labels, scores)
    metrics = compute_metrics(labels, scores, threshold, pair_ids=pair_ids, latencies_ms=latencies)
    params = {**train_params, "max_pairs": args.max_pairs, "data": split.source, "data_tag": split.tag}
    save_sklearn_model(
        args.out, model, name=args.out.name, view="markdown", threshold=threshold,
        threshold_policy=THRESHOLD_POLICY, train_manifest_sha=split.manifest_sha,
        val_metrics=metrics, params=params, sha=sha,
    )
    truncated = [any(len(line.strip()) > MAX_LINE_CHARS for line in text.split("\n")) for text in texts]
    write_predictions(
        args.results / "predictions.csv", run_id=run_id, split="val", entry_ids=val["entry_id"],
        labels=labels, scores=scores, threshold=threshold, texts=texts, pair_ids=pair_ids,
        latencies_ms=latencies, truncated=truncated,
    )
    if args.shortlist_out is not None:
        _, stage_b_ids = _split_pair_ids(split.train, seed, args.holdout_pairs)
        stage_b = split.train[split.train["pair_id"].isin(stage_b_ids)]
        _write_shortlist(args.shortlist_out, model, stage_b, val, args.shortlist_k, sha)

    append_experiment(args.experiments, {
        "run_id": run_id, "family": "line", "model": "line-logreg", "view": "markdown",
        "features": "word+char-lines", "augmentation": "none", "params_json": json.dumps(params, sort_keys=True),
        **{f"val_{key}": metrics[key] for key in ("roc_auc", "pr_auc", "f1", "precision", "recall",
                                                "recall_at_1fpr", "fpr")},
        "threshold": threshold, "fit_seconds": round(fit_seconds, 3),
        "p50_ms": metrics["p50_ms"], "p95_ms": metrics["p95_ms"],
        "n_train": model.n_train_pages_, "n_val": len(val), "git_sha": sha,
    })
    print(json.dumps({"run_id": run_id, "fit_seconds": fit_seconds, "val_metrics": metrics}, sort_keys=True),
          flush=True)


if __name__ == "__main__":
    # Use the importable class so the saved artifact also loads in other processes.
    from training.line_model import main as run_cli

    run_cli()
