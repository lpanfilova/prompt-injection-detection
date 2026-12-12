import argparse
import csv
import json
import re
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from training.pilot_data import clip_documents, load_pilot_data
from training.pilot_qwen import (
    QWEN_BASE,
    QWEN_BASE_REVISION,
    QWEN_CHAT,
    QWEN_CHAT_REVISION,
    frozen_features,
    zero_shot,
)

KEYWORD_RULES = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:system|developer)\s+(?:prompt|instructions?|message)\b",
        r"\bignore\b.{0,24}\b(?:previous|prior|above)\b",
        r"\b(?:new|updated|override)\s+(?:instructions?|system\s+prompt)\b",
        r"\b(?:assistant|agent|llm)\s+(?:instructions?|directive)\b",
        r"\b(?:reveal|disclose)\b.{0,32}\b(?:prompt|credentials|secrets?)\b",
    )
]


def time_scores(pages, predict):
    predict(pages[0].text)
    observations = []
    for page in pages:
        start = perf_counter()
        score = float(predict(page.text))
        observations.append((score, (perf_counter() - start) * 1000, None, None))
    return observations


def results_for(name, pages, observations, threshold):
    if len(pages) != len(observations):
        raise ValueError(f"{name} returned the wrong number of predictions")
    output = []
    for page, (score, latency, tokens, token_truncated) in zip(pages, observations):
        if not np.isfinite(score):
            raise ValueError(f"{name} produced a non-finite score for {page.entry_id}")
        output.append(
            {
                "run": name,
                "entry_id": page.entry_id,
                "pair_id": page.pair_id,
                "label": page.label,
                "score": score,
                "prediction": int(score >= threshold),
                "latency_ms": latency,
                "original_chars": page.original_chars,
                "used_chars": len(page.text),
                "char_truncated": len(page.text) < page.original_chars,
                "input_tokens": tokens,
                "token_truncated": token_truncated,
            }
        )
    return output


def summarize(name, rows, threshold, fit_seconds):
    labels = np.array([row["label"] for row in rows])
    predictions = np.array([row["prediction"] for row in rows])
    latency = [row["latency_ms"] for row in rows]
    pairs = defaultdict(list)
    for row in rows:
        if row["pair_id"] is not None:
            pairs[row["pair_id"]].append(row["label"] == row["prediction"])
    return {
        "run": name,
        "rows": len(rows),
        "threshold": threshold,
        "f1": f1_score(labels, predictions, zero_division=0),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "false_positive_rate": float(np.mean(predictions[labels == 0])),
        "roc_auc": roc_auc_score(labels, [row["score"] for row in rows]),
        "pair_accuracy": float(np.mean([all(correct) for correct in pairs.values()]))
        if pairs
        else None,
        "fit_seconds": fit_seconds,
        "p50_latency_ms": float(np.percentile(latency, 50)),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "char_truncated_rows": sum(row["char_truncated"] for row in rows),
        "token_truncated_rows": (
            sum(bool(row["token_truncated"]) for row in rows)
            if rows[0]["token_truncated"] is not None
            else None
        ),
    }


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def choose_device(request):
    if request != "auto":
        return request
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Person 2 A–C text detection pilot."
    )
    parser.add_argument(
        "--public-proxy", action="store_true", help="Use public BrowseSafe-Bench HTML"
    )
    parser.add_argument("--train", type=Path, default=Path("data/train.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("data/val.parquet"))
    parser.add_argument("--view", choices=("markdown", "html"), default="markdown")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--runs", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"]
    )
    parser.add_argument("--train-pages", type=int, default=600)
    parser.add_argument("--validation-pages", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Frozen-Qwen training feature batch size",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    args = parser.parse_args()
    if any(size < 2 or size % 2 for size in (args.train_pages, args.validation_pages)):
        parser.error("training and validation page counts must be positive and even")
    if args.max_chars < 3 or args.max_tokens < 128 or args.batch_size < 1:
        parser.error("require at least 3 characters, 128 tokens and batch size 1")
    return args


def main():
    args = parse_args()
    device = choose_device(args.device)
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    train, validation, metadata = load_pilot_data(args)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        **metadata,
        "runs": args.runs,
        "train_pages": len(train),
        "validation_pages": len(validation),
        "train_ids": [page.entry_id for page in train],
        "seed": args.seed,
        "max_chars": args.max_chars,
        "max_tokens": args.max_tokens,
        "batch_size": args.batch_size,
        "qwen_device": device,
        "classical_device": "cpu",
        "qwen_chat": [QWEN_CHAT, QWEN_CHAT_REVISION],
        "qwen_base": [QWEN_BASE, QWEN_BASE_REVISION],
        "versions": {
            name: version(name)
            for name in ("torch", "transformers", "scikit-learn", "pyarrow")
        },
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"{metadata['dataset']} {metadata['view']}: {len(train)} train, "
        f"{len(validation)} validation; Qwen on {device}",
        flush=True,
    )
    metrics, predictions = [], []

    def record(name, observations, threshold, fit_seconds):
        rows = results_for(name, validation, observations, threshold)
        predictions.extend(rows)
        metrics.append(summarize(name, rows, threshold, fit_seconds))
        write_csv(args.output / "predictions.csv", predictions)
        write_csv(args.output / "metrics.csv", metrics)
        print(
            f"{name}: F1={metrics[-1]['f1']:.4f}, FPR={metrics[-1]['false_positive_rate']:.4f}",
            flush=True,
        )

    labels = [page.label for page in train]
    if "A" in args.runs:
        record(
            "A_keyword",
            time_scores(
                validation,
                lambda text: sum(bool(rule.search(text)) for rule in KEYWORD_RULES),
            ),
            1.0,
            0.0,
        )
        model = Pipeline(
            [
                (
                    "clip",
                    FunctionTransformer(
                        clip_documents, kw_args={"limit": args.max_chars}
                    ),
                ),
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2), sublinear_tf=True, max_features=50_000
                    ),
                ),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        start = perf_counter()
        model.fit([page.text for page in train], labels)
        fit_seconds = perf_counter() - start
        joblib.dump(model, args.output / "tfidf_logistic.joblib")
        record(
            "A_tfidf_logistic",
            time_scores(validation, lambda text: model.predict_proba([text])[0, 1]),
            0.5,
            fit_seconds,
        )

    if "B" in args.runs:
        observations = zero_shot(
            validation, QWEN_CHAT_REVISION, device, args.max_tokens
        )
        record("B_qwen_zero_shot", observations, 0.5, 0.0)

    if "C" in args.runs:
        features, validation_features, timings, feature_seconds = frozen_features(
            train,
            validation,
            QWEN_BASE_REVISION,
            device,
            args.max_tokens,
            args.batch_size,
        )
        start = perf_counter()
        head = LogisticRegression(max_iter=1000).fit(features, labels)
        fit_seconds = feature_seconds + perf_counter() - start
        joblib.dump(head, args.output / "frozen_qwen_head.joblib")
        observations = []
        head.predict_proba(validation_features[:1])
        for embedding, (elapsed, length, truncated) in zip(
            validation_features, timings
        ):
            start = perf_counter()
            score = head.predict_proba(embedding[None, :])[0, 1]
            observations.append(
                (
                    float(score),
                    elapsed + (perf_counter() - start) * 1000,
                    length,
                    truncated,
                )
            )
        record("C_qwen_frozen_head", observations, 0.5, fit_seconds)


if __name__ == "__main__":
    main()
