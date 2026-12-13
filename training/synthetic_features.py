"""Write a synthetic Qwen feature run folder in the real on-disk format (tests and dry runs).

The real features (``python -m training.qwen_embed``) come from gated
BrowseSafe++ pages and are produced overnight on a GPU. To build and test the
head (P2-07) without them, this module writes random vectors with the same
layout: ``qwen.json``, ``shards/<split>/shard-*.parquet`` (written by
:func:`training.qwen_embed.write_shard`), ``index.parquet`` and the
consolidated ``last/`` and ``mean/`` files (:func:`training.qwen_features.consolidate`).

Each pair shares a base vector (twins look alike, as real twins do), and the
injected page adds a small shift along a fixed direction, so a head can learn
the label but not perfectly. No page text is involved.

Usage::

    python -m training.synthetic_features --out /tmp/qwen_synth --pairs 1000 --val-pairs 1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.qwen_encoder import DEFAULT_QWEN_CONFIG, QWEN_FILE
from training.qwen_features import consolidate


def make_split(split: str, n_pairs: int, hidden_size: int, signal: float, rng: np.random.Generator,
               direction: np.ndarray) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build the index rows and ``last``/``mean`` vectors of one synthetic split.

    Returns:
        ``(meta, {"last": (2n, h), "mean": (2n, h)})`` with both pages of every pair.
    """
    rows, last, mean = [], [], []
    for index in range(n_pairs):
        pair = f"{split}-pair{index:05d}"
        base = rng.standard_normal(hidden_size).astype(np.float32)
        for label in (0, 1):
            noise = 0.5 * rng.standard_normal(hidden_size).astype(np.float32)
            vector = base + noise + label * signal * direction
            n_page = int(rng.integers(200, 8000))
            rows.append({"entry_id": f"{pair}_{'malicious' if label else 'benign'}", "pair_id": pair,
                         "split": split, "label": label, "n_tokens": min(n_page + 1, 4096),
                         "n_page_tokens": n_page, "truncated": n_page + 1 > 4096,
                         "text_sha": f"synthetic-{pair}-{label}"})
            last.append(vector)
            mean.append(0.5 * vector + 0.5 * rng.standard_normal(hidden_size).astype(np.float32))
    return pd.DataFrame(rows), {"last": np.stack(last), "mean": np.stack(mean)}


def write_synthetic_features(run_dir: str | Path, train_pairs: int = 200, val_pairs: int = 100,
                             test_pairs: int = 0, hidden_size: int = 32, signal: float = 0.6,
                             chunk: int = 64, seed: int = 42, tag: str = "synthetic",
                             policy: str = "clip") -> Path:
    """Write a complete synthetic feature run folder.

    Args:
        run_dir: the folder to create, such as ``<tmp>/synthetic/clip4096-markdown``.
        train_pairs, val_pairs, test_pairs: pairs per split (a split with 0 pairs is not written).
        hidden_size: feature width (Qwen3.5-0.8B has 1024).
        signal: size of the label shift; larger is easier.
        chunk: pages per shard file, as in ``qwen_embed --chunk-size``.
        seed: random seed.
        tag: ``data.tag`` recorded in ``qwen.json`` (used in run ids).
        policy: ``clip`` or ``windows`` (recorded in ``qwen.json``).

    Returns:
        ``run_dir``.
    """
    from training.qwen_embed import write_shard

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(hidden_size).astype(np.float32)
    direction /= np.linalg.norm(direction)
    direction *= np.sqrt(hidden_size)
    pages = {}
    for split, n_pairs in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs)):
        if not n_pairs:
            continue
        meta, vectors = make_split(split, n_pairs, hidden_size, signal, rng, direction)
        pages[split] = len(meta)
        for begin in range(0, len(meta), chunk):
            part = slice(begin, begin + chunk)
            write_shard(run_dir, split, meta.iloc[part], {k: v[part] for k, v in vectors.items()})
    settings = {**DEFAULT_QWEN_CONFIG, "policy": policy, "view": "markdown", "dtype": "fp16",
                "poolings_saved": ["last", "mean"], "hidden_size": hidden_size,
                "data": {"source": "synthetic (training.synthetic_features)", "tag": tag,
                         "file_sha256": {"train": f"synthetic-seed{seed}"}, "seed": seed, "pages": pages}}
    (run_dir / QWEN_FILE).write_text(json.dumps(settings, indent=2) + "\n")
    consolidate(run_dir)
    return run_dir


def main(argv: list[str] | None = None) -> Path:
    """Command-line entry point: write a synthetic feature run folder and print its path."""
    parser = argparse.ArgumentParser(
        prog="python -m training.synthetic_features",
        description="Write a synthetic Qwen feature run folder (random vectors, real shard/index format) for "
        "dry runs of python -m training.train_head. Contains no page text and no BrowseSafe++ data.")
    parser.add_argument("--out", type=Path, required=True, help="run folder to create")
    parser.add_argument("--pairs", type=int, default=1000, help="training pairs (default 1000)")
    parser.add_argument("--val-pairs", type=int, default=1000, help="validation pairs (default 1000)")
    parser.add_argument("--test-pairs", type=int, default=0, help="test pairs (default 0)")
    parser.add_argument("--hidden-size", type=int, default=1024, help="feature width (default 1024, as Qwen3.5-0.8B)")
    parser.add_argument("--signal", type=float, default=0.05, help="label shift; larger is easier (default 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    args = parser.parse_args(argv)
    path = write_synthetic_features(args.out, args.pairs, args.val_pairs, args.test_pairs, args.hidden_size,
                                    args.signal, seed=args.seed)
    print(path)
    return path


if __name__ == "__main__":
    main()
