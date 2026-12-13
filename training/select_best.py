"""Pick the best classical model on validation and build the ``v1`` model folder (task P2-05).

Usage::

    python -m training.select_best --experiments training/results/experiments.csv --family classical
    python -m training.select_best --family classical --tag v1 --name v1           # only rows run on splits/v1
    python -m training.select_best --family classical --name v1 --push             # also upload (needs the repo)

**Ranking (PLAN section 7.4):** validation recall at 1% FPR (higher wins),
then validation PR-AUC (higher wins), then 95th-percentile latency (lower
wins), then the run id, so the choice is deterministic. Only rows with
validation results compete; cross-validation trial rows written by
``training.tune`` have none, so they are skipped automatically. ``--family
classical`` means the scikit-learn models (``family`` ``sklearn`` or
``classical``) other than the keyword baseline, which is not a trained model.

**Building ``v1``:** the winner's model folder (``model.joblib`` +
``model_card.json``) is looked up under ``training/artifacts/models/tuning/``
and ``training/artifacts/models/classical/`` and copied to
``training/artifacts/models/<name>/``. The card is rewritten with
``name``/``version`` set to ``<name>`` and ``params.source_run_id`` set to the
winner. Everything else (threshold, ``train_manifest_sha``, validation metrics)
comes from the source card, because the copied model is the same fitted
pipeline. With ``--refit`` (or when no folder is found), the winner is refitted
from its ``params_json`` on ``--data`` instead; its threshold is fixed again on
validation, and ``train_manifest_sha`` is the data manifest's hash (or the
training file's, when there is no manifest).

A ranking file ``training/results/selection_<name>.json`` (ids and metrics
only) records the decision. Nothing is uploaded without ``--push``, which needs
``HF_MODEL_REPO`` and an existing repo (no repo is ever created). The test
split is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from training.data_sources import REPO_ROOT

DEFAULT_EXPERIMENTS = REPO_ROOT / "training" / "results" / "experiments.csv"
"""The shared experiments log."""

MODEL_ROOTS = (REPO_ROOT / "training" / "artifacts" / "models" / "tuning",
               REPO_ROOT / "training" / "artifacts" / "models" / "classical")
"""Where ``training.tune`` and ``training.train`` save model folders, searched in this order."""

FAMILY_ALIASES = {"classical": {"sklearn", "classical"}, "sklearn": {"sklearn", "classical"}}
"""``--family`` values and the ``experiments.csv`` families they cover."""

EXCLUDED_MODELS = {"keyword"}
"""Baselines that never become ``v1``."""


def log(message: str) -> None:
    """Print a progress line immediately."""
    print(message, flush=True)


def read_experiments(path: str | Path) -> pd.DataFrame:
    """Read ``experiments.csv`` with numeric metric columns (empty cells become NaN)."""
    frame = pd.read_csv(path, dtype={"run_id": str, "family": str, "model": str})
    for column in ("cv_pr_auc", "val_recall_at_1fpr", "val_pr_auc", "p95_ms", "p50_ms", "threshold"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def candidates(frame: pd.DataFrame, family: str = "classical", tag: str | None = None,
               include_baselines: bool = False) -> pd.DataFrame:
    """Rows that may win: the family's models with validation results, optionally from one data tag.

    Args:
        frame: ``experiments.csv`` as read by :func:`read_experiments`.
        family: ``classical``/``sklearn``, or any exact ``family`` value.
        tag: keep only run ids starting with ``<tag>-`` (such as ``v1`` or ``dev0``).
        include_baselines: also allow the keyword baseline.
    """
    families = FAMILY_ALIASES.get(family, {family})
    keep = frame["family"].isin(families) & frame["val_recall_at_1fpr"].notna()
    if not include_baselines:
        keep &= ~frame["model"].isin(EXCLUDED_MODELS)
    if tag:
        keep &= frame["run_id"].str.startswith(f"{tag}-")
    return frame[keep]


def rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by PLAN 7.4: recall@1%FPR desc, PR-AUC desc, p95 latency asc, run id asc.

    Missing PR-AUC or latency sorts last within a tie.
    """
    ranked = frame.assign(
        _recall=frame["val_recall_at_1fpr"].fillna(-1.0),
        _pr_auc=frame["val_pr_auc"].fillna(-1.0),
        _p95=frame["p95_ms"].fillna(float("inf")),
    )
    ranked = ranked.sort_values(["_recall", "_pr_auc", "_p95", "run_id"],
                                ascending=[False, False, True, True], kind="mergesort")
    return ranked.drop(columns=["_recall", "_pr_auc", "_p95"]).reset_index(drop=True)


def pick_best(frame: pd.DataFrame, family: str = "classical", tag: str | None = None,
              include_baselines: bool = False) -> pd.Series:
    """Return the winning row (see :func:`rank`).

    Raises:
        SystemExit: if no row has validation results.
    """
    pool = candidates(frame, family, tag, include_baselines)
    if pool.empty:
        raise SystemExit(f"No {family} rows with validation results" + (f" for tag {tag!r}" if tag else ""))
    return rank(pool).iloc[0]


def find_model_folder(run_id: str, roots=MODEL_ROOTS) -> Path | None:
    """Return the first ``<root>/<run_id>`` that holds ``model.joblib`` and ``model_card.json``."""
    for root in roots:
        folder = Path(root) / run_id
        if (folder / "model.joblib").is_file() and (folder / "model_card.json").is_file():
            return folder
    return None


def copy_as(source: Path, target: Path, name: str, run_id: str) -> Path:
    """Copy a model folder to ``target`` and rename it in the card.

    The card keeps the source's threshold, metrics and ``train_manifest_sha``,
    and gains ``params.source_run_id``.
    """
    from training.model_card import read_model_card, write_model_card

    card = read_model_card(source)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copy2(source / "model.joblib", target / "model.joblib")
    params = {**(card.get("params") or {}), "source_run_id": run_id}
    write_model_card(
        target, name=name, version=name, family=card["family"], view=card["view"],
        threshold=card["threshold"], threshold_policy=card["threshold_policy"],
        train_manifest_sha=card["train_manifest_sha"], val_metrics=card["val_metrics"], params=params,
    )
    return target


def refit_as(row: pd.Series, target: Path, name: str, data: str, max_pairs: int, n_jobs: int) -> Path:
    """Refit the winner from its ``params_json`` on ``data`` and save it as ``target``."""
    from training.data_sources import load_splits
    from training.tune import refit_from_params

    params = json.loads(row["params_json"])
    split = load_splits(data, max_pairs, 0, int(params.get("seed", 42)))
    return refit_from_params(params, split, target, name=name, source_run_id=str(row["run_id"]), n_jobs=n_jobs)


def write_selection(path: Path, ranked: pd.DataFrame, winner: pd.Series, name: str, model_dir: Path) -> Path:
    """Write the ranking (ids and metrics only) and the decision to a JSON file."""
    columns = [c for c in ("run_id", "model", "features", "view", "augmentation", "cv_pr_auc",
                           "val_recall_at_1fpr", "val_pr_auc", "p95_ms", "threshold") if c in ranked.columns]
    table = ranked[columns].astype(object).where(ranked[columns].notna(), None).to_dict(orient="records")
    from training.model_card import git_sha

    payload = {"name": name, "winner": str(winner["run_id"]), "model_dir": str(model_dir),
               "policy": "val recall@1%FPR desc, then val PR-AUC desc, then p95 latency asc (PLAN 7.4)",
               "git_sha": git_sha(), "ranking": table}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def push_model(model_dir: Path, name: str, repo: str | None = None) -> str:
    """Upload ``model_dir`` to ``<repo>/<name>`` (the repo must already exist; none is created)."""
    from huggingface_hub import HfApi

    from training.model_card import read_model_card

    repo = repo or os.environ.get("HF_MODEL_REPO")
    if not repo:
        raise SystemExit("--push needs --repo or HF_MODEL_REPO (set it in .env)")
    card = read_model_card(model_dir)
    HfApi(token=os.environ.get("HF_TOKEN") or None).upload_folder(
        repo_id=repo, repo_type="model", folder_path=str(model_dir), path_in_repo=name,
        commit_message=f"Publish {name} from {card['params'].get('source_run_id')} (git {card['git_sha'][:12]})",
    )
    uri = f"hf://{repo}/{name}"
    log(f"Uploaded {model_dir} -> {uri}")
    return uri


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.select_best",
        description="Rank models on validation (recall@1%%FPR, then PR-AUC, then p95 latency; PLAN 7.4), "
        "copy (or refit) the winner into training/artifacts/models/<name>/ with a renamed model card, "
        "and record the ranking. Nothing is uploaded without --push. The test split is never read.",
    )
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS,
                        help="experiments.csv to rank (default: training/results/experiments.csv)")
    parser.add_argument("--family", default="classical",
                        help="classical (= sklearn models without the keyword baseline) or an exact family")
    parser.add_argument("--tag", help="only rows whose run id starts with '<tag>-', such as v1 or dev0")
    parser.add_argument("--include-baselines", action="store_true", help="let the keyword baseline compete")
    parser.add_argument("--name", default="v1", help="published model name and output folder (default: v1)")
    parser.add_argument("--out", type=Path, help="output model folder (default: training/artifacts/models/<name>)")
    parser.add_argument("--model-roots", help="comma-separated folders holding <run_id>/ model folders "
                        "(default: training/artifacts/models/tuning,training/artifacts/models/classical)")
    parser.add_argument("--refit", action="store_true",
                        help="refit the winner from its params_json on --data instead of copying its folder")
    parser.add_argument("--data", default="auto", help="data for --refit (auto, dev, fixture, a folder, splits/<name>)")
    parser.add_argument("--max-pairs", type=int, default=0, help="training pairs for --refit (0 = all)")
    parser.add_argument("--n-jobs", type=int, default=4, help="worker processes for --refit hashing")
    parser.add_argument("--selection", type=Path,
                        help="ranking JSON (default: training/results/selection_<name>.json)")
    parser.add_argument("--dry-run", action="store_true", help="print the ranking and the winner only")
    parser.add_argument("--push", action="store_true",
                        help="upload the folder to <HF_MODEL_REPO>/<name> (the repo must exist)")
    parser.add_argument("--repo", help="model repo for --push (default: HF_MODEL_REPO)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Command-line entry point: rank, build the model folder, optionally push."""
    from training.train import load_dotenv

    args = parse_args(argv)
    load_dotenv()
    frame = read_experiments(args.experiments)
    ranked = rank(candidates(frame, args.family, args.tag, args.include_baselines))
    if ranked.empty:
        raise SystemExit(f"No {args.family} rows with validation results in {args.experiments}")
    winner = ranked.iloc[0]
    for position, row in ranked.head(10).iterrows():
        log(f"{position + 1:>2}. {row['run_id']}: recall@1%FPR={row['val_recall_at_1fpr']:.4f} "
            f"PR-AUC={row['val_pr_auc']:.4f} p95={row['p95_ms']}ms")
    log(f"Winner: {winner['run_id']}")
    result: dict[str, Any] = {"winner": str(winner["run_id"]), "model_dir": None, "uri": None}
    if args.dry_run:
        return result
    target = args.out or REPO_ROOT / "training" / "artifacts" / "models" / args.name
    roots = [Path(r) for r in args.model_roots.split(",")] if args.model_roots else MODEL_ROOTS
    source = None if args.refit else find_model_folder(str(winner["run_id"]), roots)
    if source is not None:
        copy_as(source, target, args.name, str(winner["run_id"]))
        log(f"Copied {source} -> {target}")
    else:
        if not args.refit:
            log(f"No saved folder for {winner['run_id']}; refitting it on --data {args.data}")
        refit_as(winner, target, args.name, args.data, args.max_pairs, args.n_jobs)
        log(f"Refitted {winner['run_id']} -> {target}")
    selection = args.selection or REPO_ROOT / "training" / "results" / f"selection_{args.name}.json"
    write_selection(selection, ranked, winner, args.name, target)
    log(f"Ranking written to {selection}")
    result["model_dir"] = str(target)
    if args.push:
        result["uri"] = push_model(target, args.name, args.repo)
    return result


if __name__ == "__main__":
    main()
