"""Tests for tuning (``training.tune``), per-fold feature selection and ``training.select_best``.

All data is synthetic (no BrowseSafe++ rows). The tests check that grouped
folds never split a pair or a shared-title group, that the cached per-fold
features equal a ``TfidfVectorizer`` fitted inside the fold, that trials
resume, that model selection follows PLAN 7.4 with its tie-breaks, and that
the ``v1`` folder loads with ``training.detector.load_detector``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from training import select_best, tune
from training.data_sources import synthetic_augmented, synthetic_frame
from training.detector import load_detector
from training.feature_selection import ColumnSelector, fold_matrices
from training.logs import EXPERIMENT_COLUMNS


def write_tuning_config(tmp_path: Path, **overrides) -> Path:
    """A small tuning config whose outputs all go under ``tmp_path``."""
    config = {
        "seed": 42, "n_jobs": 1, "data": "fixture", "folds": 3, "latency_sample": 3, "top_ngrams": 5,
        "search": {"logreg": [0.1, 10], "nb": [0.1], "svm": [0.1], "max_features": [50, 0], "min_df": [1, 2]},
        "paths": {"experiments": str(tmp_path / "experiments.csv"), "results": str(tmp_path / "results"),
                  "models": str(tmp_path / "models"), "runs": str(tmp_path / "runs"),
                  "top_ngrams": str(tmp_path / "ngrams")},
    }
    config.update(overrides)
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


# --------------------------------------------------------------------------- groups and folds


def test_folds_never_split_a_pair_or_a_shared_title():
    """GroupKFold on cv_groups keeps both pages of a pair, linked pairs and augmented copies together."""
    train = synthetic_frame(n_pairs=30)
    augmented = synthetic_augmented(train)
    # Pairs 0-2 share a title, pairs 3 and 4 share a benign task: each set must stay in one fold.
    links = pd.DataFrame({"pair_id": [f"syn{i:03d}" for i in range(30)],
                          "title": ["shared"] * 3 + [f"t{i}" for i in range(3, 30)],
                          "benign_task": ["", "", "", "task", "task"] + [""] * 25})
    groups = tune.cv_groups(augmented, links)
    folds = tune.make_folds(groups, 5)
    assert len(folds) == 5
    for train_index, held_index in folds:
        train_pairs = set(tune.group_keys(augmented.iloc[train_index]))
        held_pairs = set(tune.group_keys(augmented.iloc[held_index]))
        assert not train_pairs & held_pairs
        held_out = set(augmented.iloc[held_index]["pair_id"])
        for linked in ({"syn000", "syn001", "syn002"}, {"syn003", "syn004"}):
            assert linked <= held_out or not linked & held_out
    # Without links, groups are just pairs.
    assert len(np.unique(tune.cv_groups(train))) == 30


def test_grouping_links_read_only_grouping_columns(tmp_path):
    """Only pair ids and grouping columns are read from a split file; no text."""
    frame = synthetic_frame(n_pairs=6).assign(title=lambda f: f["pair_id"].str[:5])
    frame.to_parquet(tmp_path / "train.parquet")
    links = tune.grouping_links(tune.grouping_file(str(tmp_path)))
    assert list(links.columns) == ["pair_id", "title"]
    assert tune.grouping_links(None) is None


def test_fold_features_equal_a_vectorizer_fitted_inside_the_fold():
    """Selecting columns and IDF on fold rows of shared counts equals TfidfVectorizer on those rows."""
    texts = synthetic_frame(n_pairs=20)["markdown"].tolist()
    train_index, held_index = np.arange(0, 28), np.arange(28, 40)
    counter = CountVectorizer(ngram_range=(1, 2), min_df=1, dtype=np.float32)
    counts = counter.fit_transform(texts).tocsr()
    x_train, x_held = fold_matrices(counts, train_index, held_index, min_df=2, max_features=None)

    reference = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, norm="l2", dtype=np.float32)
    ref_train = reference.fit_transform([texts[i] for i in train_index])
    ref_held = reference.transform([texts[i] for i in held_index])
    # Same columns (by n-gram), same values.
    names = counter.get_feature_names_out()
    selector = ColumnSelector(min_df=2).fit(counts[train_index])
    ours = list(names[selector.columns_])
    assert sorted(ours) == sorted(reference.get_feature_names_out())
    order = [reference.vocabulary_[name] for name in ours]
    np.testing.assert_allclose(x_train.toarray(), ref_train[:, order].toarray(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(x_held.toarray(), ref_held[:, order].toarray(), rtol=1e-5, atol=1e-6)


def test_column_selector_max_features_keeps_most_frequent():
    """max_features keeps the columns with the largest total counts among those passing min_df."""
    from scipy import sparse

    counts = sparse.csr_matrix(np.array([[5, 1, 0, 2], [5, 1, 1, 2], [0, 1, 0, 2]], dtype=np.float32))
    selector = ColumnSelector(min_df=2, max_features=2).fit(counts)
    assert list(selector.columns_) == [0, 3]
    assert selector.transform(counts).shape == (3, 2)


# --------------------------------------------------------------------------- trials


def test_expand_trials_full_grid_and_random_subset():
    """The wider LR grid gives 24 trials; max_trials samples a stable subset."""
    full = tune.expand_trials(["logreg-char-html-none"], tune.DEFAULT_SEARCH)
    assert len(full) == 24 and len({t.trial_id("v1") for t in full}) == 24
    assert {t.value for t in full} == {0.1, 1, 10, 100, 300, 1000}
    some = tune.expand_trials(["nb-word-markdown-none"], tune.DEFAULT_SEARCH, max_trials=5)
    again = tune.expand_trials(["nb-word-markdown-none"], tune.DEFAULT_SEARCH, max_trials=5)
    assert len(some) == 5 and some == again
    assert full[0].trial_id("v1") == "v1-tune-logreg-char-html-none-mf50k-md2-C0.1"
    with pytest.raises(ValueError):
        tune.parse_config_name("keyword-rules-html-none")


def test_tune_end_to_end_resumes_and_builds_v1(tmp_path, capsys):
    """Trials and refits are logged, a rerun skips them, and select_best builds a loadable v1."""
    config = write_tuning_config(tmp_path)
    configs = "logreg-word-markdown-none,nb-char-html-none"
    out = tune.main(["--config", str(config), "--configs", configs, "--no-tensorboard"])
    experiments = pd.read_csv(tmp_path / "experiments.csv")
    assert tuple(experiments.columns) == EXPERIMENT_COLUMNS
    trials = experiments[experiments["run_id"].str.contains("-tune-")]
    refits = experiments[experiments["run_id"].str.contains("-tuned-")]
    assert len(trials) == 8 + 4 and trials["cv_pr_auc"].notna().all() and trials["val_pr_auc"].isna().all()
    assert len(refits) == 2 and refits["val_fpr"].max() <= 0.01 and refits["cv_pr_auc"].notna().all()
    params = json.loads(trials.iloc[0]["params_json"])
    assert params["stage"] == "cv" and len(params["fold_pr_auc"]) == 3
    assert (tmp_path / "results" / "fixture-tuned-nb-char-html-none" / "predictions.csv").is_file()
    assert (tmp_path / "ngrams" / "top_ngrams_fixture-tuned-logreg-word-markdown-none.json").is_file()
    summary = json.loads((tmp_path / "results" / "fixture-tune" / "summary.json").read_text())["runs"][-1]
    assert summary["n_trials"] == 12 and summary["cv"]["trials"]
    assert len(out["rows"]) == 14

    # Resume: nothing new runs, nothing is duplicated.
    again = tune.main(["--config", str(config), "--configs", configs, "--no-tensorboard"])
    assert again["rows"] == [] and "0 to run" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "experiments.csv")) == 14

    # A partly finished run only runs the missing trials.
    frame = pd.read_csv(tmp_path / "experiments.csv")
    dropped = frame["run_id"].str.contains("-tune-nb-")
    frame[~dropped].to_csv(tmp_path / "experiments.csv", index=False)
    resumed = tune.main(["--config", str(config), "--configs", configs, "--no-tensorboard", "--stage", "cv"])
    assert len(resumed["rows"]) == int(dropped.sum())

    # select_best copies the winner into v1, renamed, and it loads.
    result = select_best.main(["--experiments", str(tmp_path / "experiments.csv"), "--tag", "fixture",
                               "--model-roots", str(tmp_path / "models"), "--out", str(tmp_path / "v1"),
                               "--selection", str(tmp_path / "selection.json")])
    detector = load_detector(tmp_path / "v1")
    assert detector.card["name"] == "v1" and detector.card["params"]["source_run_id"] == result["winner"]
    assert 0 <= detector.threshold <= 1 and detector.card["train_manifest_sha"]
    assert detector.score(["# a page"]).shape == (1,)
    assert json.loads((tmp_path / "selection.json").read_text())["winner"] == result["winner"]


def test_top_configs_ignore_tuning_rows_and_other_tags(tmp_path):
    """Only comparison rows of the requested tag are ranked."""
    rows = [
        {"run_id": "v1-nb-word-markdown-none", "family": "sklearn", "model": "nb", "val_recall_at_1fpr": 0.5,
         "val_pr_auc": 0.8, "p95_ms": 5},
        {"run_id": "v1-logreg-char-html-none", "family": "sklearn", "model": "logreg",
         "val_recall_at_1fpr": 0.6, "val_pr_auc": 0.9, "p95_ms": 50},
        {"run_id": "v1-tuned-svm-char-html-none", "family": "sklearn", "model": "svm",
         "val_recall_at_1fpr": 0.9, "val_pr_auc": 0.95, "p95_ms": 50},
        {"run_id": "v1-keyword-rules-html-none", "family": "sklearn", "model": "keyword",
         "val_recall_at_1fpr": 0.95, "val_pr_auc": 0.9, "p95_ms": 1},
        {"run_id": "dev0-svm-word-html-none", "family": "sklearn", "model": "svm",
         "val_recall_at_1fpr": 0.99, "val_pr_auc": 0.99, "p95_ms": 1},
    ]
    path = tmp_path / "experiments.csv"
    pd.DataFrame(rows).reindex(columns=EXPERIMENT_COLUMNS).to_csv(path, index=False)
    assert tune.top_configs(path, "v1", 5) == ["logreg-char-html-none", "nb-word-markdown-none"]
    assert tune.comparison_tag("v1-mp200-vp20") == "v1"
    with pytest.raises(SystemExit):
        tune.top_configs(path, "sample", 3)


# --------------------------------------------------------------------------- selection


def _frame(rows: list[dict]) -> pd.DataFrame:
    """Build an experiments frame with the contract columns."""
    return pd.DataFrame(rows).reindex(columns=EXPERIMENT_COLUMNS)


def test_selection_ranking_and_tie_breaks():
    """Recall@1%FPR wins; ties go to PR-AUC, then lower p95 latency; trials and keyword never win."""
    frame = _frame([
        {"run_id": "v1-a", "family": "sklearn", "model": "nb", "val_recall_at_1fpr": 0.8, "val_pr_auc": 0.90,
         "p95_ms": 5},
        {"run_id": "v1-b", "family": "sklearn", "model": "svm", "val_recall_at_1fpr": 0.8, "val_pr_auc": 0.95,
         "p95_ms": 50},
        {"run_id": "v1-c", "family": "sklearn", "model": "logreg", "val_recall_at_1fpr": 0.8,
         "val_pr_auc": 0.95, "p95_ms": 20},
        {"run_id": "v1-tune-x", "family": "sklearn", "model": "logreg", "cv_pr_auc": 0.99},
        {"run_id": "v1-keyword", "family": "sklearn", "model": "keyword", "val_recall_at_1fpr": 0.99,
         "val_pr_auc": 0.99, "p95_ms": 1},
        {"run_id": "v1-laya", "family": "laya", "model": "laya", "val_recall_at_1fpr": 0.99,
         "val_pr_auc": 0.99, "p95_ms": 1},
        {"run_id": "dev0-z", "family": "sklearn", "model": "nb", "val_recall_at_1fpr": 0.9,
         "val_pr_auc": 0.99, "p95_ms": 1},
    ])
    for column in ("val_recall_at_1fpr", "val_pr_auc", "p95_ms", "cv_pr_auc"):
        frame[column] = pd.to_numeric(frame[column])
    assert select_best.pick_best(frame, tag="v1")["run_id"] == "v1-c"
    ranked = select_best.rank(select_best.candidates(frame, tag="v1"))
    assert list(ranked["run_id"]) == ["v1-c", "v1-b", "v1-a"]
    assert select_best.pick_best(frame)["run_id"] == "dev0-z"
    assert select_best.pick_best(frame, tag="v1", include_baselines=True)["run_id"] == "v1-keyword"
    with pytest.raises(SystemExit):
        select_best.pick_best(frame, tag="nothing")


def test_select_best_refits_when_no_folder(tmp_path):
    """Without a saved folder, the winner is refitted from params_json and still loads."""
    config = write_tuning_config(tmp_path, search={"logreg": [1], "max_features": [0], "min_df": [1]})
    tune.main(["--config", str(config), "--configs", "logreg-char-markdown-none", "--no-tensorboard",
               "--top-ngrams", "0"])
    select_best.main(["--experiments", str(tmp_path / "experiments.csv"), "--tag", "fixture",
                      "--model-roots", str(tmp_path / "nowhere"), "--out", str(tmp_path / "v1"),
                      "--data", "fixture", "--n-jobs", "1", "--selection", str(tmp_path / "sel.json")])
    detector = load_detector(tmp_path / "v1")
    assert detector.card["name"] == "v1" and detector.card["params"]["stage"] == "refit"
    assert detector.predict(["<p>hello</p>"]).shape == (1,)


def test_cv_max_pairs_subsamples_cv_but_refits_on_everything(tmp_path):
    """--cv-max-pairs tags trial ids and cross-validates fewer pairs; the refit sees every training page."""
    config = write_tuning_config(tmp_path, search={"nb": [0.1], "max_features": [0], "min_df": [1]})
    out = tune.main(["--config", str(config), "--configs", "nb-word-markdown-none", "--no-tensorboard",
                     "--cv-max-pairs", "12", "--top-ngrams", "0"])
    trial, refit = out["rows"]
    assert trial["run_id"].startswith("fixture-cv12-tune-") and trial["n_train"] == 24
    assert refit["run_id"] == "fixture-tuned-nb-word-markdown-none" and refit["n_train"] > 24
    assert json.loads(refit["params_json"])["source_trial"] == trial["run_id"]


def test_existing_refit_is_replaced_for_new_cv_winner(tmp_path):
    """Extending a search can replace the saved model when its selected trial changes."""
    search = {"logreg": [1], "max_features": [0], "min_df": [1]}
    path = write_tuning_config(tmp_path, search=search)
    args = ["--config", str(path), "--configs", "logreg-char-html-none", "--top-ngrams", "0",
            "--no-tensorboard"]
    first = tune.main(args)["rows"][-1]
    assert json.loads(first["params_json"])["model_params"]["C"] == 1
    write_tuning_config(tmp_path, search={**search, "logreg": [10]})
    second = tune.main(args)["rows"][-1]
    assert second["run_id"] == first["run_id"]
    assert json.loads(second["params_json"])["model_params"]["C"] == 10
