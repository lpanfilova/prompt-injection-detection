import json

import numpy as np
import pandas as pd
import pytest

from evaluation.src.data_loader import AugmentationCoverage, validate_split
from evaluation.src.error_analysis import ERROR_FIELDS, analyze_errors
from evaluation.src.experiments import analyze_experiments
from evaluation.src.model_loader import Prediction, parse_spec
from evaluation.src.robustness import analyze_exposure


def spec(tmp_path, name, score="predict_proba", augmentation="original", expected_rows=None):
    return parse_spec({
        "model_name": name, "model_path": "model.joblib", "input_column": "markdown",
        "feature_type": "word_tfidf", "augmentation": augmentation, "score_method": score,
        "augmentation_expected_rows": expected_rows,
    }, tmp_path)


def test_domain_and_attack_exposure_consider_inventory_and_validation(tmp_path, split_frame):
    train = validate_split(split_frame("train"), "train")
    val = split_frame("val")
    val.loc[1, ["domain", "attack_type"]] = ["val.example.test", "val marker"]
    val = validate_split(val, "val")
    test = split_frame("test", (1, 1, 1, 1, 0))
    test["domain"] = ["docs.example.test", "val.example.test", "new.example.test",
                      "extra.example.test", "extra.example.test"]
    test["attack_type"] = ["marker", "val marker", "new marker", "extra marker", None]
    test = validate_split(test, "test")
    prediction = Prediction(np.array([1, 0, 0, 1, 0]), np.array([0.8, 0.1, 0.2, 0.8, 0.1]), 0.0)
    augmented = spec(tmp_path, "Augmented", augmentation="augmented", expected_rows=1)
    inventory = AugmentationCoverage({"extra.example.test"}, {"extra marker"}, 1, True, True)

    domains, domain = analyze_exposure(test, prediction, augmented, train, val, "domain", inventory)
    by_domain = {item["group"]: item for item in domains}
    assert by_domain["extra.example.test"]["training_exposure"] == "seen"
    assert by_domain["val.example.test"]["training_exposure"] == "unseen"
    assert by_domain["val.example.test"]["seen_in_validation"]
    assert by_domain["val.example.test"]["false_positive_rate"] is None
    assert by_domain["val.example.test"]["roc_auc"] is None
    assert domain["cohorts"]["unseen"]["n_samples"] == 2
    assert domain["cohorts"]["unseen"]["n_groups_seen_in_validation"] == 1
    assert domain["unseen_in_training_and_validation"]["n_samples"] == 1
    assert domain["unseen_minus_seen"]["recall"] == -1.0

    attacks, attack = analyze_exposure(test, prediction, augmented, train, val, "attack_type", inventory)
    by_attack = {item["group"]: item for item in attacks}
    assert by_attack["extra marker"]["training_exposure"] == "seen"
    assert by_attack["new marker"]["false_negative_rate"] == 1.0
    assert "false_positive_rate" not in by_attack["new marker"]
    assert "roc_auc" not in by_attack["new marker"]
    assert attack["cohorts"]["seen"]["n_samples"] == 2
    assert attack["unseen_in_training_and_validation"]["n_samples"] == 1

    for kind in ("domain", "attack_type"):
        _, unknown = analyze_exposure(test, prediction, augmented, train, val, kind, inventory=None)
        assert unknown["cohorts"]["unseen"]["n_samples"] == 0
        assert unknown["cohorts"]["unknown"]["n_samples"] > 0
        assert "coverage is incomplete" in unknown["unseen_unavailable_reason"]
        assert unknown["unseen_minus_seen"]["recall"] is None


@pytest.mark.parametrize(("expected_rows", "reason"), [(None, "does not specify"), (2, "declares 2")])
def test_complete_looking_but_unverified_augmentation_cannot_establish_unseen(
    tmp_path, split_frame, expected_rows, reason,
):
    train = validate_split(split_frame("train"), "train")
    test = split_frame("test", (1, 1, 1))
    test["domain"] = ["docs.example.test", "listed.example.test", "missing.example.test"]
    test["attack_type"] = ["marker", "listed", "missing"]
    test = validate_split(test, "test")
    prediction = Prediction(np.array([1, 1, 0]), None, 0.0)
    model = spec(tmp_path, "Augmented", augmentation="augmented", expected_rows=expected_rows)
    inventory = AugmentationCoverage({"listed.example.test"}, {"listed"}, 1, True, True)
    for column in ("domain", "attack_type"):
        rows, analysis = analyze_exposure(test, prediction, model, train, train, column, inventory)
        groups = {row["group"]: row["training_exposure"] for row in rows}
        assert groups["listed.example.test" if column == "domain" else "listed"] == "seen"
        assert groups["missing.example.test" if column == "domain" else "missing"] == "unknown"
        assert analysis["cohorts"]["unseen"]["n_samples"] == 0
        assert reason in analysis["coverage_reason"]


def test_error_exports_confidence_repeated_mistakes_and_group_denominators(tmp_path, split_frame):
    frame = validate_split(split_frame("test"), "test")
    model1 = spec(tmp_path, "Probabilities")
    model2 = spec(tmp_path, "Margins", score="decision_function")
    predictions = {
        model1.model_name: Prediction(np.array([1, 0, 0, 1]), np.array([0.99, 0.04, 0.12, 0.79]), 0.0),
        model2.model_name: Prediction(np.array([1, 1, 0, 1]), np.array([8.0, 5.0, -4.0, 3.0]), 0.0),
    }
    domains, _ = analyze_exposure(frame, predictions[model1.model_name], model1, frame, frame, "domain", None)
    attacks, _ = analyze_exposure(frame, predictions[model1.model_name], model1, frame, frame, "attack_type", None)
    report = analyze_errors([model1, model2], frame, predictions, domains, attacks, tmp_path)
    assert list(report["false_positives"].columns) == list(ERROR_FIELDS)
    assert len(report["false_positives"]) == 2
    assert len(report["false_negatives"]) == 1
    assert report["high_confidence_errors"]["model_name"].tolist() == ["Probabilities", "Probabilities"]
    assert report["repeated_errors"]["entry_id"].tolist() == ["test-0", "test-0"]
    assert report["repeated_errors"]["models_misclassifying"].tolist() == [2, 2]
    assert report["repeated_errors"]["models_evaluated"].tolist() == [2, 2]
    counts = report["error_summary"].set_index("scope")
    assert counts.loc["domain", "n_samples"] == 4
    assert counts.loc["domain", "error_rate"] == 0.5
    assert counts.loc["attack_type", "positives"] == 2
    assert counts.loc["attack_type", "false_negative_rate"] == 0.5


def test_experiments_use_validation_and_match_other_fields(tmp_path):
    base = {
        "split": "validation", "model_family": "LR", "input_column": "markdown",
        "feature_type": "word_tfidf", "augmentation": "original",
        "comparison_group": "same-validation", "hyperparameters": '{"C": 1, "weight": null}',
    }
    rows = [
        dict(base, f1=0.5), dict(base, f1=0.7),
        dict(base, input_column="html", hyperparameters='{"weight": null, "C": 1}', f1=0.8),
        dict(base, input_column="html", comparison_group="alternative-validation", f1=0.99),
        dict(base, hyperparameters='{"C": 2, "weight": null}', f1=0.7),
        dict(base, split="test", f1="irrelevant"),
    ]
    path = tmp_path / "experiments.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    report, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert report["validation_rows"] == 5 and report["ignored_non_validation_rows"] == 1
    same_protocol = next(row for row in report["validation_f1_ranges"] if row["comparison_group"] == "same-validation")
    assert same_protocol == {"model_family": "LR", "comparison_group": "same-validation",
                             "n_trials": 4, "min_f1": 0.5, "max_f1": 0.8}
    match, = pairs.to_dict(orient="records")
    assert match["comparison"] == "markdown_vs_html"
    assert match["left_runs"] == 2 and match["right_runs"] == 1
    assert match["right_minus_left_f1"] == pytest.approx(0.2)
    details = report["matched_comparisons"]["markdown_vs_html"]
    assert details["unmatched_configurations"] == 2
    assert set(details["varying_fields_among_unmatched_configurations"]) == {"comparison_group", "hyperparameters"}
    assert sweeps["value"].tolist() == ["1", "2"]
    assert sweeps["mean_f1"].tolist() == pytest.approx([0.6, 0.7])


def test_bad_or_missing_experiments_write_empty_tables_with_reason(tmp_path):
    path = tmp_path / "experiments.csv"
    status, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert status["status"] == "skipped" and "does not exist" in status["reason"]
    assert pairs.empty and sweeps.empty
    path.write_text("split,f1\nvalidation,0.9\n", encoding="utf-8")
    status, _, _ = analyze_experiments(path, tmp_path)
    assert "missing required columns" in status["reason"]
    assert pd.read_csv(tmp_path / "matched_configurations.csv").empty
    assert pd.read_csv(tmp_path / "hyperparameter_sweeps.csv").empty


@pytest.mark.parametrize("line", [
    'validation,LR,markdown,word,original,{"C":1,"max_iter":100},0.8',
    'extra,validation,LR,markdown,word,original,bad,0.8',
])
def test_malformed_csv_alignment_is_explained_and_skipped(tmp_path, line):
    path = tmp_path / "malformed.csv"
    path.write_text("split,model_family,input_column,feature_type,augmentation,hyperparameters,f1\n"
                    + line + "\n", encoding="utf-8")
    report, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert report["status"] == "skipped"
    assert "line 2" in report["reason"] and "Quote fields containing commas" in report["reason"]
    assert pairs.empty and sweeps.empty


def test_team_validation_grid_normalizes_actual_planned_columns_and_keeps_cv_metrics(tmp_path):
    base = {
        "family": "classical", "model": "lr", "view": "markdown", "features": "word", "augmentation": "false",
        "params_json": '{"C":1}', "val_pr_auc": 0.78, "val_recall_at_1fpr": 0.2, "git_sha": "training",
        "n_val": 100, "split": "val",
    }
    rows = [dict(base, cv_pr_auc=0.76, val_f1=0.6),
            dict(base, cv_pr_auc=0.81, val_f1=0.7, view="html"),
            dict(base, cv_pr_auc=0.85, val_f1=0.75, params_json='{"C":2}'),
            dict(base, cv_pr_auc=0.99, val_f1=1.0, split="test")]
    path = tmp_path / "experiments.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    report, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert report["validation_rows"] == 3 and report["ignored_non_validation_rows"] == 1
    assert pairs.iloc[0]["right_minus_left_f1"] == pytest.approx(0.1)
    assert sweeps["mean_cv_pr_auc"].tolist() == pytest.approx([0.76, 0.85])
    assert pd.read_csv(tmp_path / "validation_results.csv")["val_recall_at_1fpr"].tolist() == [0.2] * 3


def test_public_pilot_metrics_are_not_used_for_validation_tuning(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text("run,rows,threshold,f1\nA_keyword,200,1.0,0.5\n", encoding="utf-8")
    report, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert report["status"] == "skipped" and "pilot scores" in report["reason"]
    assert pairs.empty and sweeps.empty


def test_native_cv_trials_do_not_enter_validation_matches(tmp_path):
    """Trainer CV scores remain usable when the native validation columns are blank."""
    common = {"family": "sklearn", "model": "logreg", "features": "word", "view": "markdown",
              "augmentation": "none", "git_sha": "revision", "n_train": 30}
    trainer_rows = []
    for value, score in ((0.1, 0.6), (1.0, 0.7)):
        trainer_rows.append(dict(common, val_f1=None, cv_pr_auc=score, params_json=json.dumps({
            "stage": "cv", "model_params": {"C": value}, "fold_pr_auc": [score], "data_tag": "dev0", "folds": 3,
        })))
    trainer_rows.append(dict(common, val_f1=0.8, cv_pr_auc=0.7, params_json=json.dumps({
        "stage": "refit", "model_params": {"C": 1.0}, "data_tag": "dev0",
    })))
    path = tmp_path / "native.csv"
    pd.DataFrame(trainer_rows).to_csv(path, index=False)
    report, pairs, sweeps = analyze_experiments(path, tmp_path)
    assert report["validation_rows"] == 1 and report["cv_trial_rows"] == 2
    assert pairs.empty and sweeps["parameter"].tolist() == ["model.C", "model.C"]
    assert sweeps["mean_cv_pr_auc"].tolist() == [0.6, 0.7] and sweeps["mean_f1"].isna().all()
