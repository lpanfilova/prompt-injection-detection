import pandas as pd
import pytest

from evaluation.src.data_loader import audit_splits, load_splits, read_augmentation, validate_split


def test_clean_splits_preserve_text_labels_and_order(tmp_path, split_frame):
    paths = {}
    original = None
    for name in ("train", "val", "test"):
        frame = split_frame(name)
        if name == "test":
            frame.loc[0, "markdown"] = "  **Raw text**\n"
            frame.loc[0, "domain"] = " DOCS.EXAMPLE.TEST. "
            frame["pair_id"] = pd.Series([41, 41, None, 42], dtype="Int64")
            original = frame.copy()
        paths[name] = tmp_path / f"{name}.parquet"
        frame.to_parquet(paths[name], index=False)
    splits, audit = load_splits(paths)
    assert not audit.has_leakage
    assert audit.splits["test"] == {"n_samples": 4, "class_counts": {"0": 2, "1": 2}, "unpaired_rows": 1}
    assert splits["test"]["markdown"].tolist() == original["markdown"].tolist()
    assert splits["test"]["label"].tolist() == original["label"].tolist()
    assert splits["test"]["entry_id"].tolist() == original["entry_id"].tolist()
    assert splits["test"]["domain"].iloc[0] == "docs.example.test"
    assert splits["test"]["pair_id"].tolist() == ["41", "41", None, "42"]
    assert "unpaired rows" in audit.warnings[0]


@pytest.mark.parametrize(
    ("column", "value", "row"),
    [("label", 2, 0), ("label", "1", 0), ("label", None, 0), ("label", True, 0),
     ("markdown", "  ", 1), ("html", None, 1), ("entry_id", [], 0),
     ("pair_id", ["invalid", "list"], 0), ("domain", "https://example.test/a", 1),
     ("domain", "docs.example.test:443", 1), ("domain", "docs.example.test?query=1", 1),
     ("attack_type", None, 1)],
)
def test_invalid_values_have_actionable_errors(split_frame, column, value, row):
    frame = split_frame("test").astype({column: object})
    frame.at[row, column] = value
    with pytest.raises(ValueError, match=rf"{column!r}.*rows {row}"):
        validate_split(frame, "test fixture")


def test_missing_column_empty_split_and_duplicates(split_frame):
    frame = split_frame("test")
    with pytest.raises(ValueError, match="missing required columns: html"):
        validate_split(frame.drop(columns="html"), "test fixture")
    with pytest.raises(ValueError, match="is empty"):
        validate_split(frame.iloc[:0], "test fixture")
    frame.loc[1, "entry_id"] = f" {frame.loc[0, 'entry_id']}"
    with pytest.raises(ValueError, match="duplicate entry IDs"):
        validate_split(frame, "test fixture")


def test_leakage_checks_every_pair_of_splits_and_both_formats(split_frame):
    names = ("train", "val", "test")
    frames = {name: split_frame(name) for name in names}
    frames["val"].loc[0, "pair_id"] = frames["train"].loc[0, "pair_id"]
    frames["test"].loc[0, "entry_id"] = frames["val"].loc[1, "entry_id"]
    frames["test"].loc[1, "markdown"] = frames["train"].loc[0, "markdown"]
    frames["test"].loc[2, "html"] = frames["train"].loc[1, "html"]
    frames["test"].loc[3, "html"] = frames["val"].loc[0, "markdown"]
    audit = audit_splits({name: validate_split(frame, name) for name, frame in frames.items()})
    checks = {tuple(check["splits"]): check["unique_overlaps"] for check in audit.leakage_checks}
    assert audit.has_leakage
    assert checks[("train", "val")]["pair_id"] == 1
    assert checks[("train", "test")]["markdown"] == 1
    assert checks[("train", "test")]["html"] == 1
    assert checks[("val", "test")]["entry_id"] == 1
    assert checks[("val", "test")]["cross_format"] == 1


def test_augmentation_coverage_handles_labeled_benign_and_missing_values(tmp_path):
    path = tmp_path / "inventory.csv"
    path.write_text(
        "domain,attack_type,label\n DOCS.EXAMPLE.TEST. ,,0\nnew.example.test,New Marker,1\n, ,1\n",
        encoding="utf-8",
    )
    coverage = read_augmentation(path)
    assert coverage.rows == 3
    assert coverage.domains == {"docs.example.test", "new.example.test"}
    assert coverage.attack_types == {"new marker"}
    assert not coverage.domains_complete and not coverage.attack_types_complete
    path.write_text("domain,attack_type,label\nnew.example.test,,0\n", encoding="utf-8")
    complete = read_augmentation(path)
    assert complete.domains_complete and complete.attack_types_complete
    assert not complete.attack_types


def test_optional_augmentation_evidence_audits_test_and_validation(tmp_path, split_frame):
    splits = {name: validate_split(split_frame(name), name) for name in ("train", "val", "test")}
    path = tmp_path / "inventory.csv"
    evidence = splits["train"].iloc[[0, 1]].copy().reset_index(drop=True)
    evidence.loc[0, "pair_id"] = splits["test"].loc[0, "pair_id"]
    evidence.loc[0, "markdown"] = splits["test"].loc[0, "html"]
    evidence.loc[1, "html"] = splits["val"].loc[1, "html"]
    evidence.to_csv(path, index=False)
    audit = audit_splits(splits, [("Augmented model", str(path), read_augmentation(path))])
    assert not any(check["has_overlap"] for check in audit.leakage_checks)
    assert audit.has_leakage
    augmented, = audit.as_dict()["augmentation_checks"]
    assert augmented["status"] == "checked" and augmented["evidence_rows"]["pair_id"] == 2
    by_split = {row["splits"][1]: row["unique_overlaps"] for row in augmented["checks"]}
    assert by_split["test"]["pair_id"] == 1
    assert by_split["test"]["cross_format"] == 1
    assert by_split["val"]["html"] == 1

    evidence[["domain", "attack_type"]].to_csv(path, index=False)
    audit = audit_splits(splits, [("Augmented model", str(path), read_augmentation(path))])
    assert not audit.has_leakage
    assert audit.augmentation_checks[0]["status"] == "unavailable"
    assert "could not be checked" in audit.warnings[0]
