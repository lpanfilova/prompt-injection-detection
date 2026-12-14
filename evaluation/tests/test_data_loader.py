import pandas as pd
import pytest

from evaluation.src.data_loader import audit_splits, load_splits, read_augmentation, validate_split


@pytest.mark.parametrize("infer_string", [False, True])
def test_clean_splits_preserve_text_labels_and_order(tmp_path, split_frame, infer_string):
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
    with pd.option_context("future.infer_string", infer_string):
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


def test_team_domain_categories_projection_and_group_overlap(tmp_path, split_frame, monkeypatch):
    """Audit both raw views and group columns while retaining the model's view."""
    import evaluation.src.data_loader as loader

    reads = []
    iter_batches = loader.parquet.ParquetFile.iter_batches

    def read_selected(source, **kwargs):
        """Record the actual Parquet projection."""
        reads.append(kwargs["columns"])
        assert kwargs["use_threads"] is False
        return iter_batches(source, **kwargs)

    monkeypatch.setattr(loader.parquet.ParquetFile, "iter_batches", read_selected)
    monkeypatch.setattr(loader, "AUDIT_BATCH_ROWS", 2)
    paths = {}
    frames = {}
    for name in ("train", "val"):
        frame = split_frame(name)
        frame["domain"] = " Social_Media "
        frame["title"] = ["Shared template", f"{name} 2", f"{name} 3", f"{name} 4"]
        frame["screenshot"] = b"unused fixture"
        frame.loc[3, "html"] = "Shared HTML in the second batch"
        frame.loc[2, "markdown"] = f"pre{name}post"
        paths[name] = tmp_path / f"{name}.parquet"
        frame.to_parquet(paths[name], index=False)
        frames[name] = validate_split(frame, name, text_columns=("markdown",))
    limits = [("markdown", 8)]
    splits, audit = load_splits(paths, text_columns=("markdown",), scoring_split="val", clip_limits=limits)
    assert reads and all("screenshot" not in columns for columns in reads)
    assert set(splits["val"]["domain"]) == {"social_media"}
    assert "markdown" not in splits["train"] and "html" not in splits["train"]
    assert "html" not in splits["val"]
    assert splits["val"]["markdown"].tolist() == frames["val"]["markdown"].tolist()
    assert audit.as_dict() == audit_splits(frames, clip_limits=limits).as_dict()
    matches = audit.leakage_checks[0]["unique_overlaps"]
    assert matches["title"] == matches["html"] == matches["markdown_clipped_8"] == 1


def test_streaming_split_detects_duplicate_ids_across_batches(tmp_path, split_frame, monkeypatch):
    """Reject normalized duplicates that could pass individual batch validation."""
    import evaluation.src.data_loader as loader

    monkeypatch.setattr(loader, "AUDIT_BATCH_ROWS", 2)
    path = tmp_path / "val.parquet"
    frame = split_frame("val")
    frame.loc[3, "entry_id"] = f" {frame.loc[0, 'entry_id']} "
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="duplicate entry IDs"):
        load_splits({"val": path}, scoring_split="val")


def test_team_augmented_training_file_counts_only_extra_rows_and_checks_sources(tmp_path, split_frame, monkeypatch):
    """Combine augmentation evidence from batches with original and derived pages."""
    import evaluation.src.data_loader as loader

    monkeypatch.setattr(loader, "AUDIT_BATCH_ROWS", 2)
    splits = {name: validate_split(split_frame(name), name) for name in ("train", "val")}
    original = split_frame("train")
    original["augmentation"] = "none"
    original["source_entry_id"] = pd.Series([None] * len(original), dtype="string")
    additional = split_frame("augmented")
    additional["augmentation"] = "wrapping"
    additional["source_entry_id"] = splits["val"]["entry_id"].astype("string")
    path = tmp_path / "train_augmented.parquet"
    pd.concat([original, additional]).to_parquet(path, index=False)
    inventory = read_augmentation(path)
    assert inventory.total_rows == 8 and inventory.rows == 4
    assert inventory.domains_complete and inventory.attack_types_complete
    assert inventory.evidence_rows["entry_id"] == 8
    audit = audit_splits(splits, [("Augmented model", str(path), inventory)])
    check, = audit.augmentation_checks[0]["checks"]
    assert check["unique_overlaps"]["source_entry_id"] == 4 and audit.has_leakage


def test_pilot_audits_exact_overlap_after_its_saved_character_limit(split_frame):
    splits = {name: split_frame(name) for name in ("train", "val")}
    for split, middle in (("train", "one"), ("val", "two")):
        splits[split].loc[0, "markdown"] = f"pre{middle}post"
    frames = {name: validate_split(frame, name) for name, frame in splits.items()}
    assert not audit_splits(frames).has_leakage
    audit = audit_splits(frames, clip_limits=[("markdown", 8)])
    assert audit.has_leakage and audit.leakage_checks[0]["unique_overlaps"]["markdown_clipped_8"] == 1
