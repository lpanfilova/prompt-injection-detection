"""Read and audit held-out data without interpreting webpage text."""

import csv
from dataclasses import dataclass, field
from hashlib import sha256
from ipaddress import IPv6Address
from itertools import combinations
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet

from .artifacts import PARQUET_SOURCE_KEY, SYNTHETIC, check_input_source

TEXT_COLUMNS = ("markdown", "html")
ID_COLUMNS = ("entry_id", "pair_id")
OVERLAP_COLUMNS = (*ID_COLUMNS, *TEXT_COLUMNS)
REQUIRED_COLUMNS = (*OVERLAP_COLUMNS, "label", "domain", "attack_type")


@dataclass
class DataAudit:
    splits: dict
    leakage_checks: list
    warnings: list
    augmentation_checks: list = field(default_factory=list)

    @property
    def has_leakage(self):
        return any(check["has_overlap"] for check in self.leakage_checks) or any(
            check["has_overlap"] for inventory in self.augmentation_checks for check in inventory["checks"]
        )

    def as_dict(self):
        return {
            "splits": self.splits,
            "has_leakage": self.has_leakage,
            "leakage_checks": self.leakage_checks,
            "augmentation_checks": self.augmentation_checks,
            "warnings": self.warnings,
        }


@dataclass
class AugmentationCoverage:
    domains: set
    attack_types: set
    rows: int
    domains_complete: bool
    attack_types_complete: bool
    overlap_values: dict = field(default_factory=dict)
    evidence_rows: dict = field(default_factory=dict)


def require_columns(frame, required, source):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}.")


def validate_values(series, valid, source, description):
    valid_rows = series.astype(object).map(valid).astype(bool)
    if not valid_rows.all():
        positions = ", ".join(str(value) for value in series.index[~valid_rows][:5])
        raise ValueError(
            f"{source}: {int((~valid_rows).sum())} invalid values in {series.name!r} "
            f"at zero-based rows {positions}. Expected {description}."
        )


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def is_missing(value):
    return pd.api.types.is_scalar(value) and pd.isna(value)


def is_blank(value):
    return is_missing(value) or (isinstance(value, str) and not value.strip())


def is_domain(value):
    if not is_text(value):
        return False
    hostname = value.strip().rstrip(".")
    if ":" in hostname:
        if any(char.isspace() or char in "/\\?#@" for char in hostname):
            return False
        try:
            IPv6Address(hostname)
        except ValueError:
            return False
        return True
    return all(
        part and part[0].isalnum() and part[-1].isalnum()
        and all(char.isalnum() or char == "-" for char in part)
        for part in hostname.split(".")
    )


def domain_key(text):
    hostname = text.strip().rstrip(".").lower()
    return IPv6Address(hostname).compressed if ":" in hostname else hostname


def attack_key(text):
    return text.strip().casefold()


def is_identifier(value):
    return is_text(value) or (isinstance(value, Integral) and not isinstance(value, bool))


def is_binary_label(value):
    return isinstance(value, Real) and not isinstance(value, bool) and value in (0, 1)


def validate_split(frame, source):
    require_columns(frame, REQUIRED_COLUMNS, source)
    if frame.empty:
        raise ValueError(f"{source} is empty. Supply at least one example.")
    frame = frame.loc[:, list(REQUIRED_COLUMNS)].reset_index(drop=True).copy()
    validate_values(frame["label"], is_binary_label, source, "numeric labels 0 or 1")
    validate_values(frame["entry_id"], is_identifier, source, "nonblank string or integer IDs")
    validate_values(frame["pair_id"], lambda v: is_missing(v) or is_identifier(v), source,
                    "nonblank string or integer IDs, or null for unpaired rows")
    for column in TEXT_COLUMNS:
        validate_values(frame[column], is_text, source, "nonblank raw text")
    validate_values(frame["domain"], is_domain, source, "nonblank hostnames")
    frame["label"] = frame["label"].astype("int8")
    malicious = frame["label"].eq(1)
    validate_values(frame.loc[malicious, "attack_type"], is_text, source,
                    "nonblank attack categories on malicious rows")
    validate_values(frame.loc[~malicious, "attack_type"],
                    lambda v: is_missing(v) or isinstance(v, str), source,
                    "text or null on benign rows")
    frame["entry_id"] = frame["entry_id"].astype(object).map(lambda v: str(v).strip())
    frame["pair_id"] = frame["pair_id"].astype(object).map(lambda v: None if is_missing(v) else str(v).strip())
    if frame["entry_id"].duplicated().any():
        raise ValueError(f"{source} has duplicate entry IDs. Give each row a unique entry_id.")
    frame["domain"] = frame["domain"].map(domain_key)
    frame["attack_type"] = frame["attack_type"].map(lambda v: attack_key(v) if is_text(v) else None)
    return frame


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream, strict=True)
        try:
            header = next(records, [])
            if not header or any(not name for name in header) or len(set(header)) != len(header):
                raise ValueError("CSV requires nonempty, unique column names.")
            rows = []
            for row in records:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV record ending on line {records.line_num} has {len(row)} fields. "
                        f"Expected {len(header)}. Quote fields containing commas."
                    )
                rows.append(row)
        except csv.Error as exc:
            raise ValueError(
                f"Malformed CSV near line {records.line_num} ({exc}). Quote fields containing commas."
            ) from exc
    return pd.DataFrame(rows, columns=header)


def read_table(path: Path, *, allow_synthetic=False):
    try:
        check_input_source(path, allow_synthetic=allow_synthetic)
        if path.suffix.lower() == ".csv":
            frame = read_csv(path)
            if "data_source" in frame:
                check_input_source(
                    path, allow_synthetic=allow_synthetic,
                    tagged_synthetic=frame["data_source"].str.strip().str.lower().eq(SYNTHETIC).any(),
                )
            return frame
        if path.suffix.lower() == ".parquet":
            metadata = parquet.read_schema(path).metadata or {}
            check_input_source(
                path, allow_synthetic=allow_synthetic,
                tagged_synthetic=metadata.get(PARQUET_SOURCE_KEY) == SYNTHETIC.encode(),
            )
            return pd.read_parquet(path, engine="pyarrow", dtype_backend="numpy_nullable")
        raise ValueError("Expected a .csv or .parquet file.")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc


def load_splits(paths, *, allow_synthetic=False, augmentation_inputs=()):
    splits = {}
    for split, path in paths.items():
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"{split} split {path} must be a .parquet file.")
        frame = read_table(path, allow_synthetic=allow_synthetic)
        splits[split] = validate_split(frame, f"{split} split {path}")
    return splits, audit_splits(splits, augmentation_inputs)


def overlap_evidence(frame):
    values, counts = {}, {}
    for column in OVERLAP_COLUMNS:
        if column not in frame:
            continue
        present = [value for value in frame[column] if not is_blank(value)]
        counts[column] = len(present)
        if column in ID_COLUMNS:
            values[column] = {str(value).strip() for value in present}
        else:
            values[column] = {sha256(value.encode("utf-8")).digest() for value in present}
    return values, counts


def compare_evidence(left_name, right_name, left, right):
    overlaps = {
        column: len(left[column] & right[column])
        for column in OVERLAP_COLUMNS if column in left and column in right
    }
    cross_matches = [left[a] & right[b] for a, b in (TEXT_COLUMNS, TEXT_COLUMNS[::-1])
                     if a in left and b in right]
    if cross_matches:
        overlaps["cross_format"] = len(set().union(*cross_matches))
    return {
        "splits": [left_name, right_name], "unique_overlaps": overlaps, "has_overlap": any(overlaps.values()),
    }


def audit_splits(splits, augmentation_inputs=()):
    statistics = {}
    evidence = {}
    warnings = []
    for name, frame in splits.items():
        positives = int(frame["label"].sum())
        statistics[name] = {
            "n_samples": len(frame),
            "class_counts": {"0": len(frame) - positives, "1": positives},
            "unpaired_rows": int(frame["pair_id"].isna().sum()),
        }
        if positives in (0, len(frame)):
            warnings.append(f"{name} contains a single class. Some metrics will be unavailable.")
        if statistics[name]["unpaired_rows"]:
            warnings.append(
                f"{name} has {statistics[name]['unpaired_rows']} unpaired rows. "
                "Pair overlap cannot be checked for those rows."
            )
        evidence[name], _ = overlap_evidence(frame)

    checks = [compare_evidence(left, right, evidence[left], evidence[right])
              for left, right in combinations(splits, 2)]
    augmentation_checks = []
    for name, path, inventory in augmentation_inputs:
        inventory_evidence = {key: values for key, values in inventory.overlap_values.items() if values} if inventory else {}
        found = [
            compare_evidence("augmentation", split, inventory_evidence, evidence[split])
            for split in ("val", "test")
        ] if inventory_evidence else []
        if not found:
            warnings.append(f"Exact overlap with augmented training for {name!r} could not be checked. "
                            "Supply entry IDs, pair IDs, or exact text in the inventory.")
        augmentation_checks.append({
            "model_name": name, "inventory_path": path, "status": "checked" if found else "unavailable",
            "inventory_rows": inventory.rows if inventory else None,
            "evidence_rows": inventory.evidence_rows if inventory else {}, "checks": found,
        })
    return DataAudit(statistics, checks, warnings, augmentation_checks)


def read_augmentation(path, *, allow_synthetic=False):
    frame = read_table(path, allow_synthetic=allow_synthetic)
    source = f"augmentation inventory {path}"
    require_columns(frame, ("domain", "attack_type"), source)
    validate_values(frame["domain"], lambda v: is_blank(v) or is_domain(v), source,
                    "a hostname or blank if unknown")
    validate_values(frame["attack_type"], lambda v: is_blank(v) or is_text(v), source,
                    "an attack category or blank")
    relevant_attacks = frame["attack_type"]
    if "label" in frame:
        labels = frame["label"]
        if path.suffix.lower() == ".csv":
            labels = labels.map({"0": 0, "1": 1}).rename("label")
        validate_values(labels, is_binary_label, source, "labels 0 or 1 on every row")
        relevant_attacks = relevant_attacks[labels.eq(1)]
    for column in OVERLAP_COLUMNS:
        if column in frame:
            valid = is_identifier if column in ID_COLUMNS else is_text
            validate_values(frame[column], lambda value: is_blank(value) or valid(value), source,
                            "a valid ID or text value, or blank if unknown")
    values, counts = overlap_evidence(frame)
    return AugmentationCoverage(
        domains={domain_key(value) for value in frame["domain"] if not is_blank(value)},
        attack_types={attack_key(value) for value in relevant_attacks if not is_blank(value)},
        rows=len(frame),
        domains_complete=bool(len(frame) and not frame["domain"].map(is_blank).any()),
        attack_types_complete=bool(len(frame) and not relevant_attacks.map(is_blank).any()),
        overlap_values=values,
        evidence_rows=counts,
    )
