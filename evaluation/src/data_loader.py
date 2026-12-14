"""Read and audit held-out data without interpreting webpage text."""

import csv
from dataclasses import dataclass, field
from hashlib import sha256
from ipaddress import IPv6Address
import json
from itertools import combinations
from numbers import Integral, Real
from pathlib import Path

import pandas as pd
import pyarrow.parquet as parquet

from .artifacts import PARQUET_SOURCE_KEY, SYNTHETIC, check_input_source, read_json

TEXT_COLUMNS = ("markdown", "html")
ID_COLUMNS = ("entry_id", "pair_id")
GROUP_COLUMNS = ("title", "benign_task")
OVERLAP_COLUMNS = (*ID_COLUMNS, *TEXT_COLUMNS, *GROUP_COLUMNS)
BASE_COLUMNS = (*ID_COLUMNS, "label")
METADATA_COLUMNS = ("domain", "attack_type")
REQUIRED_AUGMENTATION_COLUMNS = (*METADATA_COLUMNS, "label", "augmentation")
AUDIT_BATCH_ROWS = 64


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
    total_rows: int | None = None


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
    # BrowseSafe++ supplies categories such as social_media and general_web.
    if "_" in hostname or " " in hostname:
        parts = hostname.replace("_", " ").split()
        return bool(parts) and all(all(char.isalnum() or char == "-" for char in part) for part in parts)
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


def validate_split(frame, source, *, text_columns=TEXT_COLUMNS, require_metadata=True, row_offset=0):
    """Normalize split metadata and preserve every selected page and its raw text."""
    require_columns(frame, (*BASE_COLUMNS, *text_columns), source)
    if require_metadata:
        require_columns(frame, METADATA_COLUMNS, source)
    if frame.empty:
        raise ValueError(f"{source} is empty. Supply at least one example.")
    columns = (*BASE_COLUMNS, *TEXT_COLUMNS, *METADATA_COLUMNS, *GROUP_COLUMNS)
    frame = frame.loc[:, [column for column in columns if column in frame]].copy()
    frame.index = pd.RangeIndex(row_offset, row_offset + len(frame))
    validate_values(frame["label"], is_binary_label, source, "numeric labels 0 or 1")
    validate_values(frame["entry_id"], is_identifier, source, "nonblank string or integer IDs")
    validate_values(frame["pair_id"], lambda v: is_missing(v) or is_identifier(v), source,
                    "nonblank string or integer IDs, or null for unpaired rows")
    for column in text_columns:
        validate_values(frame[column], is_text, source, "nonblank raw text")
    for column in (*TEXT_COLUMNS, *GROUP_COLUMNS):
        if column in frame and column not in text_columns:
            validate_values(frame[column], lambda v: is_blank(v) or is_text(v), source, "text or null")
    if "domain" in frame:
        validate_values(frame["domain"], is_domain, source, "nonblank hostnames or domain categories")
    else:
        frame["domain"] = None
    frame["label"] = frame["label"].astype("int8")
    malicious = frame["label"].eq(1)
    if "attack_type" in frame:
        validate_values(frame.loc[malicious, "attack_type"],
                        lambda v: is_text(v) and attack_key(v) != "none", source,
                        "nonblank attack categories on malicious rows")
        validate_values(frame.loc[~malicious, "attack_type"],
                        lambda v: is_missing(v) or isinstance(v, str), source,
                        "text or null on benign rows")
    else:
        frame["attack_type"] = None
    frame["entry_id"] = frame["entry_id"].astype(object).map(lambda v: str(v).strip())
    # Preserve None for unpaired rows under pandas string inference.
    frame["pair_id"] = pd.Series(
        [None if is_missing(value) else str(value).strip() for value in frame["pair_id"]],
        index=frame.index,
        dtype=object,
    )
    if frame["entry_id"].duplicated().any():
        raise ValueError(f"{source} has duplicate entry IDs. Give each row a unique entry_id.")
    frame["domain"] = frame["domain"].map(lambda v: domain_key(v) if is_text(v) else None)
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


def read_table(path: Path, *, allow_synthetic=False, columns=None):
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
            schema = parquet.read_schema(path)
            metadata = schema.metadata or {}
            check_input_source(
                path, allow_synthetic=allow_synthetic,
                tagged_synthetic=synthetic_parquet(metadata),
            )
            selected = [name for name in columns if name in schema.names] if columns is not None else None
            return pd.read_parquet(path, columns=selected, engine="pyarrow", dtype_backend="numpy_nullable")
        raise ValueError("Expected a .csv or .parquet file.")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc


def parquet_batches(path, columns, *, allow_synthetic):
    """Read projected Parquet rows in bounded, single-threaded batches."""
    try:
        check_input_source(path, allow_synthetic=allow_synthetic)
        with parquet.ParquetFile(path, pre_buffer=False) as source:
            schema = source.schema_arrow
            check_input_source(path, allow_synthetic=allow_synthetic,
                               tagged_synthetic=synthetic_parquet(schema.metadata or {}))
            selected = [column for column in columns if column in schema.names]
            if not source.metadata.num_rows:
                empty = source.read(columns=selected, use_threads=False)
                yield empty.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
                return
            offset = 0
            for batch in source.iter_batches(batch_size=AUDIT_BATCH_ROWS, columns=selected, use_threads=False):
                frame = batch.to_pandas(types_mapper=pd.ArrowDtype, use_threads=False, ignore_metadata=True)
                frame.index = pd.RangeIndex(offset, offset + len(frame))
                offset += len(frame)
                yield frame
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc


def producer_source(metadata):
    """Read Person 1's optional source record from Parquet schema metadata."""
    try:
        source = json.loads(metadata.get(b"source", b"{}"))
    except (ValueError, TypeError):
        return {}
    return source if isinstance(source, dict) else {}


def synthetic_parquet(metadata):
    """Recognize evaluation fixtures and Person 1's raw and prepared fixtures."""
    return (metadata.get(PARQUET_SOURCE_KEY) == SYNTHETIC.encode() or metadata.get(b"synthetic") == b"true"
            or producer_source(metadata).get("synthetic") is True)


def dataset_scope(paths, fingerprints, releases):
    """Identify fixture, sample, or full releases using schema metadata or pinned hashes."""
    schemas = {split: parquet.read_schema(path).metadata or {} for split, path in paths.items()}
    fixture = {split for split, schema in schemas.items() if synthetic_parquet(schema)}
    if fixture:
        if fixture != set(paths):
            raise ValueError("Synthetic fixtures and unmarked data cannot be mixed in the same evaluation.")
        return "fixture"
    selections = {str(producer_source(schema).get("selection")) for schema in schemas.values()}
    source_scope = {
        "all labeled training shards": "full",
        "seeded whole-group selection from first sufficient sorted training shards": "sample",
    }
    known = {value for selection, value in source_scope.items() if selection in selections}
    if len(known) > 1:
        raise ValueError("Sample and full releases cannot be mixed in the same evaluation.")
    for scope in ("sample", "full"):
        release_path = releases / f"{scope.upper()}_RELEASE.json"
        if not release_path.is_file():
            continue
        files = read_json(release_path)["files"]
        if all(path in fingerprints and files.get(f"{split}.parquet", {}).get("sha256") == fingerprints[path]
               for split, path in paths.items()):
            return scope
    return known.pop() if len(selections) == 1 and known else None


def load_splits(paths, *, allow_synthetic=False, text_columns=TEXT_COLUMNS, require_metadata=True,
                augmentation_inputs=(), clip_limits=(), scoring_split=None):
    """Audit both text formats and retain only the raw views needed for scoring."""
    splits = {}
    evidence = {}
    clip_limits = tuple(sorted(clip_limits or ()))
    columns = (*BASE_COLUMNS, *TEXT_COLUMNS, *METADATA_COLUMNS, *GROUP_COLUMNS)
    for split, path in paths.items():
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"{split} split {path} must be a .parquet file.")
        source = f"{split} split {path}"
        discard = [] if scoring_split is None else [
            column for column in TEXT_COLUMNS if split != scoring_split or column not in text_columns
        ]
        chunks = []
        evidence[split] = {}
        for batch in parquet_batches(path, columns, allow_synthetic=allow_synthetic):
            frame = validate_split(batch, source, text_columns=text_columns, require_metadata=require_metadata,
                                   row_offset=batch.index.start)
            merge_evidence(evidence[split], split_evidence(frame, clip_limits))
            chunks.append(frame.drop(columns=discard, errors="ignore"))
        splits[split] = pd.concat(chunks, ignore_index=True)
        if splits[split]["entry_id"].duplicated().any():
            raise ValueError(f"{source} has duplicate entry IDs. Give each row a unique entry_id.")
    return splits, audit_evidence(splits, evidence, augmentation_inputs, clip_limits)


def overlap_evidence(frame):
    """Return unique IDs and exact text digests with their populated row counts."""
    values, counts = {}, {}
    for column in (*OVERLAP_COLUMNS, "source_entry_id"):
        if column not in frame:
            continue
        present = [value for value in frame[column] if not is_blank(value)]
        counts[column] = len(present)
        if column in (*ID_COLUMNS, "source_entry_id"):
            values[column] = {str(value).strip() for value in present}
        else:
            values[column] = {sha256(value.encode("utf-8")).digest() for value in present}
    return values, counts


def merge_evidence(target, values):
    """Accumulate per-column unique values across batches."""
    for column, items in values.items():
        target.setdefault(column, set()).update(items)


def split_evidence(frame, clip_limits):
    """Collect exact hashes and reproduce the pilot's optional clipping audit."""
    evidence, _ = overlap_evidence(frame)
    for column, limit in clip_limits:
        head = (limit - 1) // 2
        tail = limit - head - 1
        evidence[f"{column}_clipped_{limit}"] = {
            sha256((text if len(text) <= limit else text[:head] + "\n" + text[-tail:]).encode()).digest()
            for text in frame[column]
        }
    return evidence


def compare_evidence(left_name, right_name, left, right):
    overlaps = {
        column: len(left[column] & right[column])
        for column in OVERLAP_COLUMNS if column in left and column in right
    }
    cross_matches = [left[a] & right[b] for a, b in (TEXT_COLUMNS, TEXT_COLUMNS[::-1])
                     if a in left and b in right]
    if cross_matches:
        overlaps["cross_format"] = len(set().union(*cross_matches))
    if "source_entry_id" in left and "entry_id" in right:
        overlaps["source_entry_id"] = len(left["source_entry_id"] & right["entry_id"])
    return {
        "splits": [left_name, right_name], "unique_overlaps": overlaps, "has_overlap": any(overlaps.values()),
    }


def audit_splits(splits, augmentation_inputs=(), *, clip_limits=None):
    """Audit splits already held in memory, using the same evidence as streamed splits."""
    clip_limits = tuple(sorted(clip_limits or ()))
    evidence = {name: split_evidence(frame, clip_limits) for name, frame in splits.items()}
    return audit_evidence(splits, evidence, augmentation_inputs, clip_limits)


def audit_evidence(splits, evidence, augmentation_inputs, clip_limits):
    """Compare complete split and augmentation evidence and describe any overlap."""
    statistics = {}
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

    checks = [compare_evidence(left, right, evidence[left], evidence[right])
              for left, right in combinations(splits, 2)]
    for column, limit in clip_limits:
        field = f"{column}_clipped_{limit}"
        for check in checks:
            left, right = check["splits"]
            overlap = len(evidence[left][field] & evidence[right][field])
            check["unique_overlaps"][field] = overlap
            check["has_overlap"] |= bool(overlap)
    augmentation_checks = []
    for name, path, inventory in augmentation_inputs:
        inventory_evidence = {key: values for key, values in inventory.overlap_values.items() if values} if inventory else {}
        found = [
            compare_evidence("augmentation", split, inventory_evidence, evidence[split])
            for split in ("val", "test") if split in evidence
        ] if inventory_evidence else []
        if not found:
            warnings.append(f"Exact overlap with augmented training for {name!r} could not be checked. "
                            "Supply entry IDs, pair IDs, or exact text in the inventory.")
        augmentation_checks.append({
            "model_name": name, "inventory_path": path, "status": "checked" if found else "unavailable",
            "inventory_rows": inventory.rows if inventory else None,
            "complete_training_file_rows": inventory.total_rows if inventory else None,
            "evidence_rows": inventory.evidence_rows if inventory else {}, "checks": found,
        })
    return DataAudit(statistics, checks, warnings, augmentation_checks)


def read_augmentation(path, *, allow_synthetic=False):
    """Summarize augmentation and audit text without retaining raw Parquet pages."""
    columns = (*REQUIRED_AUGMENTATION_COLUMNS, *OVERLAP_COLUMNS, "source_entry_id")
    if path.suffix.lower() != ".parquet":
        return augmentation_coverage(read_table(path, allow_synthetic=allow_synthetic, columns=columns), path)
    coverage = AugmentationCoverage(set(), set(), 0, True, True)
    for frame in parquet_batches(path, columns, allow_synthetic=allow_synthetic):
        chunk = augmentation_coverage(frame, path)
        coverage.domains.update(chunk.domains)
        coverage.attack_types.update(chunk.attack_types)
        coverage.rows += chunk.rows
        coverage.domains_complete &= chunk.domains_complete or not chunk.rows
        coverage.attack_types_complete &= chunk.attack_types_complete or not chunk.rows
        if chunk.total_rows is not None:
            coverage.total_rows = (coverage.total_rows or 0) + chunk.total_rows
        merge_evidence(coverage.overlap_values, chunk.overlap_values)
        for column, count in chunk.evidence_rows.items():
            coverage.evidence_rows[column] = coverage.evidence_rows.get(column, 0) + count
    coverage.domains_complete &= bool(coverage.rows)
    coverage.attack_types_complete &= bool(coverage.rows)
    return coverage


def augmentation_coverage(frame, path):
    """Validate and summarize one portion of the augmentation inventory."""
    source = f"augmentation inventory {path}"
    require_columns(frame, ("domain", "attack_type"), source)
    validate_values(frame["domain"], lambda v: is_blank(v) or is_domain(v), source,
                    "a hostname or blank if unknown")
    validate_values(frame["attack_type"], lambda v: is_blank(v) or is_text(v), source,
                    "an attack category or blank")
    total_rows = None
    for column in (*OVERLAP_COLUMNS, "source_entry_id"):
        if column in frame:
            valid = is_identifier if column in (*ID_COLUMNS, "source_entry_id") else is_text
            validate_values(frame[column], lambda value: is_blank(value) or valid(value), source,
                            "a valid ID or text value, or blank if unknown")
    values, counts = overlap_evidence(frame)
    if "augmentation" in frame:
        validate_values(frame["augmentation"], is_text, source, "an augmentation technique or 'none'")
        total_rows = len(frame)
        frame = frame.loc[frame["augmentation"].map(attack_key).ne("none")]
    relevant_attacks = frame["attack_type"]
    if "label" in frame:
        labels = frame["label"]
        if path.suffix.lower() == ".csv":
            labels = labels.map({"0": 0, "1": 1}).rename("label")
        validate_values(labels, is_binary_label, source, "labels 0 or 1 on every row")
        relevant_attacks = relevant_attacks[labels.eq(1)]
    return AugmentationCoverage(
        domains={domain_key(value) for value in frame["domain"] if not is_blank(value)},
        attack_types={attack_key(value) for value in relevant_attacks if not is_blank(value)},
        rows=len(frame),
        domains_complete=bool(len(frame) and not frame["domain"].map(is_blank).any()),
        attack_types_complete=bool(len(frame) and not relevant_attacks.map(is_blank).any()),
        overlap_values=values,
        evidence_rows=counts,
        total_rows=total_rows,
    )
