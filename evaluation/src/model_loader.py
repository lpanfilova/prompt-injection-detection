"""Load only the trusted local estimators explicitly listed in the manifest."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from time import perf_counter
import warnings

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from .artifacts import MODEL_SOURCE_ATTRIBUTE, SYNTHETIC, check_input_source, read_json
from .data_loader import TEXT_COLUMNS, is_binary_label, is_text


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    artifact_id: str
    model_path: Path
    input_column: str
    feature_type: str
    augmentation: str
    score_method: str
    threshold: float | None
    hyperparameters: dict
    augmentation_metadata_path: Path | None
    augmentation_expected_rows: int | None

    def as_dict(self, display_path=str):
        return {
            "model_name": self.model_name,
            "artifact_id": self.artifact_id,
            "model_path": display_path(self.model_path),
            "input_column": self.input_column,
            "feature_type": self.feature_type,
            "augmentation": self.augmentation,
            "score_method": self.score_method,
            "threshold": self.threshold,
            "hyperparameters": self.hyperparameters,
            "augmentation_metadata_path": (
                display_path(self.augmentation_metadata_path) if self.augmentation_metadata_path else None
            ),
            "augmentation_expected_rows": self.augmentation_expected_rows,
        }


@dataclass
class Prediction:
    labels: np.ndarray
    scores: np.ndarray | None
    inference_time_seconds: float


def local_path(value, base):
    if not is_text(value) or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value) or value.startswith("//"):
        raise ValueError("Expected a trusted local file path. URL and network paths are unsupported.")
    return (base / Path(value).expanduser()).resolve()


def augmentation_kind(value):
    if isinstance(value, bool):
        return "augmented" if value else "original"
    if is_text(value) and value.strip().lower() in ("augmented", "original"):
        return value.strip().lower()
    raise ValueError("augmentation must be 'original', 'augmented', or a JSON boolean.")


def parse_spec(row, base):
    fields = ("model_name", "model_path", "input_column", "feature_type", "augmentation", "score_method")
    if not isinstance(row, dict) or any(field not in row for field in fields):
        raise ValueError(f"Each model must specify {', '.join(fields)}.")
    optional = ("threshold", "hyperparameters", "augmentation_metadata_path", "augmentation_expected_rows")
    unknown = sorted(set(row).difference(fields, optional))
    if unknown:
        raise ValueError(
            f"Unknown model fields {', '.join(unknown)}. Use 'threshold' for a frozen cutoff. "
            f"Supported optional fields are {', '.join(optional)}."
        )
    if not is_text(row["model_name"]) or not is_text(row["feature_type"]):
        raise ValueError("model_name and feature_type must be nonblank strings.")
    if row["input_column"] not in TEXT_COLUMNS:
        raise ValueError("input_column must be 'markdown' or 'html'.")
    method = row["score_method"]
    if method not in ("predict_proba", "decision_function", "none"):
        raise ValueError("score_method must be 'predict_proba', 'decision_function', or 'none'.")
    threshold = row.get("threshold")
    if threshold is not None:
        if (method == "none" or type(threshold) not in (int, float) or not isfinite(threshold)):
            raise ValueError("threshold requires a continuous score method and a finite number.")
        if method == "predict_proba" and not 0 <= threshold <= 1:
            raise ValueError("A probability threshold must be between 0 and 1.")
    params = row.get("hyperparameters", {})
    if not isinstance(params, dict):
        raise ValueError("hyperparameters must be a JSON object.")
    name = row["model_name"].strip()
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "model"
    identifier = f"{slug}-{sha256(name.encode('utf-8')).hexdigest()[:10]}"
    augmentation = augmentation_kind(row["augmentation"])
    inventory = row.get("augmentation_metadata_path")
    expected = row.get("augmentation_expected_rows")
    if (inventory is not None or expected is not None) and augmentation == "original":
        raise ValueError("Augmentation inventory settings apply only to augmented models.")
    if expected is not None and (type(expected) is not int or expected < 1):
        raise ValueError("augmentation_expected_rows must be a positive integer.")
    return ModelSpec(
        name, identifier, local_path(row["model_path"], base), row["input_column"],
        row["feature_type"].strip(), augmentation, method, threshold, params,
        local_path(inventory, base) if inventory is not None else None, expected,
    )


def read_manifest(path, *, allow_synthetic=False):
    try:
        check_input_source(path, allow_synthetic=allow_synthetic)
        manifest = read_json(path)
        if (not isinstance(manifest, dict) or manifest.get("schema_version", 1) != 1
                or not isinstance(manifest.get("models"), list) or not manifest["models"]):
            raise ValueError("Expected schema version 1 with a nonempty 'models' array.")
        check_input_source(path, allow_synthetic=allow_synthetic, tagged_synthetic=manifest.get("data_source") == SYNTHETIC)
        specs = []
        for index, row in enumerate(manifest["models"]):
            try:
                specs.append(parse_spec(row, path.parent))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"model at index {index}: {exc}") from exc
        if len({spec.model_name for spec in specs}) != len(specs):
            raise ValueError("model_name values must be unique.")
        return specs
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid model manifest {path}: {exc}") from exc


def is_model_label(value):
    return isinstance(value, (bool, np.bool_)) or is_binary_label(value)


def positive_class_index(estimator):
    classes = np.asarray(getattr(estimator, "classes_", []))
    if classes.shape != (2,) or not all(is_model_label(value) for value in classes) or classes[0] == classes[1]:
        raise ValueError("Continuous scores require binary classes_ containing 0 and 1 or False and True.")
    return int(np.flatnonzero(classes == 1)[0])


def load_model(spec, *, allow_synthetic=False):
    if not spec.model_path.is_file():
        raise ValueError(f"Model {spec.model_name!r} file does not exist: {spec.model_path}")
    try:
        check_input_source(spec.model_path, allow_synthetic=allow_synthetic)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(spec.model_path)
        check_input_source(
            spec.model_path, allow_synthetic=allow_synthetic,
            tagged_synthetic=getattr(model, MODEL_SOURCE_ATTRIBUTE, None) == SYNTHETIC,
        )
        if not callable(getattr(model, "predict", None)):
            raise ValueError("Estimator must implement predict().")
        if spec.score_method != "none":
            if not callable(getattr(model, spec.score_method, None)):
                raise ValueError(f"Estimator does not implement {spec.score_method}().")
            positive_class_index(model)
        return model
    except InconsistentVersionWarning as exc:
        raise ValueError(
            f"Model {spec.model_name!r} requires the scikit-learn version used by Person 2. {exc}"
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not load model {spec.model_name!r} from {spec.model_path}: {exc}") from exc


def extract_scores(output, method, positive_index, n):
    values = np.asarray(output, dtype=float)
    if method == "predict_proba":
        if values.shape != (n, 2):
            raise ValueError(f"predict_proba() returned shape {values.shape} for {n} rows.")
        finite = np.isfinite(values)
        complete = finite.all(axis=1)
        known = values[finite]
        if np.any((known < 0) | (known > 1)) or not np.allclose(
            values[complete].sum(axis=1), 1.0, rtol=0, atol=1e-6,
        ):
            raise ValueError("Class probabilities must be between 0 and 1 and sum to 1 on each complete row.")
        return np.where(complete, values[:, positive_index], np.nan)
    if values.shape == (n, 2):
        values = values[:, positive_index]
    elif method == "decision_function" and values.shape in ((n,), (n, 1)):
        values = values.reshape(-1)
        if positive_index == 0:
            values = -values
    else:
        raise ValueError(f"{method}() returned shape {values.shape} for {n} rows.")
    return np.where(np.isfinite(values), values, np.nan)


def predict_in_batches(estimator, spec, frame, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    labels = []
    scores = []
    inference_seconds = 0.0
    score = getattr(estimator, spec.score_method) if spec.score_method != "none" else None
    positive_index = positive_class_index(estimator) if score is not None else None
    texts = frame[spec.input_column]
    for offset in range(0, len(texts), batch_size):
        batch = texts.iloc[offset:offset + batch_size].tolist()
        try:
            if spec.threshold is None:
                start = perf_counter()
                raw_labels = estimator.predict(batch)
                inference_seconds += perf_counter() - start
                if score is not None:
                    scores.append(extract_scores(score(batch), spec.score_method, positive_index, len(batch)))
                predicted = np.asarray(raw_labels)
                if (predicted.shape != (len(batch),)
                        or not all(is_model_label(value) for value in predicted)):
                    raise ValueError("predict() must return one binary label per example.")
            else:
                start = perf_counter()
                values = extract_scores(score(batch), spec.score_method, positive_index, len(batch))
                if not np.isfinite(values).all():
                    raise ValueError("Frozen-threshold evaluation requires finite scores for every example.")
                predicted = values >= spec.threshold
                inference_seconds += perf_counter() - start
                scores.append(values)
        except Exception as exc:
            raise ValueError(
                f"Inference failed for {spec.model_name!r} "
                f"on {spec.input_column} rows {offset}–{offset + len(batch) - 1}: {exc}"
            ) from exc
        labels.append(predicted.astype("int8"))
    return Prediction(
        np.concatenate(labels) if labels else np.empty(0, dtype="int8"),
        np.concatenate(scores) if scores else None,
        inference_seconds,
    )
