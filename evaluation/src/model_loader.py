"""Load only the trusted local estimators explicitly listed in the manifest."""

from dataclasses import dataclass, field, replace
from hashlib import sha256
import logging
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

LOGGER = logging.getLogger(__name__)
SCORE_TYPES = ("probability", "margin", "rule_score", "ranking", "none")
FAMILY_ALIASES = {
    "logisticregression": "logreg", "multinomialnb": "nb", "naive-bayes": "nb", "linear-svm": "svm",
    "keywords": "keyword", "qwen-head": "qwen",
}
DETECTOR_FILES = {
    "sklearn": ("model.joblib",),
    "qwen-head": ("qwen.json", "head.pt"),
    "qwen-lora": ("qwen.json", "head.pt"),
    "line-qwen": ("qwen.json", "line_model.joblib", "head.joblib", "stacker.joblib"),
}


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    artifact_id: str
    model_path: Path | None
    input_column: str
    feature_type: str
    augmentation: str
    score_method: str
    threshold: float | None
    hyperparameters: dict
    augmentation_metadata_path: Path | None
    augmentation_expected_rows: int | None
    threshold_policy: str | None = None
    train_manifest_sha: str | None = None
    model_family: str | None = None
    score_type: str | None = None
    detector_family: str | None = None
    card_name: str | None = None

    @property
    def reported_score_type(self):
        """Distinguish probability output from margins, rule scores, and unknown ranking scales."""
        return self.score_type or {
            "predict_proba": "probability", "token_probability": "probability", "decision_function": "margin",
            "rule_count": "rule_score", "none": "none",
        }.get(self.score_method, "ranking")

    def as_dict(self, display_path=str):
        """Expose model configuration with paths formatted by the current run."""
        return {
            "model_name": self.model_name,
            "artifact_id": self.artifact_id,
            "model_path": display_path(self.model_path) if self.model_path is not None else None,
            "input_column": self.input_column,
            "feature_type": self.feature_type,
            "augmentation": self.augmentation,
            "score_method": self.score_method,
            "model_family": self.model_family,
            "detector_family": self.detector_family,
            "card_name": self.card_name,
            "bundle_name": self.model_path.name if self.detector_family and self.model_path else None,
            "token_metadata_scope": {"line-qwen": "candidate_lines", "qwen-head": "page",
                                     "qwen-lora": "page"}.get(self.detector_family),
            "score_type": self.reported_score_type,
            "threshold": self.threshold,
            "hyperparameters": self.hyperparameters,
            "augmentation_metadata_path": (
                display_path(self.augmentation_metadata_path) if self.augmentation_metadata_path else None
            ),
            "augmentation_expected_rows": self.augmentation_expected_rows,
            "threshold_policy": self.threshold_policy,
            "train_manifest_sha": self.train_manifest_sha,
        }


@dataclass
class Prediction:
    labels: np.ndarray
    scores: np.ndarray | None
    inference_time_seconds: float | None
    page_details: dict = field(default_factory=dict)


def artifact_id_for(name):
    """Make a stable, filesystem-safe ID for a model or recorded run."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "model"
    return f"{slug}-{sha256(name.encode('utf-8')).hexdigest()[:10]}"


def local_path(value, base):
    """Resolve a caller-approved local path without downloading a model."""
    if not is_text(value) or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value) or value.startswith("//"):
        raise ValueError("Expected a trusted local file path. URL and network paths are unsupported.")
    return (base / Path(value).expanduser()).resolve()


def model_directory(value, base, model_root=None):
    """Find an explicit directory or a unique name in the team's local model layouts."""
    directory = local_path(value, base)
    if (directory / "model_card.json").is_file() or Path(value).parent != Path(".") or Path(value).is_absolute():
        return directory
    roots = (model_root,) if model_root else (base / "training/artifacts/models", base / "models")
    candidates = [folder / value for root in roots for folder in (root, root / "classical", root / "qwen_head")]
    matches = {path.resolve() for path in candidates if (path / "model_card.json").is_file()}
    if len(matches) == 1:
        return matches.pop()
    if matches:
        raise ValueError(f"More than one local model card matches {value!r}. Pass the desired model directory.")
    raise ValueError(f"No local model card found for {value!r}. Put the trusted model in training/artifacts/models "
                     "or pass its directory with --models.")


def augmentation_kind(value):
    """Normalize producer values for augmented and original training."""
    if isinstance(value, bool):
        return "augmented" if value else "original"
    if is_text(value):
        kind = value.strip().lower()
        if kind in ("augmented", "original", "none"):
            return "original" if kind == "none" else kind
    raise ValueError("augmentation must be 'original', 'none', 'augmented', or a JSON boolean.")


def parse_spec(row, base):
    """Validate a manifest row and preserve its frozen decision rule."""
    fields = ("model_name", "model_path", "input_column", "feature_type", "augmentation", "score_method")
    if not isinstance(row, dict) or any(field not in row for field in fields):
        raise ValueError(f"Each model must specify {', '.join(fields)}.")
    optional = ("threshold", "hyperparameters", "augmentation_metadata_path", "augmentation_expected_rows",
                "threshold_policy", "train_manifest_sha", "model_family", "score_type")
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
    if method not in ("predict_proba", "decision_function", "detector_score", "none"):
        raise ValueError("score_method must be 'predict_proba', 'decision_function', 'detector_score', or 'none'.")
    threshold = row.get("threshold")
    if threshold is not None:
        if (method == "none" or type(threshold) not in (int, float) or not isfinite(threshold)):
            raise ValueError("threshold requires a continuous score method and a finite number.")
        if method == "predict_proba" and not 0 <= threshold <= 1:
            raise ValueError("A probability threshold must be between 0 and 1.")
    if method == "detector_score" and (threshold is None or not 0 <= threshold <= 1 + 1e-9):
        raise ValueError("The detector requires a fixed cutoff in the range allowed by the team model card.")
    if threshold is None and row.get("threshold_policy") is not None:
        raise ValueError("threshold_policy requires a frozen threshold.")
    for key in ("threshold_policy", "train_manifest_sha", "model_family"):
        if row.get(key) is not None and not is_text(row[key]):
            raise ValueError(f"{key} must be a nonblank string.")
    params = row.get("hyperparameters", {})
    if not isinstance(params, dict):
        raise ValueError("hyperparameters must be a JSON object.")
    if row.get("score_type") is not None and row["score_type"] not in SCORE_TYPES:
        raise ValueError(f"score_type must be one of {', '.join(SCORE_TYPES)}.")
    name = row["model_name"].strip()
    identifier = artifact_id_for(name)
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
        row.get("threshold_policy"), row.get("train_manifest_sha"), row.get("model_family"), row.get("score_type"),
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


def read_detector_spec(directory, *, allow_synthetic=False):
    """Read the team model card and keep its cutoff in the detector's score units."""
    path = directory / "model_card.json"
    return detector_spec(read_json(path), path, allow_synthetic=allow_synthetic)


def model_files(spec):
    """Enumerate every load-bearing file in a local estimator or detector bundle."""
    if spec.score_method != "detector_score":
        return [spec.model_path] if spec.model_path else []
    directory = spec.model_path
    card = directory / "model_card.json"
    family = spec.detector_family or read_json(card).get("family")
    if family not in DETECTOR_FILES:
        raise ValueError(f"Unsupported detector family {family!r} in {card}.")
    paths = [card, *(directory / name for name in DETECTOR_FILES[family])]
    if family == "qwen-lora":
        paths += sorted(path for path in (directory / "adapter").rglob("*") if path.is_file())
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing detector component: {path}")
    return paths


def detector_spec(card, path, *, allow_synthetic=False):
    """Adapt the card shared by saved sklearn and Qwen detectors."""
    if not isinstance(card, dict) or card.get("threshold") is None:
        raise ValueError(f"{path} must record a fixed model threshold.")
    name = card.get("name")
    if is_text(name) and is_text(card.get("version")) and name != card["version"]:
        name = f"{name} ({card['version']})"
    params = card.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"{path} must record params as an object.")
    fixture_trained = str(params.get("data_tag", "")).split("-", 1)[0] == "fixture"
    check_input_source(path, allow_synthetic=allow_synthetic,
                       tagged_synthetic=card.get("data_source") == SYNTHETIC or fixture_trained)
    augmentation = card.get("augmentation", params.get("augmentation"))
    if card.get("augmentation") is not None and params.get("augmentation") is not None:
        if augmentation_kind(card["augmentation"]) != augmentation_kind(params["augmentation"]):
            raise ValueError(f"{path} contains contradictory augmentation settings.")
    family = str(card.get("family") or "")
    line_baseline = card.get("name") == "line-v1" and family == "sklearn"
    if augmentation is None and line_baseline:
        # This published bundle was fitted by training.line_model on original split A.
        augmentation = "original"
    algorithm = str(params.get("model") or ("line" if line_baseline else family)).lower()
    model_family = FAMILY_ALIASES.get(algorithm, algorithm)
    score_type = {
        "keyword": "rule_score", "logreg": "probability", "nb": "probability",
        "qwen": "probability", "line": "probability", "line-qwen": "probability", "laya": "ranking",
    }.get(model_family)
    model_params = params.get("model_params")
    if model_family == "svm" and isinstance(model_params, dict) and model_params.get("calibration_folds"):
        score_type = "probability"
    spec = parse_spec({
        "model_name": name, "model_path": ".", "input_column": card.get("view"),
        "feature_type": (card.get("features") or params.get("features") or params.get("feature_kind")
                         or ("word+char-lines" if line_baseline else family)),
        "augmentation": (
            "original" if augmentation is None else augmentation
        ),
        "score_method": "detector_score", "threshold": card["threshold"],
        "model_family": model_family, "score_type": card.get("score_type") or score_type,
        "hyperparameters": params, "threshold_policy": card.get("threshold_policy"),
        "train_manifest_sha": card.get("train_manifest_sha"),
        "augmentation_expected_rows": card.get("augmentation_expected_rows"),
    }, path.parent)
    return replace(spec, augmentation="unknown" if augmentation is None else spec.augmentation,
                   detector_family=family, card_name=card.get("name"))


def is_model_label(value):
    return isinstance(value, (bool, np.bool_)) or is_binary_label(value)


def positive_class_index(estimator):
    classes = np.asarray(getattr(estimator, "classes_", []))
    if classes.shape != (2,) or not all(is_model_label(value) for value in classes) or classes[0] == classes[1]:
        raise ValueError("Continuous scores require binary classes_ containing 0 and 1 or False and True.")
    return int(np.flatnonzero(classes == 1)[0])


def load_model(spec, *, allow_synthetic=False):
    """Load the explicitly trusted bundle, delegating team preprocessing to its detector."""
    if spec.score_method == "detector_score":
        try:
            from training.detector import load_detector
        except ImportError as exc:
            raise ValueError("Install Person 2's training.detector and its runtime dependencies to use --models.") from exc
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                detector = load_detector(str(spec.model_path))
        except InconsistentVersionWarning as exc:
            raise ValueError(f"{spec.model_name!r} requires Person 2's scikit-learn version. {exc}") from exc
        except ImportError as exc:
            raise ValueError(f"Install {exc.name!r} to load detector {spec.model_name!r}.") from exc
        check_input_source(
            spec.model_path, allow_synthetic=allow_synthetic,
            tagged_synthetic=getattr(getattr(detector, "pipeline", None), MODEL_SOURCE_ATTRIBUTE, None) == SYNTHETIC,
        )
        if (not callable(getattr(detector, "score", None)) or not callable(getattr(detector, "predict", None))
                or getattr(detector, "threshold", None) != spec.threshold
                or not isinstance(getattr(detector, "card", None), dict)
                or detector.card.get("view") != spec.input_column):
            raise ValueError(f"Detector {spec.model_name!r} must expose score(), predict(), and its original card.")
        pipeline = getattr(detector, "pipeline", None)
        if (pipeline is not None and not callable(getattr(pipeline, "predict_proba", None))
                and positive_class_index(pipeline) != 1):
            raise ValueError("The team detector's decision_function fallback requires class 1 in classes_[1].")
        return detector
    if spec.model_path is None or not spec.model_path.is_file():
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
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Could not import {exc.name!r} for {spec.model_name!r}. "
            "Make Person 2's training source and its dependencies available to this Python environment."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not load model {spec.model_name!r} from {spec.model_path}: {exc}") from exc


def extract_scores(output, method, positive_index, n):
    values = np.asarray(output, dtype=float)
    if method == "detector_score":
        if values.shape != (n,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Detector score() must return one finite score in [0, 1] per page.")
        return values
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
    """Score each page once with the team's inclusive cutoff and keep rows in input order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    labels = []
    scores = []
    page_latencies = []
    tokens, truncation = [], []
    inference_seconds = 0.0
    method = spec.score_method
    score = getattr(estimator, "score" if method == "detector_score" else method) if method != "none" else None
    positive_index = positive_class_index(estimator) if method in ("predict_proba", "decision_function") else None
    texts = frame[spec.input_column]
    encoder = getattr(estimator, "encoder", None) if method == "detector_score" else None
    # The line cascade uses tokenize()/forward() on shortlisted lines. Only
    # page encoders populate one last_* observation per input page via encode().
    family = estimator.card.get("family") if method == "detector_score" else None
    has_token_metadata = family != "line-qwen" and hasattr(
        encoder, "last_n_tokens",
    ) and hasattr(encoder, "last_truncated")
    for offset in range(0, len(texts), batch_size):
        batch = texts.iloc[offset:offset + batch_size].tolist()
        try:
            if spec.threshold is None:
                start = perf_counter()
                raw_labels = estimator.predict(batch)
                elapsed = perf_counter() - start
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
                elapsed = perf_counter() - start
                scores.append(values)
        except Exception as exc:
            raise ValueError(
                f"Inference failed for {spec.model_name!r} "
                f"on {spec.input_column} rows {offset}–{offset + len(batch) - 1}: {exc}"
            ) from exc
        labels.append(predicted.astype("int8"))
        if has_token_metadata:
            if len(encoder.last_n_tokens) != len(batch) or len(encoder.last_truncated) != len(batch):
                raise ValueError(f"Detector {spec.model_name!r} returned misaligned token metadata.")
            tokens.extend(encoder.last_n_tokens)
            truncation.extend(encoder.last_truncated)
        inference_seconds += elapsed
        if batch_size == 1:
            page_latencies.append(elapsed * 1000)
        completed = offset + len(batch)
        if len(texts) > 200 and (completed // 200 > offset // 200 or completed == len(texts)):
            LOGGER.info("%s scored %d/%d pages.", spec.model_name, completed, len(texts))
    details = {"n_chars": texts.str.len().to_numpy()}
    if page_latencies:
        details["latency_ms"] = np.asarray(page_latencies)
    if tokens:
        details.update(n_tokens=np.asarray(tokens), token_truncated=np.asarray(truncation), truncated=np.asarray(truncation))
    return Prediction(
        np.concatenate(labels) if labels else np.empty(0, dtype="int8"),
        np.concatenate(scores) if scores else None,
        inference_seconds, details,
    )
