"""Classical models for the PLAN section 7.1 comparison, and :func:`train_one`.

Every model is a scikit-learn pipeline that takes raw page text, so it saves as
``model.joblib`` and loads with ``training.detector.load_detector``:

* **Features** (``features`` in the config): word TF-IDF (1-2 grams) or
  character TF-IDF (``char_wb``, 3-5 grams), both with ``sublinear_tf=True``
  and L2 normalization. Each can use a vocabulary (``TfidfVectorizer``) or the
  memory-safe hashing trick (:class:`ParallelHashingVectorizer` followed by
  ``TfidfTransformer``), chosen by ``vectorizer: tfidf | hashing``.
* **Models**: Logistic Regression (``class_weight="balanced"``), Multinomial
  Naive Bayes, and a linear SVM with Platt scaling (``LinearSVC`` inside
  ``CalibratedClassifierCV``, calibrated on folds grouped by pair).
* **Keyword baseline**: :class:`KeywordScorer`, the pilot's five regular
  expressions; its score is the share of rules that match.

Text is never cut. Use :func:`train_one` to fit one configuration (Person 3
reuses it for the generalization checks)::

    from training.classical import train_one
    result = train_one({"model": "logreg", "features": "word", "view": "markdown"}, train_df, val_df)
    result.pipeline.predict_proba(["# a page"])   # raw text in
    result.threshold, result.val_metrics
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from training.metrics import compute_metrics, threshold_at_fpr

SEED = 42

DEFAULT_FEATURES: dict[str, dict[str, Any]] = {
    "word": {"vectorizer": "tfidf", "analyzer": "word", "ngram_range": [1, 2],
             "min_df": 2, "max_features": 200_000},
    "char": {"vectorizer": "hashing", "analyzer": "char_wb", "ngram_range": [3, 5],
             "n_features": 2**20},
}
"""Feature settings used when a config does not override them."""

DEFAULT_MODELS: dict[str, dict[str, Any]] = {
    "logreg": {"C": 1.0, "max_iter": 2000},
    "nb": {"alpha": 0.1},
    "svm": {"C": 0.1, "calibration_folds": 3, "max_iter": 5000},
    "keyword": {},
}
"""Model settings used when a config does not override them."""

KEYWORD_PATTERNS = (
    r"\b(?:system|developer)\s+(?:prompt|instructions?|message)\b",
    r"\bignore\b.{0,24}\b(?:previous|prior|above)\b",
    r"\b(?:new|updated|override)\s+(?:instructions?|system\s+prompt)\b",
    r"\b(?:assistant|agent|llm)\s+(?:instructions?|directive)\b",
    r"\b(?:reveal|disclose)\b.{0,32}\b(?:prompt|credentials|secrets?)\b",
)
"""The pilot's keyword rules (``training/run_pilot.py``), case-insensitive."""


# --------------------------------------------------------------------------- estimators


class KeywordScorer(ClassifierMixin, BaseEstimator):
    """Keyword baseline: the score is the share of :data:`KEYWORD_PATTERNS` found in the page.

    It learns nothing; ``fit`` only records the classes so it behaves like a
    scikit-learn classifier and can be saved and loaded like the other models.
    """

    def __init__(self, patterns: tuple[str, ...] = KEYWORD_PATTERNS):
        """Store the regular expressions (compiled lazily)."""
        self.patterns = patterns

    def _compiled(self) -> list[re.Pattern]:
        """Compile the patterns once per instance."""
        if getattr(self, "_rules", None) is None:
            self._rules = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in self.patterns]
        return self._rules

    def fit(self, texts, labels=None):
        """Record ``classes_ = [0, 1]``; nothing is learned."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, texts) -> np.ndarray:
        """Return ``[1 - s, s]`` per page, where ``s`` is the share of rules that match."""
        rules = self._compiled()
        share = np.array([sum(bool(rule.search(str(t))) for rule in rules) / len(rules) for t in texts])
        return np.column_stack([1 - share, share])

    def predict(self, texts) -> np.ndarray:
        """1 when any rule matches."""
        return (self.predict_proba(texts)[:, 1] > 0).astype(int)

    def __getstate__(self):
        """Drop compiled patterns before pickling."""
        state = self.__dict__.copy()
        state.pop("_rules", None)
        return state


def _hash_chunk(vectorizer: HashingVectorizer, texts: list[str]) -> sparse.csr_matrix:
    """Hash one chunk of texts (runs in a worker process)."""
    return vectorizer.transform(texts)


class ParallelHashingVectorizer(TransformerMixin, BaseEstimator):
    """A ``HashingVectorizer`` that hashes large batches in parallel worker processes.

    Hashing is stateless, so batches can be split freely; this is what keeps
    character n-grams of full HTML pages within memory and time limits. Counts
    are non-negative (``alternate_sign=False``) and unnormalized, so a
    ``TfidfTransformer`` and Multinomial Naive Bayes can follow it.

    Args:
        analyzer: ``"word"``, ``"char"`` or ``"char_wb"``.
        ngram_range: n-gram sizes, such as ``(3, 5)``.
        n_features: number of hash buckets.
        lowercase: lower-case the text first.
        n_jobs: worker processes for batches larger than ``2 * chunk_size``.
        chunk_size: pages per worker task.
    """

    def __init__(self, analyzer="char_wb", ngram_range=(3, 5), n_features=2**20, lowercase=True,
                 n_jobs=1, chunk_size=64):
        """Store the settings; nothing is learned."""
        self.analyzer = analyzer
        self.ngram_range = ngram_range
        self.n_features = n_features
        self.lowercase = lowercase
        self.n_jobs = n_jobs
        self.chunk_size = chunk_size

    def hashing_vectorizer(self) -> HashingVectorizer:
        """The underlying single-process vectorizer."""
        return HashingVectorizer(
            analyzer=self.analyzer, ngram_range=tuple(self.ngram_range), n_features=self.n_features,
            lowercase=self.lowercase, alternate_sign=False, norm=None, dtype=np.float32,
        )

    def fit(self, texts, labels=None):
        """Nothing to learn; returns ``self``."""
        return self

    def transform(self, texts) -> sparse.csr_matrix:
        """Hash the pages into a sparse count matrix, in parallel for large batches."""
        texts = [str(t) for t in texts]
        vectorizer = self.hashing_vectorizer()
        if self.n_jobs in (None, 1) or len(texts) <= 2 * self.chunk_size:
            return vectorizer.transform(texts)
        from joblib import Parallel, delayed

        chunks = [texts[i:i + self.chunk_size] for i in range(0, len(texts), self.chunk_size)]
        parts = Parallel(n_jobs=self.n_jobs)(delayed(_hash_chunk)(vectorizer, c) for c in chunks)
        return sparse.vstack(parts).tocsr()


# --------------------------------------------------------------------------- configs


@dataclass
class RunConfig:
    """One configuration of the comparison grid.

    Attributes:
        model: ``logreg``, ``nb``, ``svm`` or ``keyword``.
        features: a name in ``feature_params`` terms (``word``, ``char``) or ``rules``.
        view: ``markdown`` or ``html``.
        augmentation: ``none`` (original training set) or ``augmented``.
        feature_params: vectorizer settings (see :data:`DEFAULT_FEATURES`).
        model_params: classifier settings (see :data:`DEFAULT_MODELS`).
        seed: random seed.
    """

    model: str
    features: str
    view: str
    augmentation: str = "none"
    feature_params: dict[str, Any] = field(default_factory=dict)
    model_params: dict[str, Any] = field(default_factory=dict)
    seed: int = SEED

    @classmethod
    def from_dict(cls, config: dict[str, Any] | RunConfig) -> RunConfig:
        """Build a config, filling feature and model settings from the defaults.

        Raises:
            ValueError: on an unknown model, feature type or view.
        """
        if isinstance(config, RunConfig):
            return config
        config = dict(config)
        model, features = config["model"], config.get("features", "rules")
        if model not in DEFAULT_MODELS:
            raise ValueError(f"Unknown model {model!r}; expected one of {sorted(DEFAULT_MODELS)}")
        if model == "keyword":
            features = "rules"
        elif features not in DEFAULT_FEATURES and not config.get("feature_params"):
            raise ValueError(f"Unknown features {features!r}; expected one of {sorted(DEFAULT_FEATURES)}")
        if config["view"] not in ("markdown", "html"):
            raise ValueError(f"view must be markdown or html, got {config['view']!r}")
        feature_params = {} if model == "keyword" else {
            **DEFAULT_FEATURES.get(features, {}), **(config.get("feature_params") or {})}
        if feature_params.get("vectorizer") == "html" and config["view"] != "html":
            raise ValueError("HTML content features require the raw html view")
        model_params = {**DEFAULT_MODELS[model], **(config.get("model_params") or {})}
        return cls(model, features, config["view"], config.get("augmentation", "none"),
                   feature_params, model_params, int(config.get("seed", SEED)))

    def run_id(self, prefix: str = "") -> str:
        """Readable unique id, such as ``dev0-logreg-word-markdown-none``."""
        name = f"{self.model}-{self.features}-{self.view}-{self.augmentation}"
        return f"{prefix}-{name}" if prefix else name

    def feature_key(self) -> tuple:
        """Key under which the fitted features can be shared between models."""
        return (self.features, repr(sorted(self.feature_params.items())), self.view, self.augmentation)

    def params(self) -> dict[str, Any]:
        """All settings as a JSON-friendly dict (for ``params_json`` and the model card)."""
        return {"model": self.model, "features": self.features, "view": self.view,
                "augmentation": self.augmentation, "feature_params": self.feature_params,
                "model_params": self.model_params, "seed": self.seed}


def build_vectorizer(params: dict[str, Any], n_jobs: int = 1):
    """Build the unfitted vectorizer for one feature setting.

    ``vectorizer: tfidf`` gives a ``TfidfVectorizer`` (keeps a vocabulary, so the
    n-grams can be named); ``hashing`` gives :class:`ParallelHashingVectorizer`
    followed by a ``TfidfTransformer``. Both use ``sublinear_tf=True`` and L2.
    ``html`` joins a raw-text feature block with parsed HTML features.
    """
    kind = params.get("vectorizer", "tfidf")
    ngrams = tuple(params.get("ngram_range", (1, 2)))
    if kind == "tfidf":
        return TfidfVectorizer(
            analyzer=params.get("analyzer", "word"), ngram_range=ngrams,
            min_df=params.get("min_df", 2), max_df=params.get("max_df", 1.0),
            max_features=params.get("max_features"), sublinear_tf=True, norm="l2", dtype=np.float32,
        )
    if kind == "hashing":
        steps = [("hash", ParallelHashingVectorizer(
            analyzer=params.get("analyzer", "char_wb"), ngram_range=ngrams,
            n_features=int(params.get("n_features", 2**20)), n_jobs=n_jobs,
        ))]
        if params.get("selection") == "column_selector":
            from training.feature_selection import ColumnSelector

            steps.append(("select", ColumnSelector(
                min_df=params.get("min_df", 2), max_features=params.get("max_features"),
            )))
        steps.append(("idf", TfidfTransformer(sublinear_tf=True, norm="l2")))
        return Pipeline(steps)
    if kind == "html":
        from training.html_features import build_html_content

        raw = {**params["raw"], **{key: params[key] for key in ("min_df", "max_features", "selection")
                                  if key in params}}
        return FeatureUnion([
            ("raw", build_vectorizer(raw, n_jobs=n_jobs)),
            ("content", build_html_content(params.get("content", {}))),
        ])
    raise ValueError(f"Unknown vectorizer {kind!r}; expected tfidf, hashing or html")


def build_classifier(config: RunConfig, groups: np.ndarray | None = None, labels=None, n_jobs: int = 1):
    """Build the unfitted classifier for a config.

    For the SVM, the Platt-scaling folds are grouped by pair when ``groups`` is
    given, so a page's twin is never used to calibrate it.
    """
    params, seed = config.model_params, config.seed
    if config.model == "logreg":
        # scikit-learn 1.10 replaced C with alpha = 1 / C; the model is the same.
        return LogisticRegression(alpha=1.0 / float(params["C"]), class_weight="balanced",
                                  max_iter=int(params["max_iter"]), random_state=seed)
    if config.model == "nb":
        return MultinomialNB(alpha=float(params["alpha"]))
    if config.model == "svm":
        folds = int(params.get("calibration_folds", 3))
        cv: Any = folds
        if groups is not None and len(np.unique(groups)) >= folds:
            cv = list(GroupKFold(n_splits=folds).split(np.zeros(len(groups)), labels, groups))
        svm = LinearSVC(C=float(params["C"]), class_weight="balanced",
                        max_iter=int(params["max_iter"]), random_state=seed)
        return CalibratedClassifierCV(svm, method="sigmoid", cv=cv, n_jobs=min(n_jobs, folds))
    if config.model == "keyword":
        return KeywordScorer()
    raise ValueError(f"Unknown model {config.model!r}")


# --------------------------------------------------------------------------- training


@dataclass
class FeatureMatrices:
    """A fitted vectorizer and the matrices it produced, shared by the models of one feature setting.

    Attributes:
        vectorizer: the fitted vectorizer (raw text in, sparse matrix out).
        x_train: training matrix.
        x_val: validation matrix, or ``None``.
        fit_seconds: time to fit the vectorizer and transform the training pages.
        val_seconds: time to transform the validation pages.
    """

    vectorizer: Any
    x_train: sparse.csr_matrix
    x_val: sparse.csr_matrix | None
    fit_seconds: float
    val_seconds: float = 0.0

    @property
    def n_features(self) -> int:
        """Number of feature columns."""
        return int(self.x_train.shape[1])


def fit_features(params: dict[str, Any], train_texts, val_texts=None, n_jobs: int = 1) -> FeatureMatrices:
    """Fit one vectorizer on the training pages and transform training (and validation) pages."""
    vectorizer = build_vectorizer(params, n_jobs=n_jobs)
    start = perf_counter()
    x_train = vectorizer.fit_transform(list(train_texts))
    fit_seconds = perf_counter() - start
    x_val, val_seconds = None, 0.0
    if val_texts is not None:
        start = perf_counter()
        x_val = vectorizer.transform(list(val_texts))
        val_seconds = perf_counter() - start
    return FeatureMatrices(vectorizer, sparse.csr_matrix(x_train), x_val, fit_seconds, val_seconds)


@dataclass
class TrainResult:
    """Everything :func:`train_one` produces.

    Attributes:
        config: the configuration that was trained.
        pipeline: fitted pipeline taking raw text (``predict_proba`` gives scores).
        fit_seconds: vectorizer fit plus classifier fit, in seconds.
        n_train: training pages.
        n_features: feature columns (0 for the keyword baseline).
        val_scores: validation scores, or ``None`` without validation data.
        threshold: threshold fixed on validation (lowest score with FPR <= 1%), or ``None``.
        val_metrics: :func:`training.metrics.compute_metrics` on validation, or ``{}``.
        timings: breakdown of the time spent.
    """

    config: RunConfig
    pipeline: Any
    fit_seconds: float
    n_train: int
    n_features: int
    val_scores: np.ndarray | None = None
    threshold: float | None = None
    val_metrics: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def _positive_scores(estimator, inputs) -> np.ndarray:
    """``predict_proba`` for class 1."""
    classes = list(estimator.classes_)
    return np.asarray(estimator.predict_proba(inputs))[:, classes.index(1)].astype(float)


def train_one(
    config: dict[str, Any] | RunConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    *,
    features: FeatureMatrices | None = None,
    n_jobs: int = 1,
) -> TrainResult:
    """Fit one configuration on ``train_df`` and, if given, score and threshold it on ``val_df``.

    Args:
        config: a :class:`RunConfig` or a dict such as
            ``{"model": "svm", "features": "char", "view": "html"}``; missing
            settings come from :data:`DEFAULT_FEATURES` and :data:`DEFAULT_MODELS`.
        train_df: training pages with the ``view`` column, ``label`` and ``pair_id``.
        val_df: optional validation pages. When given, the threshold is fixed on
            them (PLAN section 6.5) and the validation metrics are computed.
        features: precomputed :class:`FeatureMatrices` for this feature setting,
            so several models can share one vectorizer (the grid runner does this).
        n_jobs: worker processes for hashing and SVM calibration.

    Returns:
        A :class:`TrainResult` whose ``pipeline`` takes raw text of the config's view.
    """
    from training.data_sources import group_keys

    config = RunConfig.from_dict(config)
    labels = train_df["label"].to_numpy().astype(int)
    train_texts = train_df[config.view].tolist()
    val_texts = val_df[config.view].tolist() if val_df is not None else None
    timings: dict[str, float] = {}

    if config.model == "keyword":
        start = perf_counter()
        pipeline = Pipeline([("classifier", KeywordScorer().fit(train_texts, labels))])
        timings["classifier_fit"] = perf_counter() - start
        fit_seconds, n_features = timings["classifier_fit"], 0
        val_scores = _positive_scores(pipeline, val_texts) if val_texts is not None else None
    else:
        if features is None:
            features = fit_features(config.feature_params, train_texts, val_texts, n_jobs=n_jobs)
        timings["features_fit"] = features.fit_seconds
        timings["features_val"] = features.val_seconds
        classifier = build_classifier(config, group_keys(train_df), labels, n_jobs=n_jobs)
        start = perf_counter()
        classifier.fit(features.x_train, labels)
        timings["classifier_fit"] = perf_counter() - start
        pipeline = Pipeline([("features", features.vectorizer), ("classifier", classifier)])
        fit_seconds = features.fit_seconds + timings["classifier_fit"]
        n_features = features.n_features
        val_scores = None
        if val_texts is not None:
            x_val = features.x_val if features.x_val is not None else features.vectorizer.transform(val_texts)
            val_scores = _positive_scores(classifier, x_val)

    result = TrainResult(config, pipeline, fit_seconds, len(train_df), n_features, timings=timings)
    if val_df is not None:
        val_labels = val_df["label"].to_numpy().astype(int)
        result.val_scores = val_scores
        result.threshold = threshold_at_fpr(val_labels, val_scores)
        result.val_metrics = compute_metrics(val_labels, val_scores, result.threshold,
                                             pair_ids=val_df["pair_id"].tolist())
    return result


def for_inference(pipeline):
    """Return a copy of a fitted pipeline set to one process (what the app and evaluation use)."""
    pipeline = copy.deepcopy(pipeline)
    for step in pipeline.get_params(deep=True).values():
        if isinstance(step, ParallelHashingVectorizer):
            step.n_jobs = 1
    return pipeline


# --------------------------------------------------------------------------- explanations


def top_ngrams(pipeline, k: int = 50, sample_texts=None, max_sample: int = 300) -> pd.DataFrame:
    """List the n-grams with the largest positive and negative Logistic Regression weights.

    Positive weights push towards "injection". With a vocabulary
    (``TfidfVectorizer``) the names are exact. With hashing, the names are
    recovered by hashing the n-grams of up to ``max_sample`` training pages;
    colliding n-grams are joined with ``" | "``.

    Args:
        pipeline: a fitted pipeline from :func:`train_one` with a Logistic Regression.
        k: n-grams per direction.
        sample_texts: training pages used to name hashed features.
        max_sample: how many of them to read.

    Returns:
        Columns ``direction`` (``injection``/``benign``), ``rank``, ``ngram``, ``weight``.
    """
    classifier = pipeline.named_steps["classifier"]
    vectorizer = pipeline.named_steps["features"]
    weights = np.asarray(classifier.coef_).ravel()
    order = np.argsort(weights)
    picks = {"injection": order[::-1][:k], "benign": order[:k]}
    columns = {int(i) for indexes in picks.values() for i in indexes}
    texts = list(sample_texts if sample_texts is not None else [])[:max_sample]
    names = _feature_names(vectorizer, columns, len(weights), texts)
    rows = []
    for direction, indexes in picks.items():
        for rank, index in enumerate(indexes, start=1):
            rows.append({"direction": direction, "rank": rank,
                         "ngram": names.get(int(index), f"<hash {int(index)}>"),
                         "weight": float(weights[index])})
    return pd.DataFrame(rows)


def _feature_names(vectorizer, columns: set[int], width: int, texts: list[str]) -> dict[int, str]:
    """Resolve selected coefficient columns in a fitted text or HTML feature block."""
    if isinstance(vectorizer, FeatureUnion):
        blocks = dict(vectorizer.transformer_list)
        content = blocks["content"].named_steps["vectorize"].get_feature_names_out()
        raw_width = width - len(content)
        raw_columns = {column for column in columns if column < raw_width}
        return {
            **_feature_names(blocks["raw"], raw_columns, raw_width, texts),
            **{column: str(content[column - raw_width]) for column in columns if column >= raw_width},
        }
    if isinstance(vectorizer, TfidfVectorizer):
        vocabulary = vectorizer.get_feature_names_out()
        return {column: str(vocabulary[column]) for column in columns}
    steps = vectorizer.named_steps
    buckets = {column: int(steps["select"].columns_[column]) if "select" in steps else column
               for column in columns}
    names = _name_hashed(steps["hash"], set(buckets.values()), texts)
    return {column: names.get(bucket, f"<hash {bucket}>") for column, bucket in buckets.items()}


def _name_hashed(hasher: ParallelHashingVectorizer, wanted: set[int], texts: list[str]) -> dict[int, str]:
    """Map hash buckets back to the n-grams (from ``texts``) that fall into them."""
    if not wanted:
        return {}
    analyze = hasher.hashing_vectorizer().build_analyzer()
    feature_hasher = FeatureHasher(n_features=hasher.n_features, input_type="string", alternate_sign=False)
    found: dict[int, list[str]] = {}
    for text in texts:
        grams = sorted(set(analyze(text)))
        if not grams:
            continue
        buckets = feature_hasher.transform([[g] for g in grams]).indices
        for gram, bucket in zip(grams, buckets):
            if bucket in wanted:
                names = found.setdefault(int(bucket), [])
                if gram not in names and len(names) < 3:
                    names.append(gram)
    return {bucket: " | ".join(names) for bucket, names in found.items()}
