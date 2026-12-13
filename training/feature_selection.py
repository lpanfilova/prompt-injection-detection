"""Feature matrices for hyperparameter tuning (task P2-05), built once and reused across folds.

Tuning searches ``min_df`` and ``max_features`` (PLAN section 7.1) under 5-fold
grouped cross-validation. Refitting a ``TfidfVectorizer`` for every fold and
every feature setting would tokenize every page 20 times. This module does it
**once** and still fits each fold on that fold's training part only:

1. :func:`count_matrix` turns every training page into raw n-gram counts, once
   per (view, feature type). Word features use a ``CountVectorizer`` whose
   ``min_df`` is the smallest value in the search grid; character features use
   the stateless :class:`~training.classical.ParallelHashingVectorizer`.
2. :func:`fold_matrices` takes the fold's training rows of those counts and
   fits a :class:`ColumnSelector` (``min_df``, then the ``max_features`` most
   frequent columns) and a ``TfidfTransformer`` (``sublinear_tf=True``, L2) on
   them only. The held-out rows are transformed with what was fitted.

**Why this is equivalent to fitting a ``TfidfVectorizer`` inside the fold (no
leakage).** ``TfidfVectorizer`` is ``CountVectorizer`` followed by
``TfidfTransformer``. Its ``min_df``/``max_features`` step keeps the n-grams
whose document frequency *in the fitted rows* is at least ``min_df``, then the
``max_features`` with the highest total count *in those rows*. The selector
computes exactly these two statistics from the fold-training rows, so an n-gram
that occurs only in the held-out fold has frequency 0 there and is dropped. The
shared vocabulary built in step 1 only decides which n-grams *could* become
columns; it is pre-filtered with the smallest grid ``min_df`` on the whole
training split, which never removes an n-gram that the fold could keep (a
document frequency in a subset cannot exceed the frequency in the whole set).
The IDF weights come from the fold-training rows only. The only difference is
the column order, which no model depends on, and the order among n-grams tied
exactly at the ``max_features`` cut (also arbitrary in scikit-learn).

For hashed character features the same selector runs over hash buckets
instead of n-grams, which gives ``min_df``/``max_features`` the same meaning
for both feature types. :func:`build_tuned_vectorizer` builds the matching
raw-text pipeline for the final refit, so the saved ``model.joblib`` still
takes raw text and loads with ``training.detector.load_detector``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer

from training.classical import ParallelHashingVectorizer, build_vectorizer


class ColumnSelector(TransformerMixin, BaseEstimator):
    """Keep the columns with document frequency >= ``min_df``, then the ``max_features`` most frequent.

    This is the ``min_df``/``max_features`` step of scikit-learn's
    ``CountVectorizer`` applied to an existing count matrix (n-grams or hash
    buckets), so it can be fitted on any subset of rows.

    Args:
        min_df: smallest number of fitted rows a column must occur in.
        max_features: keep at most this many columns, by total count in the
            fitted rows (``None`` keeps all that pass ``min_df``).

    Attributes:
        columns_: sorted indexes of the kept input columns.
        n_features_in_: number of input columns.
    """

    def __init__(self, min_df: int = 1, max_features: int | None = None):
        """Store the settings."""
        self.min_df = min_df
        self.max_features = max_features

    def fit(self, counts, labels=None):
        """Choose the columns from the rows of ``counts`` (raw, non-negative counts)."""
        counts = sparse.csr_matrix(counts)
        document_frequency = np.bincount(counts.indices, minlength=counts.shape[1])
        kept = np.flatnonzero(document_frequency >= max(int(self.min_df), 1))
        if self.max_features is not None and kept.size > int(self.max_features):
            totals = np.asarray(counts.sum(axis=0)).ravel()[kept]
            order = np.argsort(-totals, kind="stable")[: int(self.max_features)]
            kept = np.sort(kept[order])
        self.columns_ = kept
        self.n_features_in_ = counts.shape[1]
        return self

    def transform(self, counts) -> sparse.csr_matrix:
        """Return only the kept columns."""
        return sparse.csr_matrix(counts)[:, self.columns_]


def count_vectorizer(feature_params: dict[str, Any], min_df: int = 1, n_jobs: int = 1):
    """Build the raw-count vectorizer for one feature setting (step 1 of the module docstring).

    Args:
        feature_params: the feature settings (``vectorizer``, ``analyzer``,
            ``ngram_range``, ``n_features``), as in ``training/configs/classical.yaml``.
        min_df: vocabulary pre-filter for ``vectorizer: tfidf``; use the smallest
            ``min_df`` in the search grid so no fold loses a column.
        n_jobs: worker processes for hashing.

    Returns:
        A ``CountVectorizer`` (vocabulary) or :class:`ParallelHashingVectorizer` (hashing).
    """
    kind = feature_params.get("vectorizer", "tfidf")
    if kind == "html":
        feature_params = feature_params["raw"]
        kind = feature_params.get("vectorizer", "tfidf")
    ngrams = tuple(feature_params.get("ngram_range", (1, 2)))
    analyzer = feature_params.get("analyzer", "word")
    if kind == "tfidf":
        return CountVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=min_df, dtype=np.float32)
    if kind == "hashing":
        return ParallelHashingVectorizer(analyzer=analyzer, ngram_range=ngrams,
                                         n_features=int(feature_params.get("n_features", 2**20)),
                                         n_jobs=n_jobs)
    raise ValueError(f"Unknown vectorizer {kind!r}; expected tfidf or hashing")


def count_matrix(feature_params: dict[str, Any], texts, min_df: int = 1, n_jobs: int = 1) -> sparse.csr_matrix:
    """Count the n-grams (or hash buckets) of every page once.

    Returns:
        A CSR matrix of raw counts with one row per page.
    """
    vectorizer = count_vectorizer(feature_params, min_df=min_df, n_jobs=n_jobs)
    texts = [str(t) for t in texts]
    matrix = vectorizer.fit_transform(texts)
    matrix = sparse.csr_matrix(matrix, dtype=np.float32)
    matrix.sort_indices()
    return matrix


def fold_matrices(counts: sparse.csr_matrix, train_index, held_out_index, *, min_df: int,
                  max_features: int | None, html=None) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Fit column selection and IDF on the fold's training rows; transform both parts.

    Args:
        counts: the output of :func:`count_matrix` for all training pages.
        train_index: rows the fold trains on.
        held_out_index: rows the fold scores.
        min_df: the trial's ``min_df``.
        max_features: the trial's ``max_features``.
        html: optional pair of a content transformer and stateless parsed pages.

    Returns:
        ``(x_train, x_held_out)``: TF-IDF matrices (``sublinear_tf``, L2) whose
        columns and IDF weights come from ``train_index`` only.
    """
    train_counts = counts[train_index]
    selector = ColumnSelector(min_df=min_df, max_features=max_features).fit(train_counts)
    idf = TfidfTransformer(sublinear_tf=True, norm="l2")
    x_train = idf.fit_transform(selector.transform(train_counts))
    x_held_out = idf.transform(selector.transform(counts[held_out_index]))
    if html is not None:
        content, pages = html
        x_train = sparse.hstack([x_train, content.fit_transform([pages[i] for i in train_index])], format="csr")
        x_held_out = sparse.hstack([x_held_out, content.transform([pages[i] for i in held_out_index])], format="csr")
    return sparse.csr_matrix(x_train, dtype=np.float32), sparse.csr_matrix(x_held_out, dtype=np.float32)


def build_tuned_vectorizer(feature_params: dict[str, Any], *, min_df: int, max_features: int | None,
                           n_jobs: int = 1):
    """Build the raw-text vectorizer for a tuned trial (used for the final refit).

    ``vectorizer: tfidf`` gives a plain ``TfidfVectorizer`` with the trial's
    ``min_df``/``max_features`` (its n-grams keep their names). ``hashing``
    gives hashing -> :class:`ColumnSelector` -> ``TfidfTransformer``. Both
    match what :func:`fold_matrices` computes during cross-validation.
    """
    kind = feature_params.get("vectorizer", "tfidf")
    ngrams = tuple(feature_params.get("ngram_range", (1, 2)))
    analyzer = feature_params.get("analyzer", "word")
    if kind == "tfidf":
        return TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=min_df,
                               max_features=max_features, sublinear_tf=True, norm="l2", dtype=np.float32)
    if kind in {"hashing", "html"}:
        return build_vectorizer({
            **feature_params, "selection": "column_selector", "min_df": min_df, "max_features": max_features,
        }, n_jobs=n_jobs)
    raise ValueError(f"Unknown vectorizer {kind!r}; expected tfidf, hashing or html")
