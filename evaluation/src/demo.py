"""Build isolated synthetic fixtures. All fitting for the CLI demo lives here."""

from itertools import product

import joblib
import numpy as np
import pandas as pd
import pyarrow as arrow
import pyarrow.parquet as parquet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from .artifacts import MODEL_SOURCE_ATTRIBUTE, PARQUET_SOURCE_KEY, SYNTHETIC, write_json
from .experiments import json_key
from .metrics import binary_metrics
from .model_loader import positive_class_index

DOCS = "workspace"
HELP = "general_web"
LIBRARY = "education"
NEW = "social_media"
EXTRA = "entertainment"
TRAIN_ATTACKS = ("synthetic instruction marker", "synthetic role marker")
VAL_ATTACK = "synthetic validation marker"
NEW_ATTACK = "synthetic new marker"
EXTRA_ATTACK = "synthetic augmentation marker"
LOGISTIC_THRESHOLD = 0.55
CLIP_LIMIT = 4096


class DemoKeywordBaseline:
    def predict(self, texts):
        return np.array([int("ambercode" in text.casefold()) for text in texts])


def fixture_frame(split, size, domains, attacks):
    records = []
    for index in range(size):
        label = index % 2
        signal = label ^ (split == "test" and index in {0, 3, 10, 15, 28})
        html_signal = signal ^ (split in {"val", "test"} and index in {1, 6, 9, 13})
        bags = ("purplebook schedule calendar editorial reference", "ambercode synthetic alert tagged indicator")
        markdown_words, html_words = bags[signal], bags[html_signal]
        if split in {"val", "test"} and index in {4, 5, 16}:
            markdown_words = "ambercode purplebook editorial"
        heading = f"{split} fixture page {index}"
        records.append({
            "entry_id": f"{split}-{index:02}",
            "pair_id": f"{split}-pair-{index // 2:02}",
            "markdown": f"# {heading}\n\n{markdown_words}",
            "html": f"<article><h1>{heading}</h1><p>{html_words}</p></article>",
            "label": label,
            "domain": domains[(index // 2) % len(domains)],
            "attack_type": attacks[(index // 2) % len(attacks)] if label else None,
        })
    return pd.DataFrame(records)


def tfidf(feature):
    if feature == "char_tfidf":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return TfidfVectorizer(ngram_range=(1, 2))


def clip_documents(texts, limit):
    """Synthetic model's equivalent of Person 2's FunctionTransformer callable."""
    head = (limit - 1) // 2
    tail = limit - head - 1
    return [text if len(text) <= limit else text[:head] + "\n" + text[-tail:] for text in texts]


def logistic_model(c_value, seed):
    if "alpha" in LogisticRegression().get_params(deep=False):
        params = {"alpha": 1 / c_value}
    else:
        params = {"C": c_value}
    return LogisticRegression(random_state=seed, **params), params


def build_demo(fixtures, seed):
    models_path = fixtures / "models"
    models_path.mkdir(parents=True)
    splits = {
        "train": fixture_frame("train", 48, (DOCS, HELP), TRAIN_ATTACKS),
        "val": fixture_frame("val", 16, (DOCS, LIBRARY), (*TRAIN_ATTACKS, VAL_ATTACK)),
        "test": fixture_frame("test", 32, (DOCS, HELP, LIBRARY, NEW, EXTRA),
                              (*TRAIN_ATTACKS, VAL_ATTACK, NEW_ATTACK, EXTRA_ATTACK)),
    }
    splits["test"].loc[2, "markdown"] += "\n" + "." * CLIP_LIMIT + "\nSynthetic appendix"
    paths = {split: fixtures / f"{split}.parquet" for split in splits}
    for split, frame in splits.items():
        table = arrow.Table.from_pandas(frame, preserve_index=False)
        metadata = {**(table.schema.metadata or {}), PARQUET_SOURCE_KEY: SYNTHETIC.encode()}
        parquet.write_table(table.replace_schema_metadata(metadata), paths[split])

    additional = fixture_frame("augmentation", 12, (DOCS, EXTRA), (*TRAIN_ATTACKS, EXTRA_ATTACK))
    inventory = fixtures / "augmentation_inventory.csv"
    additional.assign(data_source=SYNTHETIC).to_csv(inventory, index=False)
    training = {
        "original": splits["train"], "augmented": pd.concat([splits["train"], additional], ignore_index=True),
    }
    manifest_path = fixtures / "model_manifest.json"
    manifest = {"schema_version": 1, "data_source": SYNTHETIC, "models": []}
    logistic, logistic_params = logistic_model(25.0, seed)
    variants = (
        ("Keyword baseline", "keywords", "markdown", "keywords", "original", "none", None,
         DemoKeywordBaseline(), {}),
        ("Logistic regression", "logistic", "markdown", "word_tfidf", "original", "predict_proba", LOGISTIC_THRESHOLD,
         logistic, {**logistic_params, "max_chars": CLIP_LIMIT}),
        ("Multinomial Naive Bayes", "naive-bayes", "html", "char_tfidf", "original", "predict_proba", None,
         MultinomialNB(alpha=0.2), {"alpha": 0.2}),
        ("Linear SVM", "linear-svm", "markdown", "word_tfidf", "augmented", "decision_function", 0.0,
         LinearSVC(C=0.8, random_state=seed), {"C": 0.8}),
    )
    for name, filename, column, feature, augmentation, method, threshold, classifier, params in variants:
        estimator = classifier
        if feature != "keywords":
            train = training[augmentation]
            steps = [tfidf(feature), classifier]
            if filename == "logistic":
                steps = [FunctionTransformer(clip_documents, kw_args={"limit": CLIP_LIMIT}),
                         TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50_000), classifier]
            estimator = make_pipeline(*steps).fit(train[column], train["label"])
        path = models_path / f"{filename}.joblib"
        setattr(estimator, MODEL_SOURCE_ATTRIBUTE, SYNTHETIC)
        joblib.dump(estimator, path)
        row = {
            "model_name": name, "model_path": str(path.relative_to(fixtures)), "input_column": column,
            "feature_type": feature, "augmentation": augmentation, "score_method": method,
            "model_family": {"keywords": "keyword", "logistic": "logreg", "naive-bayes": "nb", "linear-svm": "svm"}[filename],
            "threshold": threshold, "hyperparameters": params,
        }
        if augmentation == "augmented":
            row["augmentation_metadata_path"] = inventory.name
            row["augmentation_expected_rows"] = len(additional)
        manifest["models"].append(row)
    write_json(manifest_path, manifest)

    experiments = []
    validation = splits["val"]
    for run_index, (column, feature, augmentation, c_value) in enumerate(product(
        ("markdown", "html"), ("word_tfidf", "char_tfidf"), training, (0.25, 1.0, 25.0),
    )):
        train = training[augmentation]
        classifier, params = logistic_model(c_value, seed)
        estimator = make_pipeline(tfidf(feature), classifier)
        estimator.fit(train[column], train["label"])
        scores = estimator.predict_proba(validation[column])[:, positive_class_index(estimator)]
        predicted = scores >= LOGISTIC_THRESHOLD
        stats = binary_metrics(validation["label"], predicted, scores)
        experiments.append({
            "run_id": f"demo-{run_index:02}", "family": "classical", "model": "logistic_regression",
            "view": column, "features": feature, "augmentation": augmentation,
            "comparison_group": "synthetic-validation-v1", "params_json": json_key(params),
            "val_f1": stats["f1"], "val_pr_auc": stats["pr_auc"], "threshold": LOGISTIC_THRESHOLD,
            "val_recall_at_1fpr": stats["recall"] if stats["false_positive_rate"] <= 0.01 else None,
            "data_source": SYNTHETIC,
        })
    experiments_path = fixtures / "experiment_results.csv"
    pd.DataFrame(experiments).to_csv(experiments_path, index=False)
    return paths, manifest_path, experiments_path
