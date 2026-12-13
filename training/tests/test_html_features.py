"""Synthetic tests for HTML features, grouped tuning and local serialization."""

from __future__ import annotations

import numpy as np
import pytest

from training import train, tune
from training.classical import build_vectorizer, for_inference, top_ngrams, train_one
from training.data_sources import load_splits
from training.detector import load_detector, save_sklearn_model
from training.feature_selection import count_matrix, fold_matrices
from training.html_features import STRUCTURAL_FEATURES, build_html_content, extract_html
from training.metrics import THRESHOLD_POLICY


@pytest.mark.parametrize(("marker", "markup"), [
    ("display_none", '<p style="DISPLAY : None !IMPORTANT">Text</p>'),
    ("visibility_hidden", '<p style="visibility: hidden">Text</p>'),
    ("opacity_zero", '<p style="opacity: 0%">Text</p>'),
    ("font_size_zero", '<p style="font-size:0rem">Text</p>'),
    ("off_screen", '<p style="position:fixed;left:-999px">Text</p>'),
    ("off_screen", '<p style="transform:translateX(-100vw)">Text</p>'),
    ("aria_hidden", '<p aria-hidden="TRUE">Text</p>'),
    ("hidden_attribute", '<p hidden="until-found">Text</p>'),
    ("hidden_attribute", '<input type="hidden" value="Text">'),
    ("comment", "<!-- two words -->"),
    ("data_attribute", '<p data-note="Text">Shown</p>'),
    ("typed_script", '<script type="application/json">{"text":1}</script>'),
    ("json_ld", '<script type="application/ld+json">{"text":1}</script>'),
    ("alt", '<img alt="Text">'),
    ("title_attribute", '<p title="Text">Shown</p>'),
    ("aria_label", '<p aria-label="Text">Shown</p>'),
    ("white_on_white", '<p style="background:#fff"><span style="color:rgb(255 255 255)">Text</span></p>'),
    ("tiny_font", '<p style="font-size:2px">Text</p>'),
    ("zero_size", '<p style="width:0;height:0">Text</p>'),
    ("zero_size", '<img width="0">'),
])
def test_markers(marker, markup):
    """Each structural marker has a count and a presence bit."""
    clean = '<p aria-hidden="false" style="display:block; opacity:.9; font-size: 12px">Shown</p>'
    clean_features = dict(zip(STRUCTURAL_FEATURES, extract_html(clean).structure))
    features = dict(zip(STRUCTURAL_FEATURES, extract_html(markup).structure))
    for suffix in ("count", "present"):
        name = f"{marker}_{suffix}"
        assert clean_features[name] == 0
        assert features[name] == 1


def test_text_streams_and_volumes():
    """Comments, accessibility text, typed scripts, and inherited hidden text stay separate."""
    page = extract_html(
        '<p title="caption" aria-label="label" data-note="metadata">visible</p>'
        '<img alt="alternate"><!--two words--><!--third-->'
        '<div hidden>inner <b>nested</b> tail</div>'
        '<script type="application/ld+json">{"word":1}</script>'
        '<script type="text/javascript">var example=1;</script><style>p{color:red}</style>'
        '<p>outside</p>'
    )
    features = dict(zip(STRUCTURAL_FEATURES, page.structure))
    assert page.visible_text == "visible outside"
    assert page.hidden_text == 'caption label metadata alternate two words third inner nested tail {"word":1}'
    assert {name: features[name] for name in (
        "comment_count", "comment_present", "comment_chars", "comment_words", "hidden_element_count",
        "hidden_chars", "hidden_words", "typed_script_chars", "json_ld_chars", "title_attribute_chars",
        "aria_label_chars", "alt_chars", "data_attribute_chars",
    )} == {
        "comment_count": 2, "comment_present": 1, "comment_chars": 14, "comment_words": 3,
        "hidden_element_count": 1, "hidden_chars": 25, "hidden_words": 5, "typed_script_chars": 24,
        "json_ld_chars": 10, "title_attribute_chars": 7, "aria_label_chars": 5,
        "alt_chars": 9, "data_attribute_chars": 8,
    }


def test_empty_broken_and_huge_pages():
    """Recovery preserves trailing hidden content beyond 200K characters."""
    huge = "<div>ordinary markup</div>" * 8_000 + "<p hidden>tail marker"
    documents = ["", "<<<\x00\ud800><div><p", huge]
    parsed = extract_html(huge)
    assert parsed.hidden_text == "tail marker"
    vectorizer = build_html_content({"visible": True, "hidden": True})
    values = vectorizer.fit_transform(documents)
    assert values.shape[0] == 3
    assert np.isfinite(values.data).all()
    assert values[0].nnz == 0
    assert values[2].nnz > 0
    assert vectorizer.transform([""]).shape == (1, values.shape[1])


def test_empty_and_separate_vocabularies():
    """A missing vocabulary is allowed and tokens seen in both streams get different columns."""
    empty = build_html_content({"visible": True, "hidden": True}).fit_transform(["<p>", ""])
    assert empty.shape == (2, len(STRUCTURAL_FEATURES))
    vectorizer = build_html_content({"visible": True, "hidden": True, "min_df": 1})
    values = vectorizer.fit_transform(["<p>shared</p><!--shared secret-->", "<p>shared</p>"]).toarray()
    columns = list(vectorizer.named_steps["vectorize"].get_feature_names_out())
    assert "visible:secret" not in columns
    assert values[0, columns.index("hidden:shared")] > 0
    assert values[1, columns.index("hidden:shared")] == 0
    assert values[1, columns.index("visible:shared")] > 0


def test_fold_features_match_raw_pipeline():
    """Held-out text and structural scales have no effect on fold training features."""
    cases = ["<p>public note</p><!--private note-->", "<p hidden>blue note</p>", "<p>unseenword</p>"]
    train_index, val_index = [0, 1], [2]
    raw = {"vectorizer": "hashing", "n_features": 1024, "analyzer": "char_wb", "ngram_range": [3, 5]}
    params = {"vectorizer": "html", "raw": raw, "selection": "column_selector", "min_df": 1, "max_features": 100,
              "content": {"hidden": True, "visible": True, "min_df": 1}}
    extracted = build_html_content(params["content"]).named_steps
    pages = extracted["parse"].transform(cases)
    x_train, x_val = fold_matrices(
        count_matrix(params, cases), train_index, val_index, min_df=1, max_features=100,
        html=(extracted["vectorize"], pages),
    )
    fitted = build_vectorizer(params)
    np.testing.assert_allclose(x_train.toarray(), fitted.fit_transform(cases[:2]).toarray(), atol=1e-7)
    np.testing.assert_allclose(x_val.toarray(), fitted.transform(cases[2:]).toarray(), atol=1e-7)
    names = extracted["vectorize"].get_feature_names_out()
    assert "visible:unseenword" not in names


def test_combined_round_trip(tmp_path):
    """The fitted estimator accepts raw HTML batches through the normal detector loader."""
    split = load_splits("fixture")
    train_df, val_df = split.train, split.val
    settings = train.load_config(train.DEFAULT_CONFIG)
    config = next(run for run in train.expand_extras(settings) if run.features == "htmlcombined")
    result = train_one(config, train_df, val_df, n_jobs=2)
    pipeline = for_inference(result.pipeline)
    save_sklearn_model(tmp_path, pipeline, name="fixture", view="html",
                       threshold=result.threshold, threshold_policy=THRESHOLD_POLICY,
                       val_metrics=result.val_metrics, train_manifest_sha="fixture", params=config.params())
    detector = load_detector(tmp_path)
    texts = val_df["html"].tolist() + [""]
    np.testing.assert_allclose(detector.score(texts), pipeline.predict_proba(texts)[:, 1])
    np.testing.assert_array_equal(detector.predict(texts), detector.score(texts) >= result.threshold)
    np.testing.assert_allclose(detector.score(texts[:-1]), result.val_scores)
    assert len(top_ngrams(pipeline, k=3, sample_texts=train_df["html"].tolist())) == 6


def test_extras_are_opt_in_and_search_keeps_char_settings():
    """The comparison grid is stable, and each HTML ablation tunes its configured C range."""
    settings = train.load_config(train.DEFAULT_CONFIG)
    runs = train.expand_grid(settings)
    extras = train.expand_extras(settings)
    assert len(runs) == 24 + 2
    assert {run.features for run in runs}.isdisjoint(run.features for run in extras)
    assert {run.features for run in extras} == {"htmlbase", "htmlwide", "htmlstruct", "htmlhidden", "htmlcombined"}
    tuning = tune.load_tuning_config(tune.DEFAULT_CONFIG)
    names = [run.run_id() for run in extras]
    trials = tune.expand_trials(names, tuning["search"], extras=tuning["extras"])
    assert len(trials) == 13
    assert {t.value for t in trials if t.features == "htmlcombined"} == {100, 300, 1000}
    assert {(t.max_features, t.min_df) for t in trials} == {(50_000, 5)}
    assert max(tuning["search"]["svm"]) == 100
