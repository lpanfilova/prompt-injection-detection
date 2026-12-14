"""Regression tests for model publication without copying private records."""

import json

import pytest

from infra.pipeline_artifacts import stage_models


@pytest.mark.parametrize("family,files", [
    ("sklearn", ["model.joblib"]),
    ("qwen-head", ["head.pt", "qwen.json"]),
    ("line-qwen", ["line_model.joblib", "head.joblib", "stacker.joblib", "qwen.json"]),
])
def test_model_bundle(tmp_path, family, files):
    """Require exactly the detector's runtime files and exclude extra predictions."""
    source = tmp_path / "trained" / "candidate"
    source.mkdir(parents=True)
    (source / "model_card.json").write_text(json.dumps({"family": family}))
    for filename in [*files, "predictions.csv"]:
        (source / filename).touch()
    target = tmp_path / "publish"
    stage_models(source.parent, target)
    assert {p.name for p in (target / "candidate").iterdir()} == {"model_card.json", *files}
