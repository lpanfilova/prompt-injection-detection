"""Tests for ``training.model_card``."""

import json

import pytest

from training.model_card import CARD_FIELDS, build_model_card, read_model_card, write_model_card

FIELDS = dict(
    name="x", family="sklearn", view="markdown", threshold=0.5, threshold_policy="p",
    train_manifest_sha="abc", val_metrics={"pr_auc": 0.9}, params={"C": 1.0},
)


def test_card_has_exactly_the_plan_fields(tmp_path):
    """The written card has the PLAN 6.3 fields, in order, and reads back unchanged."""
    path = write_model_card(tmp_path, **FIELDS)
    card = json.loads(path.read_text())
    assert tuple(card) == CARD_FIELDS
    assert card["version"] == "x" and card["git_sha"]
    assert read_model_card(tmp_path) == card


@pytest.mark.parametrize("change", [{"family": "xgboost"}, {"view": "pdf"}, {"threshold": 1.5}])
def test_invalid_values_are_rejected(change):
    """Unknown families and views, and thresholds outside 0..1, raise."""
    with pytest.raises(ValueError):
        build_model_card(**{**FIELDS, **change})


def test_read_rejects_missing_field(tmp_path):
    """A card without a required field fails loudly."""
    card = build_model_card(**FIELDS)
    del card["threshold_policy"]
    (tmp_path / "model_card.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="threshold_policy"):
        read_model_card(tmp_path)
