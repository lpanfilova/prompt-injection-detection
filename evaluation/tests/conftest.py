import pandas as pd
import pytest


@pytest.fixture
def split_frame():
    def make(prefix, labels=(0, 1, 0, 1)):
        return pd.DataFrame({
            "entry_id": [f"{prefix}-{i}" for i in range(len(labels))],
            "pair_id": [f"{prefix}-pair-{i // 2}" for i in range(len(labels))],
            "markdown": [f"Notes for {prefix} {i}" for i in range(len(labels))],
            "html": [f"<main>{prefix} example {i}</main>" for i in range(len(labels))],
            "label": list(labels),
            "domain": ["docs.example.test"] * len(labels),
            "attack_type": ["marker" if label else None for label in labels],
        })
    return make
