"""Check the committed Colab runner without Colab, the dataset, or a GPU."""

import ast
import json
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "colab" / "qwen_features.ipynb"


def test_colab_notebook_has_safe_unexecuted_cells():
    """Check notebook structure, parse Python cells, and rule out embedded credentials."""
    raw = NOTEBOOK.read_text()
    notebook = json.loads(raw)
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert cells and cells[0]["cell_type"] == "markdown"

    sources = []
    for i, cell in enumerate(cells):
        assert cell["cell_type"] in {"code", "markdown"}
        if cell["cell_type"] == "code":
            assert cells[i - 1]["cell_type"] == "markdown"
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            source = "".join(cell["source"])
            ast.parse(source)
            sources.append(source)

    code = "\n".join(sources)
    assert "--device cuda" in code
    assert "--dtype fp16" in code
    assert re.search(r"""userdata\.get\(\s*["']HF_TOKEN["']\s*\)""", code)
    assert "--push" not in code
    assert not re.search(r"\b(?:hf_|gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b", raw)
    assert not re.search(r"(?i)\bbearer\s+[a-z0-9_.-]{16,}", raw)


def test_colab_notebook_validates_against_nbformat():
    """Validate the full v4 schema when the developer validator is installed."""
    nbformat = pytest.importorskip("nbformat")
    notebook = nbformat.read(NOTEBOOK, as_version=nbformat.NO_CONVERT)
    nbformat.validate(notebook)
