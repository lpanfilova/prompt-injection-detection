"""Validate the unexecuted LoRA notebook without Colab or private data."""

import ast
import json
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "colab" / "qwen_lora.ipynb"


def test_lora_notebook_uses_private_secrets_and_only_train_val():
    """Check syntax, downloads, resume, and the absence of outputs and token literals."""
    raw = NOTEBOOK.read_text()
    notebook = json.loads(raw)
    assert notebook["nbformat"] == 4
    assert notebook["cells"][0]["cell_type"] == "markdown"
    code = []
    for previous, cell in zip(notebook["cells"], notebook["cells"][1:]):
        if cell["cell_type"] == "code":
            assert previous["cell_type"] == "markdown"
            assert cell["execution_count"] is None and not cell["outputs"]
            source = "".join(cell["source"])
            syntax = ast.parse(source)
            if cell["id"] == "download":
                files = next(node.value for node in syntax.body if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == "DATA_FILES"
                                     for target in node.targets))
                assert ast.literal_eval(files) == ("train.parquet", "val.parquet", "manifest.json")
            code.append(source)
    source = "\n".join(code)
    assert re.search(r"""userdata\.get\(\s*["']HF_TOKEN["']\s*\)""", source)
    assert "--resume" in source and "--evaluate-only" in source
    assert "test.parquet" not in raw
    assert "--push" not in "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"\b(?:hf_|gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b", raw)
    assert not re.search(r"(?i)\bbearer\s+[a-z0-9_.-]{16,}", raw)


def test_lora_notebook_v4_schema():
    """Use nbformat to verify the full schema when the optional validator is installed."""
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))
