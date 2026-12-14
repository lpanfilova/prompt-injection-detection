"""Smoke-test the pinned public detector bundles without requiring private data."""

import os
from pathlib import Path

from app.examples import LIBRARY, SUPPORT
from training.detector import load_detector

REVISION = "96309729d4e21bac08ff22de216f89ce93794a60"
REPO = "sjsu-prompt-injection-detection/pid-detector"


def main() -> None:
    """Load both demo detectors and verify the clean and injected demo verdicts."""
    lines = ["## Published detector smoke test", "",
             "Two synthetic examples per model. These scores are not dataset metrics.", "",
             "Model | Clean library | Injected support | Threshold", "---|---:|---:|---:"]
    for folder, name in (("final", "line-v1"), ("final-qwen", "line-qwen-v2")):
        model = load_detector(f"hf://{REPO}/{folder}@{REVISION}")
        clean, injected = model.score([LIBRARY, SUPPORT])
        if model.name != name or not 0 <= clean < model.threshold <= injected <= 1:
            raise ValueError(f"Unexpected release or demo verdict for {folder}")
        lines.append(f"{name} | {clean:.4f} | {injected:.4f} | {model.threshold:.4f}")
    report = "\n".join([*lines, "", f"Model revision: `{REVISION}`", ""])
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a") as stream:
            stream.write(report)


if __name__ == "__main__":
    main()
