"""Upload one local model folder to a subfolder of a Hugging Face model repo.

The folder must already hold ``model_card.json`` (checked before uploading).
After uploading, the model loads with ``load_detector("hf://<repo>/<name>")``.
The repo must already exist; this command never creates one. ``HF_TOKEN`` is
read from the environment.

Example::

    python -m training.publish --model training/artifacts/models/v0 --repo <org>/pid-detector
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from training.model_card import read_model_card


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line options (run with ``--help`` for the list)."""
    parser = argparse.ArgumentParser(
        prog="python -m training.publish",
        description="Upload a local model folder to <repo>/<name> on the Hugging Face Hub. "
        "The repo must exist already; nothing is created.",
    )
    parser.add_argument("--model", type=Path, required=True, help="local model folder")
    parser.add_argument("--repo", required=True, help="model repo id, such as <org>/pid-detector")
    parser.add_argument("--name", help="subfolder in the repo (default: the card's name)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> str:
    """Check the card, upload the folder, and return its ``hf://`` URI."""
    from huggingface_hub import HfApi

    args = parse_args(argv)
    card = read_model_card(args.model)
    name = args.name or card["name"]
    HfApi(token=os.environ.get("HF_TOKEN") or None).upload_folder(
        repo_id=args.repo, repo_type="model", folder_path=str(args.model), path_in_repo=name,
        commit_message=f"Upload {name} ({card['family']}, git {card['git_sha'][:12]})",
    )
    uri = f"hf://{args.repo}/{name}"
    print(f"Uploaded {args.model} -> {uri}")
    return uri


if __name__ == "__main__":
    main()
