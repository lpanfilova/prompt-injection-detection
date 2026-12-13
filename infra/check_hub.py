"""Verify read/write access to the team's private dataset and public model repos.

With HF_TOKEN, HF_DATA_REPO and HF_MODEL_REPO exported, run from the repository
root using the project Hub dependency:

    uv run --python 3.12 --with huggingface-hub==2.7.0 python -m infra.check_hub --push

Each round trip creates a temporary file and two commits in the target repo.
"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def check_repo(api, repo_id, repo_type, directory):
    """Check visibility, round-trip a unique synthetic file, then remove it."""
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    expected_private = repo_type == "dataset"
    if info.private != expected_private:
        visibility = "private" if expected_private else "public"
        raise ValueError(f"{repo_id} must be {visibility} before running this check.")

    probe_id = uuid4().hex
    path = f"access-checks/{probe_id}.txt"
    payload = f"CMPE 255 access check {probe_id}\n".encode()
    commit = api.upload_file(
        path_or_fileobj=payload,
        path_in_repo=path,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="Verify team artifact access",
    )
    try:
        downloaded = api.hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=path,
            revision=commit.oid,
            cache_dir=directory,
        )
        if Path(downloaded).read_bytes() != payload:
            raise ValueError(f"Downloaded contents differ for {repo_id}/{path}")
    finally:
        api.delete_file(
            path_in_repo=path,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message="Remove access check file",
        )


def main():
    """Load team settings from the environment and check each repository."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-repo", default=os.getenv("HF_DATA_REPO"))
    parser.add_argument("--model-repo", default=os.getenv("HF_MODEL_REPO"))
    parser.add_argument("--push", action="store_true", help="Allow temporary probe uploads and cleanup")
    args = parser.parse_args()
    if not args.push:
        parser.error("Pass --push to authorize the remote upload and cleanup checks.")
    for name in ("data_repo", "model_repo"):
        repo = getattr(args, name)
        if not repo or repo.count("/") != 1 or "<" in repo or not all(repo.split("/")):
            parser.error(f"Set HF_{name.upper()} or pass --{name.replace('_', '-')} as org/name.")
    if not os.getenv("HF_TOKEN"):
        parser.error("Set HF_TOKEN to the team token before running the access check.")

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    with TemporaryDirectory() as directory:
        for repo, kind in [(args.data_repo, "dataset"), (args.model_repo, "model")]:
            check_repo(api, repo, kind, directory)
            print(f"Verified {kind} {repo}: visibility, upload, download, cleanup.")


if __name__ == "__main__":
    main()
