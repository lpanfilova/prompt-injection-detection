"""Fetch the pinned private training/validation release, without loading test data."""

import argparse
import json
import os
from pathlib import Path
import shutil

from data.full import file_hash
from data.prepare import DATA_REPO


FILES = ("train.parquet", "val.parquet", "train_augmented.parquet")
RECEIPT = Path(__file__).with_name("AUGMENTATION_RELEASE.json")


def fetch(out, repo=DATA_REPO):
    """Verify a pinned manifest and every download before copying into a clean folder.

    Repeated calls reuse matching local files. Conflicting local files, public
    repositories and mismatched checksums are refused. Test data is never fetched.
    """
    from huggingface_hub import HfApi, hf_hub_download

    receipt = json.loads(RECEIPT.read_text())
    revision = receipt["hub_revision"]
    info = HfApi().repo_info(repo, repo_type="dataset", revision=revision)
    if not info.private:
        raise ValueError("Prepared data must come from a private repository")
    manifest_path = Path(hf_hub_download(repo, "splits/v1/manifest.json", repo_type="dataset", revision=revision))
    if file_hash(manifest_path) != receipt["manifest_sha256"]:
        raise ValueError("Published manifest does not match the pinned release")
    manifest = json.loads(manifest_path.read_text())
    sources = {"manifest.json": manifest_path}
    expected = {"manifest.json": receipt["manifest_sha256"],
                **{name: manifest["files"][name]["sha256"] for name in FILES}}
    for name, digest in expected.items():
        local = out / name
        if local.exists() and file_hash(local) != digest:
            raise ValueError(f"Local {name} conflicts with the pinned release; use a fresh directory")
    for name in FILES:
        local = out / name
        path = local if local.exists() else Path(hf_hub_download(
            repo, f"splits/v1/{name}", repo_type="dataset", revision=revision))
        if file_hash(path) != expected[name]:
            raise ValueError(f"Checksum mismatch: {name}")
        sources[name] = path
    out.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        destination = out / name
        if not destination.exists():
            shutil.copyfile(path, destination)
    return {"repo": repo, "revision": revision, "files": list(sources), "checksums_verified": True}


def main():
    """Download released training inputs for local use or the validation pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--repo", default=os.environ.get("HF_DATA_REPO", DATA_REPO))
    args = parser.parse_args()
    print(json.dumps(fetch(args.out, args.repo), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
