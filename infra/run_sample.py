"""Run the pinned development sample through one classical trainer and P3 validation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

REVISION = "ae2a7f85b7d3e15fdb90a2d27ecaf2860c3569e6"
REPO = "sjsu-prompt-injection-detection/pid-data"
RUN = "sample-logreg-word-markdown-none"


def download_sample(output):
    """Fetch the manifest and two development splits, checking hashes and sizes."""
    for filename in ("manifest.json", "train.parquet", "val.parquet"):
        hf_hub_download(REPO, f"splits/sample/{filename}", repo_type="dataset",
                        revision=REVISION, local_dir=output / "input")
    data = output / "input/splits/sample"
    manifest = json.loads((data / "manifest.json").read_text())
    for split, pairs in (("train", 800), ("val", 100)):
        file = data / f"{split}.parquet"
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        ids = pq.read_table(file, columns=["pair_id"])["pair_id"]
        if (digest != manifest["files"][file.name]["sha256"]
                or len(ids) != 2 * pairs or len(set(ids.to_pylist())) != pairs):
            raise ValueError(f"{file.name} differs from the pinned release")
    return data


def main():
    """Keep all private files, model weights, metrics and logs under a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    parser.add_argument("--eval-python", type=Path, required=True, help="P3 environment interpreter")
    args = parser.parse_args()
    output = args.out.absolute()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    data = download_sample(output)
    # Reuse P2's training recipe with destinations unique to this rehearsal.
    config = yaml.safe_load(Path("training/configs/classical.yaml").read_text())
    config["paths"].update({key: str(output / path) for key, path in (
        ("models", "models"), ("results", "training-results"), ("runs", "runs"),
        ("experiments", "experiments.csv"))})
    recipe = output / "classical.yaml"
    recipe.write_text(yaml.safe_dump(config))
    subprocess.run([sys.executable, "-m", "training.train", "--config", str(recipe),
                    "--data", str(data), "--only", RUN, "--n-jobs", "1"], check=True)
    subprocess.run([str(args.eval_python.absolute()), "-m", "evaluation.evaluate",
                    "--models", str(output / "models" / RUN), "--split", "val",
                    "--train-data", str(data / "train.parquet"), "--val-data", str(data / "val.parquet"),
                    "--experiments", str(output / "experiments.csv"), "--out", str(output / "evaluation"),
                    "--batch-size", "1", "--seed", "42"], check=True)
    metadata = json.loads((output / "evaluation/run_metadata.json").read_text())
    if metadata["evaluation_split"] != "val" or metadata["n_evaluated"] != 200 or metadata["has_leakage"]:
        raise ValueError("Sample evaluation did not pass the validation checks")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as stream:
            stream.write(f"### Development sample validation\n\nModel: `{RUN}` · "
                         f"800 training pairs · 100 validation pairs · dataset revision `{REVISION}`\n")


if __name__ == "__main__":
    main()
