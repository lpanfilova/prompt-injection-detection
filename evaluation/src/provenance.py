"""Verify Person 1's release receipts and the source named in each model card."""

from .artifacts import read_json


def verify_release(scope, splits, manifest_path, augmentation_path, hashes, receipts):
    """Match supplied bytes against the applicable receipt, including manifest variants."""
    if scope not in ("sample", "full"):
        return None
    receipt = read_json(receipts / f"{scope.upper()}_RELEASE.json")
    files = {f"{split}.parquet": path for split, path in splits.items()}
    expected = dict(receipt["files"])
    manifests = {}
    if digest := receipt.get("manifest_sha256"):
        manifests["original_release_manifest"] = digest
    augmentation_revision = None
    if scope == "full":
        augmented = read_json(receipts / "AUGMENTATION_RELEASE.json")
        manifests["augmented_release_manifest"] = augmented["manifest_sha256"]
        if augmentation_path and augmentation_path.name == "train_augmented.parquet":
            augmentation_revision = augmented["hub_revision"]
            files["train_augmented.parquet"] = augmentation_path
            expected["train_augmented.parquet"] = augmented["file"]
    verified = {}
    for filename, path in files.items():
        digest = expected[filename]["sha256"]
        if hashes.get(path) != digest:
            raise ValueError(f"{filename} does not match Person 1's {scope} release checksum: {path}")
        verified[filename] = digest
    manifest_variant = None
    if manifest_path and manifests:
        manifest_variant = next((key for key, digest in manifests.items() if digest == hashes.get(manifest_path)), None)
        if manifest_variant is None:
            raise ValueError(f"{manifest_path} does not match a published {scope} manifest checksum.")
    return {"dataset_repo": receipt["dataset_repo"], "hub_revision": receipt["hub_revision"],
            "augmentation_revision": augmentation_revision, "verified_files": verified,
            "manifest_checksums": manifests, "local_manifest_variant": manifest_variant}


def training_hashes(train_path, manifest_path, hashes, release):
    """Map a model's provenance hash to verified training file or manifest evidence."""
    train_sha = hashes.get(train_path)
    if train_sha is None:
        return {}
    evidence = {train_sha: "train_file"}
    if release:
        evidence.update({digest: source for source, digest in release["manifest_checksums"].items()})
        if augmented_sha := release["verified_files"].get("train_augmented.parquet"):
            evidence[augmented_sha] = "augmented_train_file"
    if manifest_path and (not release or not release["manifest_checksums"]):
        train = read_json(manifest_path).get("files", {}).get("train.parquet", {})
        if train.get("sha256") == train_sha:
            evidence[hashes[manifest_path]] = "local_manifest"
    return evidence


def training_coverage_reason(spec, provenance, train):
    """Qualify exposure claims when a matched manifest describes only source data."""
    if spec.train_manifest_sha is not None and provenance is None:
        return "The card's training manifest does not match the supplied training split. Model exposure is unknown."
    if spec.detector_family == "line-qwen":
        return "The card inherits stage-one provenance. Exact shortlist training membership is unavailable."
    params = spec.hyperparameters
    n_pairs = params.get("n_train_pairs")
    fraction = params.get("fraction")
    max_pairs = params.get("max_pairs")
    release_pairs = train["pair_id"].nunique()
    if ((type(n_pairs) is int and n_pairs != release_pairs)
            or (type(max_pairs) is int and 0 < max_pairs < release_pairs)
            or (type(fraction) in (int, float) and fraction < 1)
            or params.get("holdout_pairs")):
        return "The card describes a subset or different set of training pairs. Model exposure is unknown."
    return None
