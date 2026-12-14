"""Write strict JSON and publish complete evaluation runs."""

import fcntl
import json
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from shutil import copytree, rmtree
from tempfile import TemporaryDirectory

PRODUCER = "cmpe255-prompt-injection-evaluation"
MANAGED = ("metrics", "charts", "errors", "robustness", "tensorboard", "reports", "fixtures")
VALIDATION_EXPORTS = ("val", "summary.md")
METADATA = "run_metadata.json"
SYNTHETIC = "synthetic"
PARQUET_SOURCE_KEY = b"cmpe255_evaluation_data_source"
MODEL_SOURCE_ATTRIBUTE = "_cmpe255_evaluation_data_source"


def reject_json_constant(value):
    raise ValueError(f"{value} is not a JSON number")


def finite_json_float(token):
    value = float(token)
    if not isfinite(value):
        raise ValueError(f"{token} is outside the supported finite JSON number range")
    return value


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_json_constant, parse_float=finite_json_float,
                         object_pairs_hook=unique_json_object)


def write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def check_input_source(path, *, allow_synthetic=False, tagged_synthetic=False):
    if allow_synthetic:
        return
    # Older demo artifacts carried their provenance only in the surrounding run.
    if not tagged_synthetic:
        for parent in path.parents:
            marker = parent.parent / METADATA
            if parent.name == "fixtures" and marker.is_file():
                try:
                    run = read_json(marker)
                except (OSError, ValueError):
                    continue
                if isinstance(run, dict) and run.get("producer") == PRODUCER and run.get("data_source") == SYNTHETIC:
                    tagged_synthetic = True
                    break
    if tagged_synthetic:
        raise ValueError(f"{path} is a synthetic evaluation fixture. Use --demo, marked --fixture-data, or real inputs.")


def fingerprint_inputs(paths, display_path):
    fingerprints = []
    for path in sorted({path for path in paths if path is not None and path.is_file()}):
        digest = sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        fingerprints.append({"path": display_path(path), "sha256": digest.hexdigest(), "size_bytes": size})
    return fingerprints


def publish(stage, output, managed):
    """Move generated paths into place, with the completion marker published last."""
    order = (*managed, METADATA)
    backup = stage / ".previous"
    backup.mkdir()
    moved_old = []
    moved_new = []
    try:
        # Remove the previous completion marker before changing any of its artifacts.
        for name in reversed(order):
            current = output / name
            if current.exists() or current.is_symlink():
                current.rename(backup / name)
                moved_old.append(name)
        for name in order:
            if (stage / name).exists():
                (stage / name).rename(output / name)
                moved_new.append(name)
    except BaseException:
        for name in reversed(moved_new):
            (output / name).rename(stage / name)
        for name in reversed(moved_old):
            (backup / name).rename(output / name)
        raise


@contextmanager
def staged_run(output: Path, data_source: str, *, evaluation_split="test", prediction_source="live",
               compatibility_exports=False):
    """Serialize writers to this destination and preserve the last successful run on failure."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"An evaluation is already writing to {output}.") from None
        managed = (*MANAGED, *VALIDATION_EXPORTS) if compatibility_exports else MANAGED
        if any((output / name).exists() or (output / name).is_symlink() for name in (*managed, METADATA)):
            try:
                prior = read_json(output / METADATA)
            except (OSError, ValueError):
                prior = {}
            if isinstance(prior, dict) and prior.get("is_final_test") is True:
                raise ValueError(f"{output} contains completed final test results and cannot be overwritten.")
            legacy_source = "recorded" if evaluation_split == "pilot" else "live"
            if (not isinstance(prior, dict) or prior.get("producer") != PRODUCER
                    or prior.get("data_source") != data_source
                    or prior.get("evaluation_split", "test") != evaluation_split
                    or prior.get("prediction_source", legacy_source) != prediction_source):
                raise ValueError(
                    f"{output} contains artifacts without a matching evaluation marker. "
                    "Choose a separate --output-dir."
                )
            if prior.get("compatibility_exports"):
                managed = (*MANAGED, *VALIDATION_EXPORTS)
            elif compatibility_exports and any((output / name).exists() or (output / name).is_symlink()
                                               for name in VALIDATION_EXPORTS):
                raise ValueError(f"{output} contains existing validation exports owned by another run.")
        with TemporaryDirectory(prefix=".evaluation-", dir=output) as temp:
            stage = Path(temp)
            for name in MANAGED:
                if name != "fixtures":
                    (stage / name).mkdir()
            yield stage
            publish(stage, output, managed)


@contextmanager
def guard_final_test(folder, test_checksum, run_id, output):
    """Allow one scoring attempt per verified held-out release in this checkout."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / f"{test_checksum}.json"
    with marker.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another final test run is underway for this release.") from None
        if marker.exists():
            raise ValueError(f"This final test release already has a scoring attempt recorded at {marker}.")

        def begin_scoring():
            """Reserve the attempt immediately before inference, after input checks."""
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"run_id": run_id, "output_dir": str(output), "test_sha256": test_checksum}, stream)
                stream.write("\n")

        yield begin_scoring


def protect_inputs(paths, output, *, compatibility_exports=False):
    """Reject inputs placed in a directory that publishing would replace."""
    managed = (*MANAGED, *VALIDATION_EXPORTS) if compatibility_exports else MANAGED
    managed_paths = [output / name for name in (*managed, METADATA)]
    for path in paths:
        if path is not None and any(path.is_relative_to(parent) for parent in managed_paths):
            raise ValueError(f"Input {path} is inside managed output. Move it outside {output}.")


@contextmanager
def validation_event_export(source, destination):
    """Publish an immutable event copy and roll it back if the enclosing run fails."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".events-", dir=destination.parent) as staging:
        temp = Path(staging) / "events"
        copytree(source, temp)
        temp.rename(destination)
    try:
        yield
    except BaseException:
        rmtree(destination)
        raise
