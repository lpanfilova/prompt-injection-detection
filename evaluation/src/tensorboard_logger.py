"""Write evaluation scalars, text, and images without TensorFlow or PyTorch."""

import json

import numpy as np
from PIL import Image
from tensorboardX import SummaryWriter


def log_png(writer, tag, file):
    """Record a PNG as an RGB image using Pillow."""
    with Image.open(file) as image:
        image = image.convert("RGB")
        image.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
        writer.add_image(tag, np.array(image), global_step=0, dataformats="HWC")


def log_text(writer, tag, value):
    """Record JSON configuration or provenance as a TensorBoard text summary."""
    writer.add_text(tag, "```json\n" + json.dumps(value, ensure_ascii=False, indent=2) + "\n```", global_step=0)


def log_scalars(writer, prefix, values):
    """Record defined numeric metrics on step zero for the frozen run."""
    for name, value in values.items():
        if type(value) in (int, float):
            writer.add_scalar(f"{prefix}/{name}", value, global_step=0)


def log_precision_recall(writer, split, result, labels, scores):
    """Write a native PR curve and describe the TensorBoard threshold axis."""
    if not result["score_availability"]["available"]:
        return
    if result["score_type"] == "probability":
        axis = "original probability scores"
    else:
        distinct, ranks = np.unique(scores, return_inverse=True)
        scores = ranks / max(len(distinct) - 1, 1)
        axis = "distinct score ranks scaled to [0, 1], with ties preserved"
    tag = f"{split}/precision_recall"
    writer.add_pr_curve(tag, labels, scores, global_step=0)
    log_text(writer, f"{tag}_axis", {"threshold_axis": axis, "score_type": result["score_type"]})


def log_run(root, run, results, generalization, charts, actual, predictions):
    """Publish per-model metrics, native PR events, figures, and run configuration."""
    logs = root / "tensorboard" / run["run_id"]
    context = {key: run[key] for key in (
        "run_id", "git_sha", "evaluation_timestamp_utc", "data_source", "dataset_scope", "evaluation_split",
        "prediction_source", "is_final_test", "seed", "batch_size", "has_leakage", "split_audit_status",
    )}
    with SummaryWriter(str(logs / "comparison")) as writer:
        log_text(writer, "run/context", context)
        for name, artifact in charts.items():
            if artifact["status"] == "written" and not name.startswith("confusion_matrices/"):
                log_png(writer, f"charts/{name.removesuffix('.png')}", root / artifact["path"])
    for result in results:
        name = result["model_name"]
        model_id = result["artifact_id"]
        with SummaryWriter(str(logs / "models" / model_id)) as writer:
            log_text(writer, "run/context", context)
            log_text(writer, "model/configuration", run["models_by_name"][name])
            log_text(writer, "metrics/continuous_score_availability", result["score_availability"])
            log_scalars(writer, run["evaluation_split"], {
                key: value for key, value in result.items() if key != "threshold"
            })
            log_precision_recall(writer, run["evaluation_split"], result, actual, predictions[name].scores)
            log_png(writer, "charts/confusion_matrix", root / "charts" / "confusion_matrices" / f"{model_id}.png")
            log_text(writer, "robustness/summary", generalization[name])
            for kind, analysis in generalization[name].items():
                if analysis.get("status") == "unavailable":
                    continue
                for exposure, metrics in analysis["cohorts"].items():
                    log_scalars(writer, f"robustness/{kind}/{exposure}", metrics)
                log_scalars(writer, f"robustness/{kind}/unseen_in_train_and_val",
                            analysis["unseen_in_training_and_validation"])
                log_scalars(writer, f"robustness/{kind}/unseen_minus_seen", analysis["unseen_minus_seen"])
