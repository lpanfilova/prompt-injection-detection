"""Measure exposure and performance according to each model's training inputs."""

import numpy as np

from .metrics import binary_metrics

COUNTS = ("n_samples", "positives", "negatives", "true_positives", "false_negatives")
DOMAIN_RATES = (
    "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
    "false_positive_rate", "false_negative_rate", "specificity",
)
ATTACK_RATES = ("recall", "false_negative_rate")
DOMAIN_METRICS = (*COUNTS, "true_negatives", "false_positives", *DOMAIN_RATES)
ATTACK_METRICS = (*COUNTS, *ATTACK_RATES)
GROUP_FIELDS = ("model_name", "group", "training_exposure", "seen_in_validation")
EXPOSURES = ("seen", "unseen", "unknown")


def group_members(frame, column):
    """Collect observed groups when split metadata is available."""
    if frame is None:
        return set()
    if column == "attack_type":
        frame = frame[frame["label"].eq(1)]
    return set(frame[column])


def inventory_coverage(spec, inventory, group_values_complete):
    if spec.augmentation == "unknown":
        return "unverified_training", "The model card does not identify the training variant."
    if spec.augmentation == "original":
        return "original_training", None
    if inventory is None:
        return "incomplete_inventory", "The model's augmentation inventory is missing."
    if spec.augmentation_expected_rows is None:
        return "unverified_inventory", "The manifest does not specify the number of augmented training rows."
    if spec.augmentation_expected_rows != inventory.rows:
        return "incomplete_inventory", (
            f"The manifest declares {spec.augmentation_expected_rows} extra training rows. "
            f"The inventory contains {inventory.rows}."
        )
    if not group_values_complete:
        return "incomplete_inventory", "Some inventory rows are missing the group metadata for this analysis."
    return "complete_inventory", None


def analyze_exposure(test, prediction, spec, train, val, column, inventory, *, training_coverage_reason=None):
    """Measure cohort performance using only training membership supported by the inputs."""
    if spec.augmentation == "original":
        inventory = None
    base_groups = group_members(train, column)
    val_groups = group_members(val, column)
    if column == "domain":
        positions = np.arange(len(test))
        metrics, rates = DOMAIN_METRICS, DOMAIN_RATES
        extra_groups = inventory.domains if inventory else set()
        inventory_complete = inventory is not None and inventory.domains_complete
    else:
        positions = np.flatnonzero(test["label"].eq(1).to_numpy())
        metrics, rates = ATTACK_METRICS, ATTACK_RATES
        extra_groups = inventory.attack_types if inventory else set()
        inventory_complete = inventory is not None and inventory.attack_types_complete

    training_groups = base_groups | extra_groups if spec.augmentation != "unknown" else set()
    coverage, coverage_reason = inventory_coverage(spec, inventory, inventory_complete)
    if train is None:
        training_coverage_reason = "Recorded validation lacks independent training membership evidence."
    if training_coverage_reason:
        training_groups = set()
        coverage, coverage_reason = "unverified_training", training_coverage_reason
    complete = coverage_reason is None
    actual = test["label"].to_numpy()

    def measure(indices):
        scores = prediction.scores[indices] if prediction.scores is not None and column == "domain" else None
        stats = binary_metrics(actual[indices], prediction.labels[indices], scores)
        return {field: stats[field] for field in metrics}

    groups = []
    grouped_indices = test.iloc[positions].groupby(column, sort=True).indices
    exposure_by_row = np.empty(len(positions), dtype=object)
    val_by_row = np.zeros(len(positions), dtype=bool)
    for group, local_indices in grouped_indices.items():
        exposure = "seen" if group in training_groups else ("unseen" if complete else "unknown")
        in_validation = group in val_groups
        exposure_by_row[local_indices] = exposure
        val_by_row[local_indices] = in_validation
        groups.append({
            "model_name": spec.model_name, "group": group, "training_exposure": exposure,
            "seen_in_validation": in_validation, **measure(positions[local_indices]),
        })

    cohorts = {}
    for exposure in EXPOSURES:
        matching_groups = [group for group in groups if group["training_exposure"] == exposure]
        cohorts[exposure] = {
            "n_groups": len(matching_groups),
            "n_groups_seen_in_validation": sum(group["seen_in_validation"] for group in matching_groups),
            **measure(positions[exposure_by_row == exposure]),
        }
    unseen_both = (exposure_by_row == "unseen") & ~val_by_row
    if cohorts["unseen"]["n_samples"]:
        reason = None
    elif cohorts["unknown"]["n_samples"]:
        reason = f"Training coverage is incomplete or unverified. {coverage_reason}"
    elif not len(positions):
        reason = "The test set has no examples in this analysis."
    else:
        reason = "All test groups in this analysis appeared in training."
    if unseen_both.any():
        both_reason = None
    elif reason:
        both_reason = reason
    else:
        both_reason = "Every training-unseen test group appeared in validation."

    seen, unseen = cohorts["seen"], cohorts["unseen"]
    return groups, {
        "coverage": coverage,
        "coverage_reason": coverage_reason,
        "n_original_training_groups": len(base_groups),
        "n_inventory_groups": len(extra_groups),
        "n_validation_groups": len(val_groups),
        "cohorts": cohorts,
        "unseen_unavailable_reason": reason,
        "unseen_minus_seen": {
            key: unseen[key] - seen[key] if unseen[key] is not None and seen[key] is not None else None
            for key in rates
        },
        "unseen_in_training_and_validation": {
            "n_groups": sum(row["training_exposure"] == "unseen" and not row["seen_in_validation"]
                            for row in groups),
            "unavailable_reason": both_reason,
            **measure(positions[unseen_both]),
        },
    }
