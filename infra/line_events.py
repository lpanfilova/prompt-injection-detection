"""Export the actual line training summary as a single TensorBoard observation."""

import csv
import sys
from pathlib import Path


def export(path: Path) -> None:
    """Record measured fit and validation values without inventing epoch data."""
    from torch.utils.tensorboard import SummaryWriter

    with path.open(newline="") as stream:
        row, = csv.DictReader(stream)
    if row["family"] != "line":
        raise ValueError("Expected one completed line trainer run")
    with SummaryWriter("training/runs/line") as writer:
        for name in ("fit_seconds", "n_train", "n_val", "threshold", "val_recall", "val_fpr", "val_f1", "val_roc_auc"):
            writer.add_scalar(name, float(row[name]), 0)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
