"""Render publication-ready PNGs with an off-screen Matplotlib backend."""

from pathlib import Path
from textwrap import shorten, wrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from .experiments import COMPARISONS

SWEEPS_IN_CHART = 8
PAIRS_IN_CHART = 16
PALETTE = sns.color_palette("colorblind")


class Charts:
    def __init__(self, root, synthetic, leakage, names):
        sns.set_theme(style="whitegrid", context="notebook", rc={"text.usetex": False, "text.parse_math": False})
        self.root = root
        self.status = {}
        self.brand = "SYNTHETIC DEMO" if synthetic else "HELD-OUT TEST"
        self.leakage = leakage
        self.colors = dict(zip(names, sns.color_palette("colorblind", n_colors=len(names))))

    def save(self, path, fig, title, experiment=False, note=None):
        label = "VALIDATION EXPERIMENTS" if experiment else "HELD-OUT TEST"
        if self.brand == "SYNTHETIC DEMO":
            label = f"{self.brand} · {label}"
        if self.leakage:
            label += " · LEAKAGE DIAGNOSTIC"
        height = fig.get_figheight()
        fig.suptitle(title, y=1 - 0.25 / height, fontsize=16, fontweight="bold")
        fig.text(0.5, 1 - 0.06 / height, label, ha="center", va="top", size=9, color="#435466")
        destination = self.root / "charts" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.49 / height))
            fig.savefig(destination, dpi=190, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)
        self.status[path] = {
            "status": "written", "path": str(Path("charts") / path), "reason": note,
        }

    def skip(self, path, reason):
        self.status[path] = {"status": "skipped", "path": None, "reason": reason}


def label_text(value, width=30):
    lines = wrap(" ".join(str(value).split()), width)
    return "\n".join(lines) if lines else ""


def bar_comparison(charts, rows, filename, title, fields, xlabel="Percent", fraction=True):
    """Draw one or more bars for each labeled row, leaving undefined metrics blank."""
    n = len(rows)
    if not n or not any(row.get(key) is not None for row in rows for key, _ in fields):
        charts.skip(filename, "No applicable values were available.")
        return
    fig, ax = plt.subplots(figsize=(10, max(3.8, 2.25 + 0.62 * n)))
    y = np.arange(n)
    width = 0.73 / len(fields)
    for index, (key, _) in enumerate(fields):
        color = PALETTE[index]
        offset = (index - (len(fields) - 1) / 2) * width
        for position, row in enumerate(rows):
            value = row.get(key)
            if len(fields) == 1:
                color = charts.colors.get(row.get("model_name"), color)
            if value is None:
                ax.text(0.009, position + offset, "N/A", size=8, va="center", color="#4b5563")
                continue
            ax.barh(position + offset, value, height=0.9 * width, color=color)
            text = f"{value:.1%}" if fraction else f"{value:.2f}"
            ax.annotate(text, (value, position + offset), xytext=(4, 0), textcoords="offset points",
                        size=8, va="center")
    ax.set_yticks(y, [label_text(row["chart_label"]) for row in rows], size=9)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    if fraction:
        ax.set_xlim(0, 1.10)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    else:
        limit = max(row[fields[0][0]] for row in rows)
        ax.set_xlim(0, max(limit * 1.14, 0.01))
    if len(fields) > 1:
        handles = [Patch(facecolor=PALETTE[index], label=label) for index, (_, label) in enumerate(fields)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                  ncols=min(len(fields), 4), frameon=False)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)
    charts.save(filename, fig, title)


def plot_curves(charts, results, actual, predictions):
    applicable = [row for row in results if row["score_availability"]["available"]]
    definitions = (
        ("roc_curves.png", "Receiver operating characteristic", "False-positive rate", "True-positive rate"),
        ("precision_recall_curves.png", "Precision–recall curves", "Recall", "Precision"),
    )
    for filename, title, xlabel, ylabel in definitions:
        if not applicable:
            charts.skip(filename, "No model had finite continuous scores on a test set with both classes.")
            continue
        fig, ax = plt.subplots(figsize=(9.5, 6))
        roc = filename == "roc_curves.png"
        for index, row in enumerate(applicable):
            name = row["model_name"]
            scores = predictions[name].scores
            kwargs = {"color": charts.colors[name], "linestyle": ("-", "--", "-.", ":")[index // 10 % 4]}
            if roc:
                x, y, _ = roc_curve(actual, scores)
                ax.plot(x, y, label=f"{name} (AUC {row['roc_auc']:.3f})", **kwargs)
            else:
                precision, recall, _ = precision_recall_curve(actual, scores)
                ax.step(recall, precision, where="post",
                        label=f"{name} (AP {row['average_precision']:.3f})", **kwargs)
        if roc:
            ax.plot([0, 1], [0, 1], "--", color="#6b7280", linewidth=1, label="Chance")
        else:
            prevalence = np.mean(actual)
            ax.axhline(prevalence, linestyle="--", color="#6b7280", linewidth=1,
                       label=f"Test prevalence ({prevalence:.1%})")
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
        sns.despine(ax=ax)
        omitted = [row["model_name"] for row in results if not row["score_availability"]["available"]]
        note = "Curves omit models with unavailable ranking metrics (" + ", ".join(omitted) + ")." if omitted else None
        charts.save(filename, fig, title, note=note)


def plot_attack_categories(charts, attack_rows, names):
    filename = "attack_category_performance.png"
    if not attack_rows:
        charts.skip(filename, "The test set contains no malicious examples with attack categories.")
        return
    counts = {row["group"]: row["n_samples"] for row in attack_rows}
    groups = sorted(counts, key=lambda group: (-counts[group], group))
    by_pair = {(row["group"], row["model_name"]): row["recall"] for row in attack_rows}
    values = np.array([[by_pair[(group, name)] for name in names] for group in groups])
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(names) + 4), max(3.8, 0.54 * len(groups) + 3)))
    sns.heatmap(
        values, ax=ax, vmin=0, vmax=1, cmap="Blues", annot=True, fmt=".0%",
        linewidths=1, linecolor="white",
        xticklabels=[label_text(name, 22) for name in names],
        yticklabels=[label_text(f"{group} (n={counts[group]})", 42) for group in groups],
        cbar_kws={"label": "Malicious recall", "format": PercentFormatter(1)},
    )
    ax.tick_params(axis="x", labelrotation=0)
    ax.tick_params(axis="y", labelrotation=0)
    charts.save(filename, fig, "Detection recall by attack category")


def plot_test_results(charts, results, predictions, actual, attack_rows, generalization):
    rows = [{**row, "chart_label": row["model_name"]} for row in results]
    bar_comparison(charts, rows, "model_comparison.png", "Held-out model performance",
                   (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")))
    bar_comparison(charts, rows, "f1_comparison.png", "Malicious-class F1 by model", (("f1", "F1"),))
    bar_comparison(charts, rows, "error_rates.png", "False-positive and false-negative rates",
                   (("false_positive_rate", "False-positive rate"), ("false_negative_rate", "False-negative rate")))
    latency = [{**row, "ms": row["inference_time_seconds"] * 1000} for row in rows]
    bar_comparison(charts, latency, "inference_time.png", "Held-out classification time",
                   (("ms", "Inference time"),), xlabel="Milliseconds across all test examples", fraction=False)

    for row in results:
        matrix = np.array(row["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.5, 4.7))
        sns.heatmap(matrix, ax=ax, annot=True, fmt="d", cbar=False, cmap="Blues",
                    vmin=0, linewidths=1, linecolor="white",
                    xticklabels=["Benign (0)", "Malicious (1)"],
                    yticklabels=["Benign (0)", "Malicious (1)"], annot_kws={"size": 15})
        ax.set(xlabel="Predicted class", ylabel="Actual class")
        ax.tick_params(axis="y", labelrotation=0)
        charts.save(f"confusion_matrices/{row['artifact_id']}.png", fig,
                    f"Confusion matrix · {label_text(row['model_name'], 42)}")

    plot_curves(charts, results, actual, predictions)
    plot_attack_categories(charts, attack_rows, [row["model_name"] for row in results])
    domain_rows = []
    for name, details in generalization.items():
        for exposure, metrics in details["domains"]["cohorts"].items():
            if metrics["n_samples"]:
                domain_rows.append({
                    "model_name": name,
                    "chart_label": f"{name} · {exposure} (n={metrics['n_samples']})",
                    **metrics, "exposure": exposure,
                })
    if not any(row["exposure"] == "unseen" for row in domain_rows):
        charts.skip("domain_generalization.png", "No domain could be confirmed as unseen in training.")
    else:
        bar_comparison(charts, domain_rows, "domain_generalization.png", "Performance by domain exposure",
                       (("accuracy", "Accuracy"), ("recall", "Recall"), ("specificity", "Specificity")))


def configuration_label(row):
    config = " · ".join(str(row.get(field, "")) for field in
                        ("model_family", "input_column", "feature_type", "augmentation", "comparison_group")
                        if isinstance(row.get(field), str) and row[field])
    if isinstance(row.get("hyperparameters"), str) and row["hyperparameters"] != "{}":
        config += f" · {row['hyperparameters']}"
    return shorten(config, width=90, placeholder="…")


def plot_validation(charts, report, pairs, sweeps):
    missing = report["reason"]
    for name, (_, left, right, title) in COMPARISONS.items():
        path = f"ablation/{name}.png"
        matched = pairs[pairs["comparison"].eq(name)]
        if matched.empty:
            charts.skip(path, missing or "No validation configurations match on all other recorded settings.")
            continue
        shown = matched.head(PAIRS_IN_CHART)
        fig, ax = plt.subplots(figsize=(10, max(4, 2.45 + 0.57 * len(shown))))
        y = np.arange(len(shown))
        ax.hlines(y, shown["left_mean_f1"], shown["right_mean_f1"], color="#a3afbd", zorder=1)
        ax.scatter(shown["left_mean_f1"], y, color=PALETTE[0], label=left.replace("_", " "), zorder=2)
        ax.scatter(shown["right_mean_f1"], y, facecolor="none", edgecolor=PALETTE[1], marker="D",
                   label=right.replace("_", " "), linewidth=1.4, s=58, zorder=3)
        labels = [label_text(configuration_label(row), 48) for row in shown.to_dict(orient="records")]
        ax.set_yticks(y, labels, size=8)
        ax.invert_yaxis()
        ax.set(xlabel="Mean validation F1", xlim=(-0.02, 1.02))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, frameon=False)
        sns.despine(ax=ax)
        note = (f"Showing {len(shown)} of {len(matched)} matched pairs. See matched_configurations.csv."
                if len(shown) < len(matched) else None)
        charts.save(path, fig, title, experiment=True, note=note)

    if pairs.empty:
        charts.skip("ablation/ablation_study.png", missing or "No matched validation ablations were available.")
    else:
        fig, ax = plt.subplots(figsize=(10, 4.6))
        for index, (name, (_, _, _, title)) in enumerate(COMPARISONS.items()):
            deltas = pairs.loc[pairs["comparison"].eq(name), "right_minus_left_f1"]
            if deltas.empty:
                continue
            y = np.linspace(index - 0.12, index + 0.12, len(deltas)) if len(deltas) > 1 else [index]
            ax.scatter(deltas, y, color=PALETTE[index], alpha=0.72, label=title)
            ax.scatter(deltas.mean(), index, facecolor="white", edgecolor=PALETTE[index],
                       marker="D", zorder=3, s=60)
        ax.axvline(0, color="#6b7280", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(COMPARISONS)), [row[3] for row in COMPARISONS.values()], size=9)
        ax.invert_yaxis()
        ax.set_xlabel("Validation F1 change in percentage points (second variant minus first) · diamond = mean")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:+.0f}" if value else "0"))
        sns.despine(ax=ax)
        charts.save("ablation/ablation_study.png", fig, "Matched validation ablations", experiment=True)

    if sweeps.empty:
        charts.skip("ablation/hyperparameter_tuning.png",
                    missing or "No validation runs vary one parameter with all other recorded settings fixed.")
    else:
        all_sweeps = list(sweeps.groupby("sweep_id", sort=True))
        shown = all_sweeps[:SWEEPS_IN_CHART]
        n_rows = (len(shown) + 1) // 2
        fig, axes = plt.subplots(n_rows, 2, squeeze=False, figsize=(12, 3.5 * n_rows))
        for ax, (_, group) in zip(axes.flat, shown):
            first = group.iloc[0]
            x = np.arange(len(group))
            ax.plot(x, group["mean_f1"], marker="o", color=PALETTE[0])
            ax.set_xticks(x, [label_text(val, 14) for val in group["value"]], size=8, rotation=15)
            ax.set(xlabel=first["parameter"], ylabel="Mean validation F1", ylim=(0, 1.03))
            label = f"{first['sweep_id']} · {configuration_label(first)}"
            if first["fixed_hyperparameters"] != "{}":
                label += " · " + shorten(first["fixed_hyperparameters"], width=36, placeholder="…")
            ax.set_title(label_text(label, 50), size=9)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            sns.despine(ax=ax)
        for ax in list(axes.flat)[len(shown):]:
            ax.axis("off")
        note = (f"Showing {len(shown)} of {len(all_sweeps)} sweeps. See hyperparameter_sweeps.csv."
                if len(shown) < len(all_sweeps) else None)
        charts.save("ablation/hyperparameter_tuning.png", fig, "Single-parameter validation sweeps",
                    experiment=True, note=note)
