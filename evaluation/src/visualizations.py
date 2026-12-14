"""Render publication-ready PNGs with an off-screen Matplotlib backend."""

from collections import defaultdict
import json
from pathlib import Path
from textwrap import shorten, wrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .experiments import COMPARISONS
from .metrics import TARGET_FPR, pair_positions

SWEEPS_IN_CHART = 8
PAIRS_IN_CHART = 16
PALETTE = sns.color_palette("colorblind")
FAMILY_ORDER = ("keyword", "logreg", "nb", "svm", "qwen", "laya", "sklearn")
STYLES = ("-", "--", "-.", ":")
MARKERS = dict(zip(STYLES, ("o", "s", "^", "D")))
SCOPE_LABELS = {
    "fixture": "SYNTHETIC FIXTURE", "demo": "SYNTHETIC DEMO", "pilot": "RECORDED PILOT",
    "sample": "DEVELOPMENT SAMPLE · VALIDATION", "recorded-validation": "RECORDED VALIDATION",
    "placeholder-validation": "RECORDED PLACEHOLDER VALIDATION",
    "validation": "VALIDATION", "full-validation": "FULL RELEASE · VALIDATION", "test": "TEST",
    "final-test": "HELD-OUT TEST",
}


class Charts:
    def __init__(self, root, synthetic, leakage, names, evaluation_split="test", recorded=False, *,
                 families=None, scope_label=None):
        """Set common scope labels, chart status, and styles keyed by model family."""
        sns.set_theme(style="whitegrid", context="notebook", rc={"text.usetex": False, "text.parse_math": False})
        self.root = root
        self.status = {}
        self.synthetic = synthetic
        self.scope = {"val": "VALIDATION", "test": "HELD-OUT TEST", "pilot": "RECORDED PILOT"}[evaluation_split]
        if recorded and evaluation_split == "val":
            self.scope = "RECORDED VALIDATION"
        if scope_label:
            self.scope = scope_label
        self.leakage = leakage
        families = families or {}
        colors = dict(zip(FAMILY_ORDER, PALETTE))
        usage = {}
        self.colors, self.styles = {}, {}
        for name in names:
            family = families.get(name) or name
            if family not in colors:
                colors[family] = PALETTE[len(colors) % len(PALETTE)]
            self.colors[name] = colors[family]
            index = usage.get(family, 0)
            self.styles[name] = STYLES[index % len(STYLES)]
            usage[family] = index + 1

    def save(self, path, fig, title, experiment=False, note=None):
        """Save a 150 DPI PNG and record its path relative to the run directory."""
        label = "VALIDATION EXPERIMENTS" if experiment else self.scope
        if self.synthetic and "SYNTHETIC" not in label:
            label = f"SYNTHETIC DEMO · {label}"
        if self.leakage:
            label += " · LEAKAGE DIAGNOSTIC"
        height = fig.get_figheight()
        fig.suptitle(title, y=1 - 0.25 / height, fontsize=16, fontweight="bold")
        fig.text(0.5, 1 - 0.06 / height, label, ha="center", va="top", size=9, color="#435466")
        destination = self.root / "charts" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.49 / height))
            fig.savefig(destination, dpi=150, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)
        self.status[path] = {
            "status": "written", "path": str(Path("charts") / path), "reason": note,
        }

    def skip(self, path, reason):
        """Record why the input cannot support the chart."""
        self.status[path] = {"status": "skipped", "path": None, "reason": reason}


def label_text(value, width=30):
    """Wrap a chart label for display."""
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
            if len(fields) == 1 or filename == "model_comparison.png":
                color = charts.colors.get(row.get("model_name"), color)
            if value is None:
                ax.text(0.009, position + offset, "N/A", size=8, va="center", color="#4b5563")
                continue
            ax.barh(position + offset, value, height=0.9 * width, color=color,
                    hatch=("", "//", "..", "xx")[index] if filename == "model_comparison.png" else None)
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
        limit = max(row[key] for row in rows for key, _ in fields if row.get(key) is not None)
        ax.set_xlim(0, max(limit * 1.14, 0.01))
    if len(fields) > 1:
        handles = [Patch(facecolor="#d9e0e6" if filename == "model_comparison.png" else PALETTE[index],
                         hatch=("", "//", "..", "xx")[index] if filename == "model_comparison.png" else None,
                         label=label) for index, (_, label) in enumerate(fields)]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                  ncols=min(len(fields), 4), frameon=False)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax)
    charts.save(filename, fig, title)


def plot_curves(charts, results, actual, predictions, *, only=None):
    """Draw combined ROC and precision–recall views for comparable scored models."""
    applicable = [row for row in results if row["score_availability"]["available"]]
    definitions = (
        ("roc_curves.png", "Receiver operating characteristic", "False-positive rate", "True-positive rate"),
        ("precision_recall_curves.png", "Precision–recall curves", "Recall", "Precision"),
    )
    for filename, title, xlabel, ylabel in definitions:
        if only and filename != only:
            continue
        if not applicable:
            charts.skip(filename, "No model had finite scores on a split containing both classes.")
            continue
        fig, ax = plt.subplots(figsize=(9.5, 6))
        roc = filename == "roc_curves.png"
        for row in applicable:
            name = row["model_name"]
            scores = predictions[name].scores
            kwargs = {"color": charts.colors[name], "linestyle": charts.styles[name]}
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
                       label=f"Malicious prevalence ({prevalence:.1%})")
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
        sns.despine(ax=ax)
        omitted = [row["model_name"] for row in results if not row["score_availability"]["available"]]
        note = "Curves omit models with unavailable ranking metrics (" + ", ".join(omitted) + ")." if omitted else None
        charts.save(filename, fig, title, note=note)


def plot_attack_categories(charts, attack_rows, names):
    """Draw malicious-class recall by observed attack category."""
    filename = "attack_category_performance.png"
    if not attack_rows:
        charts.skip(filename, "The evaluated split contains no malicious examples with attack categories.")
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


def plot_comparison(charts, results):
    """Compare class predictions at each model's configured decision rule."""
    rows = [{**row, "chart_label": row["model_name"]} for row in results]
    bar_comparison(charts, rows, "model_comparison.png", "Model performance at configured cutoffs",
                   (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")))


def plot_confusion(charts, results):
    """Draw one confusion matrix for each supplied decision rule."""
    for row in results:
        matrix = np.array(row["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.5, 4.7))
        sns.heatmap(matrix, ax=ax, annot=True, fmt="d", cbar=False,
                    cmap=sns.light_palette(charts.colors[row["model_name"]], as_cmap=True),
                    vmin=0, linewidths=1, linecolor="white",
                    xticklabels=["Benign (0)", "Malicious (1)"],
                    yticklabels=["Benign (0)", "Malicious (1)"], annot_kws={"size": 15})
        ax.set(xlabel="Predicted class", ylabel="Actual class")
        ax.tick_params(axis="y", labelrotation=0)
        threshold = row.get("threshold")
        decision = f"Frozen cutoff {threshold:g}" if threshold is not None else "Supplied class decisions"
        ax.set_title(decision, fontsize=10)
        charts.save(f"confusion_matrices/{row['artifact_id']}.png", fig,
                    f"Confusion matrix · {label_text(row['model_name'], 42)}")


def plot_test_results(charts, results, predictions, actual, attack_rows, generalization):
    """Render the shared prediction plots and the CLI's additional evaluation charts."""
    plot_comparison(charts, results)
    plot_confusion(charts, results)
    rows = [{**row, "chart_label": row["model_name"]} for row in results]
    bar_comparison(charts, rows, "f1_comparison.png", "Malicious-class F1 by model", (("f1", "F1"),))
    bar_comparison(charts, rows, "error_rates.png", "False-positive and false-negative rates",
                   (("false_positive_rate", "False-positive rate"), ("false_negative_rate", "False-negative rate")))
    latency = [{**row, "ms": row["inference_time_seconds"] * 1000 if row["inference_time_seconds"] is not None else None}
               for row in rows]
    bar_comparison(charts, latency, "inference_time.png", "Total classification time",
                   (("ms", "Inference time"),), xlabel="Milliseconds across all evaluated examples", fraction=False)
    bar_comparison(charts, rows, "latency_percentiles.png", "Per-page latency percentiles",
                   (("p50_latency_ms", "Median"), ("p95_latency_ms", "95th percentile")),
                   xlabel="Milliseconds per page (batch size 1)", fraction=False)

    plot_curves(charts, results, actual, predictions)
    plot_score_views(charts, results, actual, predictions)
    plot_calibration_curves(charts, results, actual, predictions)
    plot_latency_by_length(charts, predictions)
    attack_reason = next((item["attack_types"]["reason"] for item in generalization.values()
                          if item["attack_types"].get("status") == "unavailable"), None)
    if attack_reason:
        charts.skip("attack_category_performance.png", attack_reason)
    else:
        plot_attack_categories(charts, attack_rows, [row["model_name"] for row in results])
    domain_rows = []
    domain_reason = None
    for name, details in generalization.items():
        if details["domains"].get("status") == "unavailable":
            domain_reason = details["domains"]["reason"]
            continue
        for exposure, metrics in details["domains"]["cohorts"].items():
            if metrics["n_samples"]:
                domain_rows.append({
                    "model_name": name,
                    "chart_label": f"{name} · {exposure} (n={metrics['n_samples']})",
                    **metrics, "exposure": exposure,
                })
    if not any(row["exposure"] == "unseen" for row in domain_rows):
        charts.skip("domain_generalization.png", domain_reason or "No domain could be confirmed as unseen in training.")
    else:
        bar_comparison(charts, domain_rows, "domain_generalization.png", "Performance by domain exposure",
                       (("accuracy", "Accuracy"), ("recall", "Recall"), ("specificity", "Specificity")))


def plot_score_views(charts, results, actual, predictions, *, only=None):
    """Show distributions and the fixed operating points for scored models."""
    applicable = [row for row in results if row["score_availability"]["available"]]
    views = (
        ("score_histograms.png", "Score distributions by true class"),
        ("threshold_operating_points.png", "Performance across score thresholds"),
    )
    for filename, title in views:
        if only and filename != only:
            continue
        if not applicable:
            charts.skip(filename, "Both classes and finite ranking scores are required.")
            continue
        shown = applicable[:SWEEPS_IN_CHART]
        fig, axes = plt.subplots((len(shown) + 1) // 2, 2, squeeze=False,
                                 figsize=(11, 3.2 * ((len(shown) + 1) // 2)))
        for ax, row in zip(axes.flat, shown):
            scores = predictions[row["model_name"]].scores
            threshold = row["threshold"]
            if filename == "score_histograms.png":
                bins = np.histogram_bin_edges(scores, bins=14)
                ax.hist(scores[actual == 0], bins=bins, color=PALETTE[0], alpha=0.65, label="Benign")
                ax.hist(scores[actual == 1], bins=bins, color=PALETTE[1], alpha=0.65, label="Malicious")
                ax.set_ylabel("Pages")
            else:
                cutoffs, recall, fpr, precision = threshold_rates(actual, scores, threshold)
                measured = [row[key] for key in ("recall", "false_positive_rate", "precision")]
                for metric, value, label, color in zip((recall, fpr, precision), measured, ("Recall", "FPR", "Precision"), PALETTE):
                    ax.step(cutoffs, metric, where="pre", label=label, color=color)
                    if threshold is not None and value is not None:
                        ax.scatter([threshold], [value], color=color, s=20, zorder=4)
                ax.axhline(TARGET_FPR, color="#687482", linewidth=1, linestyle=":", label="1% FPR target")
                ax.set_ylim(0, 1.04)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if threshold is not None:
                ax.axvline(threshold, linestyle="--", color="#35465a", linewidth=1, label=f"Fixed {threshold:g}")
            ax.set(xlabel="Model score", title=label_text(row["model_name"]))
            ax.legend(fontsize=7)
        for ax in list(axes.flat)[len(shown):]:
            ax.axis("off")
        note = f"Showing {len(shown)} of {len(applicable)} scored models." if len(shown) < len(applicable) else None
        charts.save(filename, fig, title, note=note)


def threshold_rates(actual, scores, frozen):
    """Return rates at score cutoffs, including a frozen cutoff beyond observed scores."""
    fpr, recall, cutoffs = roc_curve(actual, scores, drop_intermediate=False)
    grid = cutoffs[:0:-1]
    display = np.unique(np.append(grid, frozen)) if frozen is not None else grid
    indices = np.searchsorted(grid, display, side="left")
    fpr, recall = fpr[::-1][indices], recall[::-1][indices]
    positives = np.count_nonzero(actual)
    tp, fp = recall * positives, fpr * (len(actual) - positives)
    precision = np.divide(tp, tp + fp, out=np.full_like(tp, np.nan), where=(tp + fp) > 0)
    return display, recall, fpr, precision


def plot_calibration_curves(charts, results, actual, predictions):
    """Plot empirical reliability in ten uniform bins for declared probability scores."""
    filename = "calibration_curves.png"
    available = [row for row in results if row.get("score_type") == "probability" and
                 row["score_availability"]["available"] and
                 np.all((predictions[row["model_name"]].scores >= 0) & (predictions[row["model_name"]].scores <= 1))]
    if not available:
        charts.skip(filename, "Calibration requires declared probability scores and both classes.")
        return
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for row in available:
        name = row["model_name"]
        observed, mean_score = calibration_curve(actual, predictions[name].scores, n_bins=10, strategy="uniform")
        style = charts.styles[name]
        ax.plot(mean_score, observed, marker=MARKERS[style], color=charts.colors[name], linestyle=style, label=name)
    ax.plot([0, 1], [0, 1], "--", color="#6b7280", linewidth=1, label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed malicious fraction", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    sns.despine(ax=ax)
    omitted = [row["model_name"] for row in results if row not in available]
    note = "Omitted models without usable probabilities: " + ", ".join(omitted) if omitted else None
    charts.save(filename, fig, "Probability calibration · 10 equal-width bins", note=note)


def plot_latency_by_length(charts, predictions):
    """Compare timing and raw page length only when per-page timings are known."""
    available = {}
    for name, value in predictions.items():
        chars, elapsed = (value.page_details.get(key) for key in ("n_chars", "latency_ms"))
        if chars is None or elapsed is None:
            continue
        valid = np.isfinite(chars) & np.isfinite(elapsed) & (chars >= 0) & (elapsed >= 0)
        if valid.any():
            available[name] = (chars[valid], elapsed[valid])
    if not available:
        charts.skip("latency_by_page_length.png", "Per-page timings require recorded logs or --batch-size 1.")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (chars, elapsed) in available.items():
        ax.scatter(chars, elapsed, s=12, alpha=0.55,
                   color=charts.colors[name], marker=MARKERS[charts.styles[name]], label=name)
    ax.set(xlabel="Original page characters", ylabel="Milliseconds per page")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=0.01)
    ax.legend(fontsize=8)
    charts.save("latency_by_page_length.png", fig, "Per-page latency and input length")


def plot_pair_scores(charts, frame, predictions):
    """Compare paired scores in aggregate bins without displaying page identities."""
    positions = pair_positions(frame)
    available = {}
    for name, prediction in predictions.items():
        if prediction.scores is not None:
            scores = prediction.scores[positions]
            complete = scores[np.isfinite(scores).all(axis=1)]
            if len(complete):
                available[name] = complete
    if not available:
        charts.skip("pair_rankings.png", "Paired comparisons require a benign and injected score for each pair.")
        return
    columns = min(3, len(available))
    rows = (len(available) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(4.5 * columns, 3.8 * rows))
    for ax, (name, scores) in zip(axes.flat, available.items()):
        lo, hi = min(float(scores.min()), 0.0), max(float(scores.max()), 1.0)
        bins = ax.hexbin(*scores.T, gridsize=24, extent=(lo, hi, lo, hi), mincnt=1,
                         cmap=sns.light_palette(charts.colors[name], as_cmap=True))
        ax.plot([lo, hi], [lo, hi], color="#6b7280", linestyle="--", linewidth=1)
        ax.set(xlabel="Benign score", ylabel="Injected score", title=f"{name} (n={len(scores)})")
        fig.colorbar(bins, ax=ax, label="Pairs")
    for ax in list(axes.flat)[len(available):]:
        ax.axis("off")
    charts.save("pair_rankings.png", fig, "Benign and injected scores within pairs")


def configuration_label(row):
    """Summarize a recorded experiment configuration for a plot label."""
    config = " · ".join(str(row.get(field, "")) for field in
                        ("model_family", "input_column", "feature_type", "augmentation", "comparison_group")
                        if isinstance(row.get(field), str) and row[field])
    if isinstance(row.get("hyperparameters"), str) and row["hyperparameters"] != "{}":
        config += f" · {row['hyperparameters']}"
    return shorten(config, width=90, placeholder="…")


def plot_validation(charts, report, pairs, sweeps):
    """Render matched validation ablations and single-parameter sweeps."""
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
            cv_scores = group["mean_cv_pr_auc"].notna().all()
            metric = "mean_cv_pr_auc" if cv_scores else "mean_f1"
            ax.plot(x, group[metric], marker="o", color=PALETTE[0])
            ax.set_xticks(x, [label_text(val, 14) for val in group["value"]], size=8, rotation=15)
            ax.set(xlabel=first["parameter"], ylabel="Mean CV PR-AUC" if cv_scores else "Mean validation F1",
                   ylim=(0, 1.03))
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
        charts.save("ablation/hyperparameter_tuning.png", fig, "Single-parameter experiment sweeps",
                    experiment=True, note=note)


def plot_validation_grid(charts, trials):
    """Use one recorded validation cohort for the feature and view heatmaps."""
    original = trials[trials["augmentation"].eq("original") & trials["comparison_group"].notna()
                      & trials["val_pr_auc"].notna()]
    available = list(original.groupby("comparison_group", sort=True))
    if not available:
        charts.skip("ablation/validation_quality.png", "No comparable validation PR-AUC records.")
        return
    cohort, group = max(available, key=lambda item: len(item[1]))
    group = group.assign(view_features=group["input_column"] + " · " + group["feature_type"])
    within_budget = group[group["val_fpr"].le(TARGET_FPR)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, rows, key, label in (
        (axes[0], group, "val_pr_auc", "PR-AUC"),
        (axes[1], within_budget, "val_recall_at_1fpr", "Recall with FPR ≤ 1%"),
    ):
        matrix = rows.pivot_table(index="model_family", columns="view_features", values=key, aggfunc="max")
        if matrix.empty:
            ax.text(0.5, 0.5, "No measured results", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            sns.heatmap(matrix, ax=ax, vmin=0, vmax=1, annot=True, fmt=".1%", cmap="Blues")
            ax.set(xlabel="", ylabel="")
            ax.tick_params(axis="x", labelrotation=30)
        ax.set_title(label)
    charts.save("ablation/validation_quality.png", fig, "Best recorded quality by model, features and view",
                experiment=True, note=f"Original training · {cohort}")


def plot_learning_curve(charts, trials):
    """Compare reported training fractions for a fixed Qwen-head recipe."""
    series = defaultdict(list)
    varied = {"ablation", "name", "fraction", "best_epoch", "epochs_run", "seconds_per_epoch"}
    for row in trials.dropna(subset=["n_train", "val_pr_auc", "comparison_group"]).to_dict("records"):
        params = json.loads(row["hyperparameters"])
        if params.get("ablation") not in ("main", "learning_curve") or "fraction" not in params:
            continue
        fixed = json.dumps({key: value for key, value in params.items() if key not in varied}, sort_keys=True)
        cohort = row["comparison_group"].replace("-dirty/val-", "/val-")
        key = (row["model_family"], row["input_column"], row["feature_type"], cohort, fixed)
        series[key].append(row)
    candidates = [rows for rows in series.values() if len({row["n_train"] for row in rows}) > 1]
    if not candidates:
        charts.skip("ablation/learning_curve.png", "No published training-fraction series with a matching recipe.")
        return
    points = sorted(max(candidates, key=len), key=lambda row: row["n_train"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for index, (key, label) in enumerate((("val_pr_auc", "PR-AUC"), ("val_recall_at_1fpr", "Recall with FPR ≤ 1%"))):
        measured = [row for row in points if np.isfinite(row[key])
                    and (index == 0 or row["val_fpr"] <= TARGET_FPR)]
        ax.plot([row["n_train"] for row in measured], [row[key] for row in measured],
                marker="o", color=PALETTE[index], label=label)
    ax.set(xlabel="Training pages for the Qwen head", ylabel="Validation score", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    charts.save("ablation/learning_curve.png", fig, "Published Qwen-head training fractions", experiment=True,
                note="The recipe matches across logged fractions. Some rows recorded a dirty training checkout.")


def plot_experiment_cost(charts, trials, published_runs):
    """Compare logged costs and validation PR-AUC for the verified frozen runs."""
    rows = trials[trials["run_id"].isin(published_runs)].dropna(subset=["val_pr_auc"])
    if rows.empty or not rows[["fit_seconds", "p50_ms"]].notna().any().any():
        charts.skip("ablation/cost_vs_quality.png", "No measured costs for the recorded models.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, key, label in zip(axes, ("fit_seconds", "p50_ms"), ("Reported fit seconds", "Median milliseconds per page")):
        for row in rows.dropna(subset=[key]).to_dict("records"):
            name = published_runs[row["run_id"]]
            ax.scatter(row[key], row["val_pr_auc"], color=charts.colors[name], label=name)
        ax.set(xlabel=label, ylabel="Validation PR-AUC", ylim=(0, 1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if ax.collections:
            ax.legend(fontsize=8)
    charts.save("ablation/cost_vs_quality.png", fig, "Logged cost and quality of the frozen models", experiment=True,
                note="Fit phases and per-page timing samples vary by producer run.")
