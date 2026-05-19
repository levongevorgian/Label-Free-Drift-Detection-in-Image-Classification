#!/usr/bin/env python3
"""Generate final and diagnostic figures for the Capstone repository."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.utils.visualization_style import (  # noqa: E402
    ALIGNMENT_COLORS,
    DATASET_COLORS,
    DRIFT_COLORS,
    MODEL_COLORS,
    SEVERITY_ORDER,
    apply_publication_style,
    configure_plot_environment,
    ensure_dir,
)

configure_plot_environment()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


CONTROLLED_RESULTS_DIRS = [
    PROJECT_ROOT / "outputs/results/controlled/results_cifar10",
    PROJECT_ROOT / "outputs/results/controlled/results_bloodmnist",
]
WATERBIRDS_RESULTS_DIR = PROJECT_ROOT / "outputs/results/waterbirds/results_waterbirds"
FINAL_FIGURES_DIR = PROJECT_ROOT / "code/visualizations/figures"
DIAGNOSTIC_FIGURES_DIR = PROJECT_ROOT / "code/visualizations/figures"

FIG04_COLORS = {
    "ink": "#202832",
    "muted": "#697386",
    "grid": "#e8ebef",
    "paper": "#fbfbf8",
    "cifar10": "#8f6a70",
    "bloodmnist": "#54758c",
    "waterbirds": "#748b6f",
    "gaussian_noise": "#9b6a6c",
    "motion_blur": "#5f879c",
    "brightness_shift": "#b69a63",
    "matched": "#54758c",
    "mismatched": "#8f6a70",
}


def load_results(
    controlled_dirs: list[Path],
    waterbirds_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the summary and correlation tables needed for plotting."""
    controlled_frames: list[pd.DataFrame] = []
    correlation_frames: list[pd.DataFrame] = []

    for result_dir in controlled_dirs:
        summary_path = result_dir / "experiment_results_summary.csv"
        corr_path = result_dir / "correlation_summary.csv"
        if not summary_path.exists() or not corr_path.exists():
            raise FileNotFoundError(f"Missing controlled benchmark outputs in {result_dir}")
        controlled_frames.append(pd.read_csv(summary_path))
        correlation_frames.append(pd.read_csv(corr_path))

    waterbirds_summary_path = waterbirds_dir / "experiment_results_summary.csv"
    waterbirds_corr_path = waterbirds_dir / "correlation_summary.csv"
    if not waterbirds_summary_path.exists() or not waterbirds_corr_path.exists():
        raise FileNotFoundError(f"Missing Waterbirds outputs in {waterbirds_dir}")

    waterbirds_summary = pd.read_csv(waterbirds_summary_path)
    correlation_frames.append(pd.read_csv(waterbirds_corr_path))
    return (
        pd.concat(controlled_frames, ignore_index=True),
        waterbirds_summary,
        pd.concat(correlation_frames, ignore_index=True),
    )


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save a figure at publication quality and close it cleanly."""
    ensure_dir(output_path.parent)
    fig.savefig(output_path)
    plt.close(fig)


def apply_fig04_axis_style(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply the muted publication style used by fig04 diagnostics."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(FIG04_COLORS["ink"])
    ax.spines["bottom"].set_color(FIG04_COLORS["ink"])
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.tick_params(colors=FIG04_COLORS["ink"], labelsize=6.6)
    ax.xaxis.label.set_size(7.2)
    ax.yaxis.label.set_size(7.2)
    ax.grid(True, axis=grid_axis, color=FIG04_COLORS["grid"], linewidth=0.36, alpha=0.42)


def waterbirds_subgroups(waterbirds_df: pd.DataFrame) -> pd.DataFrame:
    """Return only class-background subgroup rows for Waterbirds."""
    return waterbirds_df[
        waterbirds_df["target_group"].str.contains("landbird_|waterbird_", regex=True)
    ].copy()


def add_trendline(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Overlay a simple least-squares trendline when the data support it."""
    if len(x) < 2 or np.allclose(x, x[0]):
        return
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=0.8, alpha=0.32)


def plot_clean_accuracy_overview(
    controlled_summary: pd.DataFrame,
    waterbirds_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Compare reference accuracies across all benchmarks and backbones."""
    controlled = (
        controlled_summary.groupby(["dataset", "model"], as_index=False)["clean_accuracy"]
        .mean()
        .rename(columns={"clean_accuracy": "reference_accuracy"})
    )
    waterbirds = (
        waterbirds_summary.groupby(["dataset", "model"], as_index=False)["clean_accuracy"]
        .mean()
        .rename(columns={"clean_accuracy": "reference_accuracy"})
    )
    merged = pd.concat([controlled, waterbirds], ignore_index=True)
    merged["label"] = merged["dataset"].str.upper() + "\n" + merged["model"].str.replace(
        "EfficientNet-B0",
        "EffNet-B0",
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    ax.bar(
        range(len(merged)),
        merged["reference_accuracy"],
        color=[MODEL_COLORS.get(model, "#666666") for model in merged["model"]],
    )
    ax.set_xticks(range(len(merged)))
    ax.set_xticklabels(merged["label"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Reference accuracy")
    ax.set_title("Reference Accuracy Across Benchmarks")
    ax.grid(axis="y")
    save_figure(fig, output_path)


def plot_controlled_drift_profiles(controlled_summary: pd.DataFrame, output_path: Path) -> None:
    """Show accuracy drop by severity for each controlled drift family."""
    datasets = list(dict.fromkeys(controlled_summary["dataset"]))
    models = list(dict.fromkeys(controlled_summary["model"]))
    fig, axes = plt.subplots(
        len(datasets),
        len(models),
        figsize=(12, 7),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    if len(datasets) == 1 and len(models) == 1:
        axes = [[axes]]
    elif len(datasets) == 1:
        axes = [axes]
    elif len(models) == 1:
        axes = [[ax] for ax in axes]

    for row_idx, dataset_name in enumerate(datasets):
        for col_idx, model_name in enumerate(models):
            ax = axes[row_idx][col_idx]
            subset = controlled_summary[
                (controlled_summary["dataset"] == dataset_name)
                & (controlled_summary["model"] == model_name)
            ].copy()
            subset["severity"] = pd.Categorical(
                subset["severity"],
                categories=SEVERITY_ORDER,
                ordered=True,
            )
            subset = subset.sort_values("severity")
            for drift_type, drift_rows in subset.groupby("drift_type"):
                ax.plot(
                    drift_rows["severity"].astype(str),
                    drift_rows["accuracy_drop"],
                    marker="o",
                    linewidth=2,
                    color=DRIFT_COLORS.get(drift_type, "#666666"),
                    label=drift_type.replace("_", " "),
                )
            ax.set_title(f"{dataset_name.upper()} | {model_name}")
            ax.set_ylabel("Accuracy drop")
            ax.grid(True)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.suptitle("Controlled Benchmarks: Accuracy Drop by Drift Type and Severity")
    save_figure(fig, output_path)


def plot_correlation_overview(corr_df: pd.DataFrame, output_path: Path) -> None:
    """Summarize how strongly drift metrics track accuracy drop."""
    plot_df = corr_df[
        ["dataset", "model", "pearson_accuracy_vs_ks", "pearson_accuracy_vs_mmd"]
    ].copy()
    plot_df["label"] = plot_df["dataset"].str.upper() + "\n" + plot_df["model"].str.replace(
        "EfficientNet-B0",
        "EffNet-B0",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "pearson_accuracy_vs_ks", "Accuracy Drop vs KS"),
        (axes[1], "pearson_accuracy_vs_mmd", "Accuracy Drop vs MMD"),
    ]:
        ax.bar(
            range(len(plot_df)),
            plot_df[metric],
            color=[DATASET_COLORS.get(dataset, "#666666") for dataset in plot_df["dataset"]],
        )
        ax.set_xticks(range(len(plot_df)))
        ax.set_xticklabels(plot_df["label"], rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Pearson correlation")
        ax.set_title(title)
        ax.grid(axis="y")

    fig.suptitle("Controlled Shift Correlations Are Stronger Than Waterbirds")
    save_figure(fig, output_path)


def plot_waterbirds_subgroup_accuracy(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Compare Waterbirds subgroup accuracies across backbones."""
    subgroup_rows = waterbirds_subgroups(waterbirds_df)
    models = list(dict.fromkeys(subgroup_rows["model"]))
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(14, 6),
        sharey=True,
        constrained_layout=True,
    )
    if len(models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, models):
        subset = subgroup_rows[subgroup_rows["model"] == model_name].sort_values("drift_accuracy")
        colors = [ALIGNMENT_COLORS.get(value, "#666666") for value in subset["alignment"]]
        ax.barh(subset["target_group"], subset["drift_accuracy"], color=colors)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Subgroup accuracy")
        ax.set_title(model_name)
        ax.grid(axis="x")

    fig.suptitle("Waterbirds Subgroup Accuracy by Label-Background Environment")
    save_figure(fig, output_path)


def plot_waterbirds_drift_vs_drop(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Compare Waterbirds MMD with downstream subgroup accuracy drop."""
    subgroup_rows = waterbirds_subgroups(waterbirds_df)
    models = list(dict.fromkeys(subgroup_rows["model"]))
    colors = {
        "matched": "#54758c",
        "mismatched": "#8f6a70",
    }

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(7.16, 2.8),
        sharey=True,
        constrained_layout=True,
    )
    if len(models) == 1:
        axes = [axes]

    for ax, model_name in zip(axes, models):
        subset = subgroup_rows[subgroup_rows["model"] == model_name]
        for alignment_name, group in subset.groupby("alignment"):
            ax.scatter(
                group["mmd"],
                group["accuracy_drop"],
                s=24,
                color=colors.get(alignment_name, "#666666"),
                label=alignment_name,
                alpha=0.68,
                edgecolor="#fbfbf8",
                linewidth=0.28,
                zorder=3,
            )

        worst = subset[subset["target_group"].str.contains("waterbird_land", regex=False)]
        ax.scatter(
            worst["mmd"],
            worst["accuracy_drop"],
            s=42,
            color=colors["mismatched"],
            alpha=0.8,
            edgecolor="#2b3036",
            linewidth=0.32,
            marker="*",
            zorder=5,
        )

        ax.axhspan(0.32, 0.66, color=colors["mismatched"], alpha=0.035, zorder=0)
        ax.text(0.072, 0.012, "matched", fontsize=5.4, color="#697386", ha="left", va="bottom")
        ax.text(0.168, 0.585, "mismatched", fontsize=5.4, color="#697386", ha="left", va="center")
        if model_name == "EfficientNet-B0":
            ax.text(0.165, 0.365, "worst subgroup\nfailure", fontsize=5.2, color="#697386", ha="left", va="center", linespacing=1.05)
        else:
            ax.text(0.154, 0.382, "worst subgroup\nfailure", fontsize=5.2, color="#697386", ha="left", va="center", linespacing=1.05)

        ax.set_title(model_name, pad=3, fontsize=7.6, fontweight="regular", color="#202832")
        ax.set_xlabel("MMD")
        ax.set_ylabel("Accuracy drop")
        ax.set_xlim(0.065, 0.285)
        ax.set_ylim(-0.055, 0.665)
        ax.grid(True, color="#e8ebef", linewidth=0.38, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#202832")
        ax.spines["bottom"].set_color("#202832")
        ax.spines["left"].set_linewidth(0.55)
        ax.spines["bottom"].set_linewidth(0.55)
        ax.tick_params(colors="#202832", labelsize=6.6)
        ax.xaxis.label.set_size(7.2)
        ax.yaxis.label.set_size(7.2)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["matched"], markeredgecolor="#fbfbf8", markeredgewidth=0.28, markersize=4.6, alpha=0.68, label="Matched"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["mismatched"], markeredgecolor="#fbfbf8", markeredgewidth=0.28, markersize=4.6, alpha=0.68, label="Mismatched"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=colors["mismatched"], markeredgecolor="#2b3036", markeredgewidth=0.28, markersize=5.2, label="Worst subgroup failure"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), frameon=False, handlelength=1.0, columnspacing=1.05, fontsize=6.1)
    fig.suptitle("Waterbirds: Drift Signals Rise, but the Relationship Is Weaker", y=1.2, fontsize=8.4, fontweight="regular", color="#202832")
    save_figure(fig, output_path)


def plot_drift_vs_accuracy(
    controlled_df: pd.DataFrame,
    waterbirds_df: pd.DataFrame,
    metric: str,
    output_path: Path,
) -> None:
    """Create a benchmark-by-model scatter plot for drift versus accuracy drop."""
    metric_label = {"ks_mean": "KS Mean", "mmd": "MMD"}.get(metric, metric.upper())
    dataset_labels = {
        "cifar10": "CIFAR-10",
        "bloodmnist": "BloodMNIST",
        "waterbirds": "Waterbirds",
    }
    fig, axes = plt.subplots(3, 2, figsize=(7.16, 6.7), constrained_layout=True)
    datasets = [
        ("cifar10", controlled_df[controlled_df["dataset"] == "cifar10"]),
        ("bloodmnist", controlled_df[controlled_df["dataset"] == "bloodmnist"]),
        ("waterbirds", waterbirds_subgroups(waterbirds_df)),
    ]
    models = ["ResNet-50", "EfficientNet-B0"]

    for row_idx, (dataset_name, dataset_df) in enumerate(datasets):
        for col_idx, model_name in enumerate(models):
            ax = axes[row_idx, col_idx]
            subset = dataset_df[dataset_df["model"] == model_name].copy()
            if dataset_name == "waterbirds":
                point_colors = [FIG04_COLORS[val] for val in subset["alignment"]]
            else:
                point_colors = [FIG04_COLORS[val] for val in subset["drift_type"]]
            x = subset[metric].to_numpy(dtype=float)
            y = subset["accuracy_drop"].to_numpy(dtype=float)
            ax.scatter(x, y, s=18 if dataset_name != "waterbirds" else 22, c=point_colors, edgecolor=FIG04_COLORS["paper"], linewidth=0.25, alpha=0.68, marker="D" if dataset_name == "waterbirds" else "o")
            add_trendline(ax, x, y, FIG04_COLORS[dataset_name])
            ax.set_title(f"{dataset_labels.get(dataset_name, dataset_name)} | {model_name}", pad=3, fontsize=7.2, fontweight="regular", color=FIG04_COLORS["ink"])
            ax.set_xlabel(metric_label)
            ax.set_ylabel("Accuracy drop")
            apply_fig04_axis_style(ax)

    legend_items = [
        ("Gaussian noise", FIG04_COLORS["gaussian_noise"], "o"),
        ("Motion blur", FIG04_COLORS["motion_blur"], "o"),
        ("Brightness shift", FIG04_COLORS["brightness_shift"], "o"),
        ("Matched", FIG04_COLORS["matched"], "D"),
        ("Mismatched", FIG04_COLORS["mismatched"], "D"),
    ]
    handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor=color, markeredgecolor=FIG04_COLORS["paper"], markeredgewidth=0.25, markersize=4.2, alpha=0.72, label=label)
        for label, color, marker in legend_items
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.025), frameon=False, handlelength=1.0, columnspacing=0.8, fontsize=5.8)
    fig.suptitle(f"{metric_label} vs Accuracy Drop Across Benchmarks", y=1.065, fontsize=8.4, fontweight="regular", color=FIG04_COLORS["ink"])
    save_figure(fig, output_path)


def plot_matched_mismatched(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Highlight the matched-versus-mismatched accuracy gap on Waterbirds."""
    subset = waterbirds_df[
        waterbirds_df["target_group"].isin(
            ["val_matched", "val_mismatched", "test_matched", "test_mismatched"]
        )
    ].copy()
    order = ["val_matched", "val_mismatched", "test_matched", "test_mismatched"]

    colors = {
        "matched": FIG04_COLORS["matched"],
        "mismatched": FIG04_COLORS["mismatched"],
    }
    display_labels = {
        "val_matched": "Val\nmatched",
        "val_mismatched": "Val\nmismatched",
        "test_matched": "Test\nmatched",
        "test_mismatched": "Test\nmismatched",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True, constrained_layout=True)
    for ax, model_name in zip(axes, ["ResNet-50", "EfficientNet-B0"]):
        model_df = subset[subset["model"] == model_name].copy()
        model_df["target_group"] = pd.Categorical(
            model_df["target_group"],
            categories=order,
            ordered=True,
        )
        model_df = model_df.sort_values("target_group")
        ax.bar(
            model_df["target_group"].astype(str),
            model_df["drift_accuracy"],
            color=[colors[val] for val in model_df["alignment"]],
            alpha=0.78,
            edgecolor=FIG04_COLORS["paper"],
            linewidth=0.35,
            width=0.62,
        )
        ax.set_xticks(range(len(model_df)))
        ax.set_xticklabels([display_labels[value] for value in model_df["target_group"].astype(str)])
        ax.set_title(model_name, pad=3, fontsize=7.6, fontweight="regular", color=FIG04_COLORS["ink"])
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)
        apply_fig04_axis_style(ax, grid_axis="y")

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=colors["matched"], markeredgecolor=FIG04_COLORS["paper"], markeredgewidth=0.35, markersize=5.0, alpha=0.78, label="Matched"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=colors["mismatched"], markeredgecolor=FIG04_COLORS["paper"], markeredgewidth=0.35, markersize=5.0, alpha=0.78, label="Mismatched"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), frameon=False, handlelength=1.0, columnspacing=1.0, fontsize=6.1)
    fig.suptitle("Matched Backgrounds Preserve Accuracy; Mismatched Backgrounds Collapse It", y=1.11, fontsize=8.4, fontweight="regular", color=FIG04_COLORS["ink"])
    save_figure(fig, output_path)


def plot_worst_group_comparison(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Compare worst-group, average-group, and best-group accuracy."""
    subgroup_rows = waterbirds_subgroups(waterbirds_df)
    rows = []
    for model_name, group in subgroup_rows.groupby("model"):
        rows.append(
            {
                "model": model_name,
                "Worst-group": float(group["drift_accuracy"].min()),
                "Average-group": float(group["drift_accuracy"].mean()),
                "Best-group": float(group["drift_accuracy"].max()),
            }
        )
    plot_df = pd.DataFrame(rows)

    colors = {
        "Worst-group": "#8f6a70",
        "Average-group": "#54758c",
        "Best-group": "#748b6f",
    }

    fig, ax = plt.subplots(figsize=(7.16, 2.8), constrained_layout=True)
    x = np.arange(len(plot_df))
    width = 0.17
    for offset, column in [
        (-width, "Worst-group"),
        (0, "Average-group"),
        (width, "Best-group"),
    ]:
        ax.bar(
            x + offset,
            plot_df[column],
            width=width,
            label=column,
            color=colors[column],
            alpha=0.78,
            edgecolor="#fbfbf8",
            linewidth=0.35,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Worst-Group Accuracy Comparison on Waterbirds", pad=6, fontsize=8.4, fontweight="regular", color="#202832")
    ax.grid(axis="y", color="#e8ebef", linewidth=0.34, alpha=0.28)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#202832")
    ax.spines["bottom"].set_color("#202832")
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.tick_params(colors="#202832", labelsize=6.6)
    ax.xaxis.label.set_size(7.2)
    ax.yaxis.label.set_size(7.2)
    ax.legend(ncol=1, loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.25, fontsize=6.1)
    save_figure(fig, output_path)


def plot_subgroup_heatmap(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Render a compact subgroup-accuracy heatmap for presentations."""
    subgroup_rows = waterbirds_subgroups(waterbirds_df)
    column_labels = [
        "val_landbird_land",
        "val_landbird_water",
        "val_waterbird_land",
        "val_waterbird_water",
        "test_landbird_land",
        "test_landbird_water",
        "test_waterbird_land",
        "test_waterbird_water",
    ]
    row_labels = ["ResNet-50", "EfficientNet-B0"]
    heatmap_rows = []

    for model_name in row_labels:
        model_df = subgroup_rows[subgroup_rows["model"] == model_name].set_index("target_group")
        heatmap_rows.append([float(model_df.loc[label, "drift_accuracy"]) for label in column_labels])

    display_columns = [
        "val\nlandbird\nland",
        "val\nlandbird\nwater",
        "val\nwaterbird\nland",
        "val\nwaterbird\nwater",
        "test\nlandbird\nland",
        "test\nlandbird\nwater",
        "test\nwaterbird\nland",
        "test\nwaterbird\nwater",
    ]
    matrix = np.asarray(heatmap_rows)
    cmap = LinearSegmentedColormap.from_list(
        "muted_accuracy",
        ["#a9796d", "#efe4c6", "#6f9688"],
    )

    fig, ax = plt.subplots(figsize=(7.16, 1.9), constrained_layout=True)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0.3, vmax=1.0)
    ax.set_xticks(np.arange(len(column_labels)))
    ax.set_xticklabels(display_columns)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title("Waterbirds Subgroup Accuracy Heatmap", pad=5, fontsize=8.4, fontweight="regular", color=FIG04_COLORS["ink"])
    for row_idx in range(len(row_labels)):
        for col_idx in range(len(column_labels)):
            value = matrix[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.55 else FIG04_COLORS["ink"],
                fontsize=5.8,
            )
    ax.tick_params(colors=FIG04_COLORS["ink"], labelsize=5.8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, shrink=0.76, fraction=0.028, pad=0.012)
    cbar.set_label("Accuracy", fontsize=6.4, color=FIG04_COLORS["ink"])
    cbar.ax.tick_params(labelsize=5.8, colors=FIG04_COLORS["ink"], length=2)
    cbar.outline.set_linewidth(0.35)
    cbar.outline.set_edgecolor("#cfd5da")
    save_figure(fig, output_path)


def plot_drift_vs_worst_group_accuracy(waterbirds_df: pd.DataFrame, output_path: Path) -> None:
    """Plot subgroup accuracy against KS and MMD for quick diagnosis."""
    subgroup_rows = waterbirds_subgroups(waterbirds_df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, constrained_layout=True)

    for ax, metric in zip(axes, ["ks_mean", "mmd"]):
        for model_name in ["ResNet-50", "EfficientNet-B0"]:
            model_df = subgroup_rows[subgroup_rows["model"] == model_name]
            ax.scatter(
                model_df[metric],
                model_df["drift_accuracy"],
                s=75,
                color=MODEL_COLORS[model_name],
                alpha=0.85,
                label=model_name,
            )
            worst_row = model_df.sort_values("drift_accuracy").iloc[0]
            ax.scatter(
                [worst_row[metric]],
                [worst_row["drift_accuracy"]],
                s=140,
                marker="*",
                color="#c1121f",
                edgecolor="black",
                linewidth=0.6,
                zorder=5,
            )
            ax.annotate(worst_row["target_group"], (worst_row[metric], worst_row["drift_accuracy"]), fontsize=8)
        ax.set_xlabel(metric.upper())
        ax.set_ylabel("Subgroup accuracy")
        ax.set_title(f"{metric.upper()} vs Subgroup Accuracy")
        ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    save_figure(fig, output_path)


def write_interpretations(output_path: Path) -> None:
    """Write a simple interpretation guide for the diagnostic figures."""
    text = """# Visualization Interpretations

## Final figures

- `drift_metric_correlations.png`: summarizes how strongly drift metrics align with accuracy drop across all datasets.
- `controlled_drift_profiles.png`: shows which corruption families are most damaging as severity increases.
- `clean_accuracy_overview.png`: compares baseline/reference accuracy across datasets and backbones.
- `waterbirds_subgroup_accuracy.png`: highlights the large subgroup disparities on Waterbirds.
- `waterbirds_drift_vs_drop.png`: shows that Waterbirds drift metrics move in the right direction, but less cleanly than in controlled settings.

## Diagnostic figures

- `drift_vs_accuracy_ks.png` and `drift_vs_accuracy_mmd.png`: benchmark-by-benchmark scatter plots for the two drift metrics.
- `matched_vs_mismatched_accuracy.png`: direct comparison of Waterbirds matched and mismatched environments.
- `worst_group_comparison.png`: best/average/worst subgroup accuracy for each backbone.
- `subgroup_accuracy_heatmap.png`: compact overview of the eight Waterbirds subgroup environments.
- `drift_vs_worst_group_accuracy.png`: diagnostic view of whether the worst groups also carry the strongest drift signal.
"""
    output_path.write_text(text)


def build_all_figures(
    controlled_dirs: list[Path],
    waterbirds_dir: Path,
    final_dir: Path,
    diagnostic_dir: Path,
) -> None:
    """Generate the full publication and diagnostic figure set."""
    controlled_summary, waterbirds_summary, corr_df = load_results(controlled_dirs, waterbirds_dir)

    ensure_dir(final_dir)
    ensure_dir(diagnostic_dir)
    apply_publication_style(plt)

    plot_correlation_overview(corr_df, final_dir / "drift_metric_correlations.png")
    plot_controlled_drift_profiles(controlled_summary, final_dir / "controlled_drift_profiles.png")
    plot_clean_accuracy_overview(controlled_summary, waterbirds_summary, final_dir / "clean_accuracy_overview.png")
    plot_waterbirds_subgroup_accuracy(waterbirds_summary, final_dir / "waterbirds_subgroup_accuracy.png")
    plot_waterbirds_drift_vs_drop(waterbirds_summary, final_dir / "waterbirds_drift_vs_drop.png")

    plot_drift_vs_accuracy(controlled_summary, waterbirds_summary, "ks_mean", diagnostic_dir / "drift_vs_accuracy_ks.png")
    plot_drift_vs_accuracy(controlled_summary, waterbirds_summary, "mmd", diagnostic_dir / "drift_vs_accuracy_mmd.png")
    plot_matched_mismatched(waterbirds_summary, diagnostic_dir / "matched_vs_mismatched_accuracy.png")
    plot_worst_group_comparison(waterbirds_summary, diagnostic_dir / "worst_group_comparison.png")
    plot_subgroup_heatmap(waterbirds_summary, diagnostic_dir / "subgroup_accuracy_heatmap.png")
    plot_drift_vs_worst_group_accuracy(
        waterbirds_summary,
        diagnostic_dir / "drift_vs_worst_group_accuracy.png",
    )
    if diagnostic_dir != FINAL_FIGURES_DIR:
        write_interpretations(diagnostic_dir / "visualization_interpretations.md")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for figure generation."""
    parser = argparse.ArgumentParser(description="Generate publication-ready CAP figures from existing result folders.")
    parser.add_argument(
        "--controlled-results",
        nargs="+",
        type=Path,
        default=CONTROLLED_RESULTS_DIRS,
        help="Controlled benchmark result directories.",
    )
    parser.add_argument(
        "--waterbirds-results",
        type=Path,
        default=WATERBIRDS_RESULTS_DIR,
        help="Waterbirds result directory.",
    )
    parser.add_argument(
        "--final-dir",
        type=Path,
        default=FINAL_FIGURES_DIR,
        help="Directory for presentation-ready figures.",
    )
    parser.add_argument(
        "--diagnostic-dir",
        type=Path,
        default=DIAGNOSTIC_FIGURES_DIR,
        help="Directory for diagnostic figures and notes.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for figure generation."""
    args = parse_args()
    build_all_figures(
        controlled_dirs=[Path(path) for path in args.controlled_results],
        waterbirds_dir=Path(args.waterbirds_results),
        final_dir=Path(args.final_dir),
        diagnostic_dir=Path(args.diagnostic_dir),
    )
    print(f"Wrote final figures to {args.final_dir}")
    print(f"Wrote diagnostic figures to {args.diagnostic_dir}")


if __name__ == "__main__":
    main()
