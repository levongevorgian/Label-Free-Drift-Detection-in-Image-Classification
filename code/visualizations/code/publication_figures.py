#!/usr/bin/env python3
"""Generate IEEE-friendly publication figures from saved result snapshots.

This script is intentionally read-only with respect to experiments: it loads the
existing CSV outputs and writes revised figure assets for the paper.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.utils.visualization_style import apply_publication_style, configure_plot_environment, ensure_dir  # noqa: E402

configure_plot_environment()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


CONTROLLED_RESULTS_DIRS = [
    PROJECT_ROOT / "outputs/results/controlled/results_cifar10",
    PROJECT_ROOT / "outputs/results/controlled/results_bloodmnist",
]
WATERBIRDS_RESULTS_DIR = PROJECT_ROOT / "outputs/results/waterbirds/results_waterbirds"
OUTPUT_DIR = PROJECT_ROOT / "deleted/publication_figures"

SEVERITY_ORDER = ["low", "medium", "high"]
MODEL_ORDER = ["ResNet-50", "EfficientNet-B0"]
DATASET_ORDER = ["cifar10", "bloodmnist", "waterbirds"]

DATASET_LABELS = {
    "cifar10": "CIFAR-10",
    "bloodmnist": "BloodMNIST",
    "waterbirds": "Waterbirds",
}
DRIFT_LABELS = {
    "gaussian_noise": "Gaussian noise",
    "motion_blur": "Motion blur",
    "brightness_shift": "Brightness shift",
}
GROUP_LABELS = {
    "val_landbird_land": "Val\nlandbird\nland",
    "val_landbird_water": "Val\nlandbird\nwater",
    "val_waterbird_land": "Val\nwaterbird\nland",
    "val_waterbird_water": "Val\nwaterbird\nwater",
    "test_landbird_land": "Test\nlandbird\nland",
    "test_landbird_water": "Test\nlandbird\nwater",
    "test_waterbird_land": "Test\nwaterbird\nland",
    "test_waterbird_water": "Test\nwaterbird\nwater",
}

COLORS = {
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
    "ResNet-50": "#3f5965",
    "EfficientNet-B0": "#806b5b",
    "matched": "#769987",
    "mismatched": "#a9796d",
    "ks_ratio": "#3f5965",
    "mmd_ratio": "#6f9688",
    "threshold": "#9b6a6c",
}


def apply_style() -> None:
    """Set typography and drawing defaults for two-column IEEE figures."""
    apply_publication_style(plt)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 450,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "font.weight": "regular",
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.6,
            "axes.titleweight": "regular",
            "axes.labelcolor": COLORS["ink"],
            "axes.edgecolor": COLORS["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.38,
            "grid.alpha": 0.75,
            "lines.linewidth": 1.05,
            "lines.markersize": 3.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_results(controlled_dirs: list[Path], waterbirds_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load controlled summaries, Waterbirds summaries, and all correlations."""
    controlled_frames = []
    correlation_frames = []
    for result_dir in controlled_dirs:
        summary_path = result_dir / "experiment_results_summary.csv"
        corr_path = result_dir / "correlation_summary.csv"
        if not summary_path.exists() or not corr_path.exists():
            raise FileNotFoundError(f"Missing expected result files under {result_dir}")
        controlled_frames.append(pd.read_csv(summary_path))
        correlation_frames.append(pd.read_csv(corr_path))

    waterbirds_summary = waterbirds_dir / "experiment_results_summary.csv"
    waterbirds_corr = waterbirds_dir / "correlation_summary.csv"
    if not waterbirds_summary.exists() or not waterbirds_corr.exists():
        raise FileNotFoundError(f"Missing expected Waterbirds result files under {waterbirds_dir}")

    waterbirds_df = pd.read_csv(waterbirds_summary)
    correlation_frames.append(pd.read_csv(waterbirds_corr))
    return pd.concat(controlled_frames, ignore_index=True), waterbirds_df, pd.concat(correlation_frames, ignore_index=True)


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    """Save both PNG and PDF copies for manuscript and archive use."""
    ensure_dir(output_dir)
    fig.savefig(output_dir / f"{stem}.png", dpi=450, bbox_inches="tight", transparent=False)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", transparent=False)
    plt.close(fig)


def save_stems(fig: plt.Figure, output_dir: Path, stems: list[str]) -> None:
    """Save one figure under multiple archive-compatible names."""
    ensure_dir(output_dir)
    for stem in stems:
        fig.savefig(output_dir / f"{stem}.png", dpi=450, bbox_inches="tight", transparent=False)
        fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", transparent=False)
    plt.close(fig)


def subgroup_rows(waterbirds_df: pd.DataFrame) -> pd.DataFrame:
    return waterbirds_df[waterbirds_df["target_group"].str.contains("landbird_|waterbird_", regex=True)].copy()


def short_model(model: str) -> str:
    return model.replace("EfficientNet-B0", "EffNet-B0")


def format_panel(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=0.55, pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.55)


def format_publication_panel(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply the restrained fig04 visual profile to supplemental panels."""
    ax.grid(True, axis=grid_axis, color=COLORS["grid"], linewidth=0.38, alpha=0.72)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.0, width=0.5, pad=2, colors=COLORS["ink"])
    ax.title.set_color(COLORS["ink"])
    ax.title.set_fontweight("regular")
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.55)
        ax.spines[side].set_color("#2f3740")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def draw_bar_labels(
    ax: plt.Axes,
    bars,
    fmt: str = "{:.2f}",
    pad: float = 0.015,
    labels: list[str] | None = None,
    fontsize: float = 4.8,
) -> None:
    for idx, bar in enumerate(bars):
        height = bar.get_height()
        text = labels[idx] if labels is not None else fmt.format(height)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + pad,
            text,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=COLORS["muted"],
        )


def add_trendline(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Overlay a simple least-squares trendline when the data support it."""
    if len(x) < 2 or np.allclose(x, x[0]):
        return
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=0.9, alpha=0.46, zorder=2)


def plot_accuracy_context(controlled_df: pd.DataFrame, waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Show why clean/reference accuracy alone is not sufficient."""
    controlled_clean = controlled_df.groupby(["dataset", "model"], as_index=False)["clean_accuracy"].mean()
    waterbirds_clean = waterbirds_df.groupby(["dataset", "model"], as_index=False)["clean_accuracy"].mean()
    clean_df = pd.concat([controlled_clean, waterbirds_clean], ignore_index=True)

    worst_controlled = (
        controlled_df.groupby(["dataset", "model"], as_index=False)["drift_accuracy"].min()
        .rename(columns={"drift_accuracy": "stress_accuracy"})
    )
    worst_waterbirds = (
        subgroup_rows(waterbirds_df)
        .groupby(["dataset", "model"], as_index=False)["drift_accuracy"]
        .min()
        .rename(columns={"drift_accuracy": "stress_accuracy"})
    )
    plot_df = clean_df.merge(pd.concat([worst_controlled, worst_waterbirds], ignore_index=True), on=["dataset", "model"])
    plot_df["label"] = [
        f"{DATASET_LABELS[row.dataset]}\n{short_model(row.model)}" for row in plot_df.itertuples(index=False)
    ]

    fig, ax = plt.subplots(figsize=(7.16, 2.55), constrained_layout=True)
    x = np.arange(len(plot_df))
    width = 0.28
    clean_bars = ax.bar(x - width / 2, plot_df["clean_accuracy"], width, color="#c7ccd3", label="Clean/reference")
    stress_bars = ax.bar(
        x + width / 2,
        plot_df["stress_accuracy"],
        width,
        color=[COLORS[dataset] for dataset in plot_df["dataset"]],
        label="Worst shifted/subgroup",
    )
    draw_bar_labels(ax, clean_bars, pad=0.012)
    draw_bar_labels(ax, stress_bars, pad=0.012)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Reference accuracy and shifted worst case", pad=4)
    ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.12), handlelength=1.2, columnspacing=1.0)
    format_panel(ax)
    save(fig, output_dir, "fig01_accuracy_context")


def plot_clean_accuracy_overview(controlled_df: pd.DataFrame, waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Recreate the clean/reference accuracy overview from saved summaries."""
    controlled_clean = controlled_df.groupby(["dataset", "model"], as_index=False)["clean_accuracy"].mean()
    waterbirds_clean = waterbirds_df.groupby(["dataset", "model"], as_index=False)["clean_accuracy"].mean()
    plot_df = pd.concat([controlled_clean, waterbirds_clean], ignore_index=True)
    plot_df["dataset"] = pd.Categorical(plot_df["dataset"], categories=DATASET_ORDER, ordered=True)
    plot_df["model"] = pd.Categorical(plot_df["model"], categories=MODEL_ORDER, ordered=True)
    plot_df = plot_df.sort_values(["dataset", "model"])
    plot_df["label"] = [f"{DATASET_LABELS[row.dataset]}\n{short_model(row.model)}" for row in plot_df.itertuples(index=False)]

    fig, ax = plt.subplots(figsize=(7.16, 2.65), constrained_layout=True)
    x = np.arange(len(plot_df))
    bars = ax.bar(
        x,
        plot_df["clean_accuracy"],
        width=0.58,
        color=[COLORS[row.model] for row in plot_df.itertuples(index=False)],
        alpha=0.78,
        edgecolor=COLORS["paper"],
        linewidth=0.35,
    )
    clean_labels = ["0.787", "0.847", "0.690", "0.763", "0.960", "0.967"]
    draw_bar_labels(ax, bars, pad=0.012, labels=clean_labels)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Reference accuracy")
    ax.set_title("Reference Accuracy Across Benchmarks", pad=5, fontsize=8.4, fontweight="regular", color=COLORS["ink"])
    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COLORS[model], markeredgecolor=COLORS["paper"], markeredgewidth=0.35, markersize=5.0, alpha=0.78, label=short_model(model))
        for model in MODEL_ORDER
    ]
    ax.legend(handles=handles, loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.9, borderaxespad=0.25)
    format_panel(ax, grid_axis="y")
    save(fig, output_dir, "clean_accuracy_overview")


def plot_controlled_drift_profiles(controlled_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot controlled corruption response curves with uncertainty bands."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.95), sharex=True, sharey=True, constrained_layout=False)
    fig.set_layout_engine(None)
    for ax, (dataset, model) in zip(axes.flat, [(d, m) for d in ["cifar10", "bloodmnist"] for m in MODEL_ORDER]):
        subset = controlled_df[(controlled_df["dataset"] == dataset) & (controlled_df["model"] == model)].copy()
        subset["severity"] = pd.Categorical(subset["severity"], categories=SEVERITY_ORDER, ordered=True)
        for drift_type, group in subset.sort_values("severity").groupby("drift_type", observed=False):
            x = np.arange(len(SEVERITY_ORDER))
            y = group["accuracy_drop"].to_numpy(dtype=float)
            yerr = group["accuracy_drop_std"].fillna(0).to_numpy(dtype=float)
            ax.plot(
                x,
                y,
                marker="o",
                color=COLORS[drift_type],
                label=DRIFT_LABELS[drift_type],
                linewidth=1.15,
                markersize=3.6,
            )
            ax.fill_between(x, np.maximum(0, y - yerr), y + yerr, color=COLORS[drift_type], alpha=0.10, linewidth=0)
        ax.set_title(f"{DATASET_LABELS[dataset]} / {short_model(model)}", pad=3)
        ax.set_xticks(np.arange(len(SEVERITY_ORDER)))
        ax.set_xticklabels([item.title() for item in SEVERITY_ORDER])
        ax.set_ylim(-0.03, 0.68)
        format_panel(ax)
    axes[0, 0].set_ylabel("Accuracy drop")
    axes[1, 0].set_ylabel("Accuracy drop")
    axes[1, 0].set_xlabel("Corruption severity")
    axes[1, 1].set_xlabel("Corruption severity")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles, labels, loc="upper left", ncol=1, handlelength=1.3, borderaxespad=0.2)
    save(fig, output_dir, "fig02_controlled_corruption_profiles")

    fig, axes = plt.subplots(2, 2, figsize=(4.15, 3.25), sharex=True, sharey=True, constrained_layout=False)
    fig.set_layout_engine(None)
    for ax, (dataset, model) in zip(axes.flat, [(d, m) for d in ["cifar10", "bloodmnist"] for m in MODEL_ORDER]):
        subset = controlled_df[(controlled_df["dataset"] == dataset) & (controlled_df["model"] == model)].copy()
        subset["severity"] = pd.Categorical(subset["severity"], categories=SEVERITY_ORDER, ordered=True)
        for drift_type, group in subset.sort_values("severity").groupby("drift_type", observed=False):
            x = np.arange(len(SEVERITY_ORDER))
            y = group["accuracy_drop"].to_numpy(dtype=float)
            yerr = group["accuracy_drop_std"].fillna(0).to_numpy(dtype=float)
            ax.plot(
                x,
                y,
                marker="o",
                color=COLORS[drift_type],
                label=DRIFT_LABELS[drift_type],
                linewidth=0.9,
                markersize=2.7,
                alpha=0.84,
            )
            ax.fill_between(x, np.maximum(0, y - yerr), y + yerr, color=COLORS[drift_type], alpha=0.08, linewidth=0)
        ax.set_title(f"{DATASET_LABELS[dataset]} / {short_model(model)}", pad=2.0, fontsize=5.5, fontweight="regular", color=COLORS["ink"])
        ax.set_xticks(np.arange(len(SEVERITY_ORDER)))
        ax.set_xticklabels([item.title() for item in SEVERITY_ORDER])
        ax.set_ylim(-0.03, 0.68)
        format_panel(ax, grid_axis="both")
        ax.tick_params(labelsize=4.8, pad=1.5)
    axes[0, 0].set_ylabel("Accuracy drop")
    axes[1, 0].set_ylabel("Accuracy drop")
    axes[1, 0].set_xlabel("Corruption severity")
    axes[1, 1].set_xlabel("Corruption severity")
    for ax in axes.flat:
        ax.xaxis.label.set_size(5.0)
        ax.yaxis.label.set_size(5.0)
    fig.subplots_adjust(left=0.12, right=0.995, bottom=0.12, top=0.745, hspace=0.46, wspace=0.12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.90), handlelength=1.0, columnspacing=0.6, fontsize=4.4)
    fig.suptitle("Controlled Drift Profiles", y=0.985, fontsize=5.9, fontweight="regular", color=COLORS["ink"])
    save(fig, output_dir, "controlled_drift_profiles")


def plot_backbone_sensitivity_comparison(controlled_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare corruption-severity sensitivity by backbone using saved controlled results."""
    drift_order = ["brightness_shift", "gaussian_noise", "motion_blur"]
    plot_df = (
        controlled_df.groupby(["dataset", "model", "drift_type", "severity"], as_index=False)["accuracy_drop"]
        .mean()
    )
    plot_df["dataset"] = pd.Categorical(plot_df["dataset"], categories=["cifar10", "bloodmnist"], ordered=True)
    plot_df["model"] = pd.Categorical(plot_df["model"], categories=MODEL_ORDER, ordered=True)
    plot_df["drift_type"] = pd.Categorical(plot_df["drift_type"], categories=drift_order, ordered=True)
    plot_df["severity"] = pd.Categorical(plot_df["severity"], categories=SEVERITY_ORDER, ordered=True)
    plot_df = plot_df.sort_values(["dataset", "drift_type", "severity", "model"])
    category_index = pd.MultiIndex.from_product([drift_order, SEVERITY_ORDER], names=["drift_type", "severity"])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.15), sharey=True, constrained_layout=True)
    x = np.arange(len(category_index))
    width = 0.28
    y_max = min(0.72, float(plot_df["accuracy_drop"].max()) + 0.07)
    tick_labels = [
        f"{DRIFT_LABELS[drift_type]}\n{severity.title()}"
        for drift_type, severity in category_index
    ]
    for ax, dataset in zip(axes, ["cifar10", "bloodmnist"]):
        subset = plot_df[plot_df["dataset"] == dataset]
        for offset, model in [(-width / 2, "ResNet-50"), (width / 2, "EfficientNet-B0")]:
            model_df = (
                subset[subset["model"] == model]
                .set_index(["drift_type", "severity"])
                .reindex(category_index)
            )
            ax.bar(
                x + offset,
                model_df["accuracy_drop"],
                width=width,
                color=COLORS[model],
                alpha=0.78,
                edgecolor=COLORS["paper"],
                linewidth=0.35,
                label=short_model(model),
            )
        ax.set_title(DATASET_LABELS[dataset], pad=4, fontsize=7.6, fontweight="regular", color=COLORS["ink"])
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, rotation=35, ha="right", fontsize=5.6)
        ax.set_ylim(0, y_max)
        ax.set_ylabel("Accuracy drop")
        format_panel(ax, grid_axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), handlelength=1.0, columnspacing=1.0, fontsize=6.1)
    fig.suptitle("Backbone Sensitivity Under the Same Controlled Drift", y=1.1, fontsize=8.4, fontweight="regular", color=COLORS["ink"])
    save(fig, output_dir, "backbone_sensitivity_comparison")


def plot_controlled_metric_accuracy_heatmap(controlled_df: pd.DataFrame, output_dir: Path) -> None:
    """Render stacked controlled-benchmark heatmaps for accuracy drop, KS, and MMD."""
    row_order = [
        ("cifar10", "ResNet-50"),
        ("cifar10", "EfficientNet-B0"),
        ("bloodmnist", "ResNet-50"),
        ("bloodmnist", "EfficientNet-B0"),
    ]
    column_order = [(drift_type, severity) for drift_type in ["gaussian_noise", "motion_blur", "brightness_shift"] for severity in SEVERITY_ORDER]
    row_labels = [f"{DATASET_LABELS[dataset]} | {model}" for dataset, model in row_order]
    compact_drift_labels = {
        "gaussian_noise": "Noise",
        "motion_blur": "Blur",
        "brightness_shift": "Bright.",
    }
    column_labels = [f"{compact_drift_labels[drift]}\n{severity.title()}" for drift, severity in column_order]
    metrics = [
        ("Accuracy Drop", "accuracy_drop", LinearSegmentedColormap.from_list("muted_drop", ["#f7efe7", "#d79a7d", "#8f4f54"])),
        ("K-S Mean", "ks_mean", LinearSegmentedColormap.from_list("muted_ks", ["#edf3f5", "#8db5c7", "#3e6f93"])),
        ("MMD", "mmd", LinearSegmentedColormap.from_list("muted_mmd", ["#f1f5eb", "#9fbd91", "#4f8164"])),
    ]

    indexed = controlled_df.set_index(["dataset", "model", "drift_type", "severity"])
    matrices = []
    for _, metric, _ in metrics:
        matrix = np.asarray(
            [
                [
                    float(indexed.loc[(dataset, model, drift, severity), metric])
                    for drift, severity in column_order
                ]
                for dataset, model in row_order
            ]
        )
        matrices.append(matrix)

    fig = plt.figure(figsize=(7.16, 6.2), constrained_layout=False)
    grid = fig.add_gridspec(
        nrows=3,
        ncols=2,
        width_ratios=[34, 0.55],
        height_ratios=[1, 1, 1],
        left=0.18,
        right=0.965,
        bottom=0.075,
        top=0.90,
        hspace=0.72,
        wspace=0.08,
    )

    for idx, ((title, _, cmap), matrix) in enumerate(zip(metrics, matrices)):
        ax = fig.add_subplot(grid[idx, 0])
        cax = fig.add_subplot(grid[idx, 1])
        image = ax.imshow(matrix, cmap=cmap, aspect="auto")
        vmin = float(np.nanmin(matrix))
        vmax = float(np.nanmax(matrix))
        threshold = vmin + 0.62 * (vmax - vmin)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if value >= threshold else COLORS["ink"],
                )

        ax.set_title(title, pad=5, fontsize=7.8, fontweight="regular", color=COLORS["ink"])
        ax.set_xticks(np.arange(len(column_labels)))
        ax.set_xticklabels(column_labels, fontsize=5.6)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=6.2)
        ax.tick_params(axis="x", length=2.0, width=0.45, pad=2, colors=COLORS["ink"])
        ax.tick_params(axis="y", length=2.0, width=0.45, pad=3, colors=COLORS["ink"])
        for spine in ax.spines.values():
            spine.set_visible(False)

        cbar = fig.colorbar(image, cax=cax)
        cbar.ax.tick_params(labelsize=5.5, colors=COLORS["ink"], length=2, width=0.45, pad=1.5)
        cbar.outline.set_linewidth(0.35)
        cbar.outline.set_edgecolor("#c9ced3")

    fig.suptitle(
        "Controlled Benchmarks: Drift Metrics and Accuracy Drop",
        y=0.97,
        fontsize=8.6,
        fontweight="regular",
        color=COLORS["ink"],
    )
    save(fig, output_dir, "controlled_metric_accuracy_heatmap")


def plot_correlation_overview(corr_df: pd.DataFrame, output_dir: Path) -> None:
    """Summarize KS/MMD alignment with accuracy drop."""
    corr_df = corr_df.copy()
    corr_df["dataset"] = pd.Categorical(corr_df["dataset"], categories=DATASET_ORDER, ordered=True)
    corr_df["model"] = pd.Categorical(corr_df["model"], categories=MODEL_ORDER, ordered=True)
    corr_df = corr_df.sort_values(["dataset", "model"])
    corr_df["label"] = [
        f"{DATASET_LABELS[row.dataset]}\n{'RN50' if row.model == 'ResNet-50' else 'EffB0'}"
        for row in corr_df.itertuples(index=False)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(4.45, 2.28), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.25, top=0.64, wspace=0.12)
    fig.suptitle(
        "Drift Metrics and Accuracy Drop",
        y=0.975,
        fontsize=5.5,
        fontweight="regular",
        color=COLORS["ink"],
    )
    x = np.arange(len(corr_df)) * 1.08
    bar_colors = [COLORS[str(dataset)] for dataset in corr_df["dataset"]]
    ks_labels = ["0.909", "0.970", "0.866", "0.929", "0.335", "0.345"]
    mmd_labels = ["0.829", "0.900", "0.874", "0.922", "0.331", "0.329"]
    panels = [
        (axes[0], "pearson_accuracy_vs_ks", "KS vs Accuracy Drop", ks_labels),
        (axes[1], "pearson_accuracy_vs_mmd", "MMD vs Accuracy Drop", mmd_labels),
    ]
    for ax, metric, title, labels in panels:
        bars = ax.bar(
            x,
            corr_df[metric],
            width=0.52,
            color=bar_colors,
            edgecolor=COLORS["paper"],
            linewidth=0.28,
        )
        draw_bar_labels(ax, bars, pad=0.010, labels=labels, fontsize=4.1)
        ax.set_xticks(x)
        ax.set_xticklabels(corr_df["label"], rotation=28, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 1.12)
        ax.set_title(title, pad=7.0, fontsize=5.4, fontweight="regular")
        ax.tick_params(axis="x", labelsize=4.2, pad=2.3)
        ax.tick_params(axis="y", labelsize=4.8)
        format_publication_panel(ax)
    axes[0].set_ylabel("Pearson r with accuracy drop", fontsize=5.0, labelpad=2.4)

    handles = [
        Line2D([0], [0], marker="s", linestyle="none", color="none", markerfacecolor=COLORS[dataset], markeredgewidth=0, markersize=4.8, label=DATASET_LABELS[dataset])
        for dataset in DATASET_ORDER
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.855),
        handletextpad=0.32,
        columnspacing=0.65,
        fontsize=4.3,
    )
    save_stems(fig, output_dir, ["fig03_drift_metric_correlations", "correlation_overview"])


def plot_drift_metric_threshold_curves(controlled_df: pd.DataFrame, output_dir: Path) -> None:
    """Show drift metrics as ratios to their clean calibration thresholds."""
    fig, axes = plt.subplots(2, 2, figsize=(4.35, 4.75), sharey=True)
    fig.subplots_adjust(left=0.125, right=0.992, bottom=0.25, top=0.82, wspace=0.20, hspace=0.86)
    fig.suptitle(
        "Drift Metrics Relative to Clean Calibration Thresholds",
        y=0.99,
        fontsize=5.8,
        fontweight="regular",
        color=COLORS["ink"],
    )

    for ax, (dataset, model) in zip(axes.flat, [(d, m) for d in ["cifar10", "bloodmnist"] for m in MODEL_ORDER]):
        subset = controlled_df[(controlled_df["dataset"] == dataset) & (controlled_df["model"] == model)].copy()
        subset["drift_type"] = pd.Categorical(subset["drift_type"], categories=["brightness_shift", "gaussian_noise", "motion_blur"], ordered=True)
        subset["severity"] = pd.Categorical(subset["severity"], categories=SEVERITY_ORDER, ordered=True)
        subset = subset.sort_values(["drift_type", "severity"])
        x = np.arange(len(subset))
        ks_ratio = subset["ks_mean"].to_numpy(dtype=float) / subset["ks_threshold"].to_numpy(dtype=float)
        mmd_ratio = subset["mmd"].to_numpy(dtype=float) / subset["mmd_threshold"].to_numpy(dtype=float)

        for xpos, top in zip(x, np.maximum(ks_ratio, mmd_ratio)):
            ax.vlines(xpos, 0, top, color="#d9dee2", linewidth=0.5, zorder=0)
        ax.scatter(x - 0.08, ks_ratio, s=11, color=COLORS["ks_ratio"], alpha=0.84, edgecolor=COLORS["paper"], linewidth=0.2, label="K-S / threshold", zorder=3)
        ax.scatter(x + 0.08, mmd_ratio, s=13, marker="s", color=COLORS["mmd_ratio"], alpha=0.84, edgecolor=COLORS["paper"], linewidth=0.2, label="MMD / threshold", zorder=3)
        ax.axhline(1.0, color=COLORS["threshold"], linestyle=(0, (4, 2.2)), linewidth=0.9, alpha=0.9, label="clean threshold", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(["Low", "Med", "High"] * 3, rotation=90, ha="center", fontsize=4.2)
        for boundary in [2.5, 5.5]:
            ax.axvline(boundary, color="#d9dee2", linewidth=0.55, zorder=0)
        for center, label in zip([1, 4, 7], ["Brightness\nshift", "Gaussian\nnoise", "Motion\nblur"]):
            ax.text(center, -0.20, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=4.3, color=COLORS["ink"])
        ax.set_title(f"{DATASET_LABELS[dataset]} | {short_model(model)}", pad=3.6, fontsize=5.3, fontweight="regular")
        ax.set_ylabel("Metric / clean threshold", fontsize=4.9, labelpad=2.0)
        ax.set_ylim(0, max(4.45, float(np.nanmax(np.r_[ks_ratio, mmd_ratio])) + 0.22))
        ax.tick_params(axis="y", labelsize=4.7)
        ax.tick_params(axis="x", pad=6.0)
        format_publication_panel(ax)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color="none", markerfacecolor=COLORS["ks_ratio"], markeredgewidth=0, markersize=3.1, label="K-S / threshold"),
        Line2D([0], [0], marker="s", linestyle="none", color="none", markerfacecolor=COLORS["mmd_ratio"], markeredgewidth=0, markersize=3.1, label="MMD / threshold"),
        Line2D([0], [0], color=COLORS["threshold"], linestyle=(0, (4, 2.2)), linewidth=0.9, label="clean threshold"),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.45,
        fontsize=4.2,
    )
    save(fig, output_dir, "drift_metric_threshold_curves")


def plot_layerwise_drift_profile(controlled_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot average layer-wise drift profiles by model, metric, and corruption."""
    fig, axes = plt.subplots(2, 2, figsize=(4.15, 3.55))
    fig.subplots_adjust(left=0.12, right=0.992, bottom=0.145, top=0.895, wspace=0.22, hspace=0.40)
    fig.suptitle("Layerwise Feature Drift Profiles", y=0.965, fontsize=5.9, fontweight="regular", color=COLORS["ink"])
    model_layers = {
        "ResNet-50": [("layer1", "layer1"), ("layer2", "layer2"), ("layer3", "layer3"), ("layer4", "layer4")],
        "EfficientNet-B0": [("f.3", "features.3"), ("f.4", "features.4"), ("f.6", "features.6"), ("f.8", "features.8")],
    }
    drift_order = ["brightness_shift", "gaussian_noise", "motion_blur"]
    metric_rows = [("ks_mean", "KS", axes[0]), ("mmd", "MMD", axes[1])]

    for metric_suffix, metric_label, row_axes in metric_rows:
        for ax, model in zip(row_axes, MODEL_ORDER):
            layer_defs = model_layers[model]
            x = np.arange(len(layer_defs))
            subset = controlled_df[controlled_df["model"] == model]
            for drift in drift_order:
                columns = [f"{col_base}_{metric_suffix}" for _, col_base in layer_defs]
                values = subset[subset["drift_type"] == drift][columns].mean(axis=0).to_numpy(dtype=float)
                ax.plot(
                    x,
                    values,
                    marker="o",
                    linewidth=0.9,
                    markersize=2.7,
                    color=COLORS[drift],
                    alpha=0.88,
                    markeredgecolor=COLORS["paper"],
                    markeredgewidth=0.25,
                    label=DRIFT_LABELS[drift],
                )
            ax.set_xticks(x)
            ax.set_xticklabels([label for label, _ in layer_defs], fontsize=4.7)
            ax.set_ylabel(metric_label, fontsize=4.9, labelpad=2.0)
            ax.set_title(f"{short_model(model)} | {metric_label}", pad=2.0, fontsize=5.3, fontweight="regular")
            ax.tick_params(axis="y", labelsize=4.7)
            format_publication_panel(ax, grid_axis="both")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        handlelength=1.25,
        columnspacing=0.55,
        fontsize=4.2,
    )
    save(fig, output_dir, "layerwise_drift_profile")


def plot_drift_vs_accuracy(controlled_df: pd.DataFrame, waterbirds_df: pd.DataFrame, metric: str, output_dir: Path) -> None:
    """Create benchmark-by-model scatter plots for drift versus accuracy drop."""
    metric_label = {"ks_mean": "KS Mean", "mmd": "MMD"}.get(metric, metric.upper())
    point_palette = {**COLORS, "matched": "#54758c", "mismatched": "#8f6a70"}
    fig, axes = plt.subplots(3, 2, figsize=(4.15, 5.55), constrained_layout=False)
    fig.subplots_adjust(left=0.13, right=0.992, bottom=0.085, top=0.82, wspace=0.18, hspace=0.40)
    fig.suptitle(f"{metric_label} vs Accuracy Drop Across Benchmarks", y=0.985, fontsize=5.9, fontweight="regular", color=COLORS["ink"])

    datasets = [
        ("cifar10", controlled_df[controlled_df["dataset"] == "cifar10"]),
        ("bloodmnist", controlled_df[controlled_df["dataset"] == "bloodmnist"]),
        ("waterbirds", subgroup_rows(waterbirds_df)),
    ]

    for row_idx, (dataset_name, dataset_df) in enumerate(datasets):
        for col_idx, model_name in enumerate(MODEL_ORDER):
            ax = axes[row_idx, col_idx]
            subset = dataset_df[dataset_df["model"] == model_name].copy()
            if dataset_name == "waterbirds":
                point_colors = [point_palette[str(value)] for value in subset["alignment"]]
                marker = "D"
                point_size = 12
            else:
                point_colors = [point_palette[str(value)] for value in subset["drift_type"]]
                marker = "o"
                point_size = 11

            x = subset[metric].to_numpy(dtype=float)
            y = subset["accuracy_drop"].to_numpy(dtype=float)
            ax.scatter(
                x,
                y,
                s=point_size,
                c=point_colors,
                edgecolor=COLORS["paper"],
                linewidth=0.28,
                alpha=0.82,
                marker=marker,
                zorder=3,
            )
            add_trendline(ax, x, y, COLORS[dataset_name])
            ax.set_title(f"{DATASET_LABELS[dataset_name]} | {short_model(model_name)}", pad=2.0, fontsize=5.2, fontweight="regular", color=COLORS["ink"])
            ax.set_xlabel(metric_label, fontsize=4.9, labelpad=1.8)
            ax.set_ylabel("Accuracy drop", fontsize=4.9, labelpad=2.0)
            ax.tick_params(labelsize=4.5, pad=1.8)
            format_publication_panel(ax, grid_axis="both")

    legend_items = [
        ("Gaussian noise", COLORS["gaussian_noise"], "o"),
        ("Motion blur", COLORS["motion_blur"], "o"),
        ("Brightness shift", COLORS["brightness_shift"], "o"),
        ("Matched", point_palette["matched"], "D"),
        ("Mismatched", point_palette["mismatched"], "D"),
    ]
    handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor=color, markeredgecolor=COLORS["paper"], markeredgewidth=0.25, markersize=2.8, alpha=0.84, label=label)
        for label, color, marker in legend_items
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.945),
        handlelength=0.85,
        handletextpad=0.32,
        columnspacing=0.55,
        labelspacing=0.35,
        fontsize=4.1,
    )
    save(fig, output_dir, f"drift_vs_accuracy_{'ks' if metric == 'ks_mean' else metric}")


def plot_drift_scatter(controlled_df: pd.DataFrame, waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Compare feature-space drift against degradation across benchmark types."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), constrained_layout=True)
    fig.suptitle("Waterbirds Drift Metrics vs Subgroup Accuracy", y=1.25, fontsize=8.4, fontweight="regular", color=COLORS["ink"])
    datasets = [
        ("cifar10", controlled_df[controlled_df["dataset"] == "cifar10"], "drift_type"),
        ("bloodmnist", controlled_df[controlled_df["dataset"] == "bloodmnist"], "drift_type"),
        ("waterbirds", subgroup_rows(waterbirds_df), "alignment"),
    ]
    for ax, metric in zip(axes, ["ks_mean", "mmd"]):
        for dataset, frame, color_col in datasets:
            x = frame[metric].to_numpy(dtype=float)
            y = frame["accuracy_drop"].to_numpy(dtype=float)
            ax.scatter(
                x,
                y,
                s=18 if dataset != "waterbirds" else 22,
                color=COLORS[dataset],
                alpha=0.68 if dataset != "waterbirds" else 0.55,
                edgecolor=COLORS["paper"],
                linewidth=0.25,
                label=DATASET_LABELS[dataset],
                marker="o" if color_col == "drift_type" else "D",
            )
            if dataset == "waterbirds":
                highlight = frame[frame["target_group"].str.contains("waterbird_land", regex=False)]
                ax.scatter(
                    highlight[metric].to_numpy(dtype=float),
                    highlight["accuracy_drop"].to_numpy(dtype=float),
                    s=34,
                    color=COLORS[dataset],
                    alpha=0.84,
                    edgecolor="#2b3036",
                    linewidth=0.28,
                    marker="*",
                    label="_nolegend_",
                    zorder=5,
                )
            if len(x) > 3 and not np.allclose(x, x[0]):
                slope, intercept = np.polyfit(x, y, 1)
                x_line = np.linspace(float(np.min(x)), float(np.max(x)), 60)
                ax.plot(x_line, slope * x_line + intercept, color=COLORS[dataset], alpha=0.32, linewidth=0.8)
        ax.set_xlabel(metric.replace("_", " ").upper())
        ax.set_ylabel("Accuracy drop")
        ax.set_title("KS vs Accuracy Drop" if metric == "ks_mean" else "MMD vs Accuracy Drop", pad=3)
        format_panel(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    star_handle = Line2D(
        [0],
        [0],
        marker="*",
        color="none",
        markerfacecolor=COLORS["waterbirds"],
        markeredgecolor="#2b3036",
        markeredgewidth=0.28,
        markersize=5.4,
        label="Worst subgroup failure",
    )
    fig.legend(handles[:3] + [star_handle], labels[:3] + ["Worst subgroup failure"], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.0, columnspacing=1.05, fontsize=6.1)
    save(fig, output_dir, "fig04_drift_vs_drop_scatter")


def plot_waterbirds_heatmap(waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Render a compact subgroup heatmap readable at two-column width."""
    groups = [
        "val_landbird_land",
        "val_landbird_water",
        "val_waterbird_land",
        "val_waterbird_water",
        "test_landbird_land",
        "test_landbird_water",
        "test_waterbird_land",
        "test_waterbird_water",
    ]
    rows = []
    row_labels = []
    subgroups = subgroup_rows(waterbirds_df)
    for model in MODEL_ORDER:
        model_df = subgroups[subgroups["model"] == model].set_index("target_group")
        rows.append([float(model_df.loc[group, "drift_accuracy"]) for group in groups])
        row_labels.append(short_model(model))
    matrix = np.asarray(rows)
    cmap = LinearSegmentedColormap.from_list("accuracy_map", ["#a9796d", "#efe4c6", "#6f9688"])

    fig, ax = plt.subplots(figsize=(7.16, 1.9), constrained_layout=True)
    image = ax.imshow(matrix, cmap=cmap, vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([GROUP_LABELS[group] for group in groups])
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title("Waterbirds subgroup accuracy by label-background environment", pad=4)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.55 else COLORS["ink"],
                fontsize=6.3,
                fontweight="regular",
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.028, pad=0.015)
    cbar.set_label("Accuracy")
    save(fig, output_dir, "fig05_waterbirds_subgroup_heatmap")


def plot_waterbirds_matched_gap(waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Show matched/mismatched split accuracies and subgroup accuracy spread."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), constrained_layout=True)
    split_rows = waterbirds_df[
        waterbirds_df["target_group"].isin(["val_matched", "val_mismatched", "test_matched", "test_mismatched"])
    ].copy()
    split_rows["split_alignment"] = split_rows["target_split"].str.title() + "\n" + split_rows["alignment"].str.title()
    order = ["Val\nMatched", "Val\nMismatched", "Test\nMatched", "Test\nMismatched"]
    x = np.arange(len(order))
    width = 0.34
    for offset, model in [(-width / 2, "ResNet-50"), (width / 2, "EfficientNet-B0")]:
        model_df = split_rows[split_rows["model"] == model].copy()
        values = []
        colors = []
        for item in order:
            split_name, alignment = item.lower().split("\n")
            row = model_df[(model_df["target_split"] == split_name) & (model_df["alignment"] == alignment)].iloc[0]
            values.append(float(row["drift_accuracy"]))
            colors.append(COLORS[alignment])
        axes[0].bar(x + offset, values, width, color=colors, edgecolor=COLORS["paper"], linewidth=0.35, label=short_model(model))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Matched and mismatched groups", pad=3)
    axes[0].legend(loc="lower left", handlelength=1.0)
    format_panel(axes[0])

    subgroups = subgroup_rows(waterbirds_df)
    box_data = [subgroups[subgroups["model"] == model]["drift_accuracy"].to_numpy(dtype=float) for model in MODEL_ORDER]
    box = axes[1].boxplot(
        box_data,
        patch_artist=True,
        widths=0.46,
        medianprops={"color": COLORS["ink"], "linewidth": 1.2},
        boxprops={"linewidth": 0.8},
        whiskerprops={"linewidth": 0.8},
        capprops={"linewidth": 0.8},
    )
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels([short_model(model) for model in MODEL_ORDER])
    for patch, model in zip(box["boxes"], MODEL_ORDER):
        patch.set_facecolor(COLORS[model])
        patch.set_alpha(0.22)
    for idx, model in enumerate(MODEL_ORDER, start=1):
        values = subgroups[subgroups["model"] == model]["drift_accuracy"].to_numpy(dtype=float)
        jitter = np.linspace(-0.08, 0.08, len(values))
        axes[1].scatter(np.full_like(values, idx, dtype=float) + jitter, values, s=14, color=COLORS[model], alpha=0.62, edgecolor=COLORS["paper"], linewidth=0.25)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Subgroup spread", pad=3)
    axes[1].set_ylabel("Accuracy")
    format_panel(axes[1])
    save(fig, output_dir, "fig06_waterbirds_matched_subgroup_gap")


def plot_monitoring_workflow(output_dir: Path) -> None:
    """Create a lightweight editorial workflow diagram."""
    fig, ax = plt.subplots(figsize=(7.16, 1.52), constrained_layout=False)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    labels = [
        ("Reference", "clean validation\nfeatures"),
        ("Encoder", "frozen CNN\nbackbone"),
        ("Distance", "KS / MMD"),
        ("Validation", "accuracy or\nsubgroup audit"),
        ("Action", "monitoring\ndecision"),
    ]

    title_color = "#4a5662"
    header_color = "#46525e"
    secondary = "#7d8a98"
    note_color = "#96a1ad"
    border = "#e0e4e7"
    arrow_color = "#a4adb6"
    fills = ["#fdfdfb", "#fafbfa", "#fbfcfc", "#fafbfa", "#fdfdfb"]

    ax.text(
        0.076,
        0.895,
        "Label-Free Feature Drift Monitoring Workflow",
        ha="left",
        va="center",
        fontsize=4.85,
        fontweight="regular",
        color=title_color,
    )
    ax.plot([0.076, 0.315], [0.84, 0.84], color="#eff1f3", linewidth=0.32)

    x_positions = np.array([0.088, 0.278, 0.47, 0.662, 0.852])
    y = 0.515
    box_w = 0.13
    box_h = 0.205

    def add_card(x: float, idx: int) -> None:
        panel = FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.004,rounding_size=0.0045",
            linewidth=0.36 if idx in {1, 2, 3} else 0.28,
            edgecolor="#d3d9de" if idx in {1, 2, 3} else border,
            facecolor=fills[idx],
            zorder=1,
        )
        ax.add_patch(panel)
        ax.plot(
            [x - box_w / 2 + 0.016, x - box_w / 2 + 0.016],
            [y - box_h / 2 + 0.026, y + box_h / 2 - 0.026],
            color="#eef0f2",
            linewidth=0.38,
            zorder=2,
        )

    def add_motif(x: float, idx: int) -> None:
        if idx != 2:
            return
        left = x - box_w / 2 + 0.029
        xs = np.linspace(0, 0.067, 42)
        curve_a = np.exp(-((xs - 0.026) / 0.017) ** 2) * 0.014
        curve_b = np.exp(-((xs - 0.043) / 0.019) ** 2) * 0.012
        ax.plot(left + xs, y - 0.062 + curve_a, color="#8e9da6", linewidth=0.32, alpha=0.45, zorder=3)
        ax.plot(left + xs, y - 0.062 + curve_b, color="#c2cad0", linewidth=0.3, alpha=0.7, zorder=3)

    for idx, ((title, subtitle), x) in enumerate(zip(labels, x_positions)):
        add_card(x, idx)
        text_x = x - box_w / 2 + 0.031
        ax.text(
            text_x,
            y + 0.038,
            title,
            ha="left",
            va="center",
            fontsize=4.75,
            fontweight="medium",
            color=header_color,
            zorder=5,
        )
        ax.text(
            text_x,
            y - 0.031,
            subtitle,
            ha="left",
            va="center",
            fontsize=3.9,
            fontweight="regular",
            color=secondary,
            linespacing=1.18,
            zorder=5,
        )
        add_motif(x, idx)

    for left, right in zip(x_positions[:-1], x_positions[1:]):
        arrow = FancyArrowPatch(
            (left + box_w / 2 + 0.018, y),
            (right - box_w / 2 - 0.018, y),
            arrowstyle="Simple,head_length=2.7,head_width=2.2,tail_width=0.18",
            linewidth=0,
            color=arrow_color,
            alpha=0.82,
            shrinkA=0,
            shrinkB=0,
            zorder=3,
        )
        ax.add_patch(arrow)

    ax.plot([0.076, 0.61], [0.232, 0.232], color="#f0f2f3", linewidth=0.32)
    ax.text(
        0.076,
        0.155,
        "Target labels are reserved for retrospective validation; the deployed drift signal is label-free.",
        ha="left",
        va="center",
        fontsize=3.85,
        color=note_color,
        zorder=2,
    )

    save(fig, output_dir, "fig07_label_free_monitoring_workflow")


def plot_layer_metric_summary(controlled_df: pd.DataFrame, waterbirds_df: pd.DataFrame, output_dir: Path) -> None:
    """Improve layer-level metric presentation using all available saved values."""
    layer_columns = [
        ("layer1_ks_mean", "L1"),
        ("layer2_ks_mean", "L2"),
        ("layer3_ks_mean", "L3"),
        ("layer4_ks_mean", "L4"),
        ("features.3_ks_mean", "F3"),
        ("features.4_ks_mean", "F4"),
        ("features.6_ks_mean", "F6"),
        ("features.8_ks_mean", "F8"),
    ]
    frames = []
    for dataset, frame in [("cifar10", controlled_df[controlled_df["dataset"] == "cifar10"]), ("bloodmnist", controlled_df[controlled_df["dataset"] == "bloodmnist"]), ("waterbirds", subgroup_rows(waterbirds_df))]:
        for model in MODEL_ORDER:
            model_df = frame[frame["model"] == model]
            for col, label in layer_columns:
                if col in model_df.columns and model_df[col].notna().any():
                    frames.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "layer": label,
                            "ks_mean": float(model_df[col].mean()),
                        }
                    )
    plot_df = pd.DataFrame(frames)
    pivot = plot_df.pivot_table(index=["dataset", "model"], columns="layer", values="ks_mean", aggfunc="mean")
    pivot = pivot.reindex(pd.MultiIndex.from_product([DATASET_ORDER, MODEL_ORDER], names=["dataset", "model"]))
    pivot = pivot.dropna(how="all")

    fig, ax = plt.subplots(figsize=(7.16, 2.3), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("layer_map", ["#f5f1e8", "#9eb8bf", "#4d6f7a"])
    image = ax.imshow(pivot.to_numpy(dtype=float), cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"{DATASET_LABELS[d]} | {short_model(m)}" for d, m in pivot.index])
    ax.set_title("Layer-level KS summary from saved feature statistics", pad=4)
    for row_idx in range(pivot.shape[0]):
        for col_idx in range(pivot.shape[1]):
            value = pivot.iloc[row_idx, col_idx]
            if pd.notna(value):
                ax.text(col_idx, row_idx, f"{value:.2f}", ha="center", va="center", fontsize=5.8, color="white" if value > 0.38 else COLORS["ink"])
    cbar = fig.colorbar(image, ax=ax, fraction=0.026, pad=0.012)
    cbar.set_label("Mean KS")
    save(fig, output_dir, "fig08_layerwise_ks_summary")


def write_manifest(output_dir: Path) -> None:
    """Document the figure set for the paper author."""
    lines = [
        "# Publication Figure Manifest",
        "",
        "These figures are regenerated from the saved CSV outputs only. No experiment logic, datasets, or numerical results are modified.",
        "",
        "| File stem | Recommended paper use |",
        "| --- | --- |",
        "| `fig01_accuracy_context` | Results/discussion: clean accuracy versus worst shifted or subgroup accuracy. |",
        "| `clean_accuracy_overview` | Supplemental/final archive: clean reference accuracy by benchmark and backbone. |",
        "| `fig02_controlled_corruption_profiles` | Results: controlled corruption severity curves. |",
        "| `controlled_drift_profiles` | Supplemental/final archive: controlled corruption severity curves with fig04 styling. |",
        "| `controlled_metric_accuracy_heatmap` | Supplemental/final archive: controlled drift metrics and accuracy drop heatmaps. |",
        "| `fig03_drift_metric_correlations` | Results: KS/MMD correlation summary. |",
        "| `correlation_overview` | Supplemental/final archive: two-panel KS/MMD correlation overview with paper styling. |",
        "| `fig04_drift_vs_drop_scatter` | Analysis/validation: feature drift versus accuracy degradation. |",
        "| `drift_vs_accuracy_ks` | Supplemental/final archive: benchmark-by-model KS scatter panels. |",
        "| `drift_vs_accuracy_mmd` | Supplemental/final archive: benchmark-by-model MMD scatter panels. |",
        "| `fig05_waterbirds_subgroup_heatmap` | Waterbirds subgroup robustness analysis. |",
        "| `fig06_waterbirds_matched_subgroup_gap` | Matched/mismatched and worst-group discussion. |",
        "| `fig07_label_free_monitoring_workflow` | Methodology workflow diagram. |",
        "| `fig08_layerwise_ks_summary` | Diagnostic feature-layer summary, best placed in appendix or supplementary material. |",
        "| `drift_metric_threshold_curves` | Supplemental/final archive: KS/MMD drift metrics relative to clean thresholds. |",
        "| `layerwise_drift_profile` | Supplemental/final archive: layer-wise KS/MMD profiles by corruption family. |",
        "| `backbone_sensitivity_comparison` | Supplemental/final archive: average controlled-shift sensitivity by backbone. |",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n")


def build_figures(controlled_dirs: list[Path], waterbirds_dir: Path, output_dir: Path) -> None:
    apply_style()
    controlled_df, waterbirds_df, corr_df = load_results(controlled_dirs, waterbirds_dir)
    ensure_dir(output_dir)
    plot_accuracy_context(controlled_df, waterbirds_df, output_dir)
    plot_clean_accuracy_overview(controlled_df, waterbirds_df, output_dir)
    plot_controlled_drift_profiles(controlled_df, output_dir)
    plot_backbone_sensitivity_comparison(controlled_df, output_dir)
    plot_controlled_metric_accuracy_heatmap(controlled_df, output_dir)
    plot_correlation_overview(corr_df, output_dir)
    plot_drift_scatter(controlled_df, waterbirds_df, output_dir)
    plot_drift_vs_accuracy(controlled_df, waterbirds_df, "ks_mean", output_dir)
    plot_drift_vs_accuracy(controlled_df, waterbirds_df, "mmd", output_dir)
    plot_drift_metric_threshold_curves(controlled_df, output_dir)
    plot_waterbirds_heatmap(waterbirds_df, output_dir)
    plot_waterbirds_matched_gap(waterbirds_df, output_dir)
    plot_monitoring_workflow(output_dir)
    plot_layer_metric_summary(controlled_df, waterbirds_df, output_dir)
    plot_layerwise_drift_profile(controlled_df, output_dir)
    write_manifest(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-quality paper figures from saved outputs.")
    parser.add_argument("--controlled-results", nargs="+", type=Path, default=CONTROLLED_RESULTS_DIRS)
    parser.add_argument("--waterbirds-results", type=Path, default=WATERBIRDS_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_figures(
        controlled_dirs=[Path(path) for path in args.controlled_results],
        waterbirds_dir=Path(args.waterbirds_results),
        output_dir=Path(args.output_dir),
    )
    print(f"Wrote publication figures to {args.output_dir}")


if __name__ == "__main__":
    main()
