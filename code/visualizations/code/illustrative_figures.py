#!/usr/bin/env python3
"""Create polished illustrative dataset and corruption figures for the paper.

The script does not touch experiment logic or saved numerical results. It
extracts the existing example thumbnails embedded in the poster PDF and
recomposes them into compact publication-style figures.
"""

from __future__ import annotations

import subprocess
import sys
import shutil
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.utils.visualization_style import apply_publication_style, configure_plot_environment, ensure_dir  # noqa: E402

configure_plot_environment()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402


POSTER_PDF = PROJECT_ROOT / "poster/poster.pdf"
OUTPUT_DIR = PROJECT_ROOT / "deleted/illustrative_figures"

INK = "#202832"
MUTED = "#697386"
GRID = "#e6e9ed"
PANEL = "#fbfbf8"
SOFT_BLUE = "#6f8798"
SOFT_TEAL = "#7c9c8d"
SOFT_SAND = "#b5a06d"
SOFT_CORAL = "#a9796d"


def apply_style() -> None:
    apply_publication_style(plt)
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 450,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def render_poster() -> Image.Image | None:
    gs = shutil.which("gs")
    if gs is None:
        print("[illustrative_figures] warning: Ghostscript (`gs`) is not installed; skipping poster-derived figures.")
        return None
    if not POSTER_PDF.exists():
        print(
            f"[illustrative_figures] warning: missing {POSTER_PDF.relative_to(PROJECT_ROOT)}; "
            "skipping poster-derived figures."
        )
        return None

    with tempfile.TemporaryDirectory(prefix="capstone_poster_render_") as tmpdir:
        render_path = Path(tmpdir) / "poster_render.png"
        try:
            subprocess.run(
                [
                    gs,
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=png16m",
                    "-r300",
                    "-dFirstPage=1",
                    "-dLastPage=1",
                    f"-sOutputFile={render_path}",
                    str(POSTER_PDF),
                ],
                check=True,
            )
        except subprocess.CalledProcessError:
            print(
                "[illustrative_figures] warning: Ghostscript failed while rendering the poster PDF; "
                "skipping poster-derived figures."
            )
            return None

        Image.MAX_IMAGE_PIXELS = None
        return Image.open(render_path).convert("RGB")


def crop_from_dataset_panel(panel: Image.Image, box: tuple[int, int, int, int], pad: int = 18) -> Image.Image:
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(panel.width, x2 + pad)
    y2 = min(panel.height, y2 + pad)
    crop = panel.crop((x1, y1, x2, y2))
    side = max(crop.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas


def extract_examples() -> dict[str, Image.Image] | None:
    """Extract existing thumbnails from the poster's dataset panel."""
    poster = render_poster()
    if poster is None:
        return None
    scale = 300 / 160
    panel_box = tuple(int(v * scale) for v in (2700, 760, 5000, 1720))
    panel = poster.crop(panel_box)

    boxes = {
        "cifar_cat": (423, 625, 953, 1155),
        "cifar_ship": (1071, 625, 1599, 1153),
        "cifar_ship_alt": (423, 1225, 951, 1753),
        "blood_granulocyte": (1855, 642, 2361, 1123),
        "blood_basophil": (2534, 617, 3040, 1123),
        "blood_eosinophil": (1922, 1312, 2361, 1752),
        "water_landbird_land": (3287, 630, 3815, 1157),
        "water_landbird_water": (3935, 720, 4313, 1155),
        "water_waterbird_land": (3287, 1228, 3815, 1753),
        "water_waterbird_water": (3932, 1228, 4313, 1753),
    }
    return {name: crop_from_dataset_panel(panel, box) for name, box in boxes.items()}


def save_figure(fig: plt.Figure, stem: str) -> None:
    ensure_dir(OUTPUT_DIR)
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf")
    fig.savefig(OUTPUT_DIR / f"{stem}.png")
    plt.close(fig)


def save_figure_multiple(fig: plt.Figure, stems: tuple[str, ...]) -> None:
    ensure_dir(OUTPUT_DIR)
    for stem in stems:
        fig.savefig(OUTPUT_DIR / f"{stem}.pdf")
        fig.savefig(OUTPUT_DIR / f"{stem}.png")
    plt.close(fig)


def image_axes(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    ax = fig.add_axes([x, y, w, h])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def square_width(fig: plt.Figure, height: float) -> float:
    fig_w, fig_h = fig.get_size_inches()
    return height * fig_h / fig_w


def add_image(fig: plt.Figure, img: Image.Image, x: float, y: float, height: float) -> None:
    width = square_width(fig, height)
    ax = image_axes(fig, x, y, width, height)
    ax.imshow(img, interpolation="lanczos")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor="#ffffff", linewidth=0.8))


def draw_group_box(fig: plt.Figure, x: float, y: float, w: float, h: float, color: str, label: str, note: str) -> None:
    ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    ax.set_axis_off()
    ax.add_patch(
        Rectangle((x, y), w, h, transform=fig.transFigure, facecolor=PANEL, edgecolor=GRID, linewidth=0.65)
    )
    ax.plot([x, x + w], [y + h, y + h], transform=fig.transFigure, color=color, linewidth=1.2)
    fig.text(x + 0.012, y + h - 0.033, label, color=INK, fontsize=7.2, fontweight="regular", ha="left", va="top")
    fig.text(x + 0.012, y + 0.020, note, color=MUTED, fontsize=5.3, ha="left", va="bottom")


def polish_sample(img: Image.Image, size: int = 320, sharpen: bool = True) -> Image.Image:
    """Upscale low-resolution dataset thumbnails without adding a pixelated look."""
    img = img.convert("RGB")
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    if sharpen:
        img = img.filter(ImageFilter.UnsharpMask(radius=0.6, percent=185, threshold=1))
        img = ImageEnhance.Sharpness(img).enhance(1.25)
        img = ImageEnhance.Contrast(img).enhance(1.04)
        img = ImageEnhance.Color(img).enhance(1.03)
    return img


def load_cifar_examples() -> list[tuple[str, Image.Image]]:
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(PROJECT_ROOT / "dataset/raw_data"), train=False, download=False)
    picks = [
        ("cat", 0),
        ("ship", 1),
        ("airplane", 3),
        ("automobile", 6),
    ]
    return [(label, polish_sample(dataset[index][0], sharpen=True)) for label, index in picks]


def load_bloodmnist_examples() -> list[tuple[str, Image.Image]]:
    from medmnist import BloodMNIST

    dataset = BloodMNIST(split="test", root=str(PROJECT_ROOT / "dataset/raw_data/bloodmnist"), as_rgb=True, download=False)
    picks = [
        ("immature granulocyte", 0),
        ("basophil", 1),
        ("eosinophil", 2),
        ("neutrophil", 8),
    ]
    return [(label, polish_sample(dataset[index][0], sharpen=True)) for label, index in picks]


def load_waterbirds_examples(examples: dict[str, Image.Image]) -> list[tuple[str, Image.Image]]:
    picks = [
        ("landbird / land", "water_landbird_land"),
        ("landbird / water", "water_landbird_water"),
        ("waterbird / land", "water_waterbird_land"),
        ("waterbird / water", "water_waterbird_water"),
    ]
    return [(label, polish_sample(examples[key], sharpen=False)) for label, key in picks]


def dataset_panel(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    samples: list[tuple[str, Image.Image]],
) -> None:
    overlay = fig.add_axes([0, 0, 1, 1], frameon=False)
    overlay.set_axis_off()
    overlay.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            transform=fig.transFigure,
            facecolor="#fbfbf8",
            edgecolor="#dfe4e8",
            linewidth=0.55,
        )
    )
    overlay.add_patch(
        Rectangle(
            (x + 0.003, y + h - 0.060),
            w - 0.006,
            0.052,
            transform=fig.transFigure,
            facecolor="#f1f4f3",
            edgecolor="none",
        )
    )
    fig.text(x + w / 2, y + h - 0.034, title, color=INK, fontsize=5.9, fontweight="regular", ha="center", va="center")

    gap_x = 0.012
    gap_y = 0.030
    img_w = (w - gap_x - 0.072) / 2
    img_h = img_w * fig.get_size_inches()[0] / fig.get_size_inches()[1]
    total_w = 2 * img_w + gap_x
    start_x = x + (w - total_w) / 2
    bottom_y = y + 0.034
    top_y = bottom_y + img_h + gap_y

    positions = [
        (start_x, top_y),
        (start_x + img_w + gap_x, top_y),
        (start_x, bottom_y),
        (start_x + img_w + gap_x, bottom_y),
    ]
    for (label, img), (img_x, img_y) in zip(samples, positions):
        add_image(fig, img, img_x, img_y, img_h)
        fig.text(img_x + img_w / 2, img_y - 0.008, label, color=MUTED, fontsize=3.25, ha="center", va="top")


def plot_dataset_overview(examples: dict[str, Image.Image]) -> None:
    fig = plt.figure(figsize=(7.16, 2.62), facecolor="white")
    fig.text(
        0.5,
        0.930,
        "Benchmark Datasets for Controlled and Subgroup Shift Evaluation",
        color=INK,
        fontsize=7.1,
        fontweight="regular",
        ha="center",
        va="top",
    )

    cifar_samples = load_cifar_examples()
    blood_samples = load_bloodmnist_examples()
    water_samples = load_waterbirds_examples(examples)

    overlay = fig.add_axes([0, 0, 1, 1], frameon=False)
    overlay.set_axis_off()
    for xpos in (0.346, 0.654):
        overlay.plot([xpos, xpos], [0.070, 0.785], transform=fig.transFigure, color=GRID, linewidth=0.32, alpha=0.30)

    panel_y = 0.070
    panel_h = 0.715
    panel_w = 0.304
    left_positions = [0.022, 0.348, 0.674]
    dataset_panel(fig, left_positions[0], panel_y, panel_w, panel_h, "CIFAR-10", cifar_samples)
    dataset_panel(fig, left_positions[1], panel_y, panel_w, panel_h, "BloodMNIST", blood_samples)
    dataset_panel(fig, left_positions[2], panel_y, panel_w, panel_h, "Waterbirds", water_samples)

    save_figure_multiple(fig, ("fig09_dataset_overview", "poster_dataset_overview"))


def gaussian_noise(img: Image.Image, sigma: float, seed: int = 11) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img).astype(np.float32) / 255.0
    noisy = np.clip(arr + rng.normal(0.0, sigma, arr.shape), 0, 1)
    return Image.fromarray((noisy * 255).astype(np.uint8))


def motion_blur(img: Image.Image, radius: int) -> Image.Image:
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=max(0.1, radius / 3)))).astype(np.float32)
    shifted = np.zeros_like(arr)
    weights = []
    for offset in range(-radius, radius + 1):
        weight = radius + 1 - abs(offset)
        weights.append(weight)
        shifted += np.roll(arr, offset, axis=1) * weight
    shifted /= sum(weights)
    return Image.fromarray(np.clip(shifted, 0, 255).astype(np.uint8))


def brightness_shift(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def plot_corruption_examples(base: Image.Image) -> None:
    base = base.resize((360, 360), Image.Resampling.LANCZOS)
    rows = [
        ("Gaussian noise", [gaussian_noise(base, s) for s in (0.05, 0.11, 0.19)], SOFT_CORAL),
        ("Motion blur", [motion_blur(base, r) for r in (3, 7, 12)], SOFT_BLUE),
        ("Brightness shift", [brightness_shift(base, f) for f in (0.72, 1.02, 1.36)], SOFT_SAND),
    ]

    fig = plt.figure(figsize=(5.90, 2.55), facecolor="white")
    overlay = fig.add_axes([0, 0, 1, 1], frameon=False)
    overlay.set_axis_off()

    def add_plain_image(img: Image.Image, x: float, y: float, height: float) -> None:
        width = square_width(fig, height)
        ax = image_axes(fig, x, y, width, height)
        ax.imshow(img, interpolation="lanczos")

    fig.text(0.5, 0.930, "Controlled Corruption Examples", color=INK, fontsize=7.2, fontweight="regular", ha="center", va="top")

    clean_h = 0.550
    clean_w = square_width(fig, clean_h)
    clean_x = 0.030
    clean_y = 0.175
    add_plain_image(base, clean_x, clean_y, clean_h)
    fig.text(clean_x + clean_w / 2, 0.810, "Clean reference", color=INK, fontsize=5.8, ha="center", va="bottom")
    fig.text(clean_x + clean_w / 2, clean_y - 0.024, "unshifted input", color=MUTED, fontsize=4.2, ha="center", va="top")

    overlay.plot([0.272, 0.272], [0.125, 0.815], transform=fig.transFigure, color=GRID, linewidth=0.45, alpha=0.80)
    overlay.plot([0.292, 0.955], [0.775, 0.775], transform=fig.transFigure, color=GRID, linewidth=0.42, alpha=0.72)
    fig.text(0.617, 0.800, "Corruption severity", color=INK, fontsize=5.4, ha="center", va="bottom")

    img_h = 0.200
    img_w = square_width(fig, img_h)
    col_gap = 0.040
    row_gap = 0.025
    label_x = 0.300
    grid_x = 0.515
    grid_top = 0.525
    col_xs = [grid_x + i * (img_w + col_gap) for i in range(3)]
    row_ys = [grid_top - i * (img_h + row_gap) for i in range(3)]

    for x, heading in zip(col_xs, ["Low", "Medium", "High"]):
        fig.text(x + img_w / 2, 0.738, heading, color=MUTED, fontsize=4.8, ha="center", va="bottom")

    for x in [col_xs[1] - col_gap / 2, col_xs[2] - col_gap / 2]:
        overlay.plot([x, x], [0.110, 0.720], transform=fig.transFigure, color=GRID, linewidth=0.30, alpha=0.42)

    for row_idx, (label, _, color) in enumerate(rows):
        y = row_ys[row_idx]
        overlay.plot([0.292, 0.955], [y - 0.012, y - 0.012], transform=fig.transFigure, color=GRID, linewidth=0.32, alpha=0.52)
        overlay.plot([label_x - 0.012, label_x - 0.012], [y + 0.010, y + img_h - 0.010], transform=fig.transFigure, color=color, linewidth=0.85)
        fig.text(label_x, y + img_h / 2, label, color=INK, fontsize=5.1, ha="left", va="center")

    for row_idx, (_, variants, _) in enumerate(rows):
        for img, x in zip(variants, col_xs):
            add_plain_image(img, x, row_ys[row_idx], img_h)

    fig.text(0.623, 0.040, "same source image; controlled covariate perturbations increase from left to right", color=MUTED, fontsize=4.2, ha="center")
    save_figure(fig, "fig10_controlled_corruption_examples")


def main() -> None:
    apply_style()
    examples = extract_examples()
    if examples is None:
        return
    plot_dataset_overview(examples)
    plot_corruption_examples(examples["cifar_cat"])
    print(f"Wrote illustrative figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
