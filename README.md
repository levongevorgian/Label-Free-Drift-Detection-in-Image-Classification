# Label-Free Drift Detection in Image Classification

This repository contains the code, saved outputs, LaTeX source, and generated figures for a capstone project on label-free feature-space drift detection in image classification.

The project evaluates whether feature-space drift statistics, especially KS and MMD over pretrained feature embeddings, can indicate downstream model degradation across:

- CIFAR-10 with controlled synthetic corruptions
- BloodMNIST with controlled synthetic corruptions
- Waterbirds with natural subgroup and spurious-correlation shift

## Repository Layout

```text
.
├── code/
│   ├── main_codes/
│   ├── utils/
│   └── visualizations/
│       ├── code/
│       └── figures/
├── dataset/
│   ├── processed_data/
│   │   └── waterbirds_analysis/
│   └── raw_data/
│       ├── bloodmnist/
│       ├── cifar-10/
│       └── waterbirds/
├── docs/
│   └── run_guide.md
├── paper/
│   ├── main.tex
│   ├── references.bib
│   └── main.pdf
├── poster/
│   ├── poster.pdf
│   └── README.md
├── README.md
├── requirements.txt
└── run_all.py
```

## Project Objective

The goal is to study whether label-free feature-space drift statistics can serve as a practical signal for deployment degradation in image classifiers.

## Software Requirements

- Python 3.10 or 3.11
- Tested in this workspace with Python 3.13
- Install packages with:

```bash
python3 -m pip install -r requirements.txt
```

The repository uses `numpy`, `pandas`, `Pillow`, `scipy`, `torch`, `torchvision`, `medmnist`, `matplotlib`, and `scikit-learn`.

Conda users can create the environment with:

```bash
conda env create -f environment.yml
```

Optional system dependency:

- `ghostscript` (`gs`) is only needed for the optional poster-thumbnail figure script. If it is missing, `run_all.py` will warn and continue.

## Data Sources and Access

- **CIFAR-10**: included through the local dataset workflow under `dataset/raw_data/cifar-10/`. If the cache is missing, the experiment script can download the dataset when run with `--download` in a network-enabled environment.
- **BloodMNIST**: included through the local MedMNIST cache workflow under `dataset/raw_data/bloodmnist/`. If the cache is missing, the experiment script can download it when run with `--download` in a network-enabled environment.
- **Waterbirds**: raw images are not included in the submission archive due to dataset size/licensing constraints. To reproduce Waterbirds experiments, download the Waterbirds dataset separately from the official WILDS dataset pages (`https://wilds.stanford.edu/datasets/` and `https://wilds.stanford.edu/downloads/`) and place it under `dataset/raw_data/waterbirds/`.

The file `dataset/raw_data/waterbirds/metadata.csv` must exist directly under that folder, and the image paths referenced by the metadata must resolve relative to that directory.

## One-Command Reproduction

The primary reproduction entry point is:

```bash
python3 run_all.py
```

This command:

- runs the core CIFAR-10 and BloodMNIST experiments
- reruns the Waterbirds experiment if `dataset/raw_data/waterbirds/metadata.csv` is present
- regenerates the analysis figures and Waterbirds subgroup tables from saved outputs
- writes the canonical figure set into `code/visualizations/figures/`

If the Waterbirds raw dataset is missing, `run_all.py` prints a warning and continues using the saved Waterbirds summaries already in the repository.

Two useful variants:

```bash
python3 run_all.py --dry-run
python3 run_all.py --skip-experiments
```

## Reproduction Modes

1. Quick reproduction from saved outputs

```bash
python3 run_all.py --skip-experiments
```

This regenerates the analysis tables and figures from the saved result snapshots already included in the repository. It does not require the Waterbirds raw images.

2. Controlled rerun for CIFAR-10 and BloodMNIST

```bash
python3 run_all.py
```

This reruns the controlled experiments and refreshes the canonical figure archive. Waterbirds is rerun only if `dataset/raw_data/waterbirds/metadata.csv` is present.

3. Full rerun including Waterbirds after external download

```bash
python3 run_all.py
```

After downloading the external Waterbirds dataset and placing it under `dataset/raw_data/waterbirds/`, the same one-command entry point will also rerun the Waterbirds experiment.

## Variable / Output File Descriptions

Core experiment outputs are written to:

- `outputs/results/controlled/results_cifar10/`
- `outputs/results/controlled/results_bloodmnist/`
- `outputs/results/waterbirds/results_waterbirds/`

Per-run files:

- `experiment_results_raw.csv`: row-level trial, severity, and split measurements
- `experiment_results_summary.csv`: aggregated clean accuracy, shifted accuracy, and accuracy-drop summaries
- `correlation_summary.csv`: drift-versus-accuracy correlation statistics
- `calibration_summary.csv`: clean-window threshold calibration values
- `summary.json`: compact metadata summary of the run configuration and key results

Waterbirds post-processing files are written to:

- `dataset/processed_data/waterbirds_analysis/`

Those files contain the subgroup summary tables and the Markdown analysis report used in the paper and reviewer notes.

## Figures

The canonical generated figure archive is stored in:

- `code/visualizations/figures/`

These figures are generated programmatically from the saved CSV/JSON outputs rather than being edited by hand.

## Reproducibility

The repository is designed around a one-command reproduction flow.

What can be reproduced from the included saved outputs:

- the paper figures
- the Waterbirds subgroup summary tables
- the correlation summaries and calibration summaries

What requires local raw data:

- a full rerun of the CIFAR-10 and BloodMNIST experiments if the local caches are missing
- a full raw-data rerun of Waterbirds

What `run_all.py` does:

- runs the core experiments when the required local data is available
- uses saved Waterbirds summaries when the Waterbirds raw dataset is absent
- regenerates the canonical figure archive under `code/visualizations/figures/`
- tolerates missing optional legacy illustrative-figure dependencies such as Ghostscript if that optional step is enabled

Flags that matter:

- `--skip-experiments` regenerates figures and analysis artifacts only
- `--include-illustrative` runs the optional legacy illustrative figure step
- `--dry-run` prints the planned pipeline without executing it

## Key Scripts

- `code/main_codes/experiment_runner.py`: experiment pipeline for CIFAR-10, BloodMNIST, Waterbirds, and smoke tests
- `code/main_codes/waterbirds_reference_runner.py`: alternative Waterbirds reference evaluation
- `code/main_codes/waterbirds_mitigation_runner.py`: Waterbirds bias-mitigation comparison
- `code/visualizations/code/analysis_visualizations.py`: analysis figure regeneration
- `code/visualizations/code/waterbirds_detailed_analysis.py`: Waterbirds subgroup report generation
- `code/visualizations/code/publication_figures.py`: legacy publication-style figure generator kept for archival use
- `code/visualizations/code/illustrative_figures.py`: optional legacy poster-thumbnail figure generator

## Quick Checks

Syntax check:

```bash
python3 -m py_compile \
  run_all.py \
  code/main_codes/experiment_runner.py \
  code/main_codes/waterbirds_reference_runner.py \
  code/main_codes/waterbirds_mitigation_runner.py \
  code/visualizations/code/analysis_visualizations.py \
  code/visualizations/code/waterbirds_detailed_analysis.py \
  code/visualizations/code/publication_figures.py \
  code/visualizations/code/illustrative_figures.py
```

LaTeX build:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```
