# Dataset Layout

This project uses a mix of included local caches and one external dataset that must be supplied separately.

## Expected Local Paths

- `dataset/raw_data/cifar-10/`
- `dataset/raw_data/bloodmnist/`
- `dataset/raw_data/waterbirds/`

## Data Sources and Access

- **CIFAR-10**: used for the controlled corruption experiments. The code supports the standard `torchvision` CIFAR-10 cache layout under `dataset/raw_data/`. If the cache is missing, the experiment code can download it when run with `--download` in a network-enabled environment.
- **BloodMNIST**: used for the biomedical controlled corruption experiments. The code expects the local MedMNIST cache under `dataset/raw_data/bloodmnist/`. If the cache is missing, the experiment code can download it when run with `--download` in a network-enabled environment.
- **Waterbirds**: raw images are not included in the submission archive. To reproduce the Waterbirds experiments, download the dataset separately and place it under `dataset/raw_data/waterbirds/` with `metadata.csv` at the root of that folder. The official WILDS dataset pages are available at `https://wilds.stanford.edu/datasets/` and `https://wilds.stanford.edu/downloads/`.

## Processed Outputs

- `dataset/processed_data/waterbirds_analysis/` contains the Waterbirds subgroup summaries and Markdown report generated from saved experiment outputs.

## Data Attribution

- **CIFAR-10**: canonical natural-image benchmark for controlled corruption experiments.
- **BloodMNIST**: MedMNIST biomedical benchmark used for controlled corruption experiments.
- **Waterbirds**: WILDS subgroup-shift benchmark used to evaluate spurious-correlation failures.
