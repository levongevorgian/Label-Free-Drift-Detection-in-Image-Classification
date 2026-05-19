# Waterbirds Dataset Location

Place the raw Waterbirds dataset contents in this directory:

```text
dataset/raw_data/waterbirds/
```

The file `metadata.csv` must live directly inside this folder, and the image paths referenced by that file must resolve relative to this directory.

This dataset is required only for a full raw-data rerun of the Waterbirds experiment. If it is missing, `run_all.py` will skip the Waterbirds rerun and reuse the saved Waterbirds summaries and figures that are already in the repository.

The official WILDS dataset pages are:

- https://wilds.stanford.edu/datasets/
- https://wilds.stanford.edu/downloads/
