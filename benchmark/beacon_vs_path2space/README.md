# CTransPath + MLP vs BEACON

Frozen CTransPath embeddings and an MLP, retrained on the same bladder Visium split and the same Tumor_EGFR / Mac_EREG labels as BEACON. See `../MATCHED_BENCHMARK.md`.

## Setup

1. Download `ctranspath.pth` from <https://doi.org/10.5281/zenodo.20174301> and place it at `weights/ctranspath.pth` (or edit the YAML).
2. Install `timm` in addition to the BEACON stack.
3. Config: `../configs/benchmark_path2space.yaml`.

The MLP uses Adam (lr 1e-4, weight decay 1e-5), dropout 0.2, and a maximum of 100 epochs. Early stopping watches a holdout drawn from the training slides only, then the MLP is retrained on all training spots for the selected epoch. ST4 and BC_A1 are never used to tune the head.

## Run

From this directory, on a GPU node:

```bash
CFG=../configs/benchmark_path2space.yaml
python 01_extract_ctranspath_features.py --config "$CFG"
python 02_train_and_predict.py --config "$CFG"
python 03_collect_beacon_spots.py --config "$CFG"
python 04_run_benchmark.py --config "$CFG"
```

## Shipped tables

`results/metrics_summary.csv` and `results/metrics_per_sample.csv`. The CSV method label is `Path2Space`.

Spot crops are 128 px, resized to 224 for CTransPath. The loss is MSE on log1p abundance; metrics use expm1.
