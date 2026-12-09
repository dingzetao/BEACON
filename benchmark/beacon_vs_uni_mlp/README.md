# UNI-MLP ablation

Same Visium split, same UNI feature CSVs, and same cell2location Tumor_EGFR / Mac_EREG labels as BEACON. The head is an MLP, so the comparison isolates the spatial graph.

| Item | BEACON | UNI-MLP |
|---|---|---|
| Features | UNI 1024-d | same CSVs |
| Split | 6 train / 2 independent test | same |
| Loss | MSE on log1p | same |
| Optimizer | Adam, lr 1e-4, weight decay 1e-5 | same |
| Epochs | 300 | 300 |
| Seed | 1 | 1 |
| Head | GAT then MLP | MLP only (1024 → 128 → 32 → 1) |

## Run

Edit `../configs/benchmark_uni_mlp.yaml`, then from this directory:

```bash
CFG=../configs/benchmark_uni_mlp.yaml
python 01_train_and_predict.py --config "$CFG"
python 02_collect_beacon_spots.py --config "$CFG"
python 03_run_benchmark.py --config "$CFG"
```

Feature CSVs are `{internal_name}_UNI_features.csv` under `data/features/Tumor_EGFR` and `data/features/Mac_EREG`. The config defaults `internal_name` to the paper alias.

## Shipped tables

`results/metrics_summary.csv` and `results/metrics_per_sample.csv`.

Primary comparison: independent test slides (`ST4`, `BC_A1`), methods `BEACON` and `UNI-MLP`.
