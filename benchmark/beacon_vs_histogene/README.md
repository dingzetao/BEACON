# HisToGene backbone vs BEACON

The HisToGene ViT (flattened 112 px patch, coordinate embeddings) is retrained on the same slides and the same Tumor_EGFR / Mac_EREG labels. The endpoint is log1p MSE, not gene counts. See `../MATCHED_BENCHMARK.md`.

Vendor modules: `../histogene/` ([maxpmx/HisToGene](https://github.com/maxpmx/HisToGene)).

## Hyperparameters

| Item | Value |
|---|---|
| Patch | 112 × 112, flattened |
| Layers / dimension / dropout | 4 / 1024 / 0.1 |
| Learning rate | 1e-5 |
| Epochs | 350 |
| Position grid | 128 |
| Precision | bf16-mixed |
| Seed | 12000 |

These values were not tuned on ST4 or BC_A1.

## Run

```bash
cd benchmark/beacon_vs_histogene
CFG=../configs/benchmark_histogene.yaml
python 01_prepare_visium.py --config "$CFG"
python 02_train.py --config "$CFG"
python 03_predict.py --config "$CFG"
python 04_collect_beacon_spots.py --config "$CFG"
python 05_run_benchmark.py --config "$CFG"
```

Use a full GPU. Prepared tensors are written under `prepared/` during the run.

## Shipped tables

`results/metrics_summary.csv` and `results/metrics_per_sample.csv`. The CSV method label is `HisToGene`.
