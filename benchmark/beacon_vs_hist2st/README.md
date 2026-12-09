# Hist2ST backbone vs BEACON

The Hist2ST CNN + Transformer + GNN is retrained on the same slides and the same Tumor_EGFR / Mac_EREG labels. The ZINB term is off (`zinb: 0`) and the loss is log1p MSE. See `../MATCHED_BENCHMARK.md`.

Vendor modules: `../hist2st/`.

## Hyperparameters

| Item | Value |
|---|---|
| Patch | 112 × 112 (Hist2ST default; BEACON uses 128) |
| Learning rate | 1e-5 |
| Epochs | 350 |
| Dropout | 0.2 |
| Depths / heads / channel | 2 / 8 / 4, 16 heads, channel 32 |
| Bake / lamb | 0 / 0 |
| Precision | fp32 (`32-true`) |
| Gradient clip | 1.0 |
| Seed | 12000 |

These values were not tuned on ST4 or BC_A1. Use a full GPU.

## Run

```bash
cd benchmark/beacon_vs_hist2st
CFG=../configs/benchmark_hist2st.yaml
python 01_prepare_visium.py --config "$CFG"
python 02_train.py --config "$CFG"
python 03_predict.py --config "$CFG"
python 04_collect_beacon_spots.py --config "$CFG"
python 05_run_benchmark.py --config "$CFG"
```

## Shipped tables

`results/metrics_summary.csv` and `results/metrics_per_sample.csv`. The CSV method label is `Hist2ST`.
