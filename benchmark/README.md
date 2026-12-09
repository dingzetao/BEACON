# Matched Visium abundance benchmark

Spot-level comparison of BEACON with baselines retrained on the same eight Visium slides and the same cell2location labels (Tumor_EGFR and Mac_EREG).

The shared rules are in [`MATCHED_BENCHMARK.md`](MATCHED_BENCHMARK.md).

| Method | Folder | Config |
|---|---|---|
| HisToGene backbone, abundance head | [`beacon_vs_histogene/`](beacon_vs_histogene/) | [`configs/benchmark_histogene.yaml`](configs/benchmark_histogene.yaml) |
| Hist2ST backbone, abundance head | [`beacon_vs_hist2st/`](beacon_vs_hist2st/) | [`configs/benchmark_hist2st.yaml`](configs/benchmark_hist2st.yaml) |
| Frozen CTransPath + MLP | [`beacon_vs_path2space/`](beacon_vs_path2space/) | [`configs/benchmark_path2space.yaml`](configs/benchmark_path2space.yaml) |
| UNI features + MLP (no GAT) | [`beacon_vs_uni_mlp/`](beacon_vs_uni_mlp/) | [`configs/benchmark_uni_mlp.yaml`](configs/benchmark_uni_mlp.yaml) |

## Cohort

- **Train:** ST1, ST2, ST3, BC_B1, BC_C1, BC_D1
- **Independent test (primary table):** ST4, BC_A1

## Before running

1. Edit `benchmark/configs/*.yaml`. `project_root` is `.` (the repository root). Image, position, deconvolution, and feature paths are placeholders under `data/`.
2. Train the BEACON heads first (`scripts/03_train_gat.py`), or set `beacon_weights` in the YAML to your trained heads.
3. Run on a GPU node. Hist2ST and HisToGene need a full GPU; ST2 has on the order of 3800 spots.

Each method folder includes `results/metrics_summary.csv` and `results/metrics_per_sample.csv`. Method labels in those tables are `BEACON`, `Path2Space`, `HisToGene`, `Hist2ST`, and `UNI-MLP`.

## Figures

From this directory:

```bash
Rscript gat_performance.R
Rscript gat_performance_eachsample.R
```

`figures/method_comparison_source.csv` is the compact Pearson table behind the comparison figure.

## Vendored backbones

- `hist2st/` — Hist2ST modules used by the Hist2ST baseline
- `histogene/` — HisToGene modules used by the HisToGene baseline
