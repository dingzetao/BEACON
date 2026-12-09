# Evaluation

Spot-level checks that accompany the manuscript. Every runner uses `beacon.models.SpatialGATAbundanceHead`, log1p training, expm1 metrics, MSE, and Adam. Both niches use the same budget.

| Setting | Value |
|---|---|
| Seed | 1 |
| Epochs | 300 |
| k-NN | 6, no self-loops |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Early stopping on a test slide | no |

## Feature files

Place one CSV per slide under:

```
data/features/Tumor_EGFR/{sample}_UNI_features.csv
data/features/Mac_EREG/{sample}_UNI_features.csv
```

`{sample}` may be the paper alias (`ST1`, `ST2`, `ST3`, `ST4`, `BC_A1`, `BC_B1`, `BC_C1`, `BC_D1`) or the study-ID stem (`BCB1_0128`, `11.30T1`, `121T2`, `113BC`, `GEO_A1`, `GEO_B1`, `GEO_C1`, `GEO_D1`).

Columns: `feature_vector` (JSON list, 1024-d UNI), `x`, `y`, `label` (cell2location abundance on the original scale), optional `spot_id`.

## Designs

Leave-one-slide-out. Eight folds. Each fold trains on the other seven slides and scores the held-out slide.

```bash
python -m evaluation.loocv --niche both
```

Leave-one-dataset-out. In-house slides are ST1–ST4. Public slides are BC_A1–D1.

- `ST_to_BC`: train ST1–ST4, test BC_A1–D1
- `BC_to_ST`: train BC_A1–D1, test ST1–ST4

```bash
python -m evaluation.lodo --niche both
```

Coordinate shuffle on the fixed 6/2 split (train ST1, ST2, ST3, BC_B1, BC_C1, BC_D1; independent test ST4, BC_A1).

The only change from the main model is a within-slide permutation of (x, y) before k-NN. Features and labels stay aligned to the original spots. Plots use the true coordinates. The permutation key is seed 1 plus the study-ID stem, so the edge set matches the manuscript when the CSV row order is unchanged.

```bash
python -m evaluation.shuffled_coord --niche both
# or
python evaluation/train_tumor_shuffled_coord.py
python evaluation/train_mac_shuffled_coord.py
```

Outputs go to `outputs/evaluation/` (not tracked). Optional Slurm templates are `run_loocv.slurm`, `run_lodo.slurm`, and `run_shuffled_coord.slurm`. Edit the partition line for your cluster.

Whole-slide dense heatmaps are not part of these runners. Use `scripts/04_infer_visium_dense.py` with a saved head.
