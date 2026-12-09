# Evaluation

Spot-level runners for LOOCV, LODO, and ShuffledCoord. All use `beacon.models.SpatialGATAbundanceHead`, log1p training, expm1 metrics, MSE, and Adam. Both niches use seed 1 and 300 epochs.

| Setting | Value |
|---|---|
| Seed | 1 |
| Epochs | 300 |
| k-NN | 6, no self-loops |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| Early stopping on a held-out test slide | no |

## Feature files

```
data/features/Tumor_EGFR/{sample}_UNI_features.csv
data/features/Mac_EREG/{sample}_UNI_features.csv
```

`{sample}` may be the paper alias (`ST1`–`ST4`, `BC_A1`–`BC_D1`) or the study-ID stem (`BCB1_0128`, `11.30T1`, `121T2`, `113BC`, `GEO_A1`–`GEO_D1`).

Columns: `feature_vector` (JSON list, 1024-d UNI), `x`, `y`, `label` (cell2location abundance on the original scale), optional `spot_id`.

## Designs

### Leave-one-slide-out (LOOCV)

Eight folds. Each fold trains on seven slides and scores the remaining held-out test slide.

```bash
python -m evaluation.loocv --niche both
```

### Leave-one-dataset-out (LODO)

In-house slides are ST1–ST4. Public slides are BC_A1–D1 (GEO cohort; paper aliases use the BC_ prefix).

- `ST_to_BC`: train ST1–ST4, test BC_A1–D1
- `BC_to_ST`: train BC_A1–D1, test ST1–ST4

```bash
python -m evaluation.lodo --niche both
```

### ShuffledCoord

Same fixed 6/2 split as the primary comparison (train ST1, ST2, ST3, BC_B1, BC_C1, BC_D1; held-out test ST4, BC_A1). Only the coordinates used to build each slide graph are permuted within the slide before k-NN. Features and labels stay aligned to the original spots. Scatter plots use the true coordinates.

```bash
python -m evaluation.shuffled_coord --niche both
```

Outputs go to `outputs/evaluation/`. Optional Slurm templates: `run_loocv.slurm`, `run_lodo.slurm`, `run_shuffled_coord.slurm`.

For whole-slide dense heatmaps, use `scripts/04_infer_visium_dense.py` with a trained head.
