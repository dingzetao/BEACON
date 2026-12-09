# Methods consistency checklist (v1.0.0)

This note maps manuscript Methods blocks 5.2 and 3.2.5.1–3 onto files in this release. It is a file-and-parameter checklist for the code release.

## 3.2.5.1 Histology patches and frozen UNI features

| Manuscript item | Where it is set |
|---|---|
| Patch size 128 | `configs/example_Tumor_EGFR.yaml` (`patch_size`), `beacon/features.py`, `gui/src/core/constants.py` |
| Resize to 224 | `beacon/features.py`, `beacon/infer.py` (`F.interpolate` to 224) |
| ImageNet normalization | mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` in `beacon/features.py` and `beacon/infer.py` |
| Frozen UNI_v1, 1024-d | `encoder_factory("uni_v1")` with gradients off; `input_dim: 1024` in the example configs |
| Mac_EREG reuses Tumor_EGFR embeddings | `scripts/02_relabel_features.py`, `configs/example_Mac_EREG.yaml` |

## 3.2.5.2 Spatial graph and GAT head

| Manuscript item | Where it is set |
|---|---|
| k = 6, no self-loops | `k_neighbors: 6`; `kneighbors_graph(..., include_self=False)` in `beacon/graph.py` and `evaluation/common.py` |
| GAT 1024 → 64 × 4 heads, dropout 0.3, ELU | `SpatialGATAbundanceHead.gat1` in `beacon/models.py` |
| 256 → 128 × 1 head, dropout 0.2, ELU | `gat2` (`hidden_dim * num_heads` = 256 into 128, `concat=False`) |
| MLP 128 → 32, LayerNorm, ReLU → 1, terminal ReLU | `SpatialGATAbundanceHead.mlp` |
| Same head for both niches | `beacon/models.py`; evaluation imports that class rather than a second definition |

## 3.2.5.3 Objective, split, and dense inference

| Manuscript item | Where it is set |
|---|---|
| log1p train / expm1 eval | `beacon/graph.py` (`log1p_label=True`); `beacon/evaluate.py` (`np.expm1`) |
| MSE, Adam, lr 1e-4, weight decay 1e-5 | `beacon/train.py` |
| Seed 1 | `seed: 1` in both example YAMLs; `evaluation/common.py` `SEED = 1` |
| 300 epochs, no test early stopping | `epochs: 300` in both example YAMLs; `train_gat` runs the full loop. Evaluation defaults are `EPOCHS = 300` for Tumor_EGFR and Mac_EREG |
| Train 6 / validation 2 | train ST1, ST2, ST3, BC_B1, BC_C1, BC_D1; validation ST4, BC_A1 |
| Dense stride 128 | `infer_visium.stride: 128` |
| Discard windows with < 10% tissue | `mask_min_fraction: 0.10` in `beacon/infer.py` |
| k = 6 on window centroids | `beacon/infer.py` builds the graph on window-center coordinates |

## 5.2 Evaluation designs

| Design | Release entry | What is held fixed |
|---|---|---|
| Fixed 6/2 reference | `scripts/03_train_gat.py` with the example YAMLs | Architecture, log1p/MSE/Adam, seed 1, 300 epochs, both niches |
| Leave-one-slide-out | `python -m evaluation.loocv --niche both` | Same head and budget. Each fold holds out one of the eight slides |
| Leave-one-dataset-out | `python -m evaluation.lodo --niche both` | `ST_to_BC` trains ST1–ST4 and tests BC_A1–D1. `BC_to_ST` reverses that |
| ShuffledCoord | `python -m evaluation.shuffled_coord --niche both` | Same 6/2 split and budget. The only change is a within-slide permutation of (x, y) before k-NN. Plots keep true coordinates. The permutation key is seed 1 and the study-ID stem (`evaluation/common.py`) |
| Identically retrained baselines | `benchmark/` | Same slides and cell2location labels. UNI-MLP uses 300 epochs. Hist2ST and HisToGene use their own published optimization settings on the abundance endpoint (350 epochs). Path2Space uses a frozen CTransPath encoder plus an MLP with a maximum of 100 epochs and early stopping on a train-internal holdout, never on ST4 or BC_A1 |

LOOCV, LODO, and ShuffledCoord score spots. Whole-slide dense maps for a trained head are `scripts/04_infer_visium_dense.py`.

The toy config (`configs/toy_demo.yaml`) is a smoke test (64-d synthetic features, 50 epochs), not a manuscript run. The GUI niche label is Mac_EREG (`gui/src/core/constants.py`).
