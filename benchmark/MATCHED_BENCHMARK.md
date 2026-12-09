# Matched abundance comparison

Every method is trained and scored on the same task: predict cell2location Tumor_EGFR or Mac_EREG abundance from H&E, on the same eight slides.

## What is shared

| Item | Setting |
|---|---|
| Slides | ST1, ST2, ST3, ST4, BC_A1, BC_B1, BC_C1, BC_D1 |
| Train | ST1, ST2, ST3, BC_B1, BC_C1, BC_D1 |
| Independent test | ST4, BC_A1 (not used to choose epochs or to stop training) |
| Labels | cell2location abundance for that niche |
| Reported metrics | Pearson, Spearman, R2, MSE, MAE, OLS slope (true ~ predicted), continuous Jaccard, binarized Jaccard |
| Primary numbers | independent test slides only |

BEACON and UNI-MLP read the same frozen UNI feature CSVs. UNI-MLP removes the graph and keeps the 300-epoch Adam setup (lr 1e-4, weight decay 1e-5, seed 1, MSE on log1p).

## What each baseline keeps from its own paper

| Baseline | Kept | Changed for this comparison |
|---|---|---|
| Path2Space | Frozen CTransPath encoder, MLP head, seed 42 | Target is niche abundance (log1p MSE), not the original gene panel. Maximum 100 epochs. Early stopping uses a holdout drawn from the training slides only |
| HisToGene | ViT on flattened patches with coordinate embeddings, seed 12000 | One abundance output, log1p MSE, 350 epochs |
| Hist2ST | CNN, Transformer, and GNN backbone, 112 px patches, seed 12000 | ZINB coefficient 0, log1p MSE, one abundance output, 350 epochs. Self-distillation bake is off for these Visium slides |

Baselines reuse the published architectures and are retrained on this abundance task and this split.
