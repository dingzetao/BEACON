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
| Path2Space | Frozen CTransPath encoder, MLP head | Target is niche abundance (log1p MSE), not the original gene panel. Maximum 100 epochs. Early stopping uses a holdout drawn from the training slides only |
| HisToGene | ViT on flattened patches with coordinate embeddings | One abundance output, log1p MSE, 350 epochs, seed 1 |
| Hist2ST | CNN, Transformer, and GNN backbone, 112 px patches | ZINB coefficient 0, log1p MSE, one abundance output, 350 epochs. Self-distillation bake is off for these Visium slides |

Do not describe these runs as the unmodified published gene-expression models. They are the same architectures, retrained on this abundance task and this split.

## Out of scope

- Zero-shot gene models from another tissue as the primary table
- Predicting genes and then collapsing a marker signature as the primary table
- Using ST4 or BC_A1 to pick a checkpoint
