# GUI model directory

Expected local filenames for dense inference:

| File | Role |
|---|---|
| `uni_pytorch_model.bin` | Frozen UNI_v1 encoder (1024-d) |
| `Tumor_EGFR_gat_abundance_head.pth` | GAT abundance head for Tumor_EGFR |
| `TAM_EREG_gat_abundance_head.pth` | GAT abundance head for Mac_EREG |

The interface labels the second niche **Mac_EREG**. Paths are resolved in `gui/src/core/config.py`.
