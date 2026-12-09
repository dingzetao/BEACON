# Changelog

## 1.0.0

Public code release for the BEACON manuscript.

- GAT abundance model, Visium feature extraction, dense inference, and TMA inference.
- Fixed train/validation split used in the manuscript (6 train / 2 validation), 300 epochs, seed 1.
- Leave-one-slide-out, leave-one-dataset-out, and within-slide coordinate-shuffle runners for Tumor_EGFR and Mac_EREG.
- Identically retrained Visium baselines: Path2Space, HisToGene, Hist2ST, and UNI-MLP.
- English desktop GUI for dense inference.
