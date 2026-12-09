# BEACON

**BEACON** (**B**ladder cancer **E**valuation via **A**ttention-based **C**ross-modal **O**nco-**N**iche) maps routine H&E images to spatial abundances of the Tumor_EGFR and Mac_EREG niche states.

This directory is **version 1.0.0**, the code release for the manuscript. It contains the model, the fixed 6/2 training setup, leave-one-slide-out, leave-one-dataset-out, the within-slide coordinate shuffle, identically retrained Visium baselines, and the English inference GUI.

**Authors**

Zetao Ding<sup>1,#</sup>, Renjie Wang<sup>1,#</sup>, Haodong Chi<sup>1,#</sup>, Zijie Xu<sup>1</sup>, Zheng Tang<sup>1</sup>, Jifu Ge<sup>1</sup>, Yin Yang<sup>1</sup>, Kaiying Chen<sup>1</sup>, Junru Lu<sup>1</sup>, Qi Pan<sup>1</sup>, Yigang Zeng<sup>1</sup>, Fang Zhang<sup>1</sup>, Zhixian Yao<sup>2,\*</sup>, Zhihong Liu<sup>1,\*</sup>

<sup>1</sup> Department of Urology, Shanghai General Hospital, Shanghai Jiao Tong University School of Medicine, Shanghai, China  
<sup>2</sup> Department of Urology, Institute of Molecular Medicine, Renji Hospital, Shanghai Jiao Tong University School of Medicine, Shanghai, China  

<sup>#</sup> These authors contributed equally.  
<sup>\*</sup> Corresponding authors: Zhixian Yao ([yzxbrooklyn@sjtu.edu.cn](mailto:yzxbrooklyn@sjtu.edu.cn)), Zhihong Liu ([drzhihongliu@sjtu.edu.cn](mailto:drzhihongliu@sjtu.edu.cn)).

## Overview

```
H&E patch (128 px, resized to 224)
        │
        ▼
frozen UNI_v1 (1024-d, ImageNet normalization)
        │
        ▼
k = 6 spatial graph  →  GAT abundance head  →  expm1 abundance
```

1. Extract frozen UNI features on Visium-centered patches and attach cell2location labels (`scripts/01_extract_uni_features.py`).
2. Optionally reuse those embeddings for Mac_EREG by swapping the abundance column (`scripts/02_relabel_features.py`).
3. Train the GAT head (`scripts/03_train_gat.py`).
4. Dense Visium or TMA inference (`scripts/04_infer_visium_dense.py`, `scripts/05_infer_tma.py`).

Fixed split in the example configs:

- **Train:** ST1, ST2, ST3, BC_B1, BC_C1, BC_D1
- **Validation:** ST4, BC_A1

## Repository layout

```
beacon/          SpatialGATAbundanceHead, graphs, training, metrics, inference
scripts/         command-line pipeline
configs/         example_Tumor_EGFR.yaml, example_Mac_EREG.yaml, toy_demo.yaml
evaluation/      LOOCV, LODO, ShuffledCoord
benchmark/       Path2Space, HisToGene, Hist2ST, UNI-MLP
gui/             English inference interface
data/            local inputs (not tracked; see data/README.md)
outputs/         local runs (not tracked)
```

Parameter-to-file notes are in [`METHODS_CONSISTENCY.md`](METHODS_CONSISTENCY.md).

## Installation

```bash
git clone https://github.com/dingzetao/BEACON.git
cd BEACON
git checkout v1.0.0
conda create -n beacon python=3.10 -y
conda activate beacon
pip install -r requirements.txt
```

Training and the toy demo need PyTorch, PyTorch Geometric, and the scientific Python stack.

Feature extraction and dense or TMA inference also need [TRIDENT](https://github.com/mahmoodlab/TRIDENT) and a licensed UNI_v1 checkpoint.

The GUI has a separate dependency list: `pip install -r requirements-gui.txt`.

## Quick start

The toy run uses synthetic features. It does not load UNI and it is not the manuscript training budget (`input_dim` 64, 50 epochs).

```bash
python scripts/make_toy_demo.py
python scripts/03_train_gat.py --config configs/toy_demo.yaml
```

## Manuscript training

Edit the placeholder paths in `configs/example_Tumor_EGFR.yaml` and `configs/example_Mac_EREG.yaml`, then:

```bash
python scripts/01_extract_uni_features.py --config configs/example_Tumor_EGFR.yaml
python scripts/03_train_gat.py --config configs/example_Tumor_EGFR.yaml
python scripts/04_infer_visium_dense.py --config configs/example_Tumor_EGFR.yaml
python scripts/05_infer_tma.py --config configs/example_Tumor_EGFR.yaml

python scripts/02_relabel_features.py --config configs/example_Mac_EREG.yaml
python scripts/03_train_gat.py --config configs/example_Mac_EREG.yaml
python scripts/04_infer_visium_dense.py --config configs/example_Mac_EREG.yaml
python scripts/05_infer_tma.py --config configs/example_Mac_EREG.yaml
```

Each `{sample}_UNI_features.csv` has `sample_id`, `spot_id`, `x`, `y`, `label` (original-scale abundance), and `feature_vector` (JSON list of UNI values).

### Hyperparameters

These values are the manuscript settings. Both niches use the same budget. The example YAMLs set `epochs: 300`, `seed: 1`, and `k_neighbors: 6`.

| Item | Setting |
|---|---|
| Patch / stride | 128 / 128 |
| UNI input | resize 224, ImageNet mean and standard deviation, frozen UNI_v1, 1024-d |
| Graph | 6 nearest neighbors on spot or window centers, no self-loops |
| GAT | 1024 → 64 × 4 heads, dropout 0.3, ELU → 256 → 128 × 1 head, dropout 0.2, ELU |
| MLP head | 128 → 32, LayerNorm, ReLU → 1, then ReLU |
| Target | log1p during training, expm1 at evaluation |
| Loss / optimizer | MSE, Adam, learning rate 1e-4, weight decay 1e-5 |
| Seed / epochs | 1 / 300 |
| Early stopping | none on the validation or test slides |
| Dense mask | drop windows with less than 10% tissue |
| Split | train ST1, ST2, ST3, BC_B1, BC_C1, BC_D1; validation ST4, BC_A1 |

The GAT definition is `beacon.models.SpatialGATAbundanceHead`.

## LOOCV, LODO, and ShuffledCoord

Instructions and commands are in [`evaluation/README.md`](evaluation/README.md).

```bash
python -m evaluation.loocv --niche both
python -m evaluation.lodo --niche both
python -m evaluation.shuffled_coord --niche both
```

ShuffledCoord changes only the coordinates used to build each slide graph: (x, y) are permuted inside the slide before k-NN. Features, labels, architecture, and the 6/2 split stay the same. Both niches run for 300 epochs.

## Matched Visium baselines

Path2Space, HisToGene, Hist2ST, and UNI-MLP are retrained on the same slides and the same cell2location Tumor_EGFR / Mac_EREG labels. See [`benchmark/README.md`](benchmark/README.md). Summary metric tables are under each method’s `results/` folder.

## GUI

From the repository root:

```bash
pip install -r requirements-gui.txt
PYTHONPATH=gui python -m src
```

The server listens on port 8088. See [`gui/README.md`](gui/README.md). The interface labels the niches Tumor_EGFR and Mac_EREG.

## Code availability

Version **1.0.0** (`VERSION`, `setup.py`) is the version to cite for this manuscript.

For data access, see [`data/README.md`](data/README.md).

## License

MIT. See [`LICENSE`](LICENSE). UNI, TRIDENT, and third-party baselines remain under their own licenses.
