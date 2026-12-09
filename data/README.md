# Data directory

This folder is a **local workspace** for inputs. Except for this README (and empty `.gitkeep` placeholders), contents under `data/` are **not** tracked by Git.

## Recommended layout

```
data/
├── features/
│   ├── Tumor_EGFR/     # {sample}_UNI_features.csv for Tumor_EGFR
│   └── Mac_EREG/       # relabeled CSVs for Mac_EREG
├── tma_cores/          # TMA core H&E images, e.g. core_A-1.jpg
└── toy/                # synthetic features from scripts/make_toy_demo.py
```

Paper Visium samples used in the example configs:

- **Train:** ST1, ST2, ST3, BC_B1, BC_C1, BC_D1  
- **Held-out test:** ST4, BC_A1  

Feature files should be named `{sample}_UNI_features.csv` (for example `ST1_UNI_features.csv`).

## What to put here

| Content | How it is produced |
|---|---|
| Toy features (`data/toy/`) | `python scripts/make_toy_demo.py` |
| UNI feature CSVs | `scripts/01_extract_uni_features.py` / `02_relabel_features.py` |
| TMA core images | 2-mm cores de-arrayed in QuPath (v0.5.0), then saved as individual H&E images under `tma_cores/` |
| Visium H&E / positions / cell2location tables | Study data used by the YAML configs |

The paths in `configs/example_Tumor_EGFR.yaml` and `configs/example_Mac_EREG.yaml` are placeholders (`/path/to/...`). Point them to your local files before running the full pipeline.

## Data availability

For academic collaboration or data access requests related to the study, please contact the corresponding authors:

- Zhixian Yao, Ph.D. — [yzxbrooklyn@sjtu.edu.cn](mailto:yzxbrooklyn@sjtu.edu.cn)
- Zhihong Liu, Ph.D., Prof. — [drzhihongliu@sjtu.edu.cn](mailto:drzhihongliu@sjtu.edu.cn)

Please include your name, affiliation, and intended use in the email.

## Paper aliases and study-ID file stems

Example configs and the evaluation runners use the paper sample names. If a feature file was exported under a study ID, the runners also accept that stem.

| Paper name | Study-ID stem | Role in the fixed split |
|---|---|---|
| ST1 | BCB1_0128 | Train |
| ST2 | 11.30T1 | Train |
| ST3 | 121T2 | Train |
| ST4 | 113BC | Test |
| BC_B1 | GEO_B1 | Train |
| BC_C1 | GEO_C1 | Train |
| BC_D1 | GEO_D1 | Train |
| BC_A1 | GEO_A1 | Test |

In-house sections are ST1–ST4. Public sections (GSE171351) are BC_A1–BC_D1.

## Benchmark inputs

The matched Visium benchmark configs expect additional local paths under `data/`:

```
data/images/          H&E images named ST1.tif, ST2.tif, ... BC_A1.jpg
data/positions/       tissue position tables
data/deconv/          cell2location abundance tables
data/features/        UNI feature CSVs used by BEACON and UNI-MLP
```

Point `benchmark/configs/*.yaml` at your own files before running.
