# Hist2ST modules

Vendored backbone used by the matched abundance benchmark (CNN, Transformer, and graph network). The abundance training loop, with the ZINB term turned off, lives in `../beacon_vs_hist2st/`.

Upstream project: Hist2ST (Yuansong Zeng and colleagues). `data/download.sh` clones the original HER2 example repository and is not required to rerun the abundance comparison.

Local modules: `HIST2ST.py`, `HIST2ST_train.py`, `transformer.py`, `gcn.py`, `graph_construction.py`, `dataset.py`, `utils.py`, `NB_module.py`, `predict.py`.
