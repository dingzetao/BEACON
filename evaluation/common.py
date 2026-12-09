"""Shared settings for LOOCV, LODO, and ShuffledCoord.

Both niches use the following training setup:

- architecture: beacon.models.SpatialGATAbundanceHead
- spatial graph: k = 6, no self-loops
- labels: log1p in the loss, expm1 before metrics
- loss / optimizer: MSE, Adam, lr = 1e-4, weight decay = 1e-5
- seed = 1, epochs = 300, no early stopping on a test slide
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import kneighbors_graph

from beacon.evaluate import compute_metrics, plot_spatial_scatter, predict_abundance
from beacon.models import SpatialGATAbundanceHead
from beacon.train import set_seed, train_gat

try:
    from torch_geometric.data import Data
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "BEACON requires torch-geometric. Install with: pip install torch-geometric"
    ) from e


SEED = 1
EPOCHS = 300
K_NEIGHBORS = 6
LR = 1e-4
WEIGHT_DECAY = 1e-5
INPUT_DIM = 1024

NICHES = ("Tumor_EGFR", "Mac_EREG")

# Slide order. ST1–ST4 are in-house. BC_A1–D1 are the public cohort.
PAPER_SAMPLES = ["ST1", "ST2", "ST3", "ST4", "BC_A1", "BC_B1", "BC_C1", "BC_D1"]
INHOUSE_SAMPLES = ["ST1", "ST2", "ST3", "ST4"]
PUBLIC_SAMPLES = ["BC_A1", "BC_B1", "BC_C1", "BC_D1"]
TRAIN_SAMPLES = ["ST1", "ST2", "ST3", "BC_B1", "BC_C1", "BC_D1"]
TEST_SAMPLES = ["ST4", "BC_A1"]

# Feature files may use either the paper alias or the study-ID stem.
LAB_ALIAS = {
    "ST1": "BCB1_0128",
    "ST2": "11.30T1",
    "ST3": "121T2",
    "ST4": "113BC",
    "BC_A1": "GEO_A1",
    "BC_B1": "GEO_B1",
    "BC_C1": "GEO_C1",
    "BC_D1": "GEO_D1",
}


def feature_dir_for(niche: str, feature_root: str | Path = "data/features") -> Path:
    if niche not in NICHES:
        raise ValueError(f"Unknown niche {niche!r}. Choose one of {NICHES}.")
    return Path(feature_root) / niche


def resolve_feature_csv(feature_dir: str | Path, paper_name: str) -> Path:
    """Return the UNI feature CSV for a paper alias, accepting a study-ID stem."""
    feature_dir = Path(feature_dir)
    stems = [paper_name, LAB_ALIAS[paper_name]]
    tried = []
    for stem in stems:
        path = feature_dir / f"{stem}_UNI_features.csv"
        tried.append(str(path))
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing UNI feature CSV for {paper_name}. Looked for: {', '.join(tried)}"
    )


def per_slide_coord_rng(seed: int, rng_key: str) -> np.random.RandomState:
    """Deterministic RNG for one slide. Independent of the torch training seed.

    The key is ``md5(f"{seed}:{study_id}:shuffled_coord")``. ``study_id`` is the
    export stem in ``LAB_ALIAS`` (for example ST1 -> BCB1_0128), so the
    permutation is reproducible when the CSV row order is unchanged.
    """
    digest = hashlib.md5(f"{seed}:{rng_key}:shuffled_coord".encode()).hexdigest()
    return np.random.RandomState(int(digest[:8], 16))


def build_graph(
    csv_path: str | Path,
    paper_name: str,
    k_neighbors: int = K_NEIGHBORS,
    shuffle_coords: bool = False,
    seed: int = SEED,
) -> Data:
    """Load one feature CSV and build a k-NN graph on spot coordinates.

    When ``shuffle_coords`` is true, feature rows and abundance labels stay in
    their original order. Only the (x, y) pairs used for k-NN are permuted
    inside this slide. ``data.coords`` remains the true coordinates for plots.
    """
    df = pd.read_csv(csv_path)
    required = {"feature_vector", "x", "y", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")

    features = np.array([json.loads(vec) for vec in df["feature_vector"]], dtype=np.float32)
    labels = np.log1p(df["label"].to_numpy(dtype=np.float64))
    coords_true = df[["x", "y"]].to_numpy(dtype=np.float64)
    perm = np.arange(coords_true.shape[0])
    coords_knn = coords_true
    if shuffle_coords:
        rng_key = LAB_ALIAS[paper_name]
        perm = per_slide_coord_rng(seed, rng_key).permutation(coords_true.shape[0])
        coords_knn = coords_true[perm]

    knn = kneighbors_graph(
        coords_knn,
        n_neighbors=k_neighbors,
        mode="connectivity",
        include_self=False,
    )
    coo = knn.tocoo()
    edge_index = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)
    data = Data(
        x=torch.tensor(features, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(labels, dtype=torch.float32).unsqueeze(1),
    )
    if "spot_id" in df.columns:
        data.spot_ids = df["spot_id"].astype(str).to_numpy()
    else:
        data.spot_ids = np.array([str(i) for i in range(len(df))])
    data.coords = coords_true
    data.coords_for_knn = coords_knn
    data.coord_perm = perm
    data.paper_name = paper_name
    return data


def load_graphs(
    feature_dir: str | Path,
    sample_names: list[str],
    shuffle_coords: bool = False,
    seed: int = SEED,
    k_neighbors: int = K_NEIGHBORS,
) -> dict[str, Data]:
    graphs = {}
    for name in sample_names:
        csv_path = resolve_feature_csv(feature_dir, name)
        print(f"  loading {name} from {csv_path.name} (shuffle_coords={shuffle_coords})")
        graphs[name] = build_graph(
            csv_path,
            name,
            k_neighbors=k_neighbors,
            shuffle_coords=shuffle_coords,
            seed=seed,
        )
    return graphs


def train_head(graphs: dict[str, Data], device: torch.device, epochs: int = EPOCHS):
    """Train one GAT head for the full epoch budget. The seed is reset first."""
    set_seed(SEED)
    return train_gat(
        graphs,
        device,
        epochs=epochs,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        input_dim=INPUT_DIM,
        log_every=10,
    )


def save_state(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def evaluate_graph(model, graph, device: torch.device):
    labels, preds = predict_abundance(model, graph, device)
    metrics = compute_metrics(labels, preds)
    return labels, preds, metrics


def write_spot_table(graph, labels, preds, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "spot_id": graph.spot_ids,
            "x": graph.coords[:, 0],
            "y": graph.coords[:, 1],
            "label": labels,
            "pred": preds,
        }
    ).to_csv(path, index=False)


def write_metrics(rows: list[dict], path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def print_metric_line(sample: str, metrics: dict) -> None:
    print(
        f"  {sample}: Pearson={metrics['Pearson']:.4f} "
        f"Spearman={metrics['Spearman']:.4f} "
        f"MAE={metrics['MAE']:.4f} OLS_Slope={metrics['OLS_Slope']:.4f} "
        f"R2={metrics['R2']:.4f}"
    )


def device_or_cpu() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_niches(value: str) -> list[str]:
    if value == "both":
        return list(NICHES)
    if value in NICHES:
        return [value]
    raise ValueError(f"--niche must be Tumor_EGFR, Mac_EREG, or both (got {value})")


def new_model() -> SpatialGATAbundanceHead:
    return SpatialGATAbundanceHead(input_dim=INPUT_DIM)


def scatter(graph, labels, preds, sample_name: str, save_dir: Path) -> None:
    plot_spatial_scatter(graph.coords, labels, preds, sample_name, save_dir)
