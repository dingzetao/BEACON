"""Dense spatial graph construction: k-NN on window-center coordinates."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph


class SpatialGraphBuilder:
    """Build an undirected k-NN graph from 2D spatial coordinates."""

    def __init__(self, k_neighbors: int = 6) -> None:
        self.k_neighbors = int(k_neighbors)

    def build_edge_index(
        self,
        coords: np.ndarray,
        device: torch.device,
    ) -> Tuple[torch.Tensor, int]:
        """
        Build edge_index.

        Parameters
        ----------
        coords:
            Pixel coordinates of window centers, shape [N, 2].
        device:
            Target device.

        Returns
        -------
        edge_index, effective_k
        """
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must have shape [N, 2], got {coords.shape}")
        n = coords.shape[0]
        if n < 2:
            raise ValueError("Fewer than 2 valid tissue windows; cannot build a spatial graph")
        k = min(self.k_neighbors, n - 1)
        knn = kneighbors_graph(
            coords,
            n_neighbors=k,
            mode="connectivity",
            include_self=False,
        )
        coo = knn.tocoo()
        edges = np.vstack((coo.row, coo.col)).astype(np.int64)
        edge_index = torch.tensor(edges, dtype=torch.long, device=device)
        return edge_index, k
