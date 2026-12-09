"""Scientific export: dense_heatmap.npy and patch-level quantitative tables."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


class ScientificExporter:
    """Export numerical products for research use."""

    def export_dense_matrix(self, heatmap: np.ndarray, npy_path: Path) -> Path:
        """Export the dense heatmap matrix as dense_heatmap.npy."""
        npy_path = Path(npy_path)
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(npy_path), heatmap)
        return npy_path

    def export_patch_table(
        self,
        heatmap: np.ndarray,
        csv_path: Path,
        target: str,
    ) -> Path:
        """
        Export a patch-level quantitative table.

        One row per valid grid point: grid_i, grid_j, abundance.
        """
        rows: List[Dict[str, object]] = []
        for i in range(heatmap.shape[0]):
            for j in range(heatmap.shape[1]):
                val = heatmap[i, j]
                if not np.isfinite(val):
                    continue
                rows.append(
                    {
                        "target": target,
                        "grid_i": i,
                        "grid_j": j,
                        "abundance": float(val),
                    }
                )
        df = pd.DataFrame(rows)
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path

    def export_summary(self, rows: List[dict], csv_path: Path) -> Path:
        """Export the case-level summary table summary.csv."""
        df = pd.DataFrame(rows)
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path
