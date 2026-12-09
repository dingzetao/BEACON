"""Dual-viewer state: H&E on the left and a Dense Plot on the right, kept in sync."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from src.core.constants import TARGET_TAM, TARGET_TUMOR
from src.visualization.overlay import roi_mean_abundance


@dataclass
class DualViewerState:
    """
    State container for the linked dual viewer.

    Left pane: original H&E. Right pane: dense spatial abundance heatmap.
    Supports pan, synchronized zoom, target switching, palette, and alpha overlay.
    """

    he_image_path: Optional[str] = None
    dense_paths: Dict[str, str] = field(default_factory=dict)
    active_target: str = TARGET_TUMOR
    palette: str = "Jet"
    alpha: float = 0.45
    zoom: float = 1.0
    pan_xy: Tuple[float, float] = (0.0, 0.0)
    readout_text: str = ""
    roi_text: str = ""
    heatmap_cache: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def available_targets(self) -> list[str]:
        """Targets that can currently be switched."""
        keys = list(self.dense_paths.keys())
        if not keys:
            return [TARGET_TUMOR, TARGET_TAM]
        return keys

    def switch_target(self, target: str) -> None:
        """Switch between Tumor_EGFR and Mac_EREG."""
        self.active_target = target

    def sync_pan_zoom(self, zoom: float, pan_xy: Tuple[float, float]) -> None:
        """Synchronize pan and zoom across both panes."""
        self.zoom = float(max(0.1, min(8.0, zoom)))
        self.pan_xy = (float(pan_xy[0]), float(pan_xy[1]))

    def load_heatmap(self, target: str, npy_path: Path) -> np.ndarray:
        """Load and cache a Dense Plot matrix."""
        arr = np.load(str(npy_path))
        self.heatmap_cache[target] = arr
        self.dense_paths[target] = str(npy_path)
        return arr

    def active_heatmap(self) -> Optional[np.ndarray]:
        """Return the heatmap for the active target."""
        return self.heatmap_cache.get(self.active_target)

    def update_readout(self, grid_y: int, grid_x: int, stride: int, patch_size: int) -> str:
        """Update hover coordinates and abundance on mouse move."""
        heat = self.active_heatmap()
        if heat is None:
            self.readout_text = "No Dense Plot"
            return self.readout_text
        if not (0 <= grid_y < heat.shape[0] and 0 <= grid_x < heat.shape[1]):
            self.readout_text = "Out of bounds"
            return self.readout_text
        val = heat[grid_y, grid_x]
        px = grid_x * stride + patch_size // 2
        py = grid_y * stride + patch_size // 2
        if np.isfinite(val):
            self.readout_text = f"pixel({px}, {py}) | abundance={val:.4f}"
        else:
            self.readout_text = f"pixel({px}, {py}) | non-tissue"
        return self.readout_text

    def update_roi(self, y0: int, x0: int, y1: int, x1: int) -> str:
        """Compute the local mean abundance after a Tumor Core box selection."""
        heat = self.active_heatmap()
        if heat is None:
            self.roi_text = "No Dense Plot"
            return self.roi_text
        mean_v, n = roi_mean_abundance(heat, y0, x0, y1, x1)
        if n == 0:
            self.roi_text = "No valid abundance inside ROI"
        else:
            self.roi_text = f"Tumor Core ROI mean={mean_v:.4f} (n={n})"
        return self.roi_text
