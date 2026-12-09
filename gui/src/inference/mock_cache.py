"""Offline Mock/Demo cache: reproducible demo inference without a GPU or UNI weights."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


class MockFeatureCache:
    """
    Synthesize pseudo UNI features and a pseudo abundance field from image
    statistics so the UI can be exercised offline.

    Production runs should turn mock_demo_mode off and load the three real
    checkpoints under model/.
    """

    def __init__(self, feature_dim: int = 1024, seed: int = 20260815) -> None:
        self.feature_dim = int(feature_dim)
        self.seed = int(seed)

    def synthesize_heatmap(
        self,
        height: int,
        width: int,
        patch_size: int,
        stride: int,
        tissue_mask: np.ndarray,
        target: str,
    ) -> Tuple[np.ndarray, int]:
        """
        Synthesize a smooth Dense Plot.

        Returns the heatmap and the number of valid windows.
        """
        rng = np.random.default_rng(self.seed + sum(ord(c) for c in target))
        rows = max(0, (height - patch_size) // stride)
        cols = max(0, (width - patch_size) // stride)
        heat = np.full((rows, cols), np.nan, dtype=np.float64)
        yy, xx = np.mgrid[0:rows, 0:cols]
        # Radial gradient plus light noise, forming a continuous density field.
        cy, cx = rows / 2.0, cols / 2.0
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        dist = dist / (dist.max() + 1e-6)
        field = np.exp(-3.0 * dist) + 0.05 * rng.random((rows, cols))
        if target.upper().startswith("TAM") or "MAC" in target.upper():
            field = np.flipud(field)
        valid = 0
        for i in range(rows):
            y = i * stride
            for j in range(cols):
                x = j * stride
                roi = tissue_mask[y : y + patch_size, x : x + patch_size]
                if roi.size and float(np.mean(roi)) >= 0.10:
                    heat[i, j] = float(field[i, j])
                    valid += 1
        return heat, valid

    def describe(self) -> str:
        """Description."""
        return f"MockFeatureCache(dim={self.feature_dim}, seed={self.seed})"
