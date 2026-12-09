"""Youden-index threshold tools for deployment-time calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class ThresholdCurvePoint:
    """One point on the ROC / Youden curve."""

    threshold: float
    sensitivity: float
    specificity: float
    youden_j: float


class YoudenThresholdCalibrator:
    """
    Search for the best threshold from validation labels and predicted abundance.

    Built-in default thresholds come from an offline calibration with this method.
    """

    def __init__(self, grid_size: int = 101) -> None:
        self.grid_size = int(grid_size)

    def calibrate(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
    ) -> ThresholdCurvePoint:
        """
        Search for the threshold that maximizes J = Sensitivity + Specificity - 1.

        Parameters
        ----------
        scores:
            Continuous abundance predictions.
        labels:
            Binary reference standard, 1 = high risk / resistant, 0 = low risk.
        """
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int32)
        if s.size == 0 or s.size != y.size:
            raise ValueError("scores and labels must be non-empty and the same length")
        lo, hi = float(np.nanmin(s)), float(np.nanmax(s))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return ThresholdCurvePoint(0.3, 0.0, 0.0, -1.0)
        grid = np.linspace(lo, hi, self.grid_size)
        best = ThresholdCurvePoint(threshold=float(grid[0]), sensitivity=0.0, specificity=0.0, youden_j=-1.0)
        for thr in grid:
            pred = (s >= thr).astype(np.int32)
            tp = int(np.sum((pred == 1) & (y == 1)))
            tn = int(np.sum((pred == 0) & (y == 0)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            j = sens + spec - 1.0
            if j > best.youden_j:
                best = ThresholdCurvePoint(float(thr), float(sens), float(spec), float(j))
        return best

    def curve(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
    ) -> List[ThresholdCurvePoint]:
        """Return the full curve for manuals and internal QC plots."""
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int32)
        lo, hi = float(np.nanmin(s)), float(np.nanmax(s))
        grid = np.linspace(lo, hi, self.grid_size)
        out: List[ThresholdCurvePoint] = []
        for thr in grid:
            pred = (s >= thr).astype(np.int32)
            tp = int(np.sum((pred == 1) & (y == 1)))
            tn = int(np.sum((pred == 0) & (y == 0)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            out.append(
                ThresholdCurvePoint(float(thr), float(sens), float(spec), float(sens + spec - 1.0))
            )
        return out
