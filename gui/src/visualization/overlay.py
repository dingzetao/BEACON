"""Semi-transparent overlay of a Dense Plot on the original H&E."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.visualization.palettes import resolve_cmap


def colorize_heatmap(
    heatmap: np.ndarray,
    palette: str = "Jet",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """
    Map a dense abundance matrix to an RGB color image.

    NaN regions stay white.
    """
    data = np.array(heatmap, dtype=np.float64, copy=True)
    finite = np.isfinite(data)
    if not finite.any():
        h, w = data.shape
        return np.ones((h, w, 3), dtype=np.uint8) * 255
    lo = float(np.nanmin(data)) if vmin is None else float(vmin)
    hi = float(np.nanmax(data)) if vmax is None else float(vmax)
    if hi <= lo:
        hi = lo + 1e-6
    norm = (data - lo) / (hi - lo)
    norm = np.clip(norm, 0.0, 1.0)
    cmap = resolve_cmap(palette)
    rgba = cmap(np.where(finite, norm, np.nan))
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    rgb[~finite] = 255
    return rgb


def blend_overlay(
    rgb_he: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    palette: str = "Jet",
) -> np.ndarray:
    """
    Blend a Dense Plot onto H&E with partial transparency.

    Parameters
    ----------
    rgb_he:
        Original RGB pathology image.
    heatmap:
        Dense abundance matrix (grid resolution may be lower than the image).
    alpha:
        Heatmap opacity, typically in [0.1, 0.9].
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    heat_rgb = colorize_heatmap(heatmap, palette=palette)
    h, w = rgb_he.shape[:2]
    heat_resized = cv2.resize(heat_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.any(heat_resized < 250, axis=2)
    out = rgb_he.copy()
    blended = (
        (1.0 - alpha) * out.astype(np.float32) + alpha * heat_resized.astype(np.float32)
    ).astype(np.uint8)
    out[mask] = blended[mask]
    return out


def roi_mean_abundance(
    heatmap: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
) -> Tuple[float, int]:
    """
    Compute the local mean niche abundance inside a boxed ROI.

    Coordinates are heatmap grid indices.
    """
    ys, ye = sorted((int(y0), int(y1)))
    xs, xe = sorted((int(x0), int(x1)))
    ys = max(0, ys)
    xs = max(0, xs)
    ye = min(heatmap.shape[0], ye)
    xe = min(heatmap.shape[1], xe)
    crop = heatmap[ys:ye, xs:xe]
    finite = crop[np.isfinite(crop)]
    if finite.size == 0:
        return float("nan"), 0
    return float(np.mean(finite)), int(finite.size)
