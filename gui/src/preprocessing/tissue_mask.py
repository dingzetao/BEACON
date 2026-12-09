"""Tissue-mask generator: adaptive thresholding that drops blank background, bubbles, and debris."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class TissueMaskStats:
    """Tissue-mask statistics."""

    tissue_pixels: int
    total_pixels: int
    coverage_ratio: float
    threshold_used: int

    def describe(self) -> str:
        """Readable summary."""
        return (
            f"Tissue coverage {100.0 * self.coverage_ratio:.2f}% | "
            f"threshold {self.threshold_used} | "
            f"tissue pixels {self.tissue_pixels}/{self.total_pixels}"
        )


class TissueMaskEngine:
    """
    Built-in adaptive tissue-mask binarization.

    The front-end slider adjusts the grayscale threshold to drop blank slide
    background, bubbles, and debris.
    """

    def __init__(self, default_threshold: int = 215) -> None:
        self.default_threshold = int(default_threshold)

    def build_mask(
        self,
        bgr_image: np.ndarray,
        gray_threshold: Optional[int] = None,
        morph_open: int = 3,
        morph_close: int = 5,
    ) -> Tuple[np.ndarray, TissueMaskStats]:
        """
        Build a binary tissue mask.

        Parameters
        ----------
        bgr_image:
            OpenCV BGR image.
        gray_threshold:
            Grayscale threshold; higher values keep only darker stained tissue.
        morph_open / morph_close:
            Morphological open/close kernel sizes, used for denoising.
        """
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Input image is empty; cannot build a tissue mask")
        thr = int(self.default_threshold if gray_threshold is None else gray_threshold)
        thr = int(np.clip(thr, 1, 254))
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)
        if morph_open > 0:
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open, morph_open))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
        if morph_close > 0:
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close, morph_close))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
        mask = (binary > 0).astype(np.uint8)
        tissue = int(mask.sum())
        total = int(mask.size)
        stats = TissueMaskStats(
            tissue_pixels=tissue,
            total_pixels=total,
            coverage_ratio=float(tissue) / float(total) if total else 0.0,
            threshold_used=thr,
        )
        return mask, stats

    def patch_is_valid(
        self,
        mask: np.ndarray,
        y: int,
        x: int,
        patch_size: int,
        min_fraction: float = 0.10,
    ) -> bool:
        """Whether a sliding window contains enough tissue."""
        roi = mask[y : y + patch_size, x : x + patch_size]
        if roi.size == 0:
            return False
        return float(np.mean(roi)) >= float(min_fraction)

    def overlay_preview(
        self,
        bgr_image: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.35,
    ) -> np.ndarray:
        """Build a mask-overlay preview image."""
        base = bgr_image.copy()
        color_layer = np.zeros_like(base)
        color_layer[mask > 0] = color
        blended = cv2.addWeighted(base, 1.0 - alpha, color_layer, alpha, 0.0)
        return blended
