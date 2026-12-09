"""Slide metadata summary: resolution, window count, tissue coverage, and related fields."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.preprocessing.slide_engine import SlideEngine, SlideMeta
from src.preprocessing.tissue_mask import TissueMaskEngine, TissueMaskStats


@dataclass
class SlideAnalytics:
    """Combined metadata shown in the UI."""

    slide: SlideMeta
    mask_stats: TissueMaskStats
    grid_rows: int
    grid_cols: int
    total_windows: int
    estimated_valid_windows: int
    microns_per_pixel: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dictionary."""
        payload = {
            "path": str(self.slide.path),
            "name": self.slide.path.name,
            "width": self.slide.width,
            "height": self.slide.height,
            "megapixels": self.slide.approx_megapixels,
            "coverage_ratio": self.mask_stats.coverage_ratio,
            "gray_threshold": self.mask_stats.threshold_used,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "total_windows": self.total_windows,
            "estimated_valid_windows": self.estimated_valid_windows,
            "microns_per_pixel": self.microns_per_pixel,
        }
        return payload

    def panel_text(self) -> str:
        """Multi-line text for the control panel."""
        mpp = (
            f"{self.microns_per_pixel:.3f} um/px"
            if self.microns_per_pixel is not None
            else "not provided"
        )
        return (
            f"File: {self.slide.path.name}\n"
            f"Resolution: {self.slide.width} x {self.slide.height} px\n"
            f"Physical resolution: {mpp}\n"
            f"Sliding-window grid: {self.grid_rows} x {self.grid_cols} "
            f"({self.total_windows} windows)\n"
            f"Estimated valid tissue windows: {self.estimated_valid_windows}\n"
            f"{self.mask_stats.describe()}"
        )


class MetadataAssembler:
    """Assemble slide analytics for the front end."""

    def __init__(
        self,
        slide_engine: Optional[SlideEngine] = None,
        mask_engine: Optional[TissueMaskEngine] = None,
    ) -> None:
        self.slide_engine = slide_engine or SlideEngine()
        self.mask_engine = mask_engine or TissueMaskEngine()

    def analyze(
        self,
        path: Path,
        patch_size: int,
        stride: int,
        gray_threshold: int,
        mask_min_fraction: float,
        microns_per_pixel: Optional[float] = None,
    ) -> SlideAnalytics:
        """Fully analyze one slide."""
        meta = self.slide_engine.inspect(path)
        bgr = self.slide_engine.read_bgr(path)
        mask, stats = self.mask_engine.build_mask(bgr, gray_threshold=gray_threshold)
        rows, cols, total = self.slide_engine.estimate_patch_grid(
            meta.width, meta.height, patch_size, stride
        )
        valid = 0
        for i in range(rows):
            y = i * stride
            for j in range(cols):
                x = j * stride
                if self.mask_engine.patch_is_valid(
                    mask, y, x, patch_size, min_fraction=mask_min_fraction
                ):
                    valid += 1
        return SlideAnalytics(
            slide=meta,
            mask_stats=stats,
            grid_rows=rows,
            grid_cols=cols,
            total_windows=total,
            estimated_valid_windows=valid,
            microns_per_pixel=microns_per_pixel,
        )
