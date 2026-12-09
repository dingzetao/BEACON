"""Hints and downsampled previews for large slides and SVS files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.core.exceptions import SlideIOError


@dataclass
class LargeSlideHint:
    """Advice for handling an oversized slide."""

    path: Path
    width: int
    height: int
    recommend_dearray: bool
    message: str


class SvsAdapter:
    """
    Safe read strategy for .svs and very large TIF files.

    A full multi-resolution pyramid can be read through OpenSlide. Without
    OpenSlide this module falls back to OpenCV and, on failure, tells the
    user to dearray the TMA first.
    """

    def __init__(self, megapixel_warn: float = 200.0) -> None:
        self.megapixel_warn = float(megapixel_warn)

    def probe(self, path: Path) -> LargeSlideHint:
        """Probe slide size and return a recommendation."""
        path = Path(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            # Try OpenSlide.
            dims = self._openslide_dims(path)
            if dims is None:
                raise SlideIOError(
                    f"Cannot read {path.name} directly. For .svs/.ndpi, "
                    "dearray the TMA and import core images."
                )
            w, h = dims
            mp = (w * h) / 1e6
            return LargeSlideHint(
                path=path,
                width=w,
                height=h,
                recommend_dearray=path.suffix.lower() in {".svs", ".ndpi"} or mp > self.megapixel_warn,
                message=self._msg(path, w, h, mp),
            )
        h, w = image.shape[:2]
        mp = (w * h) / 1e6
        return LargeSlideHint(
            path=path,
            width=w,
            height=h,
            recommend_dearray=mp > self.megapixel_warn,
            message=self._msg(path, w, h, mp),
        )

    def _msg(self, path: Path, w: int, h: int, mp: float) -> str:
        base = f"{path.name}: {w}x{h} ({mp:.1f} MP)"
        if mp > self.megapixel_warn:
            return base + " — crop an ROI/TMA core before import to avoid running out of memory."
        return base + " — ready for dense inference."

    def _openslide_dims(self, path: Path) -> Optional[Tuple[int, int]]:
        try:
            import openslide  # type: ignore
        except ImportError:
            return None
        try:
            slide = openslide.OpenSlide(str(path))
            w, h = slide.dimensions
            slide.close()
            return int(w), int(h)
        except Exception:
            return None

    def downsample_preview(self, path: Path, max_side: int = 1024) -> np.ndarray:
        """Build a downsampled preview (RGB)."""
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SlideIOError(f"Preview read failed: {path}")
        h, w = image.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale < 1.0:
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
