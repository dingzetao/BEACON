"""Slide reader: single-file import and queued batch-directory import."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.core.constants import SUPPORTED_IMAGE_SUFFIXES


@dataclass
class SlideMeta:
    """Metadata for one pathology slide."""

    path: Path
    width: int
    height: int
    channels: int
    suffix: str
    approx_megapixels: float

    def describe(self) -> str:
        """Return a readable description."""
        return (
            f"{self.path.name} | {self.width}x{self.height} | "
            f"{self.approx_megapixels:.2f} MP | {self.suffix}"
        )


class SlideEngine:
    """
    Core engine for data management and slide import.

    Supports .png / .jpg / .tif / .svs and related formats. For very large
    .svs files, dearray the TMA before import.
    """

    def __init__(self, supported_suffixes: Sequence[str] = SUPPORTED_IMAGE_SUFFIXES) -> None:
        self.supported = {s.lower() for s in supported_suffixes}

    def is_supported(self, path: Path) -> bool:
        """Whether the file extension is supported."""
        return path.suffix.lower() in self.supported

    def collect_paths(self, input_path: str | Path, mode: str = "file") -> List[Path]:
        """
        Collect image paths to analyze.

        Parameters
        ----------
        input_path:
            A single file path or a batch directory.
        mode:
            ``file`` or ``directory``.
        """
        p = Path(input_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if mode == "file":
            if not p.is_file():
                raise FileNotFoundError(f"Expected a file, got: {p}")
            if not self.is_supported(p):
                raise ValueError(
                    f"Unsupported extension {p.suffix}; supported: {sorted(self.supported)}"
                )
            if p.suffix.lower() == ".svs":
                # OpenCV support for some SVS files is limited; still allow a read attempt.
                pass
            return [p]
        if not p.is_dir():
            raise NotADirectoryError(str(p))
        files = sorted(
            [
                f
                for f in p.iterdir()
                if f.is_file() and self.is_supported(f)
            ]
        )
        if not files:
            raise FileNotFoundError(f"No recognized images in directory: {p}")
        return files

    def read_bgr(self, path: Path) -> np.ndarray:
        """Read an image as BGR."""
        path = Path(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read image file: {path}")
        return image

    def read_rgb(self, path: Path) -> np.ndarray:
        """Read an image as RGB."""
        bgr = self.read_bgr(path)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def inspect(self, path: Path) -> SlideMeta:
        """Parse and return slide metadata."""
        bgr = self.read_bgr(path)
        h, w = bgr.shape[:2]
        c = 1 if bgr.ndim == 2 else bgr.shape[2]
        return SlideMeta(
            path=Path(path),
            width=int(w),
            height=int(h),
            channels=int(c),
            suffix=Path(path).suffix.lower(),
            approx_megapixels=float(w * h) / 1.0e6,
        )

    def estimate_patch_grid(
        self,
        width: int,
        height: int,
        patch_size: int,
        stride: int,
    ) -> Tuple[int, int, int]:
        """
        Estimate the sliding-window grid size.

        Returns
        -------
        (rows, cols, total_windows)
        """
        if patch_size <= 0 or stride <= 0:
            raise ValueError("patch_size and stride must be positive")
        rows = max(0, (height - patch_size) // stride)
        cols = max(0, (width - patch_size) // stride)
        # Matches the inference loop: enumerate(range(0, dim - patch_size, stride))
        return rows, cols, rows * cols

    def save_thumbnail(
        self,
        path: Path,
        out_path: Path,
        max_side: int = 512,
    ) -> Path:
        """Write a thumbnail for the UI preview and reports."""
        img = self.read_bgr(path)
        h, w = img.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return out_path

    def iter_batch(self, paths: Iterable[Path]) -> Iterable[Tuple[int, Path, SlideMeta]]:
        """Iterate batch jobs in order, with metadata."""
        for idx, path in enumerate(paths):
            yield idx, path, self.inspect(path)
