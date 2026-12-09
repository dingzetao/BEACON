"""Dense heatmap renderer: a continuous spatial density field matching the GUI Dense Plot."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.mpl_fonts import chinese_font_properties, configure_matplotlib_fonts
from src.visualization.overlay import blend_overlay, colorize_heatmap
from src.visualization.palettes import resolve_cmap

configure_matplotlib_fonts()


class DenseHeatmapVisualizer:
    """
    Rendering core of the linked dual-view spatial visualization.

    Back-projects sliding-window abundances into a continuous, seamless 2D
    Dense Heatmap / Dense Plot rather than discrete sparse dots.
    """

    def __init__(self, palette: str = "Jet", alpha: float = 0.45) -> None:
        self.palette = palette
        self.alpha = float(alpha)

    def set_palette(self, name: str) -> None:
        """Switch palette: Jet / Turbo / Viridis / Inferno."""
        self.palette = name

    def set_alpha(self, alpha: float) -> None:
        """Set overlay opacity."""
        self.alpha = float(np.clip(alpha, 0.0, 1.0))

    def render_figure(
        self,
        heatmap: np.ndarray,
        title: str,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> plt.Figure:
        """Draw a Dense Plot figure."""
        configure_matplotlib_fonts()
        fp = chinese_font_properties()
        fig, ax = plt.subplots(figsize=(10, 8))
        cmap = resolve_cmap(self.palette)
        im = ax.imshow(heatmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Predicted dense spatial abundance", fontproperties=fp)
        ax.set_title(title, fontproperties=fp)
        ax.set_xlabel("Dense grid X", fontproperties=fp)
        ax.set_ylabel("Dense grid Y", fontproperties=fp)
        fig.tight_layout()
        return fig

    def save_all(
        self,
        heatmap: np.ndarray,
        rgb_image: np.ndarray,
        save_stem: Path,
        title: Optional[str] = None,
    ) -> Dict[str, Path]:
        """
        Export npy / png / pdf / overlay.

        Returns a dictionary of output paths.
        """
        save_stem = Path(save_stem)
        save_stem.parent.mkdir(parents=True, exist_ok=True)
        npy_path = Path(str(save_stem) + ".npy")
        png_path = Path(str(save_stem) + "_dense_heatmap.png")
        pdf_path = Path(str(save_stem) + "_dense_heatmap.pdf")
        overlay_path = Path(str(save_stem) + "_overlay.png")

        np.save(str(npy_path), heatmap)
        fig = self.render_figure(heatmap, title=title or save_stem.name)
        fig.savefig(str(png_path), dpi=150)
        fig.savefig(str(pdf_path))
        plt.close(fig)

        overlay = blend_overlay(
            rgb_he=rgb_image,
            heatmap=heatmap,
            alpha=self.alpha,
            palette=self.palette,
        )
        plt.imsave(str(overlay_path), overlay)

        # Also export a colorized dense RGB so the right pane can load quickly.
        rgb_heat = colorize_heatmap(heatmap, palette=self.palette)
        rgb_path = Path(str(save_stem) + "_dense_rgb.png")
        plt.imsave(str(rgb_path), rgb_heat)

        return {
            "npy": npy_path,
            "png": png_path,
            "pdf": pdf_path,
            "overlay": overlay_path,
            "dense_rgb": rgb_path,
        }

    def pointer_probe(
        self,
        heatmap: np.ndarray,
        grid_y: int,
        grid_x: int,
        stride: int,
        patch_size: int,
    ) -> Dict[str, float]:
        """
        Interactive ROI abundance probe: return physical coordinates and abundance.

        Physical coordinates approximate the window-center pixel.
        """
        gy = int(np.clip(grid_y, 0, heatmap.shape[0] - 1))
        gx = int(np.clip(grid_x, 0, heatmap.shape[1] - 1))
        value = float(heatmap[gy, gx]) if np.isfinite(heatmap[gy, gx]) else float("nan")
        px = gx * stride + patch_size // 2
        py = gy * stride + patch_size // 2
        return {
            "grid_x": float(gx),
            "grid_y": float(gy),
            "pixel_x": float(px),
            "pixel_y": float(py),
            "abundance": value,
        }
