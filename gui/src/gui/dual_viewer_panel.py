"""Dual viewer: thumbnail H&E overlaid with a Dense Plot, plus hover/ROI abundance readout."""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from src.core.config import SystemConfig
from src.visualization.dual_viewer import DualViewerState
from src.visualization.overlay import blend_overlay, colorize_heatmap, roi_mean_abundance


class DualViewerPanel:
    """Linked dual view and interactive probing (overlay by default, same look as v1)."""

    def __init__(self, config: SystemConfig, preview_max_side: int = 768) -> None:
        self.config = config
        self.state = DualViewerState(
            palette=config.palette,
            alpha=config.overlay_alpha,
        )
        self.preview_max_side = int(preview_max_side)
        # Default overlay: Alpha and palette take effect immediately (v1 behavior).
        self.view_mode: str = "overlay"
        self._source_image: Optional[Path] = None
        self._rgb_cache: Optional[np.ndarray] = None
        self._precomputed: Dict[str, Dict[str, str]] = {}
        self._live_dir = config.output_dir / "_live_view"
        self._live_dir.mkdir(parents=True, exist_ok=True)
        self._display_right = self._live_dir / "display_right.png"
        self._display_left = self._live_dir / "display_left.jpg"
        self._display_shape: Optional[Tuple[int, int]] = None
        self._last_sig: str = ""
        self._render_lock = threading.Lock()
        self._render_thread: Optional[threading.Thread] = None
        self._pending_render: Optional[Tuple[str, Optional[Callable[[Optional[str]], None]]]] = None
        self._file_seq = 0
        self._roi_start: Optional[Tuple[float, float]] = None

    def bind_result_row(self, row: dict) -> None:
        thumb = row.get("thumbnail")
        src = thumb or row.get("image_path")
        if src:
            self._source_image = Path(str(src))
            self.state.he_image_path = str(thumb or src)
            self._rgb_cache = None
        target = str(row.get("target"))
        npy = row.get("heatmap_npy")
        if npy and Path(npy).is_file():
            self.state.load_heatmap(target, Path(npy))
        self._precomputed[target] = {
            "overlay": str(row.get("overlay_png") or ""),
            "heatmap": str(row.get("heatmap_png") or ""),
            "dense_rgb": str(row.get("dense_rgb_png") or ""),
            "preview": str(row.get("preview_png") or ""),
            "npy": str(npy or ""),
        }
        if target and self.state.active_heatmap() is None:
            self.state.switch_target(target)

    def on_palette_change(self, name: str) -> None:
        self.state.palette = name
        self.config.palette = name

    def on_alpha_change(self, alpha: float) -> None:
        self.state.alpha = float(alpha)
        self.config.overlay_alpha = float(alpha)

    def on_target_change(self, target: str) -> None:
        self.state.switch_target(target)

    def on_view_mode_change(self, mode: str) -> None:
        self.view_mode = "dense" if mode == "dense" else "overlay"

    def _stage_local(self, src: Path, dst: Path) -> str:
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(str(src), str(dst))
            dst.touch()
        except Exception:
            return str(src.resolve())
        return str(dst.resolve())

    def left_image(self) -> Optional[str]:
        path = self.state.he_image_path
        if not path or not Path(path).is_file():
            return None
        return self._stage_local(Path(path), self._display_left)

    def _load_rgb_preview(self) -> Optional[np.ndarray]:
        """Thumbnail-scale RGB (longest side capped) so the overlay stays small in memory."""
        if self._rgb_cache is not None:
            return self._rgb_cache
        path = self._source_image
        if path is None or not path.is_file():
            if self.state.he_image_path and Path(self.state.he_image_path).is_file():
                path = Path(self.state.he_image_path)
            else:
                return None
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        scale = min(1.0, float(self.preview_max_side) / float(max(h, w)))
        if scale < 1.0:
            bgr = cv2.resize(
                bgr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        self._rgb_cache = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._rgb_cache

    def _next_right_path(self) -> Path:
        """Write a new filename each render so the browser/NiceGUI cache does not ignore Alpha/palette."""
        self._file_seq += 1
        path = self._live_dir / f"display_right_{self._file_seq:04d}.png"
        self._display_right = path
        # Keep only the latest 3 files.
        old = sorted(self._live_dir.glob("display_right_*.png"))
        for p in old[:-3]:
            try:
                p.unlink()
            except OSError:
                pass
        return path

    def render_right_view(self, force: bool = False, mode: Optional[str] = None) -> Optional[str]:
        """
        Render the right pane.

        - overlay (default): thumbnail H&E plus Dense overlay; Alpha and palette apply
        - dense: colorized heatmap only
        """
        mode = mode or self.view_mode
        heat = self.state.active_heatmap()
        if heat is None:
            for t, meta in self._precomputed.items():
                npy = meta.get("npy") or ""
                if npy and Path(npy).is_file():
                    self.state.load_heatmap(t, Path(npy))
                    self.state.switch_target(t)
                    heat = self.state.active_heatmap()
                    break
        if heat is None:
            return None

        sig = (
            f"{self.state.active_target}|{self.state.palette}|{self.state.alpha:.3f}|"
            f"{mode}|{heat.shape}"
        )
        if (not force) and sig == self._last_sig and self._display_right.is_file():
            return str(self._display_right.resolve())

        with self._render_lock:
            if mode == "overlay":
                rgb = self._load_rgb_preview()
                if rgb is None:
                    return None
                img = blend_overlay(
                    rgb_he=rgb,
                    heatmap=heat,
                    alpha=float(self.state.alpha),
                    palette=str(self.state.palette),
                )
            else:
                img = colorize_heatmap(heat, palette=str(self.state.palette))
                h, w = img.shape[:2]
                scale = min(4.0, float(self.preview_max_side) / float(max(h, w, 1)))
                if scale != 1.0:
                    img = cv2.resize(
                        img,
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_NEAREST,
                    )
            out = self._next_right_path()
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out), bgr)
            self._display_shape = (img.shape[0], img.shape[1])
            self._last_sig = sig
        return str(out.resolve())

    def render_right_view_async(
        self,
        on_done: Optional[Callable[[Optional[str]], None]] = None,
        mode: Optional[str] = None,
    ) -> Optional[str]:
        """Render asynchronously. If busy, keep the latest request (latest-wins) so Alpha drags are not dropped."""
        mode = mode or self.view_mode
        quick = (
            str(self._display_right.resolve())
            if self._display_right.is_file()
            else None
        )

        def _job(job_mode: str, cb: Optional[Callable[[Optional[str]], None]]) -> None:
            try:
                path = self.render_right_view(force=True, mode=job_mode)
            except Exception:
                path = quick
            if cb is not None:
                cb(path)
            # If a newer request arrived, keep going.
            pending = None
            with self._render_lock:
                pending = self._pending_render
                self._pending_render = None
            if pending is not None:
                p_mode, p_cb = pending
                t = threading.Thread(target=_job, args=(p_mode, p_cb), daemon=True)
                self._render_thread = t
                t.start()

        if self._render_thread is not None and self._render_thread.is_alive():
            with self._render_lock:
                self._pending_render = (mode, on_done)
            return quick

        self._render_thread = threading.Thread(
            target=_job, args=(mode, on_done), daemon=True
        )
        self._render_thread.start()
        return quick

    def _display_hw(self) -> Tuple[int, int]:
        if self._display_shape is not None:
            return self._display_shape
        if self._display_right.is_file():
            im = cv2.imread(str(self._display_right), cv2.IMREAD_COLOR)
            if im is not None:
                self._display_shape = (im.shape[0], im.shape[1])
                return self._display_shape
        heat = self.state.active_heatmap()
        if heat is not None:
            return heat.shape[0], heat.shape[1]
        return 1, 1

    def _xy_to_grid(self, image_x: float, image_y: float) -> Optional[Tuple[int, int]]:
        heat = self.state.active_heatmap()
        if heat is None:
            return None
        dh, dw = self._display_hw()
        if dw <= 0 or dh <= 0:
            return None
        gx = int(np.clip(image_x / dw * heat.shape[1], 0, heat.shape[1] - 1))
        gy = int(np.clip(image_y / dh * heat.shape[0], 0, heat.shape[0] - 1))
        return gy, gx

    def probe_display(self, image_x: float, image_y: float) -> str:
        """Hover text: display coordinates, grid index, pixel location, and abundance."""
        mapped = self._xy_to_grid(image_x, image_y)
        if mapped is None:
            return "Abundance readout: no Dense Plot data (run inference first)"
        gy, gx = mapped
        detail = self.state.update_readout(
            gy, gx, stride=self.config.stride, patch_size=self.config.patch_size
        )
        return (
            f"Abundance readout: display({image_x:.0f},{image_y:.0f}) | "
            f"grid({gy},{gx}) | {detail}"
        )

    def roi_svg(self, x0: float, y0: float, x1: float, y1: float) -> str:
        xa, xb = sorted((float(x0), float(x1)))
        ya, yb = sorted((float(y0), float(y1)))
        return (
            f'<rect x="{xa:.1f}" y="{ya:.1f}" width="{max(1.0, xb - xa):.1f}" '
            f'height="{max(1.0, yb - ya):.1f}" fill="rgba(0,255,0,0.12)" '
            f'stroke="lime" stroke-width="2" />'
        )

    def roi_begin(self, image_x: float, image_y: float) -> str:
        self._roi_start = (float(image_x), float(image_y))
        return (
            f"ROI: start at display ({image_x:.0f}, {image_y:.0f}); "
            "release to finish the box"
        )

    def roi_end(self, image_x: float, image_y: float) -> Tuple[str, str]:
        if self._roi_start is None:
            self._roi_start = (float(image_x), float(image_y))
            return self.roi_begin(image_x, image_y), ""
        x0, y0 = self._roi_start
        self._roi_start = None
        svg = self.roi_svg(x0, y0, image_x, image_y)
        a = self._xy_to_grid(x0, y0)
        b = self._xy_to_grid(image_x, image_y)
        heat = self.state.active_heatmap()
        if a is None or b is None or heat is None:
            return "ROI: no valid Dense Plot", svg
        (gy0, gx0), (gy1, gx1) = a, b
        mean_v, n = roi_mean_abundance(heat, gy0, gx0, gy1, gx1)
        if n == 0:
            text = "ROI: no valid abundance inside Tumor Core"
        else:
            text = (
                f"ROI Tumor Core: grid[({gy0},{gx0})-({gy1},{gx1})] "
                f"mean={mean_v:.4f} (n={n})"
            )
        self.state.roi_text = text
        return text, svg

    def right_image(self) -> Optional[str]:
        return self.render_right_view(force=False, mode=self.view_mode)
