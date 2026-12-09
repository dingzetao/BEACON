"""Background worker thread: an async queue so the main UI never freezes."""

from __future__ import annotations

import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from src.core.config import SystemConfig
from src.core.logging_hub import GlobalLogger
from src.inference.dense_pipeline import DenseInferencePipeline, DenseInferenceResult
from src.preprocessing.batch_queue import BatchQueue, QueueItemStatus
from src.preprocessing.slide_engine import SlideEngine
from src.reporting.exporters import ScientificExporter
from src.visualization.dense_heatmap import DenseHeatmapVisualizer


FinishCallback = Callable[[], None]


@dataclass
class JobState:
    """Job state polled by the GUI."""

    status: str = "idle"
    progress: float = 0.0
    message: str = ""
    run_dir: Optional[str] = None
    results: List[dict] = field(default_factory=list)
    error: str = ""
    logs: List[str] = field(default_factory=list)


class InferenceWorker:
    """Manager for the asynchronous inference worker thread."""

    def __init__(self, config: SystemConfig, logger: GlobalLogger) -> None:
        self.config = config
        self.logger = logger
        self.state = JobState()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        """Whether a job is running."""
        return self.state.status == "running"

    def start(self) -> None:
        """Start a background job."""
        if self.busy:
            raise RuntimeError("Another inference job is already running")
        self.state = JobState(status="running", message="Job queued…")
        self._thread = threading.Thread(target=self._run_safe, daemon=True)
        self._thread.start()

    def _run_safe(self) -> None:
        try:
            self._run()
            with self._lock:
                self.state.status = "success"
                self.state.progress = 1.0
                self.state.message = "Complete"
        except Exception as exc:
            tb = traceback.format_exc()
            self.logger.error("%s\n%s", exc, tb)
            with self._lock:
                self.state.status = "failed"
                self.state.error = str(exc)
                self.state.message = f"Failed: {exc}"

    def _run(self) -> None:
        cfg = self.config
        cfg.ensure_directories()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = cfg.output_dir / f"run_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_json(run_dir / "run_config.json")
        with self._lock:
            self.state.run_dir = str(run_dir)

        engine = SlideEngine()
        paths = engine.collect_paths(cfg.input_path, mode=cfg.input_mode)
        queue = BatchQueue.from_paths(paths)
        pipeline = DenseInferencePipeline(cfg, logger=self.logger)
        pipeline.set_progress_callback(self._on_progress)
        visualizer = DenseHeatmapVisualizer(palette=cfg.palette, alpha=cfg.overlay_alpha)
        sci = ScientificExporter()

        all_rows: List[dict] = []
        for item in queue.items:
            queue.mark(item.index, QueueItemStatus.RUNNING)
            image_path = item.path
            self.logger.info("Start processing: %s", image_path.name)
            thumb = engine.save_thumbnail(image_path, run_dir / f"{image_path.stem}_thumb.jpg")
            results = pipeline.run_image(image_path)
            for res in results:
                stem = run_dir / f"{image_path.stem}_{res.target}"
                rgb_full = engine.read_rgb(image_path)
                paths_out = visualizer.save_all(
                    heatmap=res.heatmap,
                    rgb_image=rgb_full,
                    save_stem=stem,
                    title=f"{image_path.stem} | {res.target} Dense Plot",
                )
                # Lightweight preview for the GUI (full-resolution overlays can drop the connection).
                preview_path = Path(str(stem) + "_preview.png")
                try:
                    import cv2
                    import numpy as np
                    from src.visualization.overlay import blend_overlay

                    thumb_bgr = cv2.imread(str(thumb), cv2.IMREAD_COLOR)
                    if thumb_bgr is not None:
                        thumb_rgb = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2RGB)
                        prev = blend_overlay(
                            rgb_he=thumb_rgb,
                            heatmap=res.heatmap,
                            alpha=float(cfg.overlay_alpha),
                            palette=str(cfg.palette),
                        )
                        cv2.imwrite(str(preview_path), cv2.cvtColor(prev, cv2.COLOR_RGB2BGR))
                except Exception as exc:
                    self.logger.warning("Preview image failed: %s", exc)
                    preview_path = Path(paths_out.get("overlay", paths_out["png"]))

                sci.export_patch_table(
                    heatmap=res.heatmap,
                    csv_path=stem.with_suffix(".csv"),
                    target=res.target,
                )
                row = {
                    "image_id": image_path.stem,
                    "image_path": str(image_path),
                    "target": res.target,
                    "mean_abundance": res.mean_abundance,
                    "n_valid_patches": res.n_valid_patches,
                    "thumbnail": str(thumb),
                    "heatmap_png": str(paths_out["png"]),
                    "heatmap_npy": str(paths_out["npy"]),
                    "overlay_png": str(paths_out.get("overlay", "")),
                    "dense_rgb_png": str(paths_out.get("dense_rgb", "")),
                    "preview_png": str(preview_path),
                }
                all_rows.append(row)
                with self._lock:
                    self.state.results.append(row)

            queue.mark(item.index, QueueItemStatus.SUCCESS, "dense inference complete")
            if results:
                queue.set_abundance(item.index, results[0].mean_abundance)
        sci.export_summary(all_rows, run_dir / "summary.csv")
        self.logger.info("All jobs finished, output directory: %s", run_dir)

    def _on_progress(self, progress: float, message: str) -> None:
        with self._lock:
            self.state.progress = float(progress)
            self.state.message = message

    def snapshot(self) -> JobState:
        """Return a copy of the current state."""
        with self._lock:
            return JobState(
                status=self.state.status,
                progress=self.state.progress,
                message=self.state.message,
                run_dir=self.state.run_dir,
                results=list(self.state.results),
                error=self.state.error,
                logs=self.logger.recent(200),
            )
