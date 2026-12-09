"""NiceGUI main window: unified shell for the five functional modules."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from src.core.config import SystemConfig
from src.core.constants import (
    PALETTE_NAMES,
    SOFTWARE_FULL_NAME,
    SOFTWARE_SHORT_NAME,
    TARGET_TAM,
    TARGET_TUMOR,
)
from src.core.hardware import HardwareProbe
from src.core.logging_hub import GlobalLogger
from src.gui.control_panel import ControlPanelController
from src.gui.dual_viewer_panel import DualViewerPanel
from src.gui.log_console import LiveLogConsole
from src.gui.status_bar import StatusBarModel
from src.inference.worker import InferenceWorker
from src.models.checkpoint_hub import CheckpointHub
from src.preprocessing.metadata import MetadataAssembler


class MainWindow:
    """
    Browser/server front end.

    The server runs on a Linux GPU cluster; the client is a desktop-style
    interaction in the browser.
    """

    def __init__(
        self,
        cfg: SystemConfig,
        probe: HardwareProbe,
        hub: CheckpointHub,
        logger: GlobalLogger,
    ) -> None:
        self.cfg = cfg
        self.probe = probe
        self.hub = hub
        self.logger = logger
        self.controls = ControlPanelController(cfg, probe, hub)
        self.dual = DualViewerPanel(cfg)
        self.console = LiveLogConsole(logger)
        self.worker = InferenceWorker(cfg, logger)
        self.meta = MetadataAssembler()
        self._meta_text: str = "Slide metadata has not been analyzed yet"
        self._status = StatusBarModel(gpu_text=probe.primary_summary())
        self._last_result_n = 0
        self._last_clinical_n = 0
        self._last_view_sig = ""
        self._pending_right_image: Optional[str] = None

    def bind_and_run(self, host: str = "0.0.0.0", port: int = 8088) -> None:
        """Build the UI and start the NiceGUI server."""
        from nicegui import ui

        ui.page_title(SOFTWARE_SHORT_NAME)
        ui.colors(primary="#1f4e79")

        with ui.header().classes("items-center justify-between"):
            ui.label(SOFTWARE_FULL_NAME).classes("text-h6")
            gpu_label = ui.label(self._status.gpu_text).classes("text-xs")

        with ui.row().classes("w-full items-stretch no-wrap gap-4 p-4"):
            with ui.column().classes("w-1/3 min-w-[340px] gap-2"):
                ui.label("1. Data management and slide import").classes("text-h6")
                mode = ui.select(
                    {"file": "Single WSI/TMA core", "directory": "Batch directory queue"},
                    value=self.cfg.input_mode,
                    label="Import mode",
                ).classes("w-full")
                path_in = ui.input(
                    "Server path (recommended; avoids uploading a huge WSI in the browser)",
                    value=self.cfg.input_path,
                ).classes("w-full")
                thr = ui.slider(min=100, max=250, value=self.cfg.gray_threshold, step=1)
                ui.label().bind_text_from(thr, "value", lambda v: f"Tissue mask threshold: {v}")
                ui.button(
                    "Parse metadata",
                    on_click=lambda: self._on_analyze_meta(
                        path_in.value, mode.value, int(thr.value), meta_label
                    ),
                )
                meta_label = ui.markdown(self._meta_text).classes("text-sm")

                ui.separator()
                ui.label("2. Hardware and model management").classes("text-h6")
                device = ui.select(
                    {"auto": "auto", "cuda": "cuda", "cpu": "cpu"},
                    value=self.cfg.device_mode,
                    label="Compute device",
                )
                ckpt_label = ui.markdown(self.controls.checkpoint_text()).classes("text-sm")
                mock = ui.checkbox("Offline Mock/Demo cache mode", value=self.cfg.mock_demo_mode)
                ui.button(
                    "Refresh checkpoints / GPU",
                    on_click=lambda: self._refresh_hw(gpu_label, ckpt_label),
                )

                ui.separator()
                ui.label("Inference hyperparameters").classes("text-subtitle1")
                # Explicit labels plus full-width controls so Quasar does not
                # truncate Patch_size / Batch_size to "Pa...".
                with ui.grid(columns=2).classes("w-full gap-2"):
                    with ui.column().classes("w-full gap-0"):
                        ui.label("Patch_size").classes("text-xs text-grey-8")
                        patch = ui.select(
                            {128: "128", 224: "224"},
                            value=self.cfg.patch_size,
                        ).classes("w-full").props("dense outlined")
                    with ui.column().classes("w-full gap-0"):
                        ui.label("Stride").classes("text-xs text-grey-8")
                        stride = ui.number(
                            value=self.cfg.stride, min=32, max=512, step=16
                        ).classes("w-full").props("dense outlined")
                    with ui.column().classes("w-full gap-0"):
                        ui.label("k_neighbors").classes("text-xs text-grey-8")
                        knn = ui.number(
                            value=self.cfg.k_neighbors, min=1, max=32, step=1
                        ).classes("w-full").props("dense outlined")
                    with ui.column().classes("w-full gap-0"):
                        ui.label("Batch_size").classes("text-xs text-grey-8")
                        bs = ui.number(
                            value=self.cfg.batch_size, min=1, max=256, step=1
                        ).classes("w-full").props("dense outlined")
                en_t = ui.checkbox("Tumor_EGFR dense abundance", value=True)
                en_m = ui.checkbox("Mac_EREG dense abundance", value=True)

                ui.separator()
                ui.label("3. Run spatial topology inference").classes("text-h6")
                progress = ui.linear_progress(value=0).classes("w-full")
                stage = ui.label("Idle")
                ui.button(
                    "Run BEACON inference",
                    on_click=lambda: self._start(
                        path_in.value,
                        mode.value,
                        device.value,
                        int(patch.value),
                        int(stride.value),
                        int(knn.value),
                        int(bs.value),
                        int(thr.value),
                        bool(en_t.value),
                        bool(en_m.value),
                        bool(mock.value),
                    ),
                ).props("color=primary")

            with ui.column().classes("w-2/3 gap-2"):
                ui.label("4. Linked dual-view spatial visualization and dense heatmap").classes("text-h6")
                with ui.row().classes("w-full gap-2 items-end"):
                    target_sel = ui.select(
                        [TARGET_TUMOR, TARGET_TAM],
                        value=TARGET_TUMOR,
                        label="Dense Plot target",
                    )
                    palette = ui.select(PALETTE_NAMES, value=self.cfg.palette, label="Palette")
                    view_mode = ui.select(
                        {
                            "overlay": "H&E overlay (default; Alpha applies)",
                            "dense": "Dense heatmap only",
                        },
                        value="overlay",
                        label="Right pane mode",
                    ).classes("min-w-[220px]")
                with ui.row().classes("w-full items-center gap-3"):
                    alpha = ui.slider(
                        min=0.1, max=0.9, value=self.cfg.overlay_alpha, step=0.05
                    ).classes("w-full")
                alpha_val = ui.label(
                    f"Alpha={float(self.cfg.overlay_alpha):.2f}"
                ).classes("text-sm")

                with ui.row().classes("w-full gap-2"):
                    with ui.column().classes("w-1/2"):
                        ui.label("H&E").classes("text-caption text-grey-8")
                        left_img = ui.image("").classes("w-full")
                    with ui.column().classes("w-1/2"):
                        ui.label(
                            "Dense Plot overlay (hover for abundance; drag to box-select Tumor Core)"
                        ).classes("text-caption text-grey-8")
                        right_img = ui.interactive_image(
                            "",
                            cross=True,
                            events=["mousemove", "mousedown", "mouseup"],
                        ).classes("w-full")
                right_status = ui.label("Right pane: waiting for inference results…").classes("text-xs text-grey-7")
                readout_lbl = ui.label("Abundance readout: —").classes("text-sm")
                roi_lbl = ui.label("ROI: —").classes("text-sm")

                _mouse_ts = {"t": 0.0}
                _alpha_ts = {"t": 0.0, "pending": False}

                def _set_right_source(path: str) -> None:
                    right_img.set_source(path)

                def _on_mouse(e) -> None:
                    et = getattr(e, "type", "")
                    ix, iy = float(e.image_x), float(e.image_y)
                    if et == "mousemove":
                        now = time.time()
                        # Throttle so mousemove does not flood the WebSocket
                        # (a common cause of connection lost).
                        if now - _mouse_ts["t"] < 0.12:
                            return
                        _mouse_ts["t"] = now
                        readout_lbl.text = self.dual.probe_display(ix, iy)
                        if self.dual._roi_start is not None:
                            x0, y0 = self.dual._roi_start
                            right_img.content = self.dual.roi_svg(x0, y0, ix, iy)
                    elif et == "mousedown":
                        roi_lbl.text = self.dual.roi_begin(ix, iy)
                        right_img.content = self.dual.roi_svg(ix, iy, ix, iy)
                    elif et == "mouseup":
                        text, svg = self.dual.roi_end(ix, iy)
                        roi_lbl.text = text
                        right_img.content = svg

                right_img.on_mouse(_on_mouse)

                def _apply_view(recolor: bool = False) -> None:
                    """Update section 4: H&E on the left; overlay on the right by default."""
                    mode = str(view_mode.value)
                    self.dual.on_view_mode_change(mode)
                    self.dual.on_target_change(str(target_sel.value))
                    self.dual.on_palette_change(str(palette.value))
                    self.dual.on_alpha_change(float(alpha.value))
                    alpha_val.text = f"Alpha={float(alpha.value):.2f}"

                    sig = (
                        f"{target_sel.value}|{palette.value}|{mode}|"
                        f"{float(alpha.value):.3f}|{self._last_result_n}"
                    )
                    if (not recolor) and sig == self._last_view_sig:
                        return
                    self._last_view_sig = sig

                    li = self.dual.left_image()
                    if li:
                        left_img.set_source(li)

                    def _done(path: Optional[str]) -> None:
                        if path:
                            self._pending_right_image = path

                    right_status.text = f"Right pane updating… ({mode})"
                    # Always blend/colorize on the fly; do not load full-resolution *_overlay.png.
                    self.dual.render_right_view_async(on_done=_done, mode=mode)

                target_sel.on_value_change(lambda _: _apply_view(recolor=True))
                view_mode.on_value_change(lambda _: _apply_view(recolor=True))
                palette.on_value_change(lambda _: _apply_view(recolor=True))

                def _on_alpha(_: object = None) -> None:
                    alpha_val.text = f"Alpha={float(alpha.value):.2f}"
                    # Redraw only in overlay mode; Alpha has no visual effect on a pure heatmap.
                    if str(view_mode.value) != "overlay":
                        return
                    now = time.time()
                    _alpha_ts["pending"] = True
                    # Light debounce so dragging the slider does not start a thread every frame.
                    if now - _alpha_ts["t"] < 0.15:
                        return
                    _alpha_ts["t"] = now
                    _alpha_ts["pending"] = False
                    _apply_view(recolor=True)

                alpha.on_value_change(_on_alpha)

                def _refresh_dense() -> None:
                    self._last_view_sig = ""
                    _apply_view(recolor=True)

                ui.button("Refresh right pane", on_click=_refresh_dense).props("dense flat")

                ui.separator()
                ui.label("5. Clinical risk assessment and report export").classes("text-h6")
                clinical_md = ui.markdown(
                    "Waiting for inference: CR / PR / SD / PD probabilities will be estimated "
                    "from the in-house cohort, and a bar chart will be shown."
                ).classes("text-sm")
                bor_chart_img = ui.image("").classes("w-full max-w-xl")
                result_box = ui.column().classes("w-full")
                log_area = ui.textarea(value="(no logs yet)").classes("w-full").props("readonly rows=10")

                _last_log_n = {"n": 0}

                def _tick() -> None:
                    # Debounce tail: redraw the overlay once after the slider stops.
                    if _alpha_ts.get("pending") and str(view_mode.value) == "overlay":
                        if time.time() - _alpha_ts["t"] >= 0.15:
                            _alpha_ts["pending"] = False
                            _alpha_ts["t"] = time.time()
                            _apply_view(recolor=True)

                    if self._pending_right_image:
                        _set_right_source(self._pending_right_image)
                        right_status.text = (
                            f"Right pane: {self.dual.view_mode} | "
                            f"{self.dual.state.active_target} | "
                            f"Alpha={self.dual.state.alpha:.2f} | {self.dual.state.palette}"
                        )
                        self._pending_right_image = None

                    snap = self.worker.snapshot()
                    progress.value = snap.progress
                    stage.text = snap.message or snap.status
                    # Update logs/GPU less often to reduce UI load.
                    if len(snap.logs) != _last_log_n["n"]:
                        _last_log_n["n"] = len(snap.logs)
                        log_area.value = "\n".join(snap.logs[-80:]) if snap.logs else self.console.text()
                    if snap.status in ("running", "idle") or len(snap.results) != self._last_result_n:
                        gpu_label.text = self.probe.primary_summary()

                    if snap.results and len(snap.results) != self._last_result_n:
                        self._last_result_n = len(snap.results)
                        # Bind only the latest results and open the preview quickly;
                        # do not redraw at full resolution.
                        for r in snap.results[-4:]:
                            self.dual.bind_result_row(r)
                        self._last_view_sig = ""
                        _apply_view(recolor=False)
                        result_box.clear()
                        with result_box:
                            for r in snap.results[-8:]:
                                ui.label(
                                    f"{r['image_id']} | {r['target']} | "
                                    f"mean={float(r['mean_abundance']):.4f} | "
                                    f"patches={r['n_valid_patches']}"
                                )
                            if snap.run_dir:
                                ui.label(f"Output directory: {snap.run_dir}").classes("text-xs")

                    if snap.clinical_reports and len(snap.clinical_reports) != self._last_clinical_n:
                        self._last_clinical_n = len(snap.clinical_reports)
                        last_c = snap.clinical_reports[-1]
                        md = str(last_c.get("panel_markdown") or "")
                        pdf = last_c.get("report_pdf")
                        chart = last_c.get("bor_chart_png")
                        if pdf:
                            md += f"\n\nReport PDF: `{pdf}`"
                        clinical_md.content = md
                        if chart and Path(str(chart)).is_file():
                            # Copy into live_view so a query string does not break loading.
                            staged = self.dual._stage_local(
                                Path(str(chart)),
                                self.dual._live_dir / "display_bor.png",
                            )
                            bor_chart_img.set_source("")
                            bor_chart_img.set_source(staged)

                ui.timer(0.8, _tick)

        self.logger.info("Main window bound, listening on %s:%s", host, port)
        # Longer reconnect window; a burst of image loads follows the end of inference.
        ui.run(
            host=host,
            port=port,
            reload=False,
            show=False,
            reconnect_timeout=30.0,
        )

    def _refresh_hw(self, gpu_label, ckpt_label) -> None:
        gpu_label.text = self.probe.primary_summary()
        ckpt_label.content = self.controls.checkpoint_text()

    def _on_analyze_meta(self, path: str, mode: str, thr: int, label) -> None:
        """Parse metadata for one slide or every sample in a batch directory."""
        try:
            paths = self.meta.slide_engine.collect_paths(path, mode=mode)
            blocks = [f"**{len(paths)} sample(s)** (mode={mode})", ""]
            for idx, p in enumerate(paths, 1):
                analytics = self.meta.analyze(
                    p,
                    patch_size=self.cfg.patch_size,
                    stride=self.cfg.stride,
                    gray_threshold=thr,
                    mask_min_fraction=self.cfg.mask_min_fraction,
                )
                blocks.append(f"### [{idx}/{len(paths)}] {p.name}")
                blocks.append("```")
                blocks.append(analytics.panel_text())
                blocks.append("```")
                blocks.append("")
                self.logger.info("Metadata parsed [%d/%d]: %s", idx, len(paths), p.name)
            self._meta_text = "\n".join(blocks)
            label.content = self._meta_text
        except Exception as exc:
            label.content = f"Metadata parsing failed: {exc}"
            self.logger.error("%s", exc)

    def _start(
        self,
        path: str,
        mode: str,
        device: str,
        patch_size: int,
        stride: int,
        knn: int,
        batch_size: int,
        thr: int,
        en_tumor: bool,
        en_tam: bool,
        mock: bool,
    ) -> None:
        from nicegui import ui

        self.controls.apply_input(path, mode)
        self.controls.apply_device(device)
        self.controls.apply_hyperparams(
            patch_size, stride, knn, batch_size, thr, self.cfg.mask_min_fraction
        )
        self.controls.apply_targets(en_tumor, en_tam)
        self.controls.toggle_mock(mock)
        self.hub.enable_mock_if_needed()
        try:
            warns = self.controls.validate()
            for w in warns:
                self.logger.warning("%s", w)
            self._last_result_n = 0
            self._last_clinical_n = 0
            self._last_view_sig = ""
            self.worker.start()
            ui.notify("Inference started in the background", type="positive")
        except Exception as exc:
            ui.notify(str(exc), type="negative")
            self.logger.error("%s", exc)
