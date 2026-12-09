"""Application assembly: bind config, hardware probe, and the NiceGUI main window."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.core.config import SystemConfig
from src.core.hardware import HardwareProbe
from src.core.logging_hub import GlobalLogger
from src.core.mpl_fonts import configure_matplotlib_fonts
from src.gui.main_window import MainWindow
from src.models.checkpoint_hub import CheckpointHub


def resolve_package_root() -> Path:
    """Return the GUI directory (contains model/ and src/)."""
    return Path(__file__).resolve().parents[1]


def launch_application(
    host: str = "0.0.0.0",
    port: int = 8088,
    config: Optional[SystemConfig] = None,
) -> None:
    """
    Start the BEACON System browser UI.

    Parameters
    ----------
    host:
        Address the server listens on.
    port:
        Server port, default 8088.
    config:
        Optional system config. When omitted, model weights are loaded
        from the default relative paths.
    """
    root = resolve_package_root()
    font_name = configure_matplotlib_fonts()
    cfg = config or SystemConfig.from_package_root(root)
    cfg.ensure_directories()
    logger = GlobalLogger.instance(cfg.log_dir)
    logger.info("BEACON System starting, root=%s", root)
    logger.info(
        "Matplotlib font: %s",
        font_name or "not found; plot titles use the default font",
    )
    probe = HardwareProbe()
    hub = CheckpointHub(cfg)
    hub.refresh()
    for line in hub.panel_lines():
        logger.info("%s", line)
    logger.info("Hardware: %s", probe.primary_summary())
    window = MainWindow(cfg=cfg, probe=probe, hub=hub, logger=logger)
    window.bind_and_run(host=host, port=port)
