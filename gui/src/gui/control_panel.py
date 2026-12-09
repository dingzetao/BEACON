"""Control panel: data import, hardware status, hyperparameters, and checkpoint badges."""

from __future__ import annotations

from typing import Callable, Optional

from src.core.config import SystemConfig
from src.core.constants import PALETTE_NAMES, TARGET_TAM, TARGET_TUMOR
from src.core.hardware import HardwareProbe
from src.models.checkpoint_hub import CheckpointHub


class ControlPanelController:
    """
    Sync widget state into SystemConfig.

    Covers data management, hardware/model management, and inference hyperparameters.
    """

    def __init__(
        self,
        config: SystemConfig,
        probe: HardwareProbe,
        hub: CheckpointHub,
    ) -> None:
        self.config = config
        self.probe = probe
        self.hub = hub

    def apply_input(self, path: str, mode: str) -> None:
        """Set the input path and mode."""
        self.config.input_path = path
        self.config.input_mode = mode

    def apply_device(self, mode: str) -> None:
        """Set the device mode."""
        self.config.device_mode = mode

    def apply_hyperparams(
        self,
        patch_size: int,
        stride: int,
        k_neighbors: int,
        batch_size: int,
        gray_threshold: int,
        mask_min_fraction: float,
    ) -> None:
        """Apply inference hyperparameters."""
        self.config.patch_size = int(patch_size)
        self.config.stride = int(stride)
        self.config.k_neighbors = int(k_neighbors)
        self.config.batch_size = int(batch_size)
        self.config.gray_threshold = int(gray_threshold)
        self.config.mask_min_fraction = float(mask_min_fraction)

    def apply_targets(self, enable_tumor: bool, enable_tam: bool) -> None:
        """Select niche targets."""
        self.config.enable_tumor = bool(enable_tumor)
        self.config.enable_tam = bool(enable_tam)
        selected = []
        if enable_tumor:
            selected.append(TARGET_TUMOR)
        if enable_tam:
            selected.append(TARGET_TAM)
        self.config.selected_targets = selected

    def apply_visual(self, palette: str, alpha: float) -> None:
        """Apply visualization parameters."""
        if palette not in PALETTE_NAMES:
            palette = "Jet"
        self.config.palette = palette
        self.config.overlay_alpha = float(alpha)

    def toggle_mock(self, enabled: bool) -> None:
        """Toggle offline Mock/Demo mode."""
        self.config.mock_demo_mode = bool(enabled)

    def hardware_text(self) -> str:
        """Hardware status text."""
        return self.probe.primary_summary()

    def checkpoint_text(self) -> str:
        """Checkpoint status text."""
        self.hub.refresh()
        return "\n".join(self.hub.panel_lines())

    def validate(self) -> list[str]:
        """Return the warning list."""
        return self.config.validate_for_inference()
