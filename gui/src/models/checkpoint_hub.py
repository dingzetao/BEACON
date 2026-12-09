"""Checkpoint hub: readiness badges and offline Mock/Demo mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from src.core.config import SystemConfig
from src.core.constants import TARGET_TAM, TARGET_TUMOR


@dataclass
class CheckpointStatus:
    """Readiness of one checkpoint."""

    key: str
    path: Path
    exists: bool
    size_bytes: int
    ready: bool
    note: str = ""

    def badge(self) -> str:
        """Badge text for the UI."""
        if self.ready:
            return f"{self.key}: ready ({self.size_bytes / 1e6:.1f} MB)"
        return f"{self.key}: missing"


class CheckpointHub:
    """
    Checkpoint hub for hardware and model management.

    Tracks:
    - uni_pytorch_model.bin
    - Tumor_EGFR_gat_abundance_head.pth
    - TAM_EREG_gat_abundance_head.pth (Mac_EREG decoder weights)
    """

    def __init__(self, config: SystemConfig) -> None:
        self.config = config
        self._status: Dict[str, CheckpointStatus] = {}

    def refresh(self) -> Dict[str, CheckpointStatus]:
        """Rescan model/ and update status."""
        mapping = self.config.weight_map()
        status: Dict[str, CheckpointStatus] = {}
        for key, path in mapping.items():
            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            note = ""
            ready = exists and size > 0
            if not exists:
                note = "file not found"
            elif size < 1024:
                note = "file too small; may be corrupt"
                ready = False
            status[key] = CheckpointStatus(
                key=key,
                path=path,
                exists=exists,
                size_bytes=size,
                ready=ready,
                note=note,
            )
        self._status = status
        return status

    def all_ready(self, require_uni: bool = True) -> bool:
        """Whether the checkpoints required for inference are present."""
        if not self._status:
            self.refresh()
        keys = [TARGET_TUMOR, TARGET_TAM]
        if require_uni:
            keys = ["uni"] + keys
        # Only the decoder for each enabled target is required.
        needed = ["uni"] if require_uni else []
        for t in self.config.resolved_targets():
            needed.append(t)
        return all(self._status.get(k, CheckpointStatus(k, Path("."), False, 0, False)).ready for k in needed)

    def enable_mock_if_needed(self) -> bool:
        """
        Enable Mock/Demo when a critical weight is missing.

        Returns whether mock mode is active.
        """
        self.refresh()
        if self.config.mock_demo_mode:
            return True
        if not self._status.get("uni", CheckpointStatus("uni", Path("."), False, 0, False)).ready:
            self.config.mock_demo_mode = True
            return True
        return False

    def panel_lines(self) -> List[str]:
        """Lines shown on the control panel."""
        if not self._status:
            self.refresh()
        lines = [st.badge() for st in self._status.values()]
        if self.config.mock_demo_mode:
            lines.append("Mode: offline Mock/Demo cache")
        else:
            lines.append("Mode: formal inference")
        return lines
