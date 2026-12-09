"""Four-stage inference state machine and progress reporting."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from src.core.constants import STAGE_LABELS, InferenceStage


ProgressCallback = Callable[[float, str], None]


@dataclass
class StageMachine:
    """
    Four-stage state machine for dense inference:

    1. Sliding-window tile extraction
    2. UNI foundation model feature encoding
    3. Dense spatial graph construction and GAT decoding
    4. Dense niche abundance reconstruction
    """

    stage: InferenceStage = InferenceStage.IDLE
    progress: float = 0.0
    detail: str = ""
    history: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _callback: Optional[ProgressCallback] = field(default=None, repr=False)

    def set_callback(self, callback: ProgressCallback) -> None:
        """Set the progress callback."""
        self._callback = callback

    def reset(self) -> None:
        """Reset to idle."""
        with self._lock:
            self.stage = InferenceStage.IDLE
            self.progress = 0.0
            self.detail = ""
            self.history.clear()

    def enter(self, stage: InferenceStage, local_progress: float = 0.0, detail: str = "") -> None:
        """Enter a stage."""
        base = {
            InferenceStage.SLIDE_TILE: 0.0,
            InferenceStage.UNI_ENCODE: 0.25,
            InferenceStage.GAT_DECODE: 0.55,
            InferenceStage.DENSE_RECONSTRUCT: 0.80,
            InferenceStage.DONE: 1.0,
            InferenceStage.FAILED: self.progress,
            InferenceStage.IDLE: 0.0,
        }
        span = {
            InferenceStage.SLIDE_TILE: 0.25,
            InferenceStage.UNI_ENCODE: 0.30,
            InferenceStage.GAT_DECODE: 0.25,
            InferenceStage.DENSE_RECONSTRUCT: 0.20,
            InferenceStage.DONE: 0.0,
            InferenceStage.FAILED: 0.0,
            InferenceStage.IDLE: 0.0,
        }
        lp = float(np_clip(local_progress))
        overall = base.get(stage, 0.0) + span.get(stage, 0.0) * lp
        label = STAGE_LABELS.get(stage, stage.value)
        text = f"{label}" + (f" — {detail}" if detail else "")
        with self._lock:
            self.stage = stage
            self.progress = min(1.0, max(0.0, overall))
            self.detail = text
            self.history.append(text)
        if self._callback is not None:
            self._callback(self.progress, text)

    def snapshot(self) -> dict:
        """Export a state snapshot."""
        with self._lock:
            return {
                "stage": self.stage.value,
                "progress": self.progress,
                "detail": self.detail,
                "history": list(self.history[-20:]),
            }


def np_clip(x: float) -> float:
    """Clip a local progress value to [0, 1]."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)
