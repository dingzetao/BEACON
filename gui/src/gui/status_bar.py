"""Status bar: progress, stage text, and GPU summary."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.hardware import HardwareProbe
from src.inference.worker import JobState


@dataclass
class StatusBarModel:
    """View model for the status bar."""

    progress: float = 0.0
    stage_text: str = "Idle"
    gpu_text: str = ""
    job_status: str = "idle"

    @classmethod
    def from_job(cls, job: JobState, probe: HardwareProbe) -> "StatusBarModel":
        """Build from a job state."""
        return cls(
            progress=job.progress,
            stage_text=job.message or "Idle",
            gpu_text=probe.primary_summary(),
            job_status=job.status,
        )
