"""Hardware probe: CUDA availability, GPU model, and memory use."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from src.core.constants import DeviceMode


@dataclass
class GpuSnapshot:
    """Instant snapshot of one GPU."""

    index: int
    name: str
    total_memory_mb: float
    used_memory_mb: float
    free_memory_mb: float

    @property
    def occupancy_ratio(self) -> float:
        """Memory occupancy in [0, 1]."""
        if self.total_memory_mb <= 0:
            return 0.0
        return min(1.0, max(0.0, self.used_memory_mb / self.total_memory_mb))

    def summary(self) -> str:
        """Human-readable summary."""
        return (
            f"GPU{self.index} {self.name} | "
            f"{self.used_memory_mb:.0f}/{self.total_memory_mb:.0f} MB "
            f"({100.0 * self.occupancy_ratio:.1f}%)"
        )


class HardwareProbe:
    """
    Probe the compute environment in real time.

    Supports common accelerators such as NVIDIA A100 and RTX 4090.
    Falls back to CPU when CUDA is unavailable.
    """

    def __init__(self) -> None:
        self._torch = None
        try:
            import torch

            self._torch = torch
        except ImportError:
            self._torch = None

    def cuda_available(self) -> bool:
        """Whether CUDA is available."""
        if self._torch is None:
            return False
        return bool(self._torch.cuda.is_available())

    def resolve_device(self, mode: str = DeviceMode.AUTO.value):
        """
        Resolve a torch.device from the requested mode.

        Parameters
        ----------
        mode:
            auto / cuda / cpu
        """
        import torch

        mode = (mode or DeviceMode.AUTO.value).lower()
        if mode == DeviceMode.CPU.value:
            return torch.device("cpu")
        if mode == DeviceMode.CUDA.value:
            if not self.cuda_available():
                raise RuntimeError("CUDA was requested, but it is not available in this environment.")
            return torch.device("cuda")
        return torch.device("cuda" if self.cuda_available() else "cpu")

    def list_gpus(self) -> List[GpuSnapshot]:
        """Enumerate visible GPUs and read memory statistics."""
        if not self.cuda_available():
            return []
        torch = self._torch
        assert torch is not None
        snapshots: List[GpuSnapshot] = []
        count = torch.cuda.device_count()
        for idx in range(count):
            props = torch.cuda.get_device_properties(idx)
            total = float(props.total_memory) / (1024.0 ** 2)
            try:
                free_b, total_b = torch.cuda.mem_get_info(idx)
                free = float(free_b) / (1024.0 ** 2)
                used = float(total_b - free_b) / (1024.0 ** 2)
                total = float(total_b) / (1024.0 ** 2)
            except Exception:
                reserved = float(torch.cuda.memory_reserved(idx)) / (1024.0 ** 2)
                used = reserved
                free = max(0.0, total - used)
            snapshots.append(
                GpuSnapshot(
                    index=idx,
                    name=props.name,
                    total_memory_mb=total,
                    used_memory_mb=used,
                    free_memory_mb=free,
                )
            )
        return snapshots

    def primary_summary(self) -> str:
        """Return the primary-device summary shown in the status bar."""
        if not self.cuda_available():
            return "CPU fallback (CUDA unavailable)"
        gpus = self.list_gpus()
        if not gpus:
            return "CUDA is loaded but no device was enumerated"
        return " | ".join(g.summary() for g in gpus)

    def memory_pressure_warning(self, threshold: float = 0.90) -> Optional[str]:
        """Return a warning when any GPU memory occupancy exceeds the threshold."""
        for gpu in self.list_gpus():
            if gpu.occupancy_ratio >= threshold:
                return f"{gpu.name} GPU memory usage is high: {100 * gpu.occupancy_ratio:.1f}%"
        return None
