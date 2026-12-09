"""Queued batch-directory import and per-item status tracking."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional


class QueueItemStatus(str, Enum):
    """Status of one queue item."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class QueueItem:
    """One slide job in the batch queue."""

    index: int
    path: Path
    status: QueueItemStatus = QueueItemStatus.PENDING
    message: str = ""
    mean_abundance: Optional[float] = None


@dataclass
class BatchQueue:
    """Thread-safe batch import queue."""

    items: List[QueueItem] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_paths(cls, paths: List[Path]) -> "BatchQueue":
        """Build a queue from a path list."""
        items = [QueueItem(index=i, path=Path(p)) for i, p in enumerate(paths)]
        return cls(items=items)

    def mark(self, index: int, status: QueueItemStatus, message: str = "") -> None:
        """Update the status of one item."""
        with self._lock:
            item = self.items[index]
            item.status = status
            item.message = message

    def set_abundance(self, index: int, value: float) -> None:
        """Record the item's mean abundance."""
        with self._lock:
            self.items[index].mean_abundance = float(value)

    def snapshot(self) -> List[Dict[str, object]]:
        """Export a snapshot for the front end."""
        with self._lock:
            rows: List[Dict[str, object]] = []
            for item in self.items:
                rows.append(
                    {
                        "index": item.index,
                        "name": item.path.name,
                        "status": item.status.value,
                        "message": item.message,
                        "mean_abundance": item.mean_abundance,
                    }
                )
            return rows

    def progress_ratio(self) -> float:
        """Fraction complete: (success + failed + skipped) / total."""
        with self._lock:
            if not self.items:
                return 0.0
            done = sum(
                1
                for it in self.items
                if it.status
                in (
                    QueueItemStatus.SUCCESS,
                    QueueItemStatus.FAILED,
                    QueueItemStatus.SKIPPED,
                )
            )
            return float(done) / float(len(self.items))
