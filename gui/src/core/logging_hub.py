"""Global logger: file output plus a live scrolling console callback for the GUI."""

from __future__ import annotations

import logging
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, List, Optional


LogCallback = Callable[[str], None]


class GlobalLogger:
    """
    Thread-safe global logging hub.

    Writes to stdout and a log file, and keeps a short buffer for the
    front-end Live Logging Console to poll.
    """

    _instance: Optional["GlobalLogger"] = None
    _lock = threading.Lock()

    def __init__(self, log_dir: Path, max_buffer: int = 500) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"beacon_{stamp}.log"
        self._buffer: Deque[str] = deque(maxlen=max_buffer)
        self._callbacks: List[LogCallback] = []
        self._buf_lock = threading.Lock()

        self._logger = logging.getLogger("beacon_system")
        self._logger.setLevel(logging.INFO)
        self._logger.handlers.clear()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(self.log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        self._logger.addHandler(fh)
        self._logger.addHandler(sh)

    @classmethod
    def instance(cls, log_dir: Optional[Path] = None) -> "GlobalLogger":
        """Return the singleton. The first call must provide log_dir."""
        with cls._lock:
            if cls._instance is None:
                if log_dir is None:
                    raise RuntimeError("log_dir is required the first time GlobalLogger is created")
                cls._instance = cls(log_dir)
            return cls._instance

    def register_callback(self, callback: LogCallback) -> None:
        """Register a live GUI log callback."""
        self._callbacks.append(callback)

    def _emit(self, level: str, message: str, *args: object) -> None:
        text = message % args if args else message
        line = f"[{level}] {text}"
        with self._buf_lock:
            self._buffer.append(line)
        if level == "INFO":
            self._logger.info("%s", text)
        elif level == "WARNING":
            self._logger.warning("%s", text)
        elif level == "ERROR":
            self._logger.error("%s", text)
        else:
            self._logger.debug("%s", text)
        for cb in list(self._callbacks):
            try:
                cb(line)
            except Exception:
                pass

    def info(self, message: str, *args: object) -> None:
        """Info-level log."""
        self._emit("INFO", message, *args)

    def warning(self, message: str, *args: object) -> None:
        """Warning-level log."""
        self._emit("WARNING", message, *args)

    def error(self, message: str, *args: object) -> None:
        """Error-level log."""
        self._emit("ERROR", message, *args)

    def debug(self, message: str, *args: object) -> None:
        """Debug-level log."""
        self._emit("DEBUG", message, *args)

    def recent(self, n: int = 100) -> List[str]:
        """Return the most recent n log lines."""
        with self._buf_lock:
            items = list(self._buffer)
        return items[-n:]

    def clear_buffer(self) -> None:
        """Clear the in-memory log buffer."""
        with self._buf_lock:
            self._buffer.clear()
