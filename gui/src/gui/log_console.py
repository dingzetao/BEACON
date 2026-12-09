"""Data source for the live scrolling log console."""

from __future__ import annotations

from typing import List

from src.core.logging_hub import GlobalLogger


class LiveLogConsole:
    """Provide log text for periodic NiceGUI refresh."""

    def __init__(self, logger: GlobalLogger, max_lines: int = 200) -> None:
        self.logger = logger
        self.max_lines = int(max_lines)

    def text(self) -> str:
        """Return the joined console text."""
        lines: List[str] = self.logger.recent(self.max_lines)
        return "\n".join(lines) if lines else "(no logs yet)"

    def clear(self) -> None:
        """Clear the buffer."""
        self.logger.clear_buffer()
