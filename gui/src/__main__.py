"""Entry point for `python -m src`."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the GUI directory is on sys.path so `import src` works.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.app import launch_application


def main() -> None:
    """Launch the BEACON System."""
    launch_application()


if __name__ == "__main__":
    main()
