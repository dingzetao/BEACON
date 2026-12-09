"""Palette registry for dense heatmaps."""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
from matplotlib.colors import Colormap


PALETTE_MAP: Dict[str, str] = {
    "Jet": "jet",
    "Turbo": "turbo",
    "Viridis": "viridis",
    "Inferno": "inferno",
}


def resolve_cmap(name: str) -> Colormap:
    """Resolve a matplotlib colormap by name, falling back to Jet."""
    key = PALETTE_MAP.get(name, PALETTE_MAP.get(name.title(), "jet"))
    try:
        cmap = plt.get_cmap(key).copy()
    except Exception:
        cmap = plt.get_cmap("jet").copy()
    cmap.set_bad(color="white")
    return cmap
