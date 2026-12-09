"""Matplotlib font setup so plot text does not render as missing-glyph boxes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

_CONFIGURED = False
_FONT_NAME: Optional[str] = None
_FONT_PATH: Optional[Path] = None

# Cluster font files that can render a wide glyph set, in priority order.
_CANDIDATE_FONT_FILES = (
    "/usr/share/fonts/google-droid/DroidSansFallback.ttf",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def get_chinese_font_path() -> Optional[Path]:
    """Return a usable fallback font file path, if one is installed."""
    for p in _CANDIDATE_FONT_FILES:
        path = Path(p)
        if path.is_file():
            return path
    return None


def configure_matplotlib_fonts() -> Optional[str]:
    """
    Configure matplotlib to use a broad fallback font.

    Call once before any plotting.
    """
    global _CONFIGURED, _FONT_NAME, _FONT_PATH
    if _CONFIGURED:
        return _FONT_NAME

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams

    font_path = get_chinese_font_path()
    if font_path is None:
        # English-safe fallback: still disable the unicode-minus warning.
        rcParams["axes.unicode_minus"] = False
        _CONFIGURED = True
        _FONT_NAME = None
        _FONT_PATH = None
        return None

    try:
        font_manager.fontManager.addfont(str(font_path))
    except Exception:
        pass
    prop = font_manager.FontProperties(fname=str(font_path))
    name = prop.get_name()
    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [name, "DejaVu Sans", "Arial", "sans-serif"]
    rcParams["axes.unicode_minus"] = False
    _CONFIGURED = True
    _FONT_NAME = name
    _FONT_PATH = font_path
    return name


def chinese_font_properties():
    """Return FontProperties for ax.text / titles."""
    from matplotlib import font_manager

    configure_matplotlib_fonts()
    if _FONT_PATH is not None and _FONT_PATH.is_file():
        return font_manager.FontProperties(fname=str(_FONT_PATH))
    return font_manager.FontProperties()
