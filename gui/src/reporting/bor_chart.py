"""BOR probability bar chart with a soft CNS-style palette."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.mpl_fonts import chinese_font_properties, configure_matplotlib_fonts

# Soft, low-saturation colors in a Nature/CNS figure style.
CNS_BOR_COLORS: Dict[str, str] = {
    "CR": "#7FBF7F",  # soft sage green
    "PR": "#6BA3D6",  # soft sky blue
    "SD": "#E0B56A",  # soft sand / amber
    "PD": "#D98880",  # soft rose
}

BOR_ORDER: Sequence[str] = ("CR", "PR", "SD", "PD")


def render_bor_bar_chart(
    probabilities: Mapping[str, float],
    out_path: Path,
    title: Optional[str] = None,
    predicted_bor: Optional[str] = None,
) -> Path:
    """
    Draw a CR/PR/SD/PD probability bar chart and save it as PNG.

    Parameters
    ----------
    probabilities:
        Keys CR/PR/SD/PD, values probabilities in 0-1.
    out_path:
        Output image path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    configure_matplotlib_fonts()
    fp = chinese_font_properties()

    labels = list(BOR_ORDER)
    values = [float(probabilities.get(k, 0.0)) * 100.0 for k in labels]
    colors = [CNS_BOR_COLORS[k] for k in labels]

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=140)
    fig.patch.set_facecolor("#FBFBFA")
    ax.set_facecolor("#FBFBFA")

    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        values,
        color=colors,
        width=0.62,
        edgecolor="#FFFFFF",
        linewidth=1.2,
        zorder=3,
    )

    # Highlight the predicted class with a slightly darker outline, not a saturated fill.
    if predicted_bor and predicted_bor in CNS_BOR_COLORS:
        idx = labels.index(predicted_bor)
        bars[idx].set_edgecolor("#4A4A4A")
        bars[idx].set_linewidth(1.8)

    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#333333",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontproperties=fp)
    ax.set_ylim(0, max(100.0, max(values) * 1.18 if values else 100.0))
    ax.set_ylabel("Probability (%)", fontsize=10, color="#444444", fontproperties=fp)
    ttl = title or "ICB Response Probability (BOR)"
    if predicted_bor:
        ttl = f"{ttl}  |  Predicted: {predicted_bor}"
    ax.set_title(ttl, fontsize=11, color="#222222", pad=10, fontproperties=fp)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B0B0B0")
    ax.spines["bottom"].set_color("#B0B0B0")
    ax.tick_params(colors="#555555")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#D0D0D0", zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
