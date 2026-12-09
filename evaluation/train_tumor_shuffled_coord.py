"""Train the Tumor_EGFR ShuffledCoord model on the manuscript 6/2 split."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.common import EPOCHS, feature_dir_for
from evaluation.shuffled_coord import run_niche


if __name__ == "__main__":
    run_niche(
        "Tumor_EGFR",
        feature_dir_for("Tumor_EGFR"),
        Path("outputs/evaluation/shuffled_coord"),
        EPOCHS,
    )
