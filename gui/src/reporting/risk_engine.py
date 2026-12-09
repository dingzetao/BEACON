"""Clinical risk assessment: estimate ICB response probabilities CR/PR/SD/PD from the in-house cohort."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.constants import TARGET_TAM, TARGET_TUMOR


BOR_CLASSES: Tuple[str, ...] = ("CR", "PR", "SD", "PD")


@dataclass
class BorPrediction:
    """Best overall response (BOR) probability prediction for immunotherapy."""

    tumor_abundance: float
    mac_abundance: float
    probabilities: Dict[str, float]
    predicted_bor: str
    interpretation: str
    n_cohort: int
    feature_names: List[str] = field(default_factory=lambda: ["Tumor_EGFR", "Mac_EREG"])

    def as_dict(self) -> Dict[str, object]:
        """Serialize."""
        return {
            "tumor_abundance": self.tumor_abundance,
            "mac_abundance": self.mac_abundance,
            "prob_CR": self.probabilities.get("CR", 0.0),
            "prob_PR": self.probabilities.get("PR", 0.0),
            "prob_SD": self.probabilities.get("SD", 0.0),
            "prob_PD": self.probabilities.get("PD", 0.0),
            "predicted_bor": self.predicted_bor,
            "interpretation": self.interpretation,
            "n_cohort": self.n_cohort,
        }

    def panel_text(self) -> str:
        """Markdown shown in the lower-right panel."""
        lines = [
            f"**ICB treatment response probability (in-house cohort n={self.n_cohort})**",
            f"- Tumor_EGFR whole-slide mean abundance = `{self.tumor_abundance:.4f}`",
            f"- Mac_EREG whole-slide mean abundance = `{self.mac_abundance:.4f}`",
            "",
            "| Response | Probability |",
            "|---|---:|",
            f"| **CR** | **{100 * self.probabilities.get('CR', 0.0):.1f}%** |",
            f"| **PR** | **{100 * self.probabilities.get('PR', 0.0):.1f}%** |",
            f"| **SD** | **{100 * self.probabilities.get('SD', 0.0):.1f}%** |",
            f"| **PD** | **{100 * self.probabilities.get('PD', 0.0):.1f}%** |",
            "",
            f"**Predicted BOR: {self.predicted_bor}**",
            "",
            self.interpretation,
        ]
        return "\n".join(lines)


class ClinicalRiskEngine:
    """
    Fit a multinomial logistic regression on Tumor_EGFR_pred / Mac_EREG_pred
    and BOR labels from `database/Table S10.xlsx` (or the exported CSV), then
    output P(CR)/P(PR)/P(SD)/P(PD) for a new sample.
    """

    def __init__(self, database_path: Optional[Path] = None) -> None:
        root = Path(__file__).resolve().parents[2]
        self.database_path = Path(
            database_path
            if database_path is not None
            else root / "database" / "cohort_bor_abundance.csv"
        )
        self.xlsx_path = root / "database" / "Table S10.xlsx"
        self._classes: List[str] = list(BOR_CLASSES)
        self._coef: Optional[np.ndarray] = None  # [K, 2]
        self._intercept: Optional[np.ndarray] = None  # [K]
        self._mean: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._n_cohort: int = 0
        self._fit()

    def _load_table(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load cohort features and BOR labels."""
        import pandas as pd

        if self.database_path.is_file():
            df = pd.read_csv(self.database_path)
            tumor_col = "Tumor_EGFR_pred" if "Tumor_EGFR_pred" in df.columns else "Tumor_EGFR"
            mac_col = "Mac_EREG_pred" if "Mac_EREG_pred" in df.columns else "Mac_EREG"
        elif self.xlsx_path.is_file():
            raw = pd.read_excel(self.xlsx_path, header=None)
            header_row = None
            for i in range(min(6, len(raw))):
                vals = [str(v) for v in raw.iloc[i].tolist()]
                if "BOR" in vals and any("Tumor_EGFR" in v for v in vals):
                    header_row = i
                    break
            if header_row is None:
                raise FileNotFoundError(
                    "Could not locate the header in Table S10.xlsx (need BOR / Tumor_EGFR)"
                )
            df = pd.read_excel(self.xlsx_path, header=header_row)
            df = df[df["BOR"].notna()].copy()
            tumor_col = "Tumor_EGFR_pred"
            mac_col = "Mac_EREG_pred"
            # Also export CSV so environments without openpyxl can reload the cohort.
            export = self.database_path
            export.parent.mkdir(parents=True, exist_ok=True)
            df[["array_ID", "BOR", tumor_col, mac_col]].to_csv(export, index=False)
        else:
            raise FileNotFoundError(
                f"Clinical cohort file not found: {self.database_path} or {self.xlsx_path}"
            )

        x = df[[tumor_col, mac_col]].astype(float).to_numpy()
        y = df["BOR"].astype(str).str.upper().str.strip().to_numpy()
        mask = np.isfinite(x).all(axis=1) & np.isin(y, list(BOR_CLASSES))
        return x[mask], y[mask]

    def _fit(self) -> None:
        """Fit multinomial logistic regression (standardize + multinomial LR)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        x, y = self._load_table()
        self._n_cohort = int(x.shape[0])
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        max_iter=5000,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        pipe.fit(x, y)
        scaler: StandardScaler = pipe.named_steps["scaler"]
        lr: LogisticRegression = pipe.named_steps["lr"]
        self._mean = scaler.mean_.astype(np.float64)
        self._scale = scaler.scale_.astype(np.float64)
        self._coef = lr.coef_.astype(np.float64)
        self._intercept = lr.intercept_.astype(np.float64)
        self._classes = [str(c).upper() for c in lr.classes_]

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    def predict_bor(
        self,
        tumor_abundance: float,
        mac_abundance: float,
    ) -> BorPrediction:
        """
        Predict BOR probabilities from whole-slide mean Tumor_EGFR / Mac_EREG abundance.

        Parameters
        ----------
        tumor_abundance / mac_abundance:
            Whole-slide means on the same scale as Tumor_EGFR_pred / Mac_EREG_pred
            in the cohort.
        """
        if self._coef is None or self._intercept is None or self._mean is None or self._scale is None:
            raise RuntimeError("Clinical risk model is not fitted yet")
        if not np.isfinite(tumor_abundance) or not np.isfinite(mac_abundance):
            probs = {c: 0.0 for c in BOR_CLASSES}
            return BorPrediction(
                tumor_abundance=float(tumor_abundance) if tumor_abundance == tumor_abundance else float("nan"),
                mac_abundance=float(mac_abundance) if mac_abundance == mac_abundance else float("nan"),
                probabilities=probs,
                predicted_bor="NA",
                interpretation="Abundance is missing; treatment-response probability cannot be estimated.",
                n_cohort=self._n_cohort,
            )

        x = np.array([tumor_abundance, mac_abundance], dtype=np.float64)
        xs = (x - self._mean) / np.maximum(self._scale, 1e-8)
        logits = self._coef @ xs + self._intercept
        p = self._softmax(logits)
        probabilities = {c: 0.0 for c in BOR_CLASSES}
        for cls, prob in zip(self._classes, p):
            probabilities[cls] = float(prob)
        # Present classes in a fixed order.
        ordered = {c: float(probabilities.get(c, 0.0)) for c in BOR_CLASSES}
        pred = max(ordered.items(), key=lambda kv: kv[1])[0]
        interp = (
            f"Multinomial logistic regression on the in-house MIBC cohort (n={self._n_cohort}): "
            f"the most likely BOR for this sample is {pred} "
            f"(CR {100*ordered['CR']:.1f}% / PR {100*ordered['PR']:.1f}% / "
            f"SD {100*ordered['SD']:.1f}% / PD {100*ordered['PD']:.1f}%). "
            "In general, higher Tumor_EGFR and Mac_EREG abundance shifts probability toward PD/SD and away from CR."
        )
        return BorPrediction(
            tumor_abundance=float(tumor_abundance),
            mac_abundance=float(mac_abundance),
            probabilities=ordered,
            predicted_bor=pred,
            interpretation=interp,
            n_cohort=self._n_cohort,
        )

    def evaluate_case(
        self,
        abundance_by_target: Dict[str, float],
    ) -> BorPrediction:
        """Read both niche abundances from a target-name dictionary and predict."""
        tumor = abundance_by_target.get(TARGET_TUMOR, abundance_by_target.get("Tumor_EGFR", float("nan")))
        mac = abundance_by_target.get(
            TARGET_TAM,
            abundance_by_target.get("TAM_EREG", float("nan")),
        )
        # If only one target was run, fill the other side with the cohort mean so a BOR probability can still be reported.
        if self._mean is not None:
            if tumor != tumor:  # NaN
                tumor = float(self._mean[0])
            if mac != mac:
                mac = float(self._mean[1])
        return self.predict_bor(float(tumor), float(mac))
