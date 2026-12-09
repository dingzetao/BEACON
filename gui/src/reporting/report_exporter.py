"""Clinical report generator: H&E, Dense Plot, and BOR probabilities in one PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from src.core.mpl_fonts import chinese_font_properties, configure_matplotlib_fonts


class ReportExporter:
    """One-click standardized clinical report (PDF and images)."""

    def write_case_report(
        self,
        run_dir: Path,
        image_id: str,
        thumbnail: Path,
        rows: List[dict],
        bor: Optional[Dict[str, object]] = None,
        bor_chart_png: Optional[Path] = None,
    ) -> Path:
        """
        Write a single-case PDF report.

        Includes an H&E thumbnail, dual-niche Dense Plots, quantitative scores,
        and CR/PR/SD/PD probabilities.
        """
        configure_matplotlib_fonts()
        fp = chinese_font_properties()
        run_dir = Path(run_dir)
        out_pdf = run_dir / f"{image_id}_clinical_report.pdf"
        with PdfPages(str(out_pdf)) as pdf:
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.suptitle(
                f"BEACON Clinical Report — {image_id}",
                fontsize=14,
                fontweight="bold",
                fontproperties=fp,
            )
            ax0 = fig.add_subplot(2, 2, 1)
            if Path(thumbnail).is_file():
                ax0.imshow(Image.open(thumbnail))
            ax0.set_title("H&E thumbnail", fontproperties=fp)
            ax0.axis("off")

            for idx, row in enumerate(rows[:2]):
                ax = fig.add_subplot(2, 2, 2 + idx)
                png = row.get("heatmap_png")
                if png and Path(png).is_file():
                    ax.imshow(Image.open(png))
                ax.set_title(f"{row.get('target')} Dense Plot", fontproperties=fp)
                ax.axis("off")

            if len(rows) >= 2:
                pdf.savefig(fig)
                plt.close(fig)
                fig2 = plt.figure(figsize=(11.69, 8.27))
                ax_txt = fig2.add_subplot(1, 1, 1)
                self._fill_text(ax_txt, rows, bor)
                pdf.savefig(fig2)
                plt.close(fig2)
            else:
                ax_txt = fig.add_subplot(2, 2, 4)
                self._fill_text(ax_txt, rows, bor)
                pdf.savefig(fig)
                plt.close(fig)

            # BOR probability bar-chart page (soft CNS palette).
            if bor:
                from src.reporting.bor_chart import render_bor_bar_chart

                chart = Path(bor_chart_png) if bor_chart_png else None
                if chart is None or not chart.is_file():
                    chart = render_bor_bar_chart(
                        probabilities={
                            "CR": float(bor.get("prob_CR", 0.0)),
                            "PR": float(bor.get("prob_PR", 0.0)),
                            "SD": float(bor.get("prob_SD", 0.0)),
                            "PD": float(bor.get("prob_PD", 0.0)),
                        },
                        out_path=run_dir / f"{image_id}_bor_probability.png",
                        title="ICB Response Probability (BOR)",
                        predicted_bor=str(bor.get("predicted_bor") or ""),
                    )
                fig3 = plt.figure(figsize=(11.69, 8.27))
                axb = fig3.add_subplot(1, 1, 1)
                axb.imshow(Image.open(chart))
                axb.axis("off")
                axb.set_title(
                    f"Predicted BOR = {bor.get('predicted_bor')} | "
                    f"Tumor_EGFR={float(bor.get('tumor_abundance', 0)):.4f}, "
                    f"Mac_EREG={float(bor.get('mac_abundance', 0)):.4f}",
                    fontsize=12,
                )
                fig3.tight_layout()
                pdf.savefig(fig3)
                plt.close(fig3)

            summary_png = run_dir / f"{image_id}_report_summary.png"
            self._export_summary_png(summary_png, thumbnail, rows)
        return out_pdf

    def _fill_text(
        self,
        ax,
        rows: List[dict],
        bor: Optional[Dict[str, object]],
    ) -> None:
        configure_matplotlib_fonts()
        fp = chinese_font_properties()
        ax.axis("off")
        lines = ["Abundance summary:", ""]
        for row in rows:
            lines.append(
                f"- {row.get('target')}: mean={float(row.get('mean_abundance', float('nan'))):.4f}, "
                f"patches={row.get('n_valid_patches')}"
            )
        lines.append("")
        if bor:
            lines.extend(
                [
                    "ICB response probabilities (cohort multinomial LR):",
                    f"- P(CR) = {100 * float(bor.get('prob_CR', 0)):.1f}%",
                    f"- P(PR) = {100 * float(bor.get('prob_PR', 0)):.1f}%",
                    f"- P(SD) = {100 * float(bor.get('prob_SD', 0)):.1f}%",
                    f"- P(PD) = {100 * float(bor.get('prob_PD', 0)):.1f}%",
                    f"- Predicted BOR: {bor.get('predicted_bor')}",
                    "",
                    str(bor.get("interpretation", "")),
                ]
            )
        ax.text(
            0.02,
            0.98,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=11,
            fontproperties=fp,
            wrap=True,
        )
        ax.set_title("Clinical risk assessment", fontproperties=fp)

    def _export_summary_png(
        self,
        out_path: Path,
        thumbnail: Path,
        rows: List[dict],
    ) -> None:
        n = 1 + max(1, len(rows))
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
        if n == 1:
            axes = [axes]
        if Path(thumbnail).is_file():
            axes[0].imshow(Image.open(thumbnail))
        axes[0].set_title("H&E")
        axes[0].axis("off")
        for i, row in enumerate(rows):
            ax = axes[min(i + 1, n - 1)]
            png = row.get("heatmap_png")
            if png and Path(png).is_file():
                ax.imshow(Image.open(png))
            ax.set_title(str(row.get("target")))
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(str(out_path), dpi=140)
        plt.close(fig)
