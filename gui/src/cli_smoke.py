"""Command-line smoke test: checkpoint binding, mock dense inference, and export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_path() -> None:
    root = _root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def make_synthetic_he(path: Path, size: int = 512) -> Path:
    """Write a synthetic H&E-style test image."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:size, 0:size]
    tissue = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) < (size * 0.35) ** 2
    img = np.ones((size, size, 3), dtype=np.uint8) * 245
    img[tissue] = (40, 60, 180)  # BGR, purple-red tint
    img = img + rng.integers(0, 15, size=img.shape, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


def run_smoke(use_mock: bool = True) -> int:
    """Run an end-to-end smoke test and return a process code."""
    ensure_path()
    from src.core.config import SystemConfig
    from src.core.logging_hub import GlobalLogger
    from src.inference.dense_pipeline import DenseInferencePipeline
    from src.models.checkpoint_hub import CheckpointHub
    from src.reporting.exporters import ScientificExporter
    from src.reporting.risk_engine import ClinicalRiskEngine
    from src.visualization.dense_heatmap import DenseHeatmapVisualizer
    from src.preprocessing.slide_engine import SlideEngine

    root = _root()
    cfg = SystemConfig.from_package_root(root)
    cfg.mock_demo_mode = use_mock
    cfg.ensure_directories()
    logger = GlobalLogger.instance(cfg.log_dir)
    hub = CheckpointHub(cfg)
    status = hub.refresh()
    logger.info("=== Checkpoint binding check ===")
    for key, st in status.items():
        logger.info("%s | exists=%s | ready=%s | path=%s", key, st.exists, st.ready, st.path)
        if key == "uni":
            assert st.path.name == "uni_pytorch_model.bin"
        if key == "Tumor_EGFR":
            assert st.path.name == "Tumor_EGFR_gat_abundance_head.pth"
        if key == "Mac_EREG":
            assert st.path.name == "TAM_EREG_gat_abundance_head.pth"

    sample = root / "outputs" / "smoke" / "synthetic_he.png"
    make_synthetic_he(sample)
    cfg.input_path = str(sample)
    cfg.input_mode = "file"
    cfg.enable_tumor = True
    cfg.enable_tam = True
    cfg.batch_size = 8

    # Mock path: visualization and reporting still run without TRIDENT.
    if use_mock:
        from src.inference.mock_cache import MockFeatureCache
        from src.preprocessing.tissue_mask import TissueMaskEngine

        engine = SlideEngine()
        bgr = engine.read_bgr(sample)
        rgb = engine.read_rgb(sample)
        mask, _ = TissueMaskEngine().build_mask(bgr, gray_threshold=cfg.gray_threshold)
        cache = MockFeatureCache()
        viz = DenseHeatmapVisualizer(palette=cfg.palette, alpha=cfg.overlay_alpha)
        risk = ClinicalRiskEngine()
        exp = ScientificExporter()
        out_dir = root / "outputs" / "smoke"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        abundance_map = {}
        for target in cfg.resolved_targets():
            heat, n = cache.synthesize_heatmap(
                height=rgb.shape[0],
                width=rgb.shape[1],
                patch_size=cfg.patch_size,
                stride=cfg.stride,
                tissue_mask=mask,
                target=target,
            )
            stem = out_dir / f"smoke_{target}"
            paths = viz.save_all(heat, rgb, stem, title=f"smoke {target}")
            exp.export_patch_table(heat, stem.with_suffix(".csv"), target=target)
            mean_ab = float(np.nanmean(heat))
            abundance_map[target] = mean_ab
            rows.append(
                {
                    "image_id": "synthetic_he",
                    "target": target,
                    "mean_abundance": mean_ab,
                    "n_valid_patches": n,
                }
            )
            logger.info(
                "Mock Dense Plot %s mean=%.4f patches=%d png=%s",
                target,
                mean_ab,
                n,
                paths["png"],
            )
        # Use example abundances near the cohort scale to check the BOR API.
        bor = risk.predict_bor(tumor_abundance=0.85, mac_abundance=0.31)
        logger.info(
            "BOR demo: %s | CR=%.1f PR=%.1f SD=%.1f PD=%.1f",
            bor.predicted_bor,
            100 * bor.probabilities["CR"],
            100 * bor.probabilities["PR"],
            100 * bor.probabilities["SD"],
            100 * bor.probabilities["PD"],
        )
        exp.export_summary(rows, out_dir / "summary.csv")
        logger.info("Smoke test (Mock) succeeded")
        return 0

    pipeline = DenseInferencePipeline(cfg, logger=logger)
    results = pipeline.run_image(sample)
    logger.info("Formal inference finished, n_results=%d", len(results))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BEACON System smoke test")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="Try formal UNI+GAT (requires GPU/TRIDENT)",
    )
    args = parser.parse_args(argv)
    return run_smoke(use_mock=not args.formal)


if __name__ == "__main__":
    raise SystemExit(main())
