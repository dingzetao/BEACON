"""Dense sliding-window scheduler: four-stage inference and Dense Plot reconstruction."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from src.core.config import SystemConfig
from src.core.constants import InferenceStage, TARGET_TAM, TARGET_TUMOR
from src.core.hardware import HardwareProbe
from src.core.logging_hub import GlobalLogger
from src.inference.graph_builder import SpatialGraphBuilder
from src.inference.stage_machine import StageMachine
from src.models.niche_gat import NicheGATDecoder
from src.models.uni_encoder import UNIFoundationEncoder
from src.preprocessing.slide_engine import SlideEngine
from src.preprocessing.tissue_mask import TissueMaskEngine


LogFn = Callable[[str], None]


@dataclass
class DenseInferenceResult:
    """Dense inference result for one target."""

    target: str
    heatmap: np.ndarray
    n_valid_patches: int
    mean_abundance: float
    elapsed_sec: float
    image_path: Path


class DenseInferencePipeline:
    """
    Core of the spatial-topology inference module.

    Walks the whole tissue with a dense sliding window (non-overlapping or a
    controlled stride), infers each window's abundance with a k-NN graph
    attention network, and back-projects the scalars into a continuous 2D
    Dense Heatmap.
    """

    def __init__(
        self,
        config: SystemConfig,
        logger: Optional[GlobalLogger] = None,
        probe: Optional[HardwareProbe] = None,
    ) -> None:
        self.config = config
        self.logger = logger or GlobalLogger.instance(config.log_dir)
        self.probe = probe or HardwareProbe()
        self.slide_engine = SlideEngine()
        self.mask_engine = TissueMaskEngine(default_threshold=config.gray_threshold)
        self.graph_builder = SpatialGraphBuilder(k_neighbors=config.k_neighbors)
        self.stages = StageMachine()
        self._encoder: Optional[UNIFoundationEncoder] = None
        self._decoders: dict[str, NicheGATDecoder] = {}

    def set_progress_callback(self, callback) -> None:
        """Bind the UI progress bar."""
        self.stages.set_callback(callback)

    def _ensure_models(self, device: torch.device) -> None:
        """Lazily load the encoder and decoders."""
        if self._encoder is None:
            self._encoder = UNIFoundationEncoder(
                weights_path=self.config.uni_weight_path,
                mock_mode=self.config.mock_demo_mode,
            ).to(device)
            self._encoder.eval()
            self.logger.info("Encoder ready: %s", self._encoder.describe())
        for target in self.config.resolved_targets():
            if target in self._decoders:
                continue
            path = self.config.decoder_path_for(target)
            if self.config.mock_demo_mode and not path.is_file():
                decoder = NicheGATDecoder().to(device)
                decoder.eval()
            else:
                decoder = NicheGATDecoder.from_checkpoint(path, map_location=device).to(device)
            self._decoders[target] = decoder
            self.logger.info("Decoder ready: %s", target)

    def run_image(self, image_path: Path) -> List[DenseInferenceResult]:
        """Run every selected target on one slide."""
        device = self.probe.resolve_device(self.config.device_mode)
        self._ensure_models(device)
        results: List[DenseInferenceResult] = []
        targets = self.config.resolved_targets()
        for ti, target in enumerate(targets):
            self.logger.info(
                "infer dense heatmap [%d/%d] %s + %s",
                ti + 1,
                len(targets),
                image_path.stem,
                target.lower(),
            )
            result = self._infer_one(image_path, target, device)
            results.append(result)
            mem_note = self.probe.primary_summary()
            self.logger.info(
                "Finished %s | mean=%.4f | patches=%d | %.2fs | %s",
                target,
                result.mean_abundance,
                result.n_valid_patches,
                result.elapsed_sec,
                mem_note,
            )
        self.stages.enter(InferenceStage.DONE, 1.0, "All targets complete")
        return results

    def _infer_one(
        self,
        image_path: Path,
        target: str,
        device: torch.device,
    ) -> DenseInferenceResult:
        """Four-stage inference for one target."""
        assert self._encoder is not None
        t0 = time.time()
        patch_size = int(self.config.patch_size)
        stride = int(self.config.stride)

        # [1/4] Sliding-window tile extraction
        self.stages.enter(InferenceStage.SLIDE_TILE, 0.0, image_path.name)
        bgr = self.slide_engine.read_bgr(image_path)
        rgb = self.slide_engine.read_rgb(image_path)
        h, w = rgb.shape[:2]
        mask, stats = self.mask_engine.build_mask(
            bgr, gray_threshold=self.config.gray_threshold
        )
        rows = max(0, (h - patch_size) // stride)
        cols = max(0, (w - patch_size) // stride)
        heatmap = np.full((rows, cols), np.nan, dtype=np.float64)
        to_tensor = T.Compose([T.ToTensor()])
        patch_list: List[torch.Tensor] = []
        grid_coords: List[Tuple[int, int]] = []
        spatial_coords: List[List[int]] = []
        for i, y in enumerate(range(0, h - patch_size, stride)):
            if i >= rows:
                break
            for j, x in enumerate(range(0, w - patch_size, stride)):
                if j >= cols:
                    break
                if not self.mask_engine.patch_is_valid(
                    mask, y, x, patch_size, self.config.mask_min_fraction
                ):
                    continue
                patch_list.append(to_tensor(rgb[y : y + patch_size, x : x + patch_size]))
                grid_coords.append((i, j))
                spatial_coords.append([x + patch_size // 2, y + patch_size // 2])
            self.stages.enter(
                InferenceStage.SLIDE_TILE,
                (i + 1) / max(1, rows),
                f"coverage {100 * stats.coverage_ratio:.1f}%",
            )
        if not patch_list:
            raise RuntimeError(f"No valid tissue windows extracted: {image_path}")

        # [2/4] UNI encoding
        self.stages.enter(InferenceStage.UNI_ENCODE, 0.0, f"N={len(patch_list)}")
        feats: List[torch.Tensor] = []
        loader = DataLoader(patch_list, batch_size=self.config.batch_size, shuffle=False)
        total_batches = max(1, len(loader))
        for bi, batch in enumerate(loader):
            feats.append(self._encoder(batch.to(device)).cpu())
            self.stages.enter(
                InferenceStage.UNI_ENCODE,
                (bi + 1) / total_batches,
                f"batch {bi + 1}/{total_batches}",
            )
        x_inf = torch.cat(feats, dim=0)

        # [3/4] Graph construction + GAT
        self.stages.enter(InferenceStage.GAT_DECODE, 0.0, f"k={self.config.k_neighbors}")
        edge_index, k_eff = self.graph_builder.build_edge_index(
            np.asarray(spatial_coords), device=device
        )
        decoder = self._decoders[target]
        with torch.no_grad():
            preds_log = decoder(x_inf.to(device), edge_index).cpu().numpy().reshape(-1)
        preds = np.expm1(preds_log)
        preds = np.clip(preds, a_min=0.0, a_max=None)
        self.stages.enter(InferenceStage.GAT_DECODE, 1.0, f"effective_k={k_eff}")

        # [4/4] Dense reconstruction
        self.stages.enter(InferenceStage.DENSE_RECONSTRUCT, 0.0, target)
        for idx, (gi, gj) in enumerate(grid_coords):
            heatmap[gi, gj] = float(preds[idx])
            if idx % 64 == 0:
                self.stages.enter(
                    InferenceStage.DENSE_RECONSTRUCT,
                    (idx + 1) / len(grid_coords),
                    f"filled {idx + 1}/{len(grid_coords)}",
                )
        self.stages.enter(InferenceStage.DENSE_RECONSTRUCT, 1.0, "matrix complete")
        valid = preds[np.isfinite(preds)]
        mean_ab = float(np.mean(valid)) if valid.size else float("nan")
        return DenseInferenceResult(
            target=target,
            heatmap=heatmap,
            n_valid_patches=int(len(grid_coords)),
            mean_abundance=mean_ab,
            elapsed_sec=time.time() - t0,
            image_path=Path(image_path),
        )
