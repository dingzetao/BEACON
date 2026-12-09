"""System constants and enumerations."""

from __future__ import annotations

from enum import Enum
from typing import Dict, Final, List, Tuple


SOFTWARE_FULL_NAME: Final[str] = (
    "BEACON Spatial Niche Intelligence System for Bladder Cancer Pathology Images V1.0"
)
SOFTWARE_SHORT_NAME: Final[str] = "BEACON System"
SOFTWARE_VERSION: Final[str] = "V1.0"

SUPPORTED_IMAGE_SUFFIXES: Final[Tuple[str, ...]] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".svs",
)

DEFAULT_PATCH_SIZE: Final[int] = 128
DEFAULT_STRIDE: Final[int] = 128
DEFAULT_K_NEIGHBORS: Final[int] = 6
DEFAULT_BATCH_SIZE: Final[int] = 64
DEFAULT_MASK_MIN_FRACTION: Final[float] = 0.10
DEFAULT_GRAY_THRESHOLD: Final[int] = 215
UNI_FEATURE_DIM: Final[int] = 1024
UNI_INPUT_SIZE: Final[int] = 224

UNI_WEIGHT_FILENAME: Final[str] = "uni_pytorch_model.bin"
TUMOR_WEIGHT_FILENAME: Final[str] = "Tumor_EGFR_gat_abundance_head.pth"
TAM_WEIGHT_FILENAME: Final[str] = "TAM_EREG_gat_abundance_head.pth"

TARGET_TUMOR: Final[str] = "Tumor_EGFR"
TARGET_TAM: Final[str] = "Mac_EREG"
# On-disk GAT weight filename (legacy); UI niche name is Mac_EREG only.

PALETTE_NAMES: Final[List[str]] = ["Jet", "Turbo", "Viridis", "Inferno"]


class InferenceStage(str, Enum):
    """Four-stage dense inference state machine."""

    IDLE = "idle"
    SLIDE_TILE = "slide_tile"
    UNI_ENCODE = "uni_encode"
    GAT_DECODE = "gat_decode"
    DENSE_RECONSTRUCT = "dense_reconstruct"
    DONE = "done"
    FAILED = "failed"


STAGE_LABELS: Final[Dict[InferenceStage, str]] = {
    InferenceStage.SLIDE_TILE: "[1/4] Sliding-window tile extraction",
    InferenceStage.UNI_ENCODE: "[2/4] UNI foundation model feature encoding",
    InferenceStage.GAT_DECODE: "[3/4] Dense spatial graph construction and GAT decoding",
    InferenceStage.DENSE_RECONSTRUCT: "[4/4] Dense niche abundance reconstruction",
    InferenceStage.DONE: "Complete",
    InferenceStage.FAILED: "Failed",
    InferenceStage.IDLE: "Idle",
}


class RiskLevel(str, Enum):
    """Immune-resistance risk strata."""

    HIGH = "High Risk (Predicted ICB Non-responder)"
    LOW = "Low Risk (Predicted ICB Responder)"
    UNKNOWN = "Unknown"


class DeviceMode(str, Enum):
    """Compute device selection."""

    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"
