"""System configuration: defaults bind the three checkpoints under gui/model/."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GRAY_THRESHOLD,
    DEFAULT_K_NEIGHBORS,
    DEFAULT_MASK_MIN_FRACTION,
    DEFAULT_PATCH_SIZE,
    DEFAULT_STRIDE,
    DeviceMode,
    TAM_WEIGHT_FILENAME,
    TARGET_TAM,
    TARGET_TUMOR,
    TUMOR_WEIGHT_FILENAME,
    UNI_WEIGHT_FILENAME,
)


@dataclass
class SystemConfig:
    """
    Global configuration for the BEACON System.

    Paths are relative to the package root or injected by the caller.
    Do not hard-code personal absolute paths.
    """

    package_root: Path
    model_dir: Path
    uni_weight_path: Path
    tumor_weight_path: Path
    tam_weight_path: Path
    output_dir: Path
    log_dir: Path
    input_path: str = ""
    input_mode: str = "file"
    device_mode: str = DeviceMode.AUTO.value
    patch_size: int = DEFAULT_PATCH_SIZE
    stride: int = DEFAULT_STRIDE
    k_neighbors: int = DEFAULT_K_NEIGHBORS
    batch_size: int = DEFAULT_BATCH_SIZE
    mask_min_fraction: float = DEFAULT_MASK_MIN_FRACTION
    gray_threshold: int = DEFAULT_GRAY_THRESHOLD
    enable_tumor: bool = True
    enable_tam: bool = True
    palette: str = "Jet"
    overlay_alpha: float = 0.45
    mock_demo_mode: bool = False
    selected_targets: List[str] = field(default_factory=lambda: [TARGET_TUMOR, TARGET_TAM])

    @classmethod
    def from_package_root(cls, package_root: Path) -> "SystemConfig":
        """
        Build the default configuration from the package root.

        Parameters
        ----------
        package_root:
            Package root that contains `model/` and `src/`.
        """
        root = Path(package_root).resolve()
        model_dir = root / "model"
        return cls(
            package_root=root,
            model_dir=model_dir,
            uni_weight_path=model_dir / UNI_WEIGHT_FILENAME,
            tumor_weight_path=model_dir / TUMOR_WEIGHT_FILENAME,
            tam_weight_path=model_dir / TAM_WEIGHT_FILENAME,
            output_dir=root / "outputs" / "runs",
            log_dir=root / "outputs" / "logs",
        )

    def ensure_directories(self) -> None:
        """Create output and log directories."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def weight_map(self) -> Dict[str, Path]:
        """Return the path map for the three core checkpoints."""
        return {
            "uni": self.uni_weight_path,
            TARGET_TUMOR: self.tumor_weight_path,
            TARGET_TAM: self.tam_weight_path,
        }

    def resolved_targets(self) -> List[str]:
        """Return the currently selected niche targets."""
        targets: List[str] = []
        if self.enable_tumor or TARGET_TUMOR in self.selected_targets:
            targets.append(TARGET_TUMOR)
        if self.enable_tam or TARGET_TAM in self.selected_targets:
            targets.append(TARGET_TAM)
        # Deduplicate while preserving order.
        seen = set()
        ordered: List[str] = []
        for t in targets:
            if t not in seen:
                ordered.append(t)
                seen.add(t)
        return ordered

    def decoder_path_for(self, target: str) -> Path:
        """Return the GAT decoder weight path for a target name."""
        if target == TARGET_TUMOR:
            return self.tumor_weight_path
        if target in (TARGET_TAM, "Mac_EREG", "TAM_EREG"):
            return self.tam_weight_path
        raise KeyError(f"Unknown niche target: {target}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Path):
                raw[key] = str(value)
        return raw

    def save_json(self, path: Path) -> None:
        """Write a configuration snapshot to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "SystemConfig":
        """Restore configuration from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "package_root",
            "model_dir",
            "uni_weight_path",
            "tumor_weight_path",
            "tam_weight_path",
            "output_dir",
            "log_dir",
        ):
            if key in data:
                data[key] = Path(data[key])
        return cls(**data)

    def validate_for_inference(self) -> List[str]:
        """
        Validate settings before inference. Return warnings; raise on fatal errors.

        Returns
        -------
        List[str]
            Non-fatal warning messages.
        """
        warnings: List[str] = []
        if not self.input_path:
            raise ValueError("No input path specified. Import a slide or a batch directory first.")
        if not self.resolved_targets():
            raise ValueError("Enable at least one of Tumor_EGFR or Mac_EREG.")
        if self.patch_size not in (128, 224):
            warnings.append(
                f"Unusual patch_size={self.patch_size}; 128 or 224 is recommended."
            )
        if self.stride <= 0:
            raise ValueError("stride must be a positive integer.")
        if self.mock_demo_mode:
            warnings.append(
                "Offline Mock/Demo mode is on; cached features will simulate inference."
            )
        return warnings
