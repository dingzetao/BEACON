"""UNI vision foundation-model feature encoder wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.constants import UNI_FEATURE_DIM, UNI_INPUT_SIZE


class UNIFoundationEncoder(nn.Module):
    """
    Frozen UNI foundation-model encoder.

    Prefers TRIDENT ``encoder_factory('uni_v1')`` with
    ``model/uni_pytorch_model.bin``. In Mock mode a lightweight projection
    stands in for the real encoder.
    """

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        mock_mode: bool = False,
        feature_dim: int = UNI_FEATURE_DIM,
    ) -> None:
        super().__init__()
        self.weights_path = Path(weights_path) if weights_path else None
        self.mock_mode = bool(mock_mode)
        self.feature_dim = int(feature_dim)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        self._backend: Optional[nn.Module] = None
        self._mock_proj: Optional[nn.Module] = None
        if self.mock_mode:
            self._init_mock()
        else:
            self._init_trident()

    def _init_mock(self) -> None:
        """Initialize the offline Mock encoder."""
        self._mock_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, self.feature_dim),
        )
        for p in self._mock_proj.parameters():
            p.requires_grad = False
        self._mock_proj.eval()

    def _init_trident(self) -> None:
        """Load TRIDENT UNI_v1 weights."""
        try:
            from trident.patch_encoder_models import encoder_factory
        except ImportError as exc:
            raise ImportError(
                "Formal inference requires TRIDENT and UNI weights; "
                "set mock_demo_mode=True for an offline demo."
            ) from exc
        kwargs = {}
        if self.weights_path is not None and self.weights_path.is_file():
            kwargs["weights_path"] = str(self.weights_path)
        self._backend = encoder_factory("uni_v1", **kwargs)
        for p in self._backend.parameters():
            p.requires_grad = False
        self._backend.eval()

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize the input tensor to ImageNet statistics at 224x224."""
        if x.ndim != 4:
            raise ValueError(f"Expected a 4D NCHW tensor, got shape={tuple(x.shape)}")
        if x.shape[-1] != UNI_INPUT_SIZE or x.shape[-2] != UNI_INPUT_SIZE:
            x = F.interpolate(
                x,
                size=(UNI_INPUT_SIZE, UNI_INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
            )
        return (x - self.mean) / self.std

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch and return [N, feature_dim]."""
        x = self.preprocess(x)
        if self.mock_mode:
            assert self._mock_proj is not None
            # Mock: project channel means of the normalized image so the dimension is reproducible.
            feats = self._mock_proj(x)
            return feats.float()
        assert self._backend is not None
        return self._backend(x).float()

    def describe(self) -> str:
        """Return a status description of the encoder."""
        mode = "Mock" if self.mock_mode else "UNI_v1"
        wp = str(self.weights_path) if self.weights_path else "default"
        return f"UNIFoundationEncoder[{mode}] dim={self.feature_dim} weights={wp}"
