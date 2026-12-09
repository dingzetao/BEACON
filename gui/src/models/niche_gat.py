"""Graph-attention niche abundance decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.constants import UNI_FEATURE_DIM

try:
    from torch_geometric.nn import GATConv
except ImportError as exc:  # pragma: no cover
    raise ImportError("torch-geometric is required: pip install torch-geometric") from exc


class NicheGATDecoder(nn.Module):
    """
    Spatial graph-attention decoder.

    Maps a UNI patch embedding to a single niche-abundance scalar
    (trained in log1p space; expm1 is applied at inference).
    """

    def __init__(
        self,
        input_dim: int = UNI_FEATURE_DIM,
        hidden_dim: int = 64,
        out_dim: int = 128,
        num_heads: int = 4,
        dropout1: float = 0.3,
        dropout2: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, dropout=dropout1)
        self.gat2 = GATConv(
            hidden_dim * num_heads,
            out_dim,
            heads=1,
            concat=False,
            dropout=dropout2,
        )
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x:
            Node features [N, input_dim]
        edge_index:
            COO edge index [2, E]
        """
        h = F.elu(self.gat1(x, edge_index))
        h = F.elu(self.gat2(h, edge_index))
        return torch.relu(self.mlp(h))

    def load_checkpoint(self, path: Path, map_location: str | torch.device = "cpu") -> None:
        """Load weights from a .pth file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Decoder weights not found: {path}")
        state = torch.load(str(path), map_location=map_location)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        self.load_state_dict(state, strict=False)
        self.eval()

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        map_location: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> "NicheGATDecoder":
        """Factory: create a decoder and load weights."""
        model = cls(**kwargs)
        model.load_checkpoint(path, map_location=map_location)
        return model

    def hyperparams(self) -> Dict[str, object]:
        """Export a short hyperparameter description."""
        return {
            "input_dim": self.input_dim,
            "architecture": "GAT(4-head)->GAT(1-head)->MLP->scalar",
            "target_transform": "log1p / expm1",
        }
