"""Direct 1000->256 linear projection with L2 normalization for BYOL embeddings."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectProjection(nn.Linear):
    """Linear(1000->256) followed by L2 normalization; input is L2 normalized first."""

    def __init__(self, in_dim: int = 1000, out_dim: int = 256):
        super().__init__(int(in_dim), int(out_dim))
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.shape[-1] != self.in_dim:
            raise ValueError(
                f"expected {self.in_dim}-d BYOL embedding, got {tuple(embedding.shape)}"
            )
        x = F.normalize(embedding.float(), p=2, dim=-1, eps=1e-8)
        return F.normalize(super().forward(x), p=2, dim=-1, eps=1e-8)
