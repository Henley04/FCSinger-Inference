from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .speaker_contract import IDENTITY_BRIDGE_VERSION
IDENTITY_BRIDGE_VERSION = IDENTITY_BRIDGE_VERSION

class IdentityBridge(nn.Module):

    def __init__(self, in_dim: int=192, out_dim: int=256, rank: int=16, residual_limit: float=0.15):
        super().__init__()
        in_dim, out_dim, rank = (int(in_dim), int(out_dim), int(rank))
        if out_dim < in_dim:
            raise ValueError(f'[IdentityBridge] 需要 out_dim >= in_dim，收到 {out_dim} < {in_dim}')
        if rank <= 0:
            raise ValueError(f'[IdentityBridge] rank 必须为正整数，收到 {rank}')
        if residual_limit <= 0:
            raise ValueError(f'[IdentityBridge] residual_limit 必须为正，收到 {residual_limit}')
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.residual_limit = float(residual_limit)
        self.version = IDENTITY_BRIDGE_VERSION
        q = torch.zeros(out_dim, in_dim, dtype=torch.float32)
        q[:in_dim, :] = torch.eye(in_dim, dtype=torch.float32)
        self.register_buffer('q', q)
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def residual(self, identity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = F.normalize(identity.float(), p=2, dim=-1, eps=1e-08)
        base = F.linear(e, self.q)
        raw = self.up(F.silu(self.down(e))).float()
        norm = raw.norm(dim=-1, keepdim=True)
        scale = (self.residual_limit / norm.clamp_min(1e-08)).clamp(max=1.0)
        return (base, raw * scale)

    def forward(self, identity: torch.Tensor) -> torch.Tensor:
        if identity.shape[-1] != self.in_dim:
            raise ValueError(f'[IdentityBridge] 输入维度需为 {self.in_dim}，实际 {tuple(identity.shape)}')
        if not torch.isfinite(identity).all():
            raise ValueError('[IdentityBridge] 输入身份向量含 NaN/Inf')
        base, delta = self.residual(identity)
        out = F.normalize(base + delta, p=2, dim=-1, eps=1e-08)
        return out
