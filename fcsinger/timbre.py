from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

def aggregate_reference_embeddings(embs: torch.Tensor, weights: torch.Tensor | None=None):
    single = embs.dim() == 2
    if single:
        embs = embs.unsqueeze(0)
    e = F.normalize(embs, p=2, dim=-1)
    if weights is None:
        w = torch.ones(e.shape[:2], device=e.device, dtype=e.dtype)
    else:
        w = weights.to(device=e.device, dtype=e.dtype)
        if w.dim() == 1:
            w = w.unsqueeze(0).expand(e.shape[0], -1)
        w = w.clamp_min(0.0)
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1e-08)
    out = (e * w.unsqueeze(-1)).sum(dim=1) / denom
    out = F.normalize(out, p=2, dim=-1)
    return out.squeeze(0) if single else out

class TimbrePrototypeBank(nn.Module):

    def __init__(self, n_groups: int=12, n_registers: int=3, feat_dim: int=48):
        super().__init__()
        self.n_groups = int(n_groups)
        self.n_registers = int(n_registers)
        self.feat_dim = int(feat_dim)
        self.register_buffer('prototypes', torch.zeros(n_groups, n_registers, feat_dim))
        self.register_buffer('confidence', torch.zeros(n_groups, n_registers))

    @torch.no_grad()
    def set_prototypes(self, prototypes: torch.Tensor, confidence: torch.Tensor | None=None):
        assert prototypes.shape == self.prototypes.shape, f'prototype 形状须为 {tuple(self.prototypes.shape)}，实际 {tuple(prototypes.shape)}'
        self.prototypes.copy_(prototypes.to(self.prototypes))
        if confidence is None:
            self.confidence.fill_(1.0)
        else:
            assert confidence.shape == self.confidence.shape
            self.confidence.copy_(confidence.to(self.confidence).clamp(0.0, 1.0))

    def query(self, group_ids: torch.Tensor, register_ids: torch.Tensor, global_pred: torch.Tensor):
        if global_pred.dim() == 2:
            global_pred = global_pred.unsqueeze(1)
            squeeze = True
        else:
            squeeze = False
        B, T, D = global_pred.shape
        gi = group_ids.clamp(0, self.n_groups - 1).long()
        ri = register_ids.clamp(0, self.n_registers - 1).long()
        raw_proto = self.prototypes[gi, ri]
        finite = torch.isfinite(raw_proto).all(dim=-1)
        proto = torch.nan_to_num(raw_proto, nan=0.0, posinf=0.0, neginf=0.0)
        conf = self.confidence[gi, ri].to(global_pred.dtype)
        conf = conf * finite.to(conf.dtype)
        g = global_pred.to(proto.dtype)
        mixed = conf.unsqueeze(-1) * proto + (1.0 - conf.unsqueeze(-1)) * g
        return (mixed.squeeze(1), conf.squeeze(1)) if squeeze else (mixed, conf)

class TimbreAdapter(nn.Module):

    def __init__(self, feat_dim: int, spk_dim: int, in_dim: int, hidden: int=96, rank: int=32):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.rank = int(rank)
        self.coeff = nn.Sequential(nn.Linear(spk_dim, hidden), nn.SiLU(), nn.Linear(hidden, rank))
        self.gate = nn.Conv1d(in_dim, rank, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.basis = nn.Parameter(torch.randn(feat_dim, rank) * 0.01)

    def forward(self, hidden: torch.Tensor, spk_emb: torch.Tensor, base_spk_emb: torch.Tensor | None=None, strength: float=1.0):
        if float(strength) == 0.0:
            return hidden.new_zeros(hidden.shape[0], self.feat_dim, hidden.shape[-1])
        if base_spk_emb is None:
            base_spk_emb = torch.zeros_like(spk_emb)
        z = self.coeff(spk_emb) - self.coeff(base_spk_emb)
        g = self.gate(hidden)
        a = z.unsqueeze(-1) * g
        delta = torch.einsum('dk,bkt->bdt', self.basis, a)
        return delta * float(strength)

def multi_reference_weight(voiced_ratio: torch.Tensor, quality: torch.Tensor | None=None):
    w = voiced_ratio.float().clamp(0.0, 1.0)
    if quality is not None:
        w = w * quality.float().clamp_min(0.0)
    return w
