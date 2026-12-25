from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNorm(nn.Module):

    def __init__(self, in_ch, out_ch, kernel=5, dilation=1, causal=False, act=True):
        super().__init__()
        pad = dilation * (kernel - 1)
        self.left_pad = pad if causal else pad // 2
        self.right_pad = 0 if causal else pad - pad // 2
        self.act = bool(act)
        self.conv = nn.utils.weight_norm(nn.Conv1d(in_ch, out_ch, kernel, padding=0, dilation=dilation))

    def forward(self, x, mask=None):
        if self.left_pad:
            x = F.pad(x, (self.left_pad, self.right_pad))
        y = self.conv(x)
        if self.act:
            y = F.silu(y)
        if mask is not None:
            y = y * mask
        return y

class ResBlock1D(nn.Module):

    def __init__(self, channels, kernel=5, dilations=(1, 3), dropout=0.0, film_dim=None):
        super().__init__()
        self.convs = nn.ModuleList([ConvNorm(channels, channels, kernel, d) for d in dilations])
        self.dropout = nn.Dropout(dropout)
        self.film = None
        if film_dim is not None:
            self.film = FiLM(film_dim, channels)

    def forward(self, x, cond=None, film_gb=None, mask=None):
        y = x
        gb = film_gb
        if self.film is not None and cond is not None and (gb is None):
            gb = self.film.precompute(cond)
        for conv in self.convs:
            y = conv(y, mask=mask)
            if self.film is not None and (cond is not None or gb is not None):
                y = self.film(y, cond=cond, gamma_beta=gb)
                if mask is not None:
                    y = y * mask
            y = self.dropout(y)
        return x + 0.5 * y

class FiLM(nn.Module):

    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.mlp = nn.Linear(cond_dim, feature_dim * 2)

    def precompute(self, cond):
        if cond is None:
            raise ValueError('FiLM.precompute 需要 cond')
        if cond.dim() not in (2, 3):
            raise ValueError(f'FiLM cond 必须是 [B,C] 或 [B,C,T]，实际 {tuple(cond.shape)}')
        if cond.dim() == 2:
            return self.mlp(cond).unsqueeze(-1)
        return self.mlp(cond.transpose(1, 2)).transpose(1, 2)

    def forward(self, x, cond=None, gamma_beta=None):
        if gamma_beta is None:
            if cond is None:
                raise ValueError('FiLM 需要 cond 或 gamma_beta')
            if cond.shape[0] != x.shape[0]:
                raise ValueError(f'FiLM batch 不一致：x={tuple(x.shape)} cond={tuple(cond.shape)}')
            gamma_beta = self.precompute(cond)
            if cond.dim() == 3 and gamma_beta.shape[-1] == 1 and (x.shape[-1] != 1):
                gamma_beta = gamma_beta.expand(-1, -1, x.shape[-1])
        elif gamma_beta.shape[0] != x.shape[0]:
            raise ValueError(f'FiLM batch 不一致：x={tuple(x.shape)} gamma_beta={tuple(gamma_beta.shape)}')
        if gamma_beta.shape[-1] == 1 and x.shape[-1] != 1:
            gamma_beta = gamma_beta.expand(-1, -1, x.shape[-1])
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return x * gamma + beta

class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1, local_radius=None, use_rel_pos=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model))
        self.drop = nn.Dropout(dropout)
        self.nhead = int(nhead)
        self.local_radius = int(local_radius) if local_radius and int(local_radius) > 0 else None
        self.use_rel_pos = bool(use_rel_pos and self.local_radius is not None)
        if self.use_rel_pos:
            self.rel_pos_bias = nn.Parameter(torch.zeros(2 * self.local_radius + 1, self.nhead))

    def _local_attn_mask(self, h: torch.Tensor, key_padding_mask):
        B, L, _ = h.shape
        dev, dt = (h.device, h.dtype)
        idx = torch.arange(L, device=dev)
        dist = idx[None, :] - idx[:, None]
        allowed = dist.abs() <= self.local_radius
        allowed = allowed.unsqueeze(0).expand(B, -1, -1)
        if key_padding_mask is not None:
            kp = key_padding_mask.to(device=dev, dtype=torch.bool)
            allowed = allowed & (~kp).unsqueeze(1)
            row_any = allowed.any(dim=-1)
            diag = torch.eye(L, device=dev, dtype=torch.bool).unsqueeze(0)
            allowed = allowed | diag & (~row_any).unsqueeze(-1)
        if self.use_rel_pos:
            ridx = dist.clamp(-self.local_radius, self.local_radius) + self.local_radius
            bias = self.rel_pos_bias[ridx].permute(2, 0, 1)
            bias = bias.unsqueeze(0).expand(B, -1, -1, -1)
        else:
            bias = torch.zeros(B, self.nhead, L, L, device=dev, dtype=dt)
        neg = -1000000000.0 if dt in (torch.float32, torch.float64) else -10000.0
        bias = bias.masked_fill(~allowed.unsqueeze(1), float(neg))
        return bias.reshape(B * self.nhead, L, L)

    def forward(self, x, key_padding_mask=None):
        h = self.norm1(x)
        if self.local_radius is not None:
            attn_mask = self._local_attn_mask(h, key_padding_mask)
            attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, key_padding_mask=None, need_weights=False)
        else:
            attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)
        h = self.norm2(x)
        return x + self.drop(self.ffn(h))

class GradientReversal(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output.neg() * ctx.alpha, None)

def grad_reverse(x, alpha=0.1):
    return GradientReversal.apply(x, alpha)

class Upsample1D(nn.Module):

    def __init__(self, in_ch, out_ch, factor, kernel=5, act=True):
        super().__init__()
        self.factor = factor
        self.conv = ConvNorm(in_ch, out_ch, kernel, act=act)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.factor, mode='nearest')
        return self.conv(x)

def f0_to_semitone(f0: torch.Tensor, ref: float=440.0) -> torch.Tensor:
    eps = 1e-06
    valid = f0 > 0
    semitone = 69.0 + 12.0 * torch.log2(f0.clamp_min(eps) / float(ref))
    return torch.where(valid, semitone, torch.zeros_like(semitone))

def length_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    idx = torch.arange(max_len, device=lengths.device)[None, :]
    return idx >= lengths[:, None]
