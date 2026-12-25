from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class _DepthwiseSeparableBlock(nn.Module):

    def __init__(self, channels, kernel=5, dilation=1, dropout=0.05):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.dw = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        y = self.dw(x)
        y = self.pw(y)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(y)
        y = self.dropout(y)
        if mask is not None:
            y = y * mask
        return x + 0.5 * y

class MelDetailRefiner(nn.Module):

    def __init__(self, feat_dim: int, cond_dim: int, dim: int=128, blocks: int=2, kernel_size: int=5, dilation=(1, 2), dropout: float=0.05, zero_init_output: bool=True, event_gate: bool=True, event_feat_dim: int=4, gate_floor: float=0.25):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.event_gate = bool(event_gate)
        self.event_feat_dim = int(event_feat_dim)
        self.gate_floor = float(gate_floor)
        self.in_proj = nn.Conv1d(feat_dim + cond_dim, dim, 1)
        self.blocks = nn.ModuleList([_DepthwiseSeparableBlock(dim, kernel_size, int(dilation[i % len(dilation)]), dropout) for i in range(int(blocks))])
        self.out_proj = nn.Conv1d(dim, feat_dim, 1)
        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        if self.event_gate:
            self.gate_conv = nn.Conv1d(cond_dim, 1, 3, padding=1)
            nn.init.zeros_(self.gate_conv.weight)
            nn.init.constant_(self.gate_conv.bias, -2.0)
            self.gate_event = nn.Conv1d(self.event_feat_dim, 1, 1)
            nn.init.zeros_(self.gate_event.weight)
            nn.init.zeros_(self.gate_event.bias)

    @staticmethod
    def _event_prior(event_feats_bt):
        if event_feats_bt is None or event_feats_bt.shape[-1] < 3:
            return None
        p = 2.0 * event_feats_bt[..., 0:1] + 2.0 * event_feats_bt[..., 1:2] + 1.0 * event_feats_bt[..., 2:3]
        return p.transpose(1, 2)

    def _normalize_event_feats(self, event_feats, T, device, dtype):
        if event_feats is None:
            return None
        ef = torch.as_tensor(event_feats, device=device, dtype=dtype)
        if ef.dim() == 2:
            ef = ef.unsqueeze(0)
        if ef.dim() != 3:
            return None
        if ef.shape[-1] != self.event_feat_dim and ef.shape[1] == self.event_feat_dim:
            ef = ef.transpose(1, 2)
        if ef.shape[-1] != self.event_feat_dim:
            return None
        if ef.shape[1] > T:
            ef = ef[:, :T]
        elif ef.shape[1] < T:
            ef = F.pad(ef, (0, 0, 0, T - ef.shape[1]))
        return ef

    def forward(self, feat_norm, event_hidden=None, mask=None, event_feats=None, return_aux: bool=False, silence_gate=None):
        if event_hidden is None:
            raise ValueError('[MelRefiner] event_hidden 不能为空（禁止退回读 F0-conditioned h2）')
        if feat_norm.shape[-1] != event_hidden.shape[-1]:
            event_hidden = F.interpolate(event_hidden, size=feat_norm.shape[-1], mode='nearest')
        x = torch.cat([feat_norm, event_hidden], dim=1)
        x = F.silu(self.in_proj(x))
        if mask is not None:
            x = x * mask
        for block in self.blocks:
            x = block(x, mask=mask)
        delta = self.out_proj(x)
        gate = None
        if self.event_gate:
            gate_logits = self.gate_conv(event_hidden)
            ef = self._normalize_event_feats(event_feats, gate_logits.shape[-1], gate_logits.device, gate_logits.dtype)
            if ef is not None:
                gate_logits = gate_logits + self.gate_event(ef.transpose(1, 2))
                gate_logits = gate_logits + self._event_prior(ef)
            gate = torch.sigmoid(gate_logits)
            gating = self.gate_floor + (1.0 - self.gate_floor) * gate
            delta = delta * gating
        if mask is not None:
            delta = delta * mask
        if silence_gate is not None:
            delta = delta * silence_gate.to(delta.dtype)
        out = feat_norm + delta
        if return_aux:
            return (out, {'delta': delta, 'gate': gate, 'silence_gate': silence_gate})
        return out
