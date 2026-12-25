from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import ConvNorm

def build_projection(in_dim, out_dim, n_layers, hidden_dim=None):
    hidden_dim = hidden_dim or out_dim
    dims = [in_dim] + [hidden_dim] * max(0, n_layers - 1) + [out_dim]
    return nn.Sequential(*[ConvNorm(dims[i], dims[i + 1], 5) for i in range(len(dims) - 1)])

class LyricEntry(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        self.proj = build_projection(m.d_model, m.dec_dim, m.entry_proj_layers)
        self.boundary_head = nn.Sequential(ConvNorm(m.dec_dim, m.dec_dim, 5), nn.Conv1d(m.dec_dim, 1, 1))
        self.radius = m.boundary_radius
        self.ssl_proj = nn.Identity() if int(m.dec_dim) == int(m.d_model) else nn.Linear(int(m.dec_dim), int(m.d_model))

    @staticmethod
    def _project(x, layers, mask=None):
        for layer in layers:
            x = layer(x, mask=mask)
        return x

    def infer(self, frame_hidden, mask=None):
        return self._project(frame_hidden.transpose(1, 2), self.proj, mask=mask)

    @staticmethod
    def boundary_target(phn_dur, total_frames, radius=1):
        B = phn_dur.shape[0]
        target = torch.zeros(B, total_frames, device=phn_dur.device)
        for i in range(B):
            d = phn_dur[i].clamp_min(1).round().long()
            edges = torch.cat([torch.zeros(1, device=d.device), d.cumsum(0)[:-1]])
            for e in edges:
                lo = max(0, int(e) - radius)
                hi = min(total_frames, int(e) + radius + 1)
                if lo < hi:
                    target[i, lo:hi] = 1.0
        return target
