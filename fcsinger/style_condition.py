from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

class StyleCondition(nn.Module):

    def __init__(self, cfg, dec_dim: int, high_dim: int):
        super().__init__()
        m = getattr(cfg, 'model', None)
        hidden = int(getattr(m, 'style_hidden', 32)) if m is not None else 32
        self.dec_dim = int(dec_dim)
        self.high_dim = int(high_dim)
        self.film_low = nn.Sequential(nn.Conv1d(1, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 2 * self.dec_dim, 1))
        self.film_high = nn.Sequential(nn.Conv1d(1, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 2 * self.high_dim, 1))
        self.zero_init()

    def zero_init(self):
        for seq in (self.film_low, self.film_high):
            last = seq[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def _as_b1t(tension, like: torch.Tensor) -> torch.Tensor:
        B, _, T = like.shape
        t = torch.as_tensor(tension, device=like.device, dtype=like.dtype)
        if t.dim() == 0:
            t = t.view(1, 1, 1).expand(B, 1, T)
        elif t.dim() == 1:
            if t.shape[0] != B:
                raise ValueError(f'tension [B] 批大小 {t.shape[0]} != {B}')
            t = t.view(B, 1, 1).expand(B, 1, T)
        elif t.dim() == 2:
            if t.shape[1] == 1:
                t = t.expand(B, T)
            t = t.unsqueeze(1)
        elif t.dim() == 3:
            if t.shape[1] != 1:
                raise ValueError(f'tension [B,1,T] 第二维须为 1，实际 {tuple(t.shape)}')
        else:
            raise ValueError(f'tension 维度非法: {tuple(t.shape)}')
        if t.shape[-1] != T:
            raise ValueError(f'tension 帧数 {t.shape[-1]} != hidden 帧数 {T}')
        return t

    @staticmethod
    def _is_neutral(tension) -> bool:
        if tension is None:
            return True
        if torch.is_tensor(tension):
            return bool(torch.all(tension == 0))
        arr = np.asarray(tension)
        return bool(np.all(arr == 0))

    def apply_low(self, h: torch.Tensor, tension) -> torch.Tensor:
        if self._is_neutral(tension):
            return h
        t = self._as_b1t(tension, h)
        raw = self.film_low(t)
        g, b = raw.chunk(2, dim=1)
        g = g * t
        b = b * t
        return h * (1.0 + g) + b

    def apply_high(self, h: torch.Tensor, tension) -> torch.Tensor:
        if self._is_neutral(tension):
            return h
        t = self._as_b1t(tension, h)
        raw = self.film_high(t)
        g, b = raw.chunk(2, dim=1)
        g = g * t
        b = b * t
        return h * (1.0 + g) + b

    def neutral_identity(self, h_low, h_high):
        lo = self.apply_low(h_low, 0.0)
        hi = self.apply_high(h_high, 0.0)
        return (lo, hi)
