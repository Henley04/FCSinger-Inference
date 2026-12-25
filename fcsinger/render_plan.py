from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from .timing import frame_owner_200, expand_hard_200hz, frames_to_200
from .score_encoder import limit_f0_residual, F0_MODE_CENTS

@dataclass(frozen=True)
class RenderPlan:
    phn_id: torch.Tensor
    dur_frames200: torch.Tensor
    note_pitch: torch.Tensor
    f0_mode: str = 'strict'
    valid_mask: Optional[torch.Tensor] = None

    def __post_init__(self):
        if self.f0_mode not in F0_MODE_CENTS:
            raise ValueError(f'RenderPlan.f0_mode 非法: {self.f0_mode!r}（可选 {sorted(F0_MODE_CENTS)}）')
        if self.dur_frames200.shape != self.phn_id.shape:
            raise ValueError(f'phn_id {tuple(self.phn_id.shape)} 与 dur {tuple(self.dur_frames200.shape)} 形状不一致')
        if self.note_pitch.shape != self.phn_id.shape:
            raise ValueError(f'phn_id {tuple(self.phn_id.shape)} 与 note_pitch {tuple(self.note_pitch.shape)} 形状不一致')
        if (self.dur_frames200 < 0).any():
            raise ValueError('RenderPlan 含负时长（契约：时长非负）')

    def total_frames(self) -> int:
        d = self.dur_frames200.float()
        if self.valid_mask is not None:
            d = torch.where(self.valid_mask.to(torch.bool), d.clamp_min(0.0), torch.zeros_like(d))
        else:
            d = d.clamp_min(0.0)
        return int(d.sum(dim=1).round().max().item())

    def frame_owner(self):
        return frame_owner_200(self.dur_frames200, valid_mask=self.valid_mask)

    def expand_pitch(self):
        h50 = self.note_pitch.unsqueeze(-1)
        out = expand_hard_200hz(h50, self.dur_frames200, valid_mask=self.valid_mask)
        return out.squeeze(-1)

    def strict_f0_hz(self):
        if self.f0_mode != 'strict':
            raise ValueError(f'strict_f0_hz 仅适用 f0_mode=strict（当前 {self.f0_mode}）')
        pitch_frames = self.expand_pitch()
        base = torch.where(pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), torch.zeros_like(pitch_frames))
        return base

    def limit_f0(self, f0):
        pitch_frames = self.expand_pitch()
        max_cents = F0_MODE_CENTS[self.f0_mode]
        out, base = limit_f0_residual(f0, pitch_frames, max_cents)
        return (out, base)

    def output_samples(self, hop: int=120) -> int:
        return self.total_frames() * int(hop)

    def assert_length(self, actual_frames: int, hop: int=120):
        exp_frames = self.total_frames()
        if int(actual_frames) != exp_frames:
            raise AssertionError(f'输出长度 {actual_frames} 帧 != 计划 {exp_frames} 帧')
        return True

def split_phrase_spans(phn_id, dur_frames200, frame_rate: float=200.0, min_pause_sec: float=0.25, user_breaks=None):
    import numpy as np
    from .phone_vocab import PAU_ID, SIL_ID, BR_ID

    def _to_np(x):
        if hasattr(x, 'detach'):
            return x.detach().cpu().numpy()
        return np.asarray(x)
    phn = _to_np(phn_id).reshape(-1)
    dur = np.asarray(_to_np(dur_frames200), dtype=np.float64).reshape(-1)
    L = min(len(phn), len(dur))
    if L == 0:
        return []
    valid_idx = np.where(dur[:L] > 0)[0]
    if valid_idx.size == 0:
        return []
    L = int(valid_idx[-1]) + 1
    min_pause = float(min_pause_sec) * float(frame_rate)
    ub = set()
    for x in user_breaks or []:
        xi = int(x)
        if 0 < xi < L:
            ub.add(xi)
    spans, start, has_content = ([], 0, False)
    for i in range(L):
        p = int(phn[i])
        d = float(dur[i])
        if d <= 0:
            continue
        is_pause = p in (PAU_ID, SIL_ID, BR_ID)
        if not is_pause:
            has_content = True
        force = i + 1 in ub
        if is_pause and d >= min_pause and has_content or force:
            spans.append((start, i + 1))
            start = i + 1
            has_content = False
    if start < L or not spans:
        spans.append((start, L))
    return spans
