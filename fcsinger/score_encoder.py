from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import TransformerEncoderLayer, f0_to_semitone
from .timing import FRAME_TIMING_FEATURE_DIM, expand_200hz, expand_hard_200hz, extract_event_features, frame_timing_features, boundary_target_200
from .phone_vocab import padding_mask, valid_mask as valid_phone_mask
F0_MODE_CENTS = {'strict': 0.0, 'assisted': 25.0, 'natural': 50.0, 'free': 2400.0}

def f0_mode_max_cents(cfg, mode):
    default = F0_MODE_CENTS.get(mode)
    if default is None:
        return None
    if mode == 'free' and cfg is not None:
        return float(getattr(getattr(cfg, 'model', None), 'f0_max_cents', default))
    return default

def cents_to_log_scale(cents: float) -> float:
    return float(cents) * math.log(2.0) / 1200.0

def limit_f0_residual(f0, pitch_frames, max_cents: float):
    base = torch.where(pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), torch.zeros_like(pitch_frames))
    if max_cents is None:
        return (f0, base)
    if float(max_cents) <= 0.0:
        return (base, base)
    s = cents_to_log_scale(max_cents)
    ratio = (f0 / base.clamp_min(1e-06)).clamp(math.exp(-s), math.exp(s))
    out = torch.where(pitch_frames > 0, base * ratio, torch.zeros_like(f0))
    return (out, base)

class ScoreEncoder(nn.Module):

    def __init__(self, cfg, n_phonemes: int):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.phn_emb = nn.Embedding(n_phonemes, d, padding_idx=0)
        self.pitch_proj = nn.Linear(1, d)
        self.attention_type = str(getattr(m, 'attention_type', 'full')).lower()
        self.use_abs_pos_emb = bool(getattr(m, 'use_abs_pos_emb', self.attention_type != 'local_bidirectional'))
        self.pos_emb = nn.Parameter(torch.randn(1, 4096, d) * 0.02)
        self.pos_emb.requires_grad_(self.use_abs_pos_emb)
        lr_cfg = getattr(m, 'local_radius', [6, 8, 8, 10])
        is_local = self.attention_type in ('local', 'local_bidirectional', 'local_bidir')
        if is_local and isinstance(lr_cfg, (list, tuple)) and (len(lr_cfg) != int(m.score_layers)):
            raise ValueError(f'[ScoreEncoder] local_radius 长度={len(lr_cfg)} != score_layers={int(m.score_layers)}（{list(lr_cfg)}）；第五轮要求精确一致，请改配置（15h 方案A [6,8,8]）')
        if isinstance(lr_cfg, (int, float)):
            radii = [int(lr_cfg)] * int(m.score_layers)
        else:
            radii = [int(x) for x in lr_cfg]
            while len(radii) < int(m.score_layers):
                radii.append(radii[-1])
        self.local_radii = radii[:int(m.score_layers)]
        self.layers = nn.ModuleList([TransformerEncoderLayer(d, m.score_heads, m.score_ffn, m.score_dropout, local_radius=self.local_radii[i] if is_local else None, use_rel_pos=is_local) for i in range(int(m.score_layers))])
        self.norm = nn.LayerNorm(d)
        self.ds_factor = m.ds_factor
        self.dur_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        init_frames = float(getattr(m, 'dur_init_frames', 25)) * self.ds_factor
        nn.init.zeros_(self.dur_head[-1].weight)
        self.dur_head[-1].bias.data.fill_(max(2.0, init_frames - 1.0))
        self.f0_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.voicing_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.boundary_radius = int(getattr(m, 'boundary_radius', 1))
        self.f0_mode = getattr(m, 'f0_mode', None)
        if self.f0_mode in F0_MODE_CENTS:
            self.f0_expr_scale = cents_to_log_scale(F0_MODE_CENTS[self.f0_mode])
        else:
            self.f0_expr_scale = float(getattr(m, 'f0_expr_scale', 0.12))
        if self.f0_mode == 'free':
            self.f0_expr_scale = cents_to_log_scale(f0_mode_max_cents(cfg, 'free'))
            nn.init.zeros_(self.f0_head[-1].weight)
            nn.init.zeros_(self.f0_head[-1].bias)
        self.use_frame_condition = bool(getattr(m, 'use_frame_condition', True))
        if self.use_frame_condition:
            n_scalar = int(FRAME_TIMING_FEATURE_DIM)
            in_dim = 3 * d + n_scalar
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1234 + int(d))
                self.frame_cond = nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d))
            nn.init.zeros_(self.frame_cond[-1].weight)
            nn.init.zeros_(self.frame_cond[-1].bias)
        else:
            self.frame_cond = None

    def _frame_condition_bias_from_info(self, info):
        if self.frame_cond is None:
            return None
        e_cur = self.phn_emb(info['owner_ids'])
        e_prev = self.phn_emb(info['prev_ids'])
        e_next = self.phn_emb(info['next_ids'])
        x = torch.cat([e_cur, e_prev, e_next, info['feats']], dim=-1)
        return self.frame_cond(x) * info['frame_valid'].to(x.dtype).unsqueeze(-1)

    def _frame_condition_bias(self, phn_id, dur, target_frames, valid_phn):
        if self.frame_cond is None:
            return None
        info = frame_timing_features(phn_id, dur, target_frames=target_frames, valid_mask=valid_phn)
        return self._frame_condition_bias_from_info(info)

    def encode_notes(self, phn_id, phn_dur, note_pitch):
        B, L = phn_id.shape
        h = self.phn_emb(phn_id) + self.pitch_proj(note_pitch.float().unsqueeze(-1))
        if self.use_abs_pos_emb:
            h = h + self.pos_emb[:, :L, :]
        pad = padding_mask(phn_id, phn_dur)
        mask = pad
        for layer in self.layers:
            h = layer(h, key_padding_mask=mask)
        h = self.norm(h)
        dur_pred = F.softplus(self.dur_head(h).squeeze(-1)) + 1.0
        return (h, dur_pred)

    @staticmethod
    def _expand(h, durations, target_frames=None, valid_mask=None):
        outs = []
        for i in range(h.shape[0]):
            d = durations[i]
            if valid_mask is not None:
                d = torch.where(valid_mask[i], d.clamp_min(1.0), torch.zeros_like(d))
            else:
                d = d.clamp_min(1.0)
            reps = h[i].repeat_interleave(d.round().long(), dim=0)
            outs.append(reps)
        T = max((o.shape[0] for o in outs))
        if target_frames is not None:
            T = target_frames
        frame = torch.zeros(h.shape[0], T, h.shape[-1], device=h.device, dtype=h.dtype)
        for i, o in enumerate(outs):
            n = min(o.shape[0], T)
            frame[i, :n] = o[:n]
        return frame

    def forward(self, phn_id, phn_dur, note_pitch, target_frames=None, use_pred_dur=False):
        h, dur_pred = self.encode_notes(phn_id, phn_dur, note_pitch)
        chosen_dur = dur_pred if use_pred_dur else phn_dur.float()
        valid_phn = valid_phone_mask(phn_id, phn_dur)
        frame_h = self._expand(h, chosen_dur, target_frames, valid_mask=valid_phn)
        pitch_frames = self._expand(note_pitch.float().unsqueeze(-1), chosen_dur, target_frames, valid_mask=valid_phn).squeeze(-1)
        base_hz = torch.where(pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), 0.0)
        delta = torch.tanh(self.f0_head(frame_h).squeeze(-1)) * self.f0_expr_scale
        f0_pred = base_hz * torch.exp(delta)
        voiced_gt = (pitch_frames > 0).float()
        voicing_logits = self.voicing_head(frame_h).squeeze(-1)
        voicing_pred = torch.sigmoid(voicing_logits) * voiced_gt
        return {'frame_hidden': frame_h, 'dur_pred': dur_pred, 'f0_pred': f0_pred, 'f0_pred_hz': f0_pred, 'f0_residual_log': delta, 'voicing_pred': voicing_pred, 'voicing_logits': voicing_logits, 'pitch_frames': pitch_frames}

    def forward_200(self, phn_id, dur_frames200, note_pitch, target_frames=None, use_pred_dur=False, boundary_dur=None):
        h, dur_pred = self.encode_notes(phn_id, dur_frames200, note_pitch)
        chosen = dur_pred if use_pred_dur else dur_frames200.float()
        valid_phn = valid_phone_mask(phn_id, dur_frames200)
        frame_h = expand_200hz(h, chosen, target_frames, valid_mask=valid_phn)
        event_feats = None
        if self.frame_cond is not None:
            info = frame_timing_features(phn_id, chosen, target_frames=frame_h.shape[1], valid_mask=valid_phn)
            bias = self._frame_condition_bias_from_info(info)
            if bias is not None and bias.shape[1] == frame_h.shape[1]:
                frame_h = frame_h + bias
            event_feats = extract_event_features(info['feats'])
        pitch_frames = expand_hard_200hz(note_pitch.float().unsqueeze(-1), chosen, target_frames, valid_mask=valid_phn).squeeze(-1)
        base_hz = torch.where(pitch_frames > 0, 440.0 * 2.0 ** ((pitch_frames - 69.0) / 12.0), 0.0)
        delta = torch.tanh(self.f0_head(frame_h).squeeze(-1)) * self.f0_expr_scale
        f0_pred = base_hz * torch.exp(delta)
        voiced_gt = (pitch_frames > 0).float()
        voicing_logits = self.voicing_head(frame_h).squeeze(-1)
        voicing_pred = torch.sigmoid(voicing_logits) * voiced_gt
        if target_frames is None:
            target_frames = frame_h.shape[1]
        bnd_dur = boundary_dur if boundary_dur is not None else chosen
        boundary = boundary_target_200(bnd_dur, target_frames, radius=self.boundary_radius * self.ds_factor, valid_mask=valid_phn)
        return {'frame_hidden': frame_h, 'dur_pred': dur_pred, 'f0_pred': f0_pred, 'f0_pred_hz': f0_pred, 'f0_residual_log': delta, 'voicing_pred': voicing_pred, 'voicing_logits': voicing_logits, 'pitch_frames': pitch_frames, 'boundary': boundary, 'event_feats': event_feats}
