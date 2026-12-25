from __future__ import annotations
import math
import torch
NEUTRAL = 0.0
RENDER_CONTROL_NAMES = ('energy', 'brightness', 'formant', 'vibrato', 'breathiness')
MEL_DB_MIN = -140.0
MEL_DB_MAX = -1.8
ENERGY_MAX_DB = 12.0
BRIGHTNESS_MAX_TILT_DB = 6.0
FORMANT_MAX_SHIFT_BINS = 6.0
VIBRATO_MAX_CENTS = 60.0
BREATHINESS_MAX_MIX = 0.8
BREATH_SINE_CUT = 0.6
BREATH_NOISE_BOOST = 1.5

def _is_neutral(amount) -> bool:
    if torch.is_tensor(amount):
        return bool(torch.all(amount == NEUTRAL))
    return float(amount) == NEUTRAL

def _broadcast(amount, target: torch.Tensor):
    if not torch.is_tensor(amount):
        return amount
    if amount.dim() == 1 and target.dim() >= 2:
        shape = [1] * target.dim()
        shape[0] = amount.shape[0]
        return amount.view(shape)
    if amount.dim() == 2 and target.dim() == 3 and (tuple(amount.shape) == (target.shape[0], target.shape[2])):
        return amount.unsqueeze(1)
    return amount

def apply_energy(mel_db: torch.Tensor, amount) -> torch.Tensor:
    if _is_neutral(amount):
        return mel_db
    gain = ENERGY_MAX_DB * _broadcast(amount, mel_db)
    return mel_db + gain

def apply_brightness(mel_db: torch.Tensor, amount) -> torch.Tensor:
    if _is_neutral(amount):
        return mel_db
    slope = BRIGHTNESS_MAX_TILT_DB * _broadcast(amount, mel_db)
    w = torch.linspace(-1.0, 1.0, mel_db.shape[1], device=mel_db.device, dtype=mel_db.dtype).view(1, -1, 1)
    tilted = mel_db + slope * w
    p0 = torch.pow(10.0, mel_db / 10.0).sum(dim=1, keepdim=True).clamp_min(1e-30)
    p1 = torch.pow(10.0, tilted / 10.0).sum(dim=1, keepdim=True).clamp_min(1e-30)
    g = 10.0 * torch.log10(p0 / p1)
    return tilted + g

def _formant_shift_bins(amount, B: int, T: int, device, dtype) -> torch.Tensor:
    scale = FORMANT_MAX_SHIFT_BINS
    if torch.is_tensor(amount):
        a = amount.to(device=device, dtype=dtype)
        if a.dim() == 0:
            return a.expand(B, T) * scale
        if a.dim() == 1:
            return a[:, None].expand(B, T) * scale
        if a.dim() == 2 and tuple(a.shape) in ((B, T), (B, 1)):
            return a.expand(B, T) * scale
        raise ValueError(f'formant amount 须为标量/[B]/[B,T]/[B,1]，实际 {tuple(a.shape)}')
    return torch.full((B, T), float(amount) * scale, device=device, dtype=dtype)

def apply_formant(mel_db: torch.Tensor, amount) -> torch.Tensor:
    if _is_neutral(amount):
        return mel_db
    B, C, T = mel_db.shape
    shift = _formant_shift_bins(amount, B, T, mel_db.device, mel_db.dtype)
    frame_mean = mel_db.mean(dim=1, keepdim=True)
    k = 5 if C >= 5 else C if C % 2 == 1 else C - 1
    k = max(1, k)
    pad = k // 2
    if k > 1 and pad > 0:
        padded = torch.nn.functional.pad(mel_db.transpose(1, 2), (pad, pad), mode='replicate')
        env = torch.nn.functional.avg_pool1d(padded, kernel_size=k, stride=1).transpose(1, 2)
    else:
        env = mel_db
    res = mel_db - env
    arange = torch.arange(C, device=mel_db.device, dtype=mel_db.dtype).view(1, 1, C)
    src = arange.expand(B, T, C) - shift[..., None]
    lo = src.floor().long().clamp(0, C - 1)
    hi = src.ceil().long().clamp(0, C - 1)
    w = (src - lo.to(src.dtype)).clamp(0.0, 1.0)
    lo, hi, w = (lo.permute(0, 2, 1), hi.permute(0, 2, 1), w.permute(0, 2, 1))
    env_shift = env.gather(1, lo) * (1.0 - w) + env.gather(1, hi) * w
    out = env_shift + res
    out = out + (frame_mean - out.mean(dim=1, keepdim=True))
    return out

def apply_vibrato(f0: torch.Tensor, voicing: torch.Tensor | None, amount=None, frame_rate: float=200.0, rate_hz: float=5.5, *, depth_cents=None, phase_rad: float=0.0, delay_ms: float=0.0, attack_ms: float=0.0, release_ms: float=0.0) -> torch.Tensor:
    if depth_cents is None:
        if _is_neutral(amount):
            return f0
        amplitude = VIBRATO_MAX_CENTS * _broadcast(amount, f0)
        T = f0.shape[-1]
        t = torch.arange(T, device=f0.device, dtype=f0.dtype) / float(frame_rate)
        cents = amplitude * torch.sin(2.0 * math.pi * float(rate_hz) * t)[None, :]
        if voicing is not None:
            cents = cents * (voicing > 0.5).to(f0.dtype)
        return f0 * torch.pow(2.0, cents / 1200.0)
    if float(depth_cents) == 0.0:
        return f0
    T = f0.shape[-1]
    t = torch.arange(T, device=f0.device, dtype=f0.dtype) / float(frame_rate)
    t_sec = t - float(delay_ms) / 1000.0
    env = torch.clamp(t_sec / max(float(attack_ms) / 1000.0, 1e-06), 0.0, 1.0) if attack_ms > 0 else (t_sec >= 0).to(f0.dtype)
    if release_ms > 0:
        rem = T / float(frame_rate) - t
        env = env * torch.clamp(rem / (float(release_ms) / 1000.0), 0.0, 1.0)
    cents = float(depth_cents) * env * torch.sin(2.0 * math.pi * float(rate_hz) * t + float(phase_rad))
    if voicing is not None:
        cents = cents * (voicing > 0.5).to(f0.dtype)
    return f0 * torch.pow(2.0, cents / 1200.0)

def apply_breathiness(noise: torch.Tensor, excitation: torch.Tensor, amount) -> torch.Tensor:
    if _is_neutral(amount):
        return excitation
    if noise.shape != excitation.shape:
        raise ValueError(f'noise/excitation 形状须一致，实际 {tuple(noise.shape)} / {tuple(excitation.shape)}')
    a = amount if torch.is_tensor(amount) else torch.as_tensor(float(amount), dtype=excitation.dtype)
    a = a.to(device=excitation.device, dtype=excitation.dtype).clamp(0.0, 1.0) * BREATHINESS_MAX_MIX
    if torch.is_tensor(a):
        B = excitation.shape[0]
        Ta = excitation.shape[-1]
        if a.dim() == 0:
            a = a.reshape(1, 1)
        elif a.dim() == 1 and a.shape[0] == B:
            a = a.view(B, 1)
        elif a.dim() == 2 and a.shape[0] == B and (a.shape[-1] != Ta):
            a = torch.nn.functional.interpolate(a.unsqueeze(1), size=Ta, mode='linear', align_corners=False).squeeze(1)
        if a.dim() >= 1 and a.shape[0] == 1 and (excitation.shape[0] > 1):
            a = a.expand(excitation.shape[0], *a.shape[1:])
    if bool(torch.all(a == 0)):
        return excitation
    theta = 0.5 * math.pi * a
    exc_rms = excitation.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-06)
    noise_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-06)
    noise_norm = noise * (exc_rms / noise_rms)
    return torch.cos(theta) * excitation + torch.sin(theta) * noise_norm

def breathiness_scales(amount):
    if _is_neutral(amount):
        return (1.0, 1.0)
    a = amount if torch.is_tensor(amount) else torch.as_tensor(float(amount), dtype=torch.float32)
    a = a.to(torch.float32)
    sine = (1.0 - BREATH_SINE_CUT * a).clamp_min(0.1)
    noise = (1.0 + BREATH_NOISE_BOOST * a).clamp_min(0.1)
    return (sine, noise)

def apply_controls(mel_db: torch.Tensor | None=None, f0: torch.Tensor | None=None, voicing: torch.Tensor | None=None, excitation: torch.Tensor | None=None, noise: torch.Tensor | None=None, *, energy=0.0, brightness=0.0, formant=0.0, vibrato=0.0, breathiness=0.0, vibrato_depth=None, vibrato_phase=0.0, vibrato_delay_ms=0.0, vibrato_attack_ms=0.0, vibrato_release_ms=0.0, gain_db=0.0, frame_rate: float=200.0, vibrato_rate_hz: float=5.5, controls=None) -> dict:
    amounts = dict(energy=energy, brightness=brightness, formant=formant, vibrato=vibrato, breathiness=breathiness)
    if controls is not None:
        if isinstance(controls, dict):
            for name in RENDER_CONTROL_NAMES:
                if name in controls:
                    amounts[name] = controls[name]
        elif torch.is_tensor(controls):
            n = len(RENDER_CONTROL_NAMES)
            if controls.dim() == 2:
                if controls.shape[-1] != n:
                    raise ValueError(f'controls [B,5] 末维须为 5，实际 {tuple(controls.shape)}')
                for i, name in enumerate(RENDER_CONTROL_NAMES):
                    amounts[name] = controls[:, i]
            elif controls.dim() == 3:
                if controls.shape[1] != n:
                    raise ValueError(f'controls [B,5,T] 第 1 维须为 5，实际 {tuple(controls.shape)}')
                for i, name in enumerate(RENDER_CONTROL_NAMES):
                    amounts[name] = controls[:, i, :]
            else:
                raise ValueError(f'controls 须为 [B,5] 或 [B,5,T]，实际 {tuple(controls.shape)}')
        else:
            raise TypeError('controls 须为 dict 或 torch.Tensor')
    energy, brightness, formant, vibrato, breathiness = (amounts[name] for name in RENDER_CONTROL_NAMES)
    out = {}
    if mel_db is not None:
        y = apply_energy(mel_db, energy)
        y = apply_brightness(y, brightness)
        y = apply_formant(y, formant)
        out['mel_db'] = y
    if f0 is not None:
        if vibrato_depth is not None:
            out['f0'] = apply_vibrato(f0, voicing, None, frame_rate, vibrato_rate_hz, depth_cents=vibrato_depth, phase_rad=vibrato_phase, delay_ms=vibrato_delay_ms, attack_ms=vibrato_attack_ms, release_ms=vibrato_release_ms)
        else:
            out['f0'] = apply_vibrato(f0, voicing, vibrato, frame_rate, vibrato_rate_hz)
    if excitation is not None:
        if noise is None:
            raise ValueError('excitation 给定时必须同时给 noise（breathiness 需要噪声源）')
        out['excitation'] = apply_breathiness(noise, excitation, breathiness)
    sine_scale, noise_scale = breathiness_scales(breathiness)
    out['sine_scale'] = sine_scale
    out['noise_scale'] = noise_scale
    out['gain_db'] = gain_db
    return out
