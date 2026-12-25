from __future__ import annotations
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
_THIRD_PARTY = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'vaesifigan'))
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def resolve_vae_checkpoint(path):
    p = os.path.expanduser(os.path.expandvars(str(path)))
    if os.path.isabs(p):
        return p
    in_repo = os.path.join(_REPO_ROOT, p)
    if os.path.exists(in_repo):
        return os.path.abspath(in_repo)
    return os.path.abspath(p)

def continuous_f0(f0, voicing=None):
    B, T = f0.shape
    v = f0 > 0 if voicing is None else voicing > 0.5
    device, dtype = (f0.device, f0.dtype)
    idx = torch.arange(T, device=device, dtype=torch.long)
    out = torch.zeros_like(f0)
    for b in range(B):
        vi = v[b]
        n_voiced = int(vi.sum().item())
        if n_voiced == 0:
            continue
        pos = torch.nonzero(vi, as_tuple=False).squeeze(-1)
        vals = f0[b, pos]
        if n_voiced == 1:
            out[b] = vals[0]
            continue
        first, last = (int(pos[0].item()), int(pos[-1].item()))
        out[b, :first] = vals[0]
        out[b, last:] = vals[-1]
        seg = torch.arange(first, last + 1, device=device, dtype=dtype)
        left = torch.searchsorted(pos.to(dtype), seg, right=True) - 1
        left = left.clamp(0, n_voiced - 1)
        right = (left + 1).clamp(0, n_voiced - 1)
        lp, rp = (pos[left], pos[right])
        lv, rv = (vals[left], vals[right])
        denom = (rp - lp).clamp_min(1)
        interp = lv + (rv - lv) * (seg - lp.to(dtype)) / denom.to(dtype)
        out[b, first:last + 1] = interp
    return out

class VAESiFiGANWrapper(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        from vaesifigan.models.vaesifigan import VAESiFiGAN
        self.cfg = cfg
        v = cfg.vocoder
        self.hop = int(cfg.audio.hop_length)
        self.sample_rate = int(getattr(v, 'sample_rate', 24000))
        ckpt_path = resolve_vae_checkpoint(getattr(v, 'vae_checkpoint', 'pretrained/vaesifigan/vaesifigan.pkl'))
        self.ckpt_path = ckpt_path
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f'[vae_sifigan] 预训练权重不存在: {ckpt_path}。请从 https://github.com/zodiac-18/VAE-SiFiGAN/releases 或 https://www.modelscope.cn/models/syxppp/SiFiGAN-model-stats 下载 vaesifigan.pkl 到 pretrained/vaesifigan/（见 README）')
        self.ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        self.core = VAESiFiGAN(**self.ckpt['config'])
        self.core.load_state_dict(self.ckpt['model'], strict=True)
        self.excitation = dict(self.ckpt['config']['excitation'])
        self.dense_factors = tuple((float(x) for x in self.excitation['dense_factors']))
        self.sine_amp = float(self.excitation['sine_amp'])
        self.noise_amp = float(self.excitation['noise_amp'])
        scales = list(self.ckpt['config']['decoder']['upsample_scales'])
        self.cumulative_scales = []
        acc = 1
        for s in scales:
            acc *= int(s)
            self.cumulative_scales.append(acc)
        assert self.cumulative_scales[-1] == self.hop, (self.cumulative_scales, self.hop)
        self.num_mels = int(self.ckpt['config']['features']['num_mels'])
        self._loaded_params = {n for n, _ in self.core.named_parameters()}
        self._deterministic = True
        self._latent_stats = None
        self._assert_stats_consistency(cfg)

    def _assert_stats_consistency(self, cfg):
        d = getattr(cfg, 'data', None)
        if d is None:
            return
        recorded_sha = getattr(d, 'vae_ckpt_sha256', '')
        if not recorded_sha:
            return
        import hashlib
        h = hashlib.sha256()
        with open(self.ckpt_path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if actual_sha != recorded_sha:
            raise RuntimeError(f'[vae_sifigan] checkpoint sha256 不匹配 config/vae_stats.json 记录！\n  stats 记录: {recorded_sha}\n  实际权重:   {actual_sha}\n请核对 config/vae_stats.json 与 vaesifigan.pkl 是否匹配。')
        mean = getattr(d, 'vae_mean', None)
        scale = getattr(d, 'vae_scale', None)
        if isinstance(mean, (list, tuple)) and isinstance(scale, (list, tuple)):
            m = torch.as_tensor(mean, dtype=torch.float32)
            s = torch.as_tensor(scale, dtype=torch.float32)
            bm = self.core.logmsp_mean.detach().cpu().float()
            bs = self.core.logmsp_scale.detach().cpu().float()
            if m.shape != bm.shape or s.shape != bs.shape:
                raise RuntimeError('[vae_sifigan] config/vae_stats.json 统计量维度与 checkpoint buffer 不符')
            dm = float((m - bm).abs().max())
            ds = float((s - bs).abs().max())
            if max(dm, ds) > 1e-06:
                raise RuntimeError(f'[vae_sifigan] config/vae_stats.json 统计量与 checkpoint buffer 不一致: max|Δmean|={dm:.2e}, max|Δscale|={ds:.2e} (>1e-6)。')

    def _dense_factors(self, cf0):
        out = []
        c64 = cf0.to(torch.float64)
        for df, us in zip(self.dense_factors, self.cumulative_scales):
            denom = torch.where(c64 > 0, c64, torch.full_like(c64, self.sample_rate / df))
            d = self.sample_rate / df / denom.clamp_min(1e-05)
            out.append(d.to(cf0.dtype).repeat_interleave(us, dim=-1).unsqueeze(1))
        return out

    @staticmethod
    def _interp(f0_a, size):
        return F.interpolate(f0_a.unsqueeze(1), size=size, mode='linear', align_corners=False).squeeze(1)

    def _sine_excitation(self, cf0, phase_state=None, noise=None, noise_seed=None, sine_scale=1.0, noise_scale=1.0, breathiness=None):
        B, T = cf0.shape
        Ta = T * self.hop
        dev = cf0.device
        cf0_a = self._interp(cf0.to(torch.float64), Ta)
        radians = cf0_a / float(self.sample_rate) % 1.0
        phase_acc = torch.cumsum(radians, dim=-1) * (2.0 * math_pi())
        if phase_state is not None:
            phase_acc = phase_acc + phase_state[:, None].to(torch.float64)
        new_phase = torch.remainder(phase_acc[:, -1], 2.0 * math_pi()).detach().clone()
        sine = torch.sin(phase_acc).to(cf0.dtype) * self.sine_amp
        if noise is None:
            if noise_seed is None:
                noise = torch.randn(B, Ta, device=dev, dtype=cf0.dtype)
            else:
                g = torch.Generator(device=dev).manual_seed(int(noise_seed))
                noise = torch.randn(B, Ta, device=dev, dtype=cf0.dtype, generator=g)
        elif noise.shape[-1] == T:
            noise = noise.repeat_interleave(self.hop, dim=-1)
        if noise.shape[-1] != Ta:
            raise ValueError(f'noise 长度须为 Taudio={Ta} 或帧长={T}，实际 {noise.shape[-1]}')
        vuv = self._interp((cf0 > 0).to(cf0.dtype), Ta)
        amplitude = vuv * self.noise_amp + (1.0 - vuv) * self.noise_amp / 3.0

        def _to_audio_scale(x):
            if torch.is_tensor(x):
                if x.dim() == 0:
                    return x.to(device=dev, dtype=cf0.dtype)
                if x.dim() == 1 and x.shape[-1] == B:
                    return x.to(device=dev, dtype=cf0.dtype).view(B, 1).expand(B, Ta)
                if x.shape[-1] == T:
                    return self._interp(x.to(device=dev, dtype=cf0.dtype), Ta)
                if x.shape[-1] == Ta:
                    return x.to(device=dev, dtype=cf0.dtype)
                raise ValueError(f'调制张量长度须为 T={T} 或 Ta={Ta} 或 B={B}，实际 {x.shape[-1]}')
            return x
        if not isinstance(sine_scale, float) or sine_scale != 1.0:
            sine = sine * _to_audio_scale(sine_scale)
        if not isinstance(noise_scale, float) or noise_scale != 1.0:
            amplitude = amplitude * _to_audio_scale(noise_scale)
        src = sine * vuv + noise * amplitude
        if breathiness is not None:
            b = _to_audio_scale(breathiness)
            if torch.is_tensor(b):
                active = bool((b != 0).any())
            else:
                active = float(b) != 0.0
            if active:
                b = (b.clamp(0.0, 1.0) if torch.is_tensor(b) else torch.as_tensor(max(0.0, min(1.0, float(b))), dtype=src.dtype, device=src.device)) * 0.8
                theta = 0.5 * math_pi() * b
                src_rms = src.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-06)
                noise_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-06)
                noise_norm = noise * (src_rms / noise_rms)
                src = torch.cos(theta) * src + torch.sin(theta) * noise_norm
        return (src.unsqueeze(1), new_phase.to(cf0.dtype))

    def forward_with_source(self, feat, f0_200, voicing_200, phase_state=None, noise=None, deterministic=None, noise_seed=None, feat_domain='dB', sine_scale=1.0, noise_scale=1.0, breathiness=None):
        B, C, T = feat.shape
        Ta = T * self.hop
        if C != self.num_mels:
            raise ValueError(f'[vae_sifigan] feat 须为 {self.num_mels} 维 logmsp(dB)，实际 {C}')
        if feat_domain not in ('dB', 'normalized'):
            raise ValueError(f"[vae_sifigan] feat_domain 须为 'dB'|'normalized'，实际 {feat_domain!r}")
        if feat_domain == 'normalized' and bool((feat < -50.0).any()):
            raise ValueError(f"[vae_sifigan] feat_domain='normalized' 但 feat.min()={float(feat.min()):.1f}<-50，疑似把 dB 域张量当归一化域传入（会双重归一化）。请改用 feat_domain='dB'。")
        if f0_200.dim() == 3:
            f0_200 = f0_200.squeeze(1)
            voicing_200 = voicing_200.squeeze(1)
        if f0_200.shape[-1] != T:
            f0_200 = self._interp(f0_200, T)
            voicing_200 = self._interp(voicing_200, T)
        cf0 = continuous_f0(f0_200, voicing_200)
        src, new_phase = self._sine_excitation(cf0, phase_state=phase_state, noise=noise, noise_seed=noise_seed, sine_scale=sine_scale, noise_scale=noise_scale, breathiness=breathiness)
        d = self._dense_factors(cf0)
        if feat_domain == 'dB':
            mean = self.core.logmsp_mean.to(device=feat.device, dtype=torch.float32).view(1, C, 1)
            scale = self.core.logmsp_scale.to(device=feat.device, dtype=torch.float32).view(1, C, 1)
            mel = (feat.float() - mean) / scale
        else:
            mel = feat.float()
        mean_z, logs_z = self.core.encoder(mel)
        det = self._deterministic if deterministic is None else deterministic
        if det:
            z = mean_z
        else:
            z = mean_z + torch.randn_like(mean_z) * torch.exp(logs_z)
        self._latent_stats = (mean_z, logs_z) if not det else None
        wav, excitation = self.core.decoder(src, z, d)
        if wav.shape[-1] != Ta:
            raise RuntimeError(f'[vae_sifigan] 解码器输出长度 {wav.shape[-1]} != T*hop={Ta}；上游契约已变，请检查 upsample_scales/hop 配置')
        return (wav, excitation, new_phase)

    def forward(self, feat, f0_200, voicing_200, phase_state=None, noise=None, deterministic=None, noise_seed=None, feat_domain='dB', sine_scale=1.0, noise_scale=1.0, breathiness=None):
        wav, _, new_phase = self.forward_with_source(feat, f0_200, voicing_200, phase_state=phase_state, noise=noise, deterministic=deterministic, noise_seed=noise_seed, feat_domain=feat_domain, sine_scale=sine_scale, noise_scale=noise_scale, breathiness=breathiness)
        return (wav, new_phase)

    def infer_block(self, feat, f0_200, voicing_200, phase_state=None, noise=None, noise_seed=None, feat_domain='dB', sine_scale=1.0, noise_scale=1.0, breathiness=None):
        return self.forward(feat, f0_200, voicing_200, phase_state=phase_state, noise=noise, deterministic=True, noise_seed=noise_seed, feat_domain=feat_domain, sine_scale=sine_scale, noise_scale=noise_scale, breathiness=breathiness)

def math_pi():
    import math
    return math.pi
SVSGenerator = VAESiFiGANWrapper
