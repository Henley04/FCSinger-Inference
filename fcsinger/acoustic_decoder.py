from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import ConvNorm, ResBlock1D, Upsample1D, FiLM, f0_to_semitone
from .style_condition import StyleCondition
from .timbre import TimbreAdapter
from .aux_heads import ShortTimeAuxHead
from .mel_refiner import MelDetailRefiner

class AcousticDecoder(nn.Module):

    def __init__(self, cfg, feat_dim: int):
        super().__init__()
        m = cfg.model
        c = m.dec_dim
        self.feat_dim = feat_dim
        self.mcep_dim = int(getattr(m, 'mcep_dim', feat_dim))
        self.bap_dim = int(getattr(m, 'bap_dim', 0))
        d = getattr(cfg, 'data', None)
        mean = getattr(d, 'vae_mean', 0.0) if d is not None else 0.0
        scale = getattr(d, 'vae_scale', 1.0) if d is not None else 1.0
        if not isinstance(mean, (list, tuple)) or len(mean) != feat_dim:
            mean = [0.0] * feat_dim
        if not isinstance(scale, (list, tuple)) or len(scale) != feat_dim:
            scale = [1.0] * feat_dim
        self.register_buffer('feat_mean', torch.as_tensor(mean, dtype=torch.float32).view(1, feat_dim, 1))
        self.register_buffer('feat_scale', torch.as_tensor(scale, dtype=torch.float32).view(1, feat_dim, 1))
        self.spk_proj = nn.Sequential(nn.Linear(m.spk_dim, c), nn.SiLU(), nn.Linear(c, c))
        self.low_blocks = nn.ModuleList([ResBlock1D(c, m.res_kernel, (1, 3), m.res_dropout, film_dim=c) for _ in range(m.n_resblocks)])
        n_low = len(self.low_blocks)
        raw_inj = getattr(m, 'speaker_inject_at_low_block', None)
        if raw_inj is None:
            inj = n_low // 2 + 1
        else:
            inj = int(raw_inj)
            if inj <= 0:
                inj = 1
        self.speaker_inject_at = max(1, min(int(inj), max(1, n_low)))
        for i, block in enumerate(self.low_blocks):
            if i + 1 < self.speaker_inject_at and getattr(block, 'film', None) is not None:
                for p_film in block.film.parameters():
                    p_film.requires_grad_(False)
        self.upsample = Upsample1D(feat_dim, feat_dim, m.ds_factor, m.res_kernel, act=False)
        self.f0_cond = nn.Sequential(ConvNorm(3, m.high_dim, 5), ConvNorm(m.high_dim, 3, 5, act=False))
        self.high_blocks = nn.ModuleList([ResBlock1D(m.high_dim, m.high_kernel, (1, 2), 0.0, film_dim=3) for _ in range(m.high_layers)])
        self.high_in = ConvNorm(c, m.high_dim, 5)
        self.low_feat = ConvNorm(c, feat_dim, m.res_kernel, act=False)
        self.high_feat = ConvNorm(m.high_dim, feat_dim, m.res_kernel, act=False)
        self._group_init(self.low_feat)
        self._group_init(self.high_feat)
        self.boundary_head = nn.Sequential(ConvNorm(m.high_dim, m.high_dim, 5), nn.Conv1d(m.high_dim, 1, 1))
        self.use_style_condition = bool(getattr(m, 'use_style_condition', False))
        if self.use_style_condition:
            self.style = StyleCondition(cfg, c, m.high_dim)
        else:
            self.style = None
        self.use_uncertainty = bool(m.use_uncertainty)
        if self.use_uncertainty:
            self.unc_head = nn.Sequential(ConvNorm(m.high_dim, m.high_dim, 5), nn.Conv1d(m.high_dim, 1, 1))
        self.use_short_aux = bool(getattr(m, 'use_short_loss', False))
        self.short_head = ShortTimeAuxHead(m.high_dim) if self.use_short_aux else None
        self.use_timbre_adapter = bool(getattr(m, 'use_timbre_adapter', False))
        if self.use_timbre_adapter:
            self.timbre = TimbreAdapter(feat_dim, m.spk_dim, m.high_dim, hidden=int(getattr(m, 'timbre_hidden', 96)), rank=int(getattr(m, 'timbre_rank', 32)))
        else:
            self.timbre = None
        mr_cfg = getattr(m, 'mel_refiner', None)
        self.use_mel_refiner = bool(mr_cfg and getattr(mr_cfg, 'enabled', False))
        self.mel_refiner = None
        if self.use_mel_refiner:
            dil = getattr(mr_cfg, 'dilation', [1, 2])
            if isinstance(dil, (int, float)):
                dil = [int(dil)]
            self.mel_refiner = MelDetailRefiner(feat_dim, m.high_dim, dim=int(getattr(mr_cfg, 'dim', 128)), blocks=int(getattr(mr_cfg, 'blocks', 2)), kernel_size=int(getattr(mr_cfg, 'kernel_size', 5)), dilation=[int(x) for x in dil] or [1, 2], dropout=float(getattr(mr_cfg, 'dropout', 0.05)), zero_init_output=bool(getattr(mr_cfg, 'zero_init_output', True)), event_gate=bool(getattr(mr_cfg, 'event_gate', True)))
            self.mel_silence_guard_db = float(getattr(mr_cfg, 'silence_guard_db', 0.0) or 0.0)
            self.mel_silence_guard_soft = float(getattr(mr_cfg, 'silence_guard_soft', 3.0) or 3.0)

    def _silence_gate(self, feat_norm):
        g = float(getattr(self, 'mel_silence_guard_db', 0.0))
        if g <= 0.0:
            return None
        mean = self.feat_mean.to(dtype=feat_norm.dtype)
        scale = self.feat_scale.to(dtype=feat_norm.dtype)
        db = feat_norm * scale.view(1, -1, 1) + mean.view(1, -1, 1)
        loud = db.mean(dim=1, keepdim=True)
        peak = loud.amax(dim=(1, 2), keepdim=True)
        thr = (peak - g).clamp(min=-110.0, max=-35.0)
        return torch.sigmoid((loud - thr) / max(0.001, self.mel_silence_guard_soft))

    def compile_singer(self, spk_emb):
        cond_spk = self.spk_proj(spk_emb)
        low_films = []
        for i, block in enumerate(self.low_blocks):
            if i + 1 >= self.speaker_inject_at and getattr(block, 'film', None) is not None:
                low_films.append(block.film.precompute(cond_spk))
            else:
                low_films.append(None)
        return {'spk_emb': spk_emb, 'cond_spk': cond_spk, 'low_films': tuple(low_films), 'speaker_inject_at': self.speaker_inject_at}

    def _group_init(self, conv: ConvNorm):
        with torch.no_grad():
            inner = conv.conv
            g = getattr(inner, 'weight_g', None)
            if 0 < self.bap_dim < inner.out_channels:
                if g is not None:
                    g[-self.bap_dim:].mul_(0.1)
                else:
                    inner.weight[-self.bap_dim:].mul_(0.1)
            if inner.bias is not None:
                inner.bias.zero_()

    @staticmethod
    def _condition(f0, voicing, target_len):
        if f0.dim() == 3:
            f0 = f0.squeeze(1)
        if voicing.dim() == 3:
            voicing = voicing.squeeze(1)
        if f0.shape[-1] != target_len:
            f0 = F.interpolate(f0.unsqueeze(1), size=target_len, mode='linear', align_corners=False).squeeze(1)
            voicing = F.interpolate(voicing.unsqueeze(1), size=target_len, mode='linear', align_corners=False).squeeze(1)
        semi = f0_to_semitone(f0) / 48.0
        delta = torch.zeros_like(semi)
        delta[..., 1:] = semi[..., 1:] - semi[..., :-1]
        prev_voiced = torch.zeros_like(voicing)
        prev_voiced[..., 1:] = voicing[..., :-1]
        voiced_pair = (voicing > 0.5) & (prev_voiced > 0.5)
        delta = delta * voiced_pair.to(delta.dtype)
        return torch.stack([semi, voicing, delta], dim=1)

    def forward_200(self, content200, f0_200, voicing_200, spk_emb, return_boundary=False, return_unc=False, tension=None, return_aux=False, base_spk_emb=None, timbre_strength=1.0, compiled_singer=None, frame_mask=None, event_feats=None):
        B, C, T200 = content200.shape
        if compiled_singer is not None:
            if compiled_singer.get('spk_emb') is not None:
                spk_emb = compiled_singer['spk_emb']
            elif spk_emb is None:
                spk_emb = compiled_singer.get('spk_emb')
            cond_spk = compiled_singer.get('cond_spk')
            low_films = compiled_singer.get('low_films')
            if cond_spk is None:
                cond_spk = self.spk_proj(spk_emb)
                low_films = None
        else:
            cond_spk = self.spk_proj(spk_emb)
            low_films = None
        m = None
        if frame_mask is not None:
            m = frame_mask.to(device=content200.device, dtype=content200.dtype)
            if m.dim() == 2:
                m = m.unsqueeze(1)
            if m.shape[-1] != T200:
                if m.shape[-1] > T200:
                    m = m[..., :T200]
                else:
                    m = F.pad(m, (0, T200 - m.shape[-1]))
        h = content200 * m if m is not None else content200
        for i, block in enumerate(self.low_blocks):
            use_spk = i + 1 >= self.speaker_inject_at
            gb = low_films[i] if low_films is not None and use_spk else None
            cond_i = cond_spk if use_spk else None
            h = block(h, cond=cond_i, film_gb=gb, mask=m)
        if self.style is not None:
            h = self.style.apply_low(h, tension)
            if m is not None:
                h = h * m
        base = self.low_feat(h, mask=m)
        assert base.shape[-1] == T200, (base.shape, T200)
        cond_in = self._condition(f0_200, voicing_200, T200)
        for layer in self.f0_cond:
            cond_in = layer(cond_in, mask=m)
        cond_f0 = cond_in
        h_event = self.high_in(h, mask=m)
        h2 = h_event
        for block in self.high_blocks:
            h2 = block(h2, cond=cond_f0, mask=m)
        if self.style is not None:
            h2 = self.style.apply_high(h2, tension)
            if m is not None:
                h2 = h2 * m
        residual = self.high_feat(h2, mask=m)
        feat_norm = base + residual
        extra = {}
        if self.timbre is not None:
            delta = self.timbre(h2, spk_emb, base_spk_emb, strength=timbre_strength)
            if m is not None:
                delta = delta * m
            feat_norm = feat_norm + delta
            extra['timbre_delta'] = delta
        if self.mel_refiner is not None:
            sg = self._silence_gate(feat_norm)
            if sg is not None and m is not None:
                sg = sg * m
            feat_norm = self.mel_refiner(feat_norm, h_event, mask=m, event_feats=event_feats, silence_gate=sg)
        mean = self.feat_mean.to(dtype=feat_norm.dtype)
        scale = self.feat_scale.to(dtype=feat_norm.dtype)
        acoustic_db = feat_norm * scale + mean
        out = {'acoustic': acoustic_db, 'acoustic_norm': feat_norm, 'feature': h2}
        out.update(extra)
        if return_boundary:
            bl = self.boundary_head(h2)
            if m is not None:
                bl = bl * m
            out['boundary_logits'] = bl.squeeze(1)
        if return_unc and self.use_uncertainty:
            out['logvar'] = self.unc_head(h2)
        if return_aux and self.short_head is not None:
            out['short_aux'] = self.short_head(h2, mask=m)
        return out
