"""Inference-only FCSinger system: score -> 80-dim log-mel(dB) -> VAE-SiFiGAN waveform."""
from __future__ import annotations

import hashlib
import inspect
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .score_encoder import ScoreEncoder, F0_MODE_CENTS, f0_mode_max_cents, limit_f0_residual
from .entries import LyricEntry
from .acoustic_decoder import AcousticDecoder
from .projection import IdentityBridge
from .vae_vocoder import VAESiFiGANWrapper
from .cache import RenderCache, tensor_key
from .control_render import apply_controls
from .speaker_contract import check_identity_contract
from .vae_stats import assert_vae_stats

INFER_PREFIXES = ("score_encoder.", "lyric_entry.", "decoder.", "identity_bridge.", "vocoder.")


def build_vocoder(cfg):
    arch = str(getattr(cfg.vocoder, "arch", "vae_sifigan"))
    if arch == "vae_sifigan":
        return VAESiFiGANWrapper(cfg)
    raise ValueError(f"unsupported vocoder.arch for inference: {arch!r}")


class FCSingerSystem(nn.Module):
    def __init__(self, cfg, n_phonemes: int | None = None):
        super().__init__()
        self.cfg = cfg
        n_phonemes = n_phonemes or int(cfg.data.n_phonemes)
        n_mels = int(cfg.audio.n_mels)
        self.score_encoder = ScoreEncoder(cfg, n_phonemes)
        self.lyric_entry = LyricEntry(cfg)
        self.decoder = AcousticDecoder(cfg, int(cfg.model.feat_dim))
        spk = cfg.speaker.identity_bridge
        self.identity_bridge = IdentityBridge(
            in_dim=int(spk.input_dim),
            out_dim=int(spk.output_dim),
            rank=int(spk.rank),
            residual_limit=float(spk.max_delta_norm),
        )
        self.vocoder = build_vocoder(cfg)

    def _cache_signature(self) -> str:
        tensors = (list(self.score_encoder.state_dict().values())
                   + list(self.decoder.state_dict().values())
                   + list(self.identity_bridge.state_dict().values()))
        h = hashlib.sha256()
        for t in tensors:
            h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def load_checkpoint(self, path: str, check_contract: bool = True) -> dict:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = payload.get("model") if isinstance(payload, dict) else None
        if not isinstance(sd, dict):
            raise RuntimeError(f"invalid checkpoint payload: {path}")
        inf_sd = {k: v for k, v in sd.items() if k.startswith(INFER_PREFIXES)}
        for name in ("score_encoder", "lyric_entry", "decoder", "identity_bridge", "vocoder"):
            sub = getattr(self, name)
            sub_sd = {k[len(name) + 1:]: v for k, v in inf_sd.items() if k.startswith(name + ".")}
            sub.load_state_dict(sub_sd, strict=True)
        if check_contract:
            saved = (payload.get("extra") or {}).get("identity_contract")
            if saved is not None:
                from .speaker_contract import speaker_contract
                check_identity_contract(saved, speaker_contract(self.cfg), context=path)
        return payload

    def speaker_embedding(self, ref_spk_raw: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(ref_spk_raw):
            ref_spk_raw = torch.as_tensor(ref_spk_raw)
        raw = ref_spk_raw.float()
        if raw.ndim != 2 or raw.shape[-1] != 192:
            raise ValueError(f"ref_spk_raw must be [B,192], got {tuple(raw.shape)}")
        if not torch.isfinite(raw).all():
            raise ValueError("ref_spk_raw contains NaN/Inf")
        if (raw.norm(dim=-1) < 1e-8).any():
            raise ValueError("ref_spk_raw contains zero vector")
        return self.identity_bridge(raw)

    def compile_singer(self, ref_spk_raw: torch.Tensor) -> dict:
        spk_emb = self.speaker_embedding(ref_spk_raw)
        return self.decoder.compile_singer(spk_emb)

    def infer(
        self,
        phn_id: torch.Tensor,
        phn_dur: torch.Tensor,
        note_pitch: torch.Tensor,
        ref_spk_raw: torch.Tensor,
        seed: int | None = None,
        tension: float | None = None,
        controls: dict | None = None,
        strict_pitch: bool = False,
        use_pred_dur: bool = False,
        f0_mode: str | None = None,
        cache: RenderCache | None = None,
        compiled_singer: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert_vae_stats(self.cfg, context="FCSingerSystem.infer")
        self.eval()
        tr_cfg = getattr(self.cfg, "train", None)
        strict_dur = bool(getattr(tr_cfg, "strict_render_uses_input_duration", False))
        auto_dur = bool(getattr(tr_cfg, "auto_duration", True))
        effective_pred_dur = bool(use_pred_dur) and (not strict_dur) and auto_dur

        cache_owner = None
        if cache is not None:
            cache_owner = self._cache_signature()
            if hasattr(cache, "bind"):
                cache.bind(cache_owner)
        spk_emb = None
        if compiled_singer is None:
            singer_key = (tensor_key("singer", cache_owner, ref_spk_raw)
                          if cache is not None else None)
            if cache is not None:
                compiled_singer = cache.get_singer(singer_key)
            if compiled_singer is None:
                spk_emb = self.speaker_embedding(ref_spk_raw)
                compiled_singer = self.decoder.compile_singer(spk_emb)
                if cache is not None:
                    cache.put_singer(singer_key, compiled_singer)
        if spk_emb is None:
            spk_emb = compiled_singer["spk_emb"]

        score = None
        score_key = None
        if cache is not None:
            score_key = tensor_key("score", cache_owner, phn_id, phn_dur, note_pitch,
                                   bool(effective_pred_dur))
            score = cache.get_score(score_key)
        if score is None:
            score = self.score_encoder.forward_200(phn_id, phn_dur, note_pitch,
                                                   use_pred_dur=effective_pred_dur)
            if cache is not None:
                cache.put_score(score_key, score)

        f0 = score["f0_pred"]
        if strict_pitch or f0_mode == "strict":
            pf = score["pitch_frames"]
            f0 = torch.where(pf > 0, 440.0 * 2.0 ** ((pf - 69.0) / 12.0),
                             torch.zeros_like(pf))
        elif f0_mode in F0_MODE_CENTS:
            f0, _ = limit_f0_residual(f0, score["pitch_frames"],
                                      f0_mode_max_cents(self.cfg, f0_mode))
        voicing = score["voicing_pred"]
        content = self.lyric_entry.infer(score["frame_hidden"])
        acoustic = self.decoder.forward_200(
            content, f0, voicing, spk_emb, tension=tension,
            compiled_singer=compiled_singer,
            event_feats=score.get("event_feats"),
        )["acoustic"]
        if f0.shape[-1] != acoustic.shape[-1]:
            f0 = F.interpolate(f0.unsqueeze(1), size=acoustic.shape[-1],
                               mode="linear", align_corners=False).squeeze(1)
            voicing = F.interpolate(voicing.unsqueeze(1), size=acoustic.shape[-1],
                                    mode="linear", align_corners=False).squeeze(1)

        sine_scale = noise_scale = 1.0
        gain_db = 0.0
        if controls is not None:
            cd = apply_controls(mel_db=acoustic, f0=f0, voicing=voicing,
                                frame_rate=float(getattr(self.cfg.model, "high_rate", 200)),
                                **controls)
            acoustic = cd["mel_db"]
            f0 = cd["f0"]
            sine_scale, noise_scale = cd["sine_scale"], cd["noise_scale"]
            gain_db = float(cd.get("gain_db", 0.0))

        noise = None
        if seed is not None:
            hop = int(self.cfg.audio.hop_length)
            g = torch.Generator(device=acoustic.device).manual_seed(int(seed))
            noise = torch.randn(acoustic.shape[0], acoustic.shape[-1] * hop,
                                generator=g, device=acoustic.device, dtype=acoustic.dtype)
        kw = {"noise": noise}
        params = inspect.signature(self.vocoder.infer_block).parameters
        if "breathiness" in params:
            kw["sine_scale"] = 1.0
            kw["noise_scale"] = 1.0
            if controls is not None:
                kw["breathiness"] = controls.get("breathiness", 0.0)
        elif "sine_scale" in params:
            kw["sine_scale"] = sine_scale
            kw["noise_scale"] = noise_scale
        wav, _ = self.vocoder.infer_block(acoustic, f0, voicing, **kw)
        if gain_db != 0.0:
            wav = wav * (10.0 ** (gain_db / 20.0))
        return wav, acoustic
