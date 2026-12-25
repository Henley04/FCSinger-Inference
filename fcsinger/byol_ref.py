"""Frozen BYOL singer-identity reference encoder + learned 1000->192 projection."""
from __future__ import annotations

import math
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

BYOL_MODEL_ID = "syxppp/singer-identity-byol"
BYOL_WINDOW = 44100 * 4


def _resample(wav: np.ndarray, sr: int, target: int = 44100) -> np.ndarray:
    if sr == target:
        return wav.astype(np.float32)
    g = math.gcd(sr, target)
    return resample_poly(wav.astype(np.float64), target // g, sr // g).astype(np.float32)


def _l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=-1, eps=1e-8)


def resolve_byol_ts(path: str | None = None) -> str:
    if path and os.path.isfile(path):
        return os.path.abspath(path)
    try:
        from modelscope import snapshot_download
        root = snapshot_download(BYOL_MODEL_ID)
        p = os.path.join(root, "byol", "model.ts")
        if os.path.isfile(p):
            return p
    except Exception as exc:
        raise RuntimeError(
            f"BYOL TorchScript model.ts not found at {path!r} and ModelScope download failed: {exc}"
        ) from exc
    raise RuntimeError(f"BYOL TorchScript model.ts not found in {root}")


class BYOLReferenceEncoder:
    """Produces [1,192] ref_spk_raw from a 4-second reference waveform."""

    def __init__(self, byol_ts_path: str | None = None, byol_proj_sd: dict | None = None,
                 device: str = "cpu"):
        self.device = device
        self.byol = torch.jit.load(resolve_byol_ts(byol_ts_path),
                                   map_location=device).eval()
        for p in self.byol.parameters():
            p.requires_grad_(False)
        self.proj = nn.Sequential(nn.Linear(1000, 192), nn.LayerNorm(192)).to(device).eval()
        if byol_proj_sd is not None:
            self.proj.load_state_dict(byol_proj_sd, strict=True)
        else:
            raise RuntimeError("checkpoint missing byol_proj weights")

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, byol_ts_path: str | None = None,
                        device: str = "cpu") -> "BYOLReferenceEncoder":
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = payload.get("byol_proj")
        if not isinstance(sd, dict):
            raise RuntimeError(f"checkpoint {ckpt_path} has no byol_proj weights")
        return cls(byol_ts_path=byol_ts_path, byol_proj_sd=sd, device=device)

    @torch.no_grad()
    def encode_wav(self, wav: np.ndarray, sr: int) -> torch.Tensor:
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        x = _resample(x, int(sr), 44100)
        if len(x) < BYOL_WINDOW:
            reps = math.ceil(BYOL_WINDOW / max(1, len(x)))
            x = np.tile(x, reps)[:BYOL_WINDOW]
        else:
            x = x[:BYOL_WINDOW]
        t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        emb = _l2(self.byol(t))
        return _l2(self.proj(emb))

    @torch.no_grad()
    def encode_file(self, path: str) -> torch.Tensor:
        wav, sr = sf.read(path, dtype="float32")
        return self.encode_wav(wav, sr)
