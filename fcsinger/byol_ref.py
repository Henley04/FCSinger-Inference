"""Frozen BYOL singer-identity reference encoder + learned 1000->256 linear projection."""
from __future__ import annotations

import math
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from .projection import DirectProjection

BYOL_MODEL_ID = "syxppp/singer-identity-byol"
BYOL_WINDOW = 44100 * 4
BYOL_EMBED_DIM = 1000
CHECKPOINT_FORMAT = "fc_singer_inference_direct_v1"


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
    """Produces L2-normalized [1,256] speaker conditioning from a 4-second reference waveform."""

    def __init__(self, byol_ts_path: str | None = None, byol_proj_sd: dict | None = None,
                 out_dim: int = 256, device: str = "cpu"):
        self.device = device
        self.byol = torch.jit.load(resolve_byol_ts(byol_ts_path),
                                   map_location=device).eval()
        for p in self.byol.parameters():
            p.requires_grad_(False)
        if not isinstance(byol_proj_sd, dict):
            raise RuntimeError("checkpoint missing byol_proj weights")
        weight = byol_proj_sd.get("weight")
        bias = byol_proj_sd.get("bias")
        if weight is None or tuple(weight.shape) != (int(out_dim), BYOL_EMBED_DIM):
            raise RuntimeError(
                f"expected byol_proj.weight {(int(out_dim), BYOL_EMBED_DIM)}, "
                f"got {None if weight is None else tuple(weight.shape)}"
            )
        if bias is None or tuple(bias.shape) != (int(out_dim),):
            raise RuntimeError(
                f"expected byol_proj.bias {(int(out_dim),)}, "
                f"got {None if bias is None else tuple(bias.shape)}"
            )
        self.proj = DirectProjection(BYOL_EMBED_DIM, int(out_dim)).to(device).eval()
        self.proj.load_state_dict({"weight": weight, "bias": bias}, strict=True)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, byol_ts_path: str | None = None,
                        device: str = "cpu") -> "BYOLReferenceEncoder":
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT \
                or not bool((payload.get("extra") or {}).get("byol_direct")):
            raise RuntimeError(
                f"checkpoint {ckpt_path} is not the direct-projection FCSinger release "
                f"({CHECKPOINT_FORMAT}, extra.byol_direct=true)"
            )
        sd = payload.get("byol_proj")
        if not isinstance(sd, dict) or "weight" not in sd:
            raise RuntimeError(f"checkpoint {ckpt_path} has no direct byol_proj weights")
        out_dim = int(sd["weight"].shape[0])
        return cls(byol_ts_path=byol_ts_path, byol_proj_sd=sd, out_dim=out_dim, device=device)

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
        return _l2(self.proj(self.byol(t)))

    @torch.no_grad()
    def encode_file(self, path: str) -> torch.Tensor:
        wav, sr = sf.read(path, dtype="float32")
        return self.encode_wav(wav, sr)
