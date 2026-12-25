"""VAE-SiFiGAN mel normalization constant loader."""
from __future__ import annotations

import json
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAE_STATS_PATH = os.path.join(_ROOT, "config", "vae_stats.json")
REQUIRED_KEYS = ("logmsp_mean", "logmsp_scale", "num_mels", "vae_ckpt_sha256")


def load_vae_stats(path=None) -> dict:
    p = path or VAE_STATS_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"[vae_stats] missing {p}")
    with open(p, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    if isinstance(d, dict) and "vae" in d and isinstance(d["vae"], dict):
        d = d["vae"]
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        raise RuntimeError(f"[vae_stats] {p} missing keys {missing}")
    n = int(d["num_mels"])
    if len(d["logmsp_mean"]) != n or len(d["logmsp_scale"]) != n:
        raise RuntimeError(f"[vae_stats] mean/scale dimension mismatch with num_mels={n}")
    return d


def inject_vae_stats(cfg, path=None) -> None:
    st = load_vae_stats(path)
    d = getattr(cfg, "data", None)
    if d is None:
        raise RuntimeError("[vae_stats] cfg has no data section")
    d.vae_mean = st["logmsp_mean"]
    d.vae_scale = st["logmsp_scale"]
    d.vae_ckpt_sha256 = st["vae_ckpt_sha256"]


def assert_vae_stats(cfg, context: str = "infer") -> bool:
    if str(getattr(getattr(cfg, "vocoder", None), "arch", "")) != "vae_sifigan":
        return True
    d = getattr(cfg, "data", None)
    mean = getattr(d, "vae_mean", None) if d is not None else None
    scale = getattr(d, "vae_scale", None) if d is not None else None
    sha = getattr(d, "vae_ckpt_sha256", "") if d is not None else ""
    if (not isinstance(mean, (list, tuple)) or not isinstance(scale, (list, tuple))
            or not mean or len(mean) != len(scale) or not sha):
        raise RuntimeError(f"[{context}] VAE statistics missing or incomplete; call inject_vae_stats()")
    return True
