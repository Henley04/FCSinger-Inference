"""Command-line inference entry point for FCSinger."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch

from .byol_ref import BYOLReferenceEncoder, resolve_byol_ts
from .cache import RenderCache
from .config import load_config, resolve_config_path
from .system import FCSingerSystem
from .vae_stats import inject_vae_stats

CONTROL_KEYS = ("energy", "brightness", "formant", "vibrato", "breathiness", "gain_db")


def resolve_model_file(spec: str | None, repo_id: str = "Henley04/FCSinger",
                       filename: str = "fc_singer_p1_byol_direct_8000_heldout.pt",
                       modelscope_repo: str = "syxppp/FCSinger") -> str:
    if spec and os.path.isfile(spec):
        return os.path.abspath(spec)
    target = spec or filename
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo_id, filename=target)
    except Exception:
        from modelscope import model_file_download
        return model_file_download(modelscope_repo, target)


def resolve_vae_ckpt(path: str | None) -> str:
    if path and os.path.isfile(path):
        return os.path.abspath(path)
    try:
        from modelscope import model_file_download
        return model_file_download("syxppp/vae-sifigan-svs", "vaesifigan.pkl")
    except Exception as exc:
        raise RuntimeError(f"VAE-SiFiGAN checkpoint not found: {path}") from exc


def load_score(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    phn_id = torch.as_tensor(d["phn_id"], dtype=torch.long)[None]
    if "phn_dur_ms" in d:
        phn_dur = torch.as_tensor(d["phn_dur_ms"], dtype=torch.float32)[None] / 5.0
    elif "phn_dur" in d:
        phn_dur = torch.as_tensor(d["phn_dur"], dtype=torch.float32)[None]
    else:
        raise KeyError("score JSON needs phn_dur_ms (milliseconds) or phn_dur (200 Hz frames)")
    note_pitch = torch.as_tensor(d["note_pitch"], dtype=torch.float32)[None]
    return {"phn_id": phn_id, "phn_dur": phn_dur, "note_pitch": note_pitch}


def main(argv: list[str] | None = None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="FCSinger score-driven non-autoregressive SVS inference")
    p.add_argument("--ckpt", default=None, help="local checkpoint path or remote filename")
    p.add_argument("--config", default=os.path.join(root, "config.yaml"))
    p.add_argument("--vae-ckpt", default=None, help="vaesifigan.pkl (auto-download if omitted)")
    p.add_argument("--byol-ts", default=None, help="BYOL model.ts (auto-download if omitted)")
    p.add_argument("--score", required=True, help="score JSON with phn_id / phn_dur_ms / note_pitch")
    p.add_argument("--ref-audio", default=None, help="reference vocal waveform (any sample rate)")
    p.add_argument("--ref-embedding", default=None, help="pre-extracted 256-d L2-normalized .npy vector")
    p.add_argument("--out", required=True, help="output WAV path")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--f0-mode", choices=["strict", "assisted", "natural", "free"], default=None)
    p.add_argument("--strict-pitch", action="store_true")
    p.add_argument("--use-pred-dur", action="store_true")
    p.add_argument("--tension", type=float, default=0.0)
    for k in CONTROL_KEYS:
        p.add_argument("--" + k.replace("_", "-"), type=float, default=0.0)
    p.add_argument("--cache", action="store_true", help="enable singer/score render cache")
    args = p.parse_args(argv)

    ckpt_path = resolve_model_file(args.ckpt)
    cfg = load_config(resolve_config_path(args.config))
    vae_path = resolve_vae_ckpt(args.vae_ckpt)
    cfg.vocoder.vae_checkpoint = vae_path
    inject_vae_stats(cfg, os.path.join(root, "config", "vae_stats.json"))

    model = FCSingerSystem(cfg).to(args.device)
    model.load_checkpoint(ckpt_path)
    score = load_score(args.score)
    score = {k: v.to(args.device) for k, v in score.items()}

    if args.ref_embedding is not None:
        ref = torch.as_tensor(np.load(args.ref_embedding), dtype=torch.float32)
        if ref.ndim == 1:
            ref = ref[None]
        ref = ref.to(args.device)
    elif args.ref_audio is not None:
        byol = BYOLReferenceEncoder.from_checkpoint(ckpt_path, args.byol_ts, args.device)
        ref = byol.encode_file(args.ref_audio).to(args.device)
    else:
        p.error("provide --ref-audio or --ref-embedding")

    controls = {k: getattr(args, k) for k in CONTROL_KEYS}
    cache = RenderCache() if args.cache else None
    with torch.no_grad():
        wav, _ = model.infer(
            score["phn_id"], score["phn_dur"], score["note_pitch"],
            ref_spk_raw=ref, seed=args.seed, tension=args.tension or None,
            controls=controls, strict_pitch=args.strict_pitch,
            use_pred_dur=args.use_pred_dur, f0_mode=args.f0_mode, cache=cache,
        )
    audio = wav.detach().cpu().float().squeeze().numpy()
    audio = np.clip(audio, -1.0, 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    sf.write(args.out, audio, int(cfg.audio.sample_rate), subtype="PCM_16")
    print(f"[FCSinger] wrote {args.out} ({len(audio) / int(cfg.audio.sample_rate):.2f}s, "
          f"{int(cfg.audio.sample_rate)} Hz)")


if __name__ == "__main__":
    main()
