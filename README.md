# FCSinger — Inference

Score-driven, non-autoregressive singing voice synthesis (200 Hz acoustic decoding, no diffusion at inference).
This repository contains **inference code only**; model weights are published separately on
[Hugging Face](https://huggingface.co/Henley04/FCSinger) and [ModelScope](https://www.modelscope.cn/models/syxppp/FCSinger).

Licensed under **Apache-2.0** (see [LICENSE](LICENSE)). `third_party/vaesifigan/` retains its upstream MIT license.

## Architecture

- 24 kHz audio, hop 120 (5 ms/frame), 200 Hz frame rate, 80-dim log-mel (dB).
- 64-class IPA phoneme vocabulary (6 reserved events + 58 IPA symbols; Japanese-focused with a small set of English vowels).
- `ScoreEncoder`: 4-layer local bidirectional Transformer (`d_model=160`, relative position bias).
- `AcousticDecoder`: 8 residual blocks + 3-block F0-free Mel Refiner.
- Reference timbre: frozen BYOL singing-identity encoder (1000-d) → `byol_proj` (`Linear(1000→256)` + L2 normalization) → Speaker FiLM (direct projection, no identity bridge).
- Vocoder: frozen VAE-SiFiGAN (20.68 M parameters, deterministic posterior mean).
- Deterministic controls: `energy`, `brightness`, `formant`, `vibrato`, `breathiness`, `tension`, `gain_db` (all zero = identity).

## Released checkpoint

The inference code in this repository targets the latest direct-projection release:

| Item | Value |
|---|---|
| File | `fc_singer_p1_byol_direct_8000_heldout.pt` |
| Size | 109,802,611 bytes |
| SHA-256 | `d25d1cf729bf99069c2a24517f0a50542466ee23e3a6719bfbfbe6c69bc6797b` |
| Format | `fc_singer_inference_direct_v1` (`extra.byol_direct=true`) |
| Contents | `model` (526 inference tensors), `byol_proj` (2 tensors: `weight` [256,1000], `bias` [256]), metadata |
| Parameters | 27,403,572 cached-identity rendering parameters (acoustic stack incl. `byol_proj` + vocoder; excludes frozen BYOL encoder) |

It replaces the earlier 192-d `IdentityBridge` release (`fc_singer_p1_byol_4000.pt`); this code rejects the old checkpoint format with an explicit error.

## Installation

```bash
pip install torch numpy scipy soundfile PyYAML
# optional, for automatic dependency download:
pip install huggingface_hub modelscope
```

## Quick start

```bash
python -m fcsinger.cli \
  --score examples/score.json \
  --ref-audio /path/to/reference_vocal.wav \
  --out output.wav
```

On first run the CLI downloads the checkpoint (`fc_singer_p1_byol_direct_8000_heldout.pt`, from `Henley04/FCSinger` / `syxppp/FCSinger`),
`vaesifigan.pkl` (`syxppp/vae-sifigan-svs`), and the BYOL TorchScript encoder
`byol/model.ts` (`syxppp/singer-identity-byol`, MIT). All three can also be supplied locally
via `--ckpt`, `--vae-ckpt`, and `--byol-ts`.

Score JSON format (`phn_dur_ms` in milliseconds, `note_pitch` in MIDI note numbers, 0 = rest):

```json
{
  "phn_id": [1, 12, 21, 12, 1],
  "phn_dur_ms": [100.0, 200.0, 400.0, 200.0, 100.0],
  "note_pitch": [0.0, 69.0, 71.0, 69.0, 0.0]
}
```

Optional flags: `--f0-mode strict|assisted|natural|free`, `--strict-pitch`, `--seed`,
`--energy`, `--brightness`, `--formant`, `--vibrato`, `--breathiness`, `--tension`,
`--gain-db`, `--cache`, `--ref-embedding` (pre-extracted 256-d L2-normalized `.npy` vector).

## Programmatic API

```python
from fcsinger.config import load_config
from fcsinger.vae_stats import inject_vae_stats
from fcsinger.system import FCSingerSystem
from fcsinger.byol_ref import BYOLReferenceEncoder
import torch

cfg = load_config("config.yaml")
cfg.vocoder.vae_checkpoint = "/path/to/vaesifigan.pkl"
inject_vae_stats(cfg, "config/vae_stats.json")

model = FCSingerSystem(cfg)
model.load_checkpoint("/path/to/fc_singer_p1_byol_direct_8000_heldout.pt")
byol = BYOLReferenceEncoder.from_checkpoint("/path/to/fc_singer_p1_byol_direct_8000_heldout.pt",
                                            "/path/to/byol/model.ts")
ref = byol.encode_file("/path/to/reference_vocal.wav")  # [1, 256], L2-normalized

phn_id = torch.tensor([[1, 12, 21, 12, 1]])
phn_dur = torch.tensor([[20., 40., 80., 40., 20.]])  # 200 Hz frames
note_pitch = torch.tensor([[0., 69., 71., 69., 0.]])
with torch.no_grad():
    wav, mel = model.infer(phn_id, phn_dur, note_pitch, ref_spk_raw=ref, seed=1234)
```

## Reproducibility

- Deterministic inference: fixed `--seed` and deterministic score/timing contracts reproduce identical waveforms on the same runtime; see the paper for the execution contract.
- Released weights correspond to the strict unseen-singer protocol: both training stages exclude 6 held-out singers (3 dev + 3 test), and reference-side adaptation uses 47 training singers / 11,618 score-aligned training segments (including 2,643 short-phrase clips) for 8,000 steps with a `Linear(1000→256)+L2` projection.
- The standalone inference package was verified against the training implementation with identical weights, reference embeddings, and seeds (waveform and mel difference 0.0 on the checked sample).

## Third-party components

| Component | Source | License |
|---|---|---|
| VAE-SiFiGAN inference modules (`third_party/vaesifigan/`) | zodiac-18/VAE-SiFiGAN | MIT |
| Frozen BYOL singer identity encoder (`byol/model.ts`) | BernardoTorres/singer-identity | MIT |
