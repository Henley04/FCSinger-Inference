"""Identity-bridge metadata contract for checkpoint compatibility checks."""
from __future__ import annotations

FRONTEND_VERSION = "kaldi_fbank80_v1"
IDENTITY_BRIDGE_VERSION = "isometric_residual_v1"
DOMAIN_ADAPTER_VERSION = "residual_mlp_v1"
CACHE_SCHEMA_VERSION = 2
SPEAKER_WEIGHT_SHA256 = "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c"
SPEAKER_SOURCE_COMMIT = "065629c313eaf1a01c65c640c46d77e61e9607b4"
ROUTE_LEGACY = "legacy"
ROUTE_PRETRAINED = "pretrained_external"

CONTRACT_KEYS = (
    "route", "backend", "model_id", "revision", "weight_sha256",
    "frontend_version", "embedding_dim", "spk_dim", "bridge_version",
    "domain_adapter",
)


def speaker_contract(cfg) -> dict:
    spk = cfg.speaker
    bridge = spk.identity_bridge
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "route": str(spk.route),
        "backend": str(spk.backend),
        "model_id": str(spk.model.id),
        "revision": str(spk.model.revision),
        "weight_sha256": SPEAKER_WEIGHT_SHA256,
        "source_commit": SPEAKER_SOURCE_COMMIT,
        "frontend_version": FRONTEND_VERSION,
        "embedding_dim": int(spk.model.embedding_size),
        "spk_dim": int(cfg.model.spk_dim),
        "dtype": "float32",
        "normalization": "l2",
        "dither": 0.0,
        "mean_normalization": True,
        "bridge_version": IDENTITY_BRIDGE_VERSION,
        "bridge": {
            "input_dim": int(bridge.input_dim),
            "output_dim": int(bridge.output_dim),
            "rank": int(bridge.rank),
            "max_delta_norm": float(bridge.max_delta_norm),
        },
        "domain_adapter": {"enabled": False, "version": None, "sha256": None},
    }


def check_identity_contract(saved, expected, context: str = "ckpt") -> None:
    if not isinstance(saved, dict):
        raise RuntimeError(f"[{context}] checkpoint missing identity_contract")
    diffs = []
    for k in CONTRACT_KEYS:
        sv, ev = saved.get(k), expected.get(k)
        if k == "domain_adapter":
            sv = bool((sv or {}).get("enabled")) if isinstance(sv, dict) else bool(sv)
            ev = bool((ev or {}).get("enabled")) if isinstance(ev, dict) else bool(ev)
        if sv != ev:
            diffs.append(f"{k}: ckpt={sv!r} config={ev!r}")
    if diffs:
        raise RuntimeError(f"[{context}] identity_contract mismatch: " + "; ".join(diffs))
