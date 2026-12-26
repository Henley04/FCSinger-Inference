"""Direct-projection checkpoint contract for the released FCSinger weights."""
from __future__ import annotations

CHECKPOINT_FORMAT = "fc_singer_inference_direct_v1"
DIRECT_PROJECTION_VERSION = "linear_l2_v1"
FRONTEND_VERSION = "byol_torchscript_44k1_v1"
BYOL_EMBEDDING_DIM = 1000


def speaker_contract(cfg) -> dict:
    proj = cfg.speaker.projection
    return {
        "schema_version": 3,
        "route": str(cfg.speaker.route),
        "backend": str(cfg.speaker.backend),
        "model_id": str(cfg.speaker.model.id),
        "embedding_dim": int(cfg.speaker.model.embedding_size),
        "spk_dim": int(cfg.model.spk_dim),
        "projection_version": DIRECT_PROJECTION_VERSION,
        "projection": {
            "input_dim": int(proj.input_dim),
            "output_dim": int(proj.output_dim),
            "l2_normalize": bool(proj.l2_normalize),
        },
    }


def check_direct_contract(payload, cfg, context: str = "ckpt") -> None:
    if not isinstance(payload, dict):
        raise RuntimeError(f"[{context}] invalid checkpoint payload")
    fmt = payload.get("format")
    if fmt != CHECKPOINT_FORMAT:
        raise RuntimeError(
            f"[{context}] unsupported checkpoint format {fmt!r}; "
            f"this release requires {CHECKPOINT_FORMAT!r}"
        )
    extra = payload.get("extra") or {}
    if not bool(extra.get("byol_direct")):
        raise RuntimeError(f"[{context}] checkpoint does not declare extra.byol_direct=true")
    proj_sd = payload.get("byol_proj")
    if not isinstance(proj_sd, dict):
        raise RuntimeError(f"[{context}] checkpoint missing byol_proj weights")
    spk_dim = int(cfg.model.spk_dim)
    in_dim = int(cfg.speaker.model.embedding_size)
    weight = proj_sd.get("weight")
    bias = proj_sd.get("bias")
    if weight is None or tuple(weight.shape) != (spk_dim, in_dim):
        raise RuntimeError(
            f"[{context}] byol_proj.weight must be {(spk_dim, in_dim)}, "
            f"got {None if weight is None else tuple(weight.shape)}"
        )
    if bias is None or tuple(bias.shape) != (spk_dim,):
        raise RuntimeError(
            f"[{context}] byol_proj.bias must be {(spk_dim,)}, "
            f"got {None if bias is None else tuple(bias.shape)}"
        )
