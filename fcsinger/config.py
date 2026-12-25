"""YAML configuration loader with attribute access."""
from __future__ import annotations

import copy
import os

import yaml


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    @classmethod
    def from_dict(cls, obj):
        out = cls()
        for k, v in obj.items():
            out[k] = cls.from_dict(v) if isinstance(v, dict) else copy.deepcopy(v)
        return out


BOOL_TRUE = ("true", "yes", "on")
BOOL_FALSE = ("false", "no", "off")


def _coerce(val: str):
    low = val.strip().lower()
    if low in BOOL_TRUE:
        return True
    if low in BOOL_FALSE:
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_config(path: str, overrides: list[str] | None = None) -> AttrDict:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = AttrDict.from_dict(raw or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in node:
                node[p] = AttrDict()
            elif not isinstance(node[p], dict):
                raise ValueError(f"override path {key!r} crosses non-dict node {p!r}")
            node = node[p]
        last = parts[-1]
        if last not in node:
            node[last] = _coerce(val)
            continue
        old = node[last]
        if isinstance(old, bool):
            low = val.strip().lower()
            if low in BOOL_TRUE or low == "1":
                node[last] = True
            elif low in BOOL_FALSE or low == "0":
                node[last] = False
            else:
                raise ValueError(f"bool override {key!r} invalid: {val!r}")
        elif isinstance(old, int):
            node[last] = int(float(val))
        elif isinstance(old, float):
            node[last] = float(val)
        else:
            node[last] = val
    return cfg


def resolve_config_path(name_or_path: str) -> str:
    if os.path.isabs(name_or_path) and os.path.exists(name_or_path):
        return name_or_path
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(root, name_or_path)
    if not candidate.endswith(".yaml"):
        candidate += ".yaml"
    if os.path.exists(candidate):
        return candidate
    return name_or_path
