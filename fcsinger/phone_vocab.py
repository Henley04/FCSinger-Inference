from __future__ import annotations
import json
import os
from functools import lru_cache
PAD_ID = 0
SIL_ID = 1
PAU_ID = 2
BR_ID = 3
CL_ID = 4
N_ID = 5
FIRST_FREE_ID = 6
RESERVED_TOKENS = {'pad': PAD_ID, 'PAD': PAD_ID, 'sil': SIL_ID, 'SIL': SIL_ID, 'pau': PAU_ID, 'PAU': PAU_ID, 'br': BR_ID, 'BR': BR_ID, 'AP': BR_ID, 'ap': BR_ID, '<AP>': BR_ID, '<ap>': BR_ID, '<SP>': PAU_ID, '<sp>': PAU_ID, '<SIL>': SIL_ID, '<BR>': BR_ID, '<CL>': CL_ID, 'cl': CL_ID, 'CL': CL_ID, 'N': N_ID, 'n': N_ID}

def padding_mask(phn_id, phn_dur):
    return (phn_id == PAD_ID) & (phn_dur <= 0)

def valid_mask(phn_id, phn_dur):
    return ~padding_mask(phn_id, phn_dur)
ART_PAD = 0
ART_SILENCE = 1
ART_GEMINATE = 2
ART_NASAL = 3
ART_VOWEL = 4
ART_CONSONANT = 5
ART_UNKNOWN = 6
ART_NUM_CLASSES = 7
ART_FEATURE_DIM = ART_NUM_CLASSES
_SILENCE_SYMBOLS = {'SIL', 'PAU', 'BR', 'AP', '<SP>', '<sp>', '<AP>', '<ap>', '<SIL>', '<BR>', 'pau', 'sil', 'ap', 'br', 'xx', 'SP'}
_VOWEL_SYMBOLS = {'a', 'e', 'i', 'o', 'ɨ', 'ɯ', 'aː', 'eː', 'iː', 'oː', 'ɨː', 'ɯː', 'j', 'w', 'v', 'æ', 'ɑ', 'ʌ', 'ə', 'ɪ'}
_NASAL_SYMBOLS = {'N', 'm', 'mʲ', 'n', 'nː', 'ŋ', 'ɲ'}
_GEMINATE_SYMBOLS = {'CL', 'tː'}
_CONSONANT_SYMBOLS = {'b', 'bʲ', 'c', 'd', 'dz', 'dʑ', 'h', 'k', 'kʲ', 'p', 'pʲ', 's', 't', 'ts', 'tɕ', 'z', 'ç', 'ɕ', 'ɟ', 'ɡ', 'ɡʲ', 'ɸ', 'ɾ', 'ɾʲ', 'ʑ', 'dʲ', 'tʲ', 'ɸʲ', 'l', 'ɹ', 'θ', 'ð'}

def classify_phone_symbol(symbol: str) -> int:
    s = str(symbol)
    if s in ('PAD', 'pad'):
        return ART_PAD
    if s in _SILENCE_SYMBOLS or (s.startswith('<') and s.endswith('>')):
        return ART_SILENCE
    if s in _GEMINATE_SYMBOLS:
        return ART_GEMINATE
    if s in _NASAL_SYMBOLS:
        return ART_NASAL
    if s in _VOWEL_SYMBOLS:
        return ART_VOWEL
    if s in _CONSONANT_SYMBOLS:
        return ART_CONSONANT
    return ART_UNKNOWN

def _default_phone_map_path() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, 'config', 'phone_map_ja.json')

@lru_cache(maxsize=8)
def _phone_map_id_classes(path: str, _mtime_ns: int=0, _size: int=0):
    with open(path, 'r', encoding='utf-8') as fh:
        doc = json.load(fh)
    id_to_cls = {}

    def _put(pid, cls, sym):
        pid = int(pid)
        old = id_to_cls.get(pid)
        if old is not None and old != cls:
            raise ValueError(f'[phone_vocab] phone_map ID={pid} 被多个不同类别的符号占用: {old} vs {cls} ({sym!r})')
        id_to_cls[pid] = cls
    for sym, pid in (doc.get('reserved_ids') or {}).items():
        _put(pid, classify_phone_symbol(sym), sym)
    for sym, pid in (doc.get('phones') or {}).items():
        _put(pid, classify_phone_symbol(sym), sym)
    return id_to_cls

def build_articulation_lut(n_phonemes: int, phone_map_path: str | None=None):
    path = str(phone_map_path or _default_phone_map_path())
    st = os.stat(path)
    id_to_cls = _phone_map_id_classes(path, int(st.st_mtime_ns), int(st.st_size))
    n = int(n_phonemes)
    return [int(id_to_cls.get(i, ART_UNKNOWN)) for i in range(n)]

@lru_cache(maxsize=16)
def _articulation_lut_tensor_cached(path: str, _mtime_ns: int, _size: int, device_str: str):
    import torch
    id_to_cls = _phone_map_id_classes(path, _mtime_ns, _size)
    max_id = max(id_to_cls, default=-1)
    n = max(max_id + 1, 1)
    values = [int(id_to_cls.get(i, ART_UNKNOWN)) for i in range(n)] + [ART_UNKNOWN]
    return torch.tensor(values, dtype=torch.long, device=device_str)

def build_articulation_lut_tensor(device='cpu', phone_map_path: str | None=None):
    path = str(phone_map_path or _default_phone_map_path())
    st = os.stat(path)
    return _articulation_lut_tensor_cached(path, int(st.st_mtime_ns), int(st.st_size), str(device))
