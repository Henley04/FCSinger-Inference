from __future__ import annotations
import hashlib
from collections import OrderedDict
import numpy as np
import torch

def _feed(h: 'hashlib._Hash', obj):
    if obj is None:
        h.update(b'N;')
    elif isinstance(obj, bool):
        h.update(b'B1;' if obj else b'B0;')
    elif isinstance(obj, (int, np.integer)):
        h.update(f'I{int(obj)};'.encode())
    elif isinstance(obj, (float, np.floating)):
        h.update(f'F{float(obj):.9g};'.encode())
    elif isinstance(obj, str):
        h.update(b'S' + obj.encode('utf-8') + b';')
    elif torch.is_tensor(obj):
        t = obj.detach().to('cpu').contiguous()
        h.update(f'T{tuple(t.shape)}:{t.dtype}:{obj.device};'.encode())
        try:
            raw = t.numpy()
        except TypeError:
            raw = t.float().numpy()
        h.update(raw.tobytes())
    elif isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        h.update(f'A{a.shape}:{a.dtype};'.encode())
        h.update(a.tobytes())
    elif isinstance(obj, dict):
        h.update(b'D{')
        for k in sorted(obj.keys(), key=str):
            _feed(h, k)
            _feed(h, obj[k])
        h.update(b'}')
    elif isinstance(obj, (list, tuple)):
        h.update(b'L[')
        for x in obj:
            _feed(h, x)
        h.update(b']')
    else:
        h.update(b'R' + repr(obj).encode('utf-8') + b';')

def tensor_key(*objs) -> str:
    h = hashlib.sha1()
    for o in objs:
        _feed(h, o)
    return h.hexdigest()

class RenderCache:

    def __init__(self, max_entries: int=8):
        self.max_entries = int(max_entries)
        self._singer: 'OrderedDict[str, dict]' = OrderedDict()
        self._score: 'OrderedDict[str, dict]' = OrderedDict()
        self._phrase: 'OrderedDict[str, tuple]' = OrderedDict()
        self.hits = {'singer': 0, 'score': 0, 'phrase': 0}
        self.misses = {'singer': 0, 'score': 0, 'phrase': 0}
        self._owner = None

    def bind(self, owner):
        if self._owner is not None and self._owner != owner:
            self.clear()
        self._owner = owner
        return self

    def _get(self, store, key):
        if key in store:
            store.move_to_end(key)
            return store[key]
        return None

    def _put(self, store, key, value):
        store[key] = value
        store.move_to_end(key)
        while len(store) > self.max_entries:
            store.popitem(last=False)

    @staticmethod
    def _detach(value):
        if torch.is_tensor(value):
            return value.detach()
        if isinstance(value, dict):
            return {k: RenderCache._detach(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple((RenderCache._detach(v) for v in value))
        if isinstance(value, list):
            return [RenderCache._detach(v) for v in value]
        return value

    def get_singer(self, key):
        v = self._get(self._singer, key)
        self.hits['singer'] += int(v is not None)
        self.misses['singer'] += int(v is None)
        return v

    def put_singer(self, key, value):
        self._put(self._singer, key, self._detach(value))

    def get_score(self, key):
        v = self._get(self._score, key)
        self.hits['score'] += int(v is not None)
        self.misses['score'] += int(v is None)
        return v

    def put_score(self, key, value):
        self._put(self._score, key, self._detach(value))

    def get_phrase(self, key):
        v = self._get(self._phrase, key)
        self.hits['phrase'] += int(v is not None)
        self.misses['phrase'] += int(v is None)
        if v is None:
            return None
        if isinstance(v, tuple):
            return tuple((x.clone() if torch.is_tensor(x) else x for x in v))
        return v

    def put_phrase(self, key, value):

        def _clone(x):
            if torch.is_tensor(x):
                return x.detach().clone()
            if isinstance(x, tuple):
                return tuple((_clone(y) for y in x))
            if isinstance(x, dict):
                return {k: _clone(y) for k, y in x.items()}
            return x
        self._put(self._phrase, key, _clone(value))

    def clear(self):
        self._singer.clear()
        self._score.clear()
        self._phrase.clear()
        self.hits = {'singer': 0, 'score': 0, 'phrase': 0}
        self.misses = {'singer': 0, 'score': 0, 'phrase': 0}

    def stats(self):
        return {'singer_hits': self.hits['singer'], 'singer_misses': self.misses['singer'], 'score_hits': self.hits['score'], 'score_misses': self.misses['score'], 'phrase_hits': self.hits['phrase'], 'phrase_misses': self.misses['phrase'], 'singer_entries': len(self._singer), 'score_entries': len(self._score), 'phrase_entries': len(self._phrase)}
