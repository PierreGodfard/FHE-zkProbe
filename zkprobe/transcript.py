"""Fiat-Shamir transcript (SHA-256 hash chain).

Prover and verifier must perform the same sequence of absorb/challenge calls.
Arrays are absorbed as little-endian uint64 bytes (cupy arrays are moved to the
host first), prefixed by label and length.
"""
import hashlib

import numpy as np

from .field import P, to_np


def _to_bytes(data):
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if isinstance(data, str):
        return data.encode()
    if isinstance(data, int) and not isinstance(data, bool):
        return int(data).to_bytes(32, "little", signed=True)
    if isinstance(data, (tuple, list)):
        return b"".join(int(v).to_bytes(32, "little", signed=True) for v in data)
    host = np.ascontiguousarray(to_np(data))
    return host.astype("<u8").tobytes()


class Transcript:
    def __init__(self, label=b"zkprobe"):
        if isinstance(label, str):
            label = label.encode()
        self._state = hashlib.sha256(b"zkprobe-transcript/v1|" + label).digest()
        self._ctr = 0

    def absorb(self, label, data):
        if isinstance(label, str):
            label = label.encode()
        raw = _to_bytes(data)
        h = hashlib.sha256()
        h.update(self._state)
        h.update(b"A")
        h.update(len(label).to_bytes(8, "little"))
        h.update(label)
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
        self._state = h.digest()

    def _squeeze_base(self, coord=0):
        # 8 hash bytes per coordinate, rejection sampling of values >= p.  The
        # coordinate index is hashed in, so the two coordinates of an extension
        # challenge come from two domain-separated hash calls (and never share
        # hash output bytes).
        while True:
            h = hashlib.sha256(self._state + b"C" + bytes([coord])
                               + self._ctr.to_bytes(8, "little")).digest()
            self._ctr += 1
            v = int.from_bytes(h[:8], "little")
            if v < P:
                return v

    def challenge_ext(self):
        """One extension-field challenge as a numpy E scalar (shape (2,)).
        Both coordinates are derived independently (separate hash calls with
        distinct coordinate tags and counters), each uniform in [0, p)."""
        c = np.array([self._squeeze_base(0), self._squeeze_base(1)], dtype=np.uint64)
        # ratchet so that later absorbs/challenges depend on this one
        self._state = hashlib.sha256(self._state + b"R" + self._ctr.to_bytes(8, "little")).digest()
        return c

    def challenge_ext_vec(self, k):
        if k == 0:
            return np.zeros((0, 2), dtype=np.uint64)
        return np.stack([self.challenge_ext() for _ in range(k)], axis=0)
