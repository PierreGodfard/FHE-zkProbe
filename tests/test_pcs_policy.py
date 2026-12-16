"""Regression test for a review finding: the commitment verifier must not take
its security parameters (number of queries, blow-up) on trust from the prover."""
import dataclasses
import hashlib
import sys

import numpy as np

from zkprobe.pcs import ligero


class T:
    def __init__(self):
        self.h = hashlib.sha256(b"t")
        self.c = 0

    def absorb(self, label, data):
        if isinstance(label, str):
            label = label.encode()
        if not isinstance(data, (bytes, bytearray)):
            data = np.ascontiguousarray(np.asarray(data, dtype=np.uint64)).tobytes()
        self.h.update(len(label).to_bytes(4, "little") + label + len(data).to_bytes(8, "little") + bytes(data))

    def challenge_ext(self):
        out = []
        for _ in range(2):
            while True:
                d = hashlib.sha256(self.h.digest() + self.c.to_bytes(8, "little")).digest()
                self.c += 1
                v = int.from_bytes(d[:8], "little")
                if v < ligero.g.P:
                    out.append(v)
                    break
        self.h.update(b"c")
        return np.array(out, dtype=np.uint64)


def main():
    rng = np.random.default_rng(1)
    v = rng.integers(0, 1 << 20, size=1 << 12, dtype=np.uint64)
    com, st = ligero.commit(v)
    r = rng.integers(0, 1 << 60, size=(12, 2), dtype=np.uint64)
    value, proof = ligero.open(st, r, T())
    assert ligero.verify(com, r, value, proof, T()), "honest opening must verify"
    # 1. degenerate commitment: zero queries must be refused whatever the proof says
    bad = dataclasses.replace(com, queries=0)
    assert not ligero.check_params(bad)
    assert not ligero.verify(bad, r, value, proof, T()), "queries=0 accepted"
    # 2. a verifier that states its policy refuses weaker commitments
    weak_com, weak_st = ligero.commit(v, ligero.PCSParams(blowup=2, queries=8))
    wv, wp = ligero.open(weak_st, r, T())
    # the DEFAULT policy is the scheme default (review finding A10): weak is refused
    assert not ligero.verify(weak_com, r, wv, wp, T()), "weak opening accepted under the default policy"
    assert ligero.verify(weak_com, r, wv, wp, T(), min_queries=8, min_blowup=2), \
        "weak opening must verify when the verifier asks for exactly those parameters"
    assert not ligero.verify(weak_com, r, wv, wp, T(), min_queries=ligero.DEFAULT_QUERIES, min_blowup=ligero.DEFAULT_BLOWUP), \
        "weak parameters accepted under an explicit policy"
    assert ligero.verify(com, r, value, proof, T(), min_queries=ligero.DEFAULT_QUERIES, min_blowup=ligero.DEFAULT_BLOWUP)
    print("test_pcs_policy PASSED")


if __name__ == "__main__":
    sys.exit(main())
