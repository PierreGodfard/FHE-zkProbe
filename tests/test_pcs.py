"""Tests for zkprobe.pcs.  Run: python3 tests/test_pcs.py  (no pytest needed)."""
import copy
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe.pcs import _gl as g                       # noqa: E402
from zkprobe.pcs import ligero, ligero_zk, PCSParams, CommittedActivations   # noqa: E402

# These are mechanics tests at small query counts: they lower the process-wide verifier
# floor EXPLICITLY (the default floor is the scheme default, 241 queries and blow-up 4;
# tests/test_pcs_policy.py checks that default).
ligero.set_verifier_policy(min_queries=1, min_blowup=2)

U64 = np.uint64
P = g.P


class Transcript:
    """Minimal sha256 Fiat-Shamir transcript with the shared interface."""

    def __init__(self, label=b"zkprobe-test"):
        self.state = hashlib.sha256(label).digest()
        self.ctr = 0

    def absorb(self, label, data):
        if isinstance(label, str):
            label = label.encode()
        if not isinstance(data, (bytes, bytearray)):
            data = np.ascontiguousarray(data, dtype="<u8").tobytes()
        self.state = hashlib.sha256(self.state + len(label).to_bytes(4, "little") + label
                                    + len(data).to_bytes(8, "little") + bytes(data)).digest()
        self.ctr = 0

    def _fe(self):
        while True:
            h = hashlib.sha256(self.state + b"chal" + self.ctr.to_bytes(8, "little")).digest()
            self.ctr += 1
            x = int.from_bytes(h[:8], "little")
            if x < P:
                return x

    def challenge_ext(self):
        out = np.array([self._fe(), self._fe()], dtype=U64)
        self.state = hashlib.sha256(self.state + b"squeeze").digest()
        self.ctr = 0
        return out


def rand_point(m, seed):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2**63, size=(m, 2), dtype=np.uint64) * U64(2) + U64(1)) % U64(P)


def rand_table(n, seed, signed=True):
    rng = np.random.default_rng(seed)
    if signed:
        return rng.integers(-(1 << 20), 1 << 20, size=n, dtype=np.int64)
    return rng.integers(0, 2**63, size=n, dtype=np.uint64) % U64(P)


def naive_eval(v, r):
    """Independent python-int MLE evaluation (small sizes only)."""
    def em(x, y):
        return ((x[0] * y[0] + 7 * x[1] * y[1]) % P, (x[0] * y[1] + x[1] * y[0]) % P)
    vals = [(int(x) % P, 0) for x in v]
    for j in range(len(r)):
        rj = (int(r[j][0]), int(r[j][1]))
        nxt = []
        for i in range(0, len(vals), 2):
            a, b = vals[i], vals[i + 1]
            d = em(((b[0] - a[0]) % P, (b[1] - a[1]) % P), rj)
            nxt.append(((a[0] + d[0]) % P, (a[1] + d[1]) % P))
        vals = nxt
    return vals[0]


def roundtrip(n, params, seed=0, signed=True):
    v = rand_table(n, seed, signed)
    m = n.bit_length() - 1
    r = rand_point(m, seed + 1)
    t0 = time.time(); com, st = ligero.commit(v, params); t1 = time.time()
    val, proof = ligero.open(st, r, Transcript()); t2 = time.time()
    ok = ligero.verify(com, r, val, proof, Transcript()); t3 = time.time()
    return dict(v=v, r=r, com=com, st=st, val=val, proof=proof, ok=ok,
                t_commit=t1 - t0, t_open=t2 - t1, t_verify=t3 - t2)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok:", msg)


def test_completeness():
    print("completeness")
    for n, params, signed in [(1 << 10, PCSParams(), True), (1 << 10, PCSParams(), False),
                              (1 << 14, PCSParams(), True), (1 << 18, PCSParams(), True),
                              (1 << 15, PCSParams(m1=5), True),      # non-square: 32 x 1024
                              (1 << 13, PCSParams(m1=9, queries=40), False)]:  # 512 x 16
        res = roundtrip(n, params, seed=n % 97, signed=signed)
        check(res["ok"], f"n=2^{n.bit_length()-1} m1={res['com'].m1} m2={res['com'].m2} t={params.queries} verifies")
        direct = ligero.evaluate(res["v"], res["r"])
        check(np.array_equal(direct, res["val"]), "  value equals direct eq-table MLE evaluation")
        if n <= 1 << 10:
            check(naive_eval(res["v"], res["r"]) == tuple(int(x) for x in res["val"]),
                  "  value equals independent python-int MLE evaluation")
    # boolean point: MLE equals table entry
    v = rand_table(1 << 10, 5)
    com, st = ligero.commit(v)
    i = 0b1011001101
    r = np.array([[(i >> j) & 1, 0] for j in range(10)], dtype=U64)
    val, proof = ligero.open(st, r, Transcript())
    check(ligero.verify(com, r, val, proof, Transcript()) and int(val[0]) == int(v[i]) % P and int(val[1]) == 0,
          "boolean point opens to table entry (index convention)")


def test_negative():
    print("negative tests")
    n = 1 << 12
    params = PCSParams(queries=60)
    base = roundtrip(n, params, seed=3)
    com, r, val, proof, v = base["com"], base["r"], base["val"], base["proof"], base["v"]
    check(base["ok"], "baseline verifies")

    bad = val.copy(); bad[0] = (int(bad[0]) + 1) % P
    check(not ligero.verify(com, r, bad, proof, Transcript()), "wrong value rejected")

    p2 = copy.deepcopy(proof); p2.u[3, 0] = (int(p2.u[3, 0]) + 1) % P
    check(not ligero.verify(com, r, val, p2, Transcript()), "tampered row u rejected")
    # tampered u with the value adjusted to match <u, eq_lo>
    val2 = g.edot(p2.u, g.eq_table(r[:com.m2]))
    check(not ligero.verify(com, r, val2, p2, Transcript()), "tampered row u + consistent wrong value rejected")

    p3 = copy.deepcopy(proof); p3.u_prox[0, 1] = (int(p3.u_prox[0, 1]) + 1) % P
    check(not ligero.verify(com, r, val, p3, Transcript()), "tampered proximity row rejected")

    p4 = copy.deepcopy(proof); p4.columns[7, 2] = (int(p4.columns[7, 2]) + 1) % P
    check(not ligero.verify(com, r, val, p4, Transcript()), "tampered opened column rejected")

    p5 = copy.deepcopy(proof)
    h = bytearray(p5.paths[4][1]); h[0] ^= 1; p5.paths[4][1] = bytes(h)
    check(not ligero.verify(com, r, val, p5, Transcript()), "tampered Merkle path rejected")

    # table changed after commitment: prover opens with a modified matrix but the old tree
    st2 = copy.deepcopy(base["st"])
    st2.M[1, 2] = (int(st2.M[1, 2]) + 1) % P
    val6, p6 = ligero.open(st2, r, Transcript())
    check(not ligero.verify(com, r, val6, p6, Transcript()), "table changed after commitment (old tree) rejected")
    # ... and against a commitment to a different table
    v7 = v.copy(); v7[17] += 1
    com7, _ = ligero.commit(v7, params)
    check(com7.root != com.root, "changed table gives a different root")
    check(not ligero.verify(com7, r, val, proof, Transcript()), "proof against commitment of a changed table rejected")

    r8 = r.copy(); r8[0, 0] = (int(r8[0, 0]) + 1) % P
    check(not ligero.verify(com, r8, val, proof, Transcript()), "different point (low coord) rejected")
    r9 = r.copy(); r9[-1, 1] = (int(r9[-1, 1]) + 1) % P
    check(not ligero.verify(com, r9, val, proof, Transcript()), "different point (high coord) rejected")

    check(not ligero.verify(com, r, val, proof, Transcript(b"other")), "different transcript prefix rejected")

    # malicious commitment far from the code: half of the encoded columns are garbage,
    # the tree is built honestly over the garbage, openings are otherwise honest.
    st12 = copy.deepcopy(base["st"])
    N = com.n_cols
    garbage = np.random.default_rng(5).integers(0, 2**62, size=(N // 2, st12.enc_t.shape[1]), dtype=np.uint64)
    st12.enc_t[::2] = garbage
    leaves = [ligero._leaf_hash(row) for row in st12.enc_t]
    st12.layers = ligero._merkle_layers(leaves)
    com12 = ligero.Commitment(st12.layers[-1][0], com.m, com.m1, com.m2, com.blowup, com.queries)
    st12.commitment = com12
    val12, p12 = ligero.open(st12, r, Transcript())
    check(not ligero.verify(com12, r, val12, p12, Transcript()), "commitment with half the columns off-code rejected")
    # a single corrupted column that is not queried is (correctly) tolerated or caught; just check no crash
    ligero.verify(com12, r, val12, p12, Transcript())
    p10 = copy.deepcopy(proof); p10.u[0, 0] = U64(P)  # non-canonical
    check(not ligero.verify(com, r, val, p10, Transcript()), "non-canonical element rejected")
    p11 = copy.deepcopy(proof); p11.columns = p11.columns[:-1]; p11.paths = p11.paths[:-1]
    check(not ligero.verify(com, r, val, p11, Transcript()), "too few opened columns rejected")


def test_activations():
    print("CommittedActivations")
    rng = np.random.default_rng(11)
    T, d = 13, 200                      # pads to 16 x 256 -> 12 variables
    X = rng.integers(-(1 << 15), 1 << 15, size=(T, d), dtype=np.int64)
    ca = CommittedActivations.commit(X, PCSParams(queries=80))
    check(ca.n_vars == 12, "padded shape 16 x 256")
    pub = ca.public()
    r = rand_point(ca.n_vars, 21)
    tp, tv = Transcript(), Transcript()
    ca.bind(tp); pub.bind(tv)
    val, opening = ca.discharge(r, tp)
    check(pub.verify(r, val, opening, tv), "discharge/verify round trip")
    check(np.array_equal(tp.challenge_ext(), tv.challenge_ext()), "transcripts stay in sync")
    # layout: boolean point (t, i) -> X[t, i]; index = t * d_pad + i
    t_i, i_i = 9, 137
    idx = t_i * 256 + i_i
    rb = np.array([[(idx >> j) & 1, 0] for j in range(12)], dtype=U64)
    tp, tv = Transcript(), Transcript(); ca.bind(tp); pub.bind(tv)
    vb, ob = ca.discharge(rb, tp)
    check(pub.verify(rb, vb, ob, tv) and int(vb[0]) == int(X[t_i, i_i]) % P, "flattening t*d_pad + i (signed entry)")
    bad = val.copy(); bad[1] = (int(bad[1]) + 5) % P
    tv = Transcript(); pub.bind(tv)
    check(not pub.verify(r, bad, opening, tv), "wrong value rejected")
    check(not pub.verify(r, val, opening, Transcript()), "unbound transcript rejected")
    X2 = X.copy(); X2[0, 0] += 1
    pub2 = CommittedActivations.commit(X2, PCSParams(queries=80)).public()
    tv = Transcript(); pub2.bind(tv)
    check(not pub2.verify(r, val, opening, tv), "opening against a different tensor's commitment rejected")
    caz = CommittedActivations.commit(X, PCSParams(queries=80), zk=True)
    pubz = caz.public()
    tp, tv = Transcript(), Transcript(); caz.bind(tp); pubz.bind(tv)
    vz, oz = caz.discharge(r, tp)
    check(pubz.verify(r, vz, oz, tv) and np.array_equal(vz, val), "zk=True backend round trip, same value")
    tv = Transcript(); pubz.bind(tv)
    check(not pubz.verify(r, bad, oz, tv), "zk=True wrong value rejected")


def bench():
    print("benchmarks (default params: rate 1/4, t = %d, %.1f bits by the (3/4)^t bound, %.1f by the 5/8 estimate)"
          % (PCSParams().queries, PCSParams().soundness_bits(True), PCSParams().soundness_bits(False)))
    for n, params in [(1 << 18, PCSParams()), (1 << 20, PCSParams()), (1 << 20, PCSParams(m1=7))]:
        res = roundtrip(n, params, seed=7)
        assert res["ok"]
        com = res["com"]
        assert len(res["proof"].to_bytes()) == res["proof"].size_bytes()
        print("  n=2^%d rows=2^%d cols=2^%d: commit %.2fs  open %.2fs  verify %.2fs  proof %d bytes (%.2f MB)  verified=%s"
              % (com.m, com.m1, com.m2, res["t_commit"], res["t_open"], res["t_verify"],
                 res["proof"].size_bytes(), res["proof"].size_bytes() / 2**20, res["ok"]))

def test_zk_variant():
    print("zero-knowledge variant (ligero_zk)")
    for n, params in [(1 << 10, PCSParams(queries=40)), (1 << 14, PCSParams()), (1 << 13, PCSParams(m1=4, queries=50))]:
        v = rand_table(n, 31)
        r = rand_point(n.bit_length() - 1, 32)
        com, st = ligero_zk.commit(v, params)
        val, proof = ligero_zk.open(st, r, Transcript())
        check(ligero_zk.verify(com, r, val, proof, Transcript()), f"zk n=2^{com.m} m1={com.m1} t={params.queries} N={com.n_cols} verifies")
        check(np.array_equal(val, ligero.evaluate(v, r)), "  zk value equals direct MLE evaluation")
    try:
        ligero_zk.open(st, r, Transcript()); reopened = True
    except RuntimeError:
        reopened = False
    check(not reopened, "second opening of a zk commitment refused by default")
    n, params = 1 << 12, PCSParams(queries=60)
    v = rand_table(n, 41); r = rand_point(12, 42)
    com, st = ligero_zk.commit(v, params)
    val, proof = ligero_zk.open(st, r, Transcript())
    check(ligero_zk.verify(com, r, val, proof, Transcript()), "zk baseline verifies")
    bad = val.copy(); bad[0] = (int(bad[0]) + 1) % P
    check(not ligero_zk.verify(com, r, bad, proof, Transcript()), "zk wrong value rejected")
    for name, field, pos in [("u_star", "u_star", (3, 0)), ("u_star pad part", "u_star", (-1, 1)),
                             ("u_prox", "u_prox", (0, 1)), ("data column", "columns", (5, 2)),
                             ("mask-row column entry", "columns", (5, -1)), ("s", "s", (0,))]:
        p2 = copy.deepcopy(proof); a = getattr(p2, field); a[pos] = (int(a[pos]) + 1) % P
        check(not ligero_zk.verify(com, r, val, p2, Transcript()), f"zk tampered {name} rejected")
    p3 = copy.deepcopy(proof); p3.salts[2] = bytes(32)
    check(not ligero_zk.verify(com, r, val, p3, Transcript()), "zk tampered salt rejected")
    p4 = copy.deepcopy(proof); h = bytearray(p4.paths[1][0]); h[5] ^= 4; p4.paths[1][0] = bytes(h)
    check(not ligero_zk.verify(com, r, val, p4, Transcript()), "zk tampered Merkle path rejected")
    r5 = r.copy(); r5[2, 0] = (int(r5[2, 0]) + 1) % P
    check(not ligero_zk.verify(com, r5, val, proof, Transcript()), "zk different point rejected")
    st6 = copy.deepcopy(st); st6.opened = False; st6.Mx[1, 2] = (int(st6.Mx[1, 2]) + 1) % P
    val6, p6 = ligero_zk.open(st6, r, Transcript())
    check(not ligero_zk.verify(com, r, val6, p6, Transcript()), "zk table changed after commitment rejected")
    # hiding sanity (not a proof): same table + point, fresh randomness -> different root and rows
    comb, stb = ligero_zk.commit(v, params)
    valb, proofb = ligero_zk.open(stb, r, Transcript())
    check(comb.root != com.root and not np.array_equal(proofb.u_star, proof.u_star) and np.array_equal(valb, val),
          "zk commitments/openings are randomised, value unchanged")
    for n, params in [(1 << 18, PCSParams()), (1 << 20, PCSParams()), (1 << 20, PCSParams(m1=7))]:
        v = rand_table(n, 51); r = rand_point(n.bit_length() - 1, 52)
        t0 = time.time(); com, st = ligero_zk.commit(v, params); t1 = time.time()
        val, proof = ligero_zk.open(st, r, Transcript()); t2 = time.time()
        ok = ligero_zk.verify(com, r, val, proof, Transcript()); t3 = time.time()
        assert ok
        print("  zk n=2^%d rows=2^%d cols=2^%d N=%d: commit %.2fs  open %.2fs  verify %.2fs  proof %d bytes (%.2f MB)  verified=%s"
              % (com.m, com.m1, com.m2, com.n_cols, t1 - t0, t2 - t1, t3 - t2, proof.size_bytes(), proof.size_bytes() / 2**20, ok))


if __name__ == "__main__":
    t0 = time.time()
    test_completeness()
    test_negative()
    test_activations()
    if "--no-bench" not in sys.argv:
        bench()
        test_zk_variant()
    print("ALL PCS TESTS PASSED in %.1fs" % (time.time() - t0))
