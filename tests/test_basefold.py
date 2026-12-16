"""Tests for zkprobe.pcs.basefold.  Plain script, no pytest.

  python3 tests/test_basefold.py                  # all tests (NumPy; the GPU tests run when CuPy and a CUDA device exist)
  python3 tests/test_basefold.py --hooks MODULE   # validate replacement GPU hooks defined in MODULE (see check_hooks)
  python3 tests/test_basefold.py --sizes [...]    # proof-size tables      (see sizes_main)
  python3 tests/test_basefold.py --bench [...]    # commit/open/verify timings (see bench_main; --gpu, --kernels)
"""
import copy
import hashlib
import importlib
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import field as F                          # noqa: E402
from zkprobe.field import P, to_np                      # noqa: E402
from zkprobe.mle import eq_table, mle_eval              # noqa: E402
from zkprobe.transcript import Transcript               # noqa: E402
from zkprobe.pcs import basefold as bf                  # noqa: E402
from zkprobe.pcs.basefold import Params                 # noqa: E402

U64 = np.uint64
N_CHECKS = [0]


def check(cond, name):
    N_CHECKS[0] += 1
    if not cond:
        raise AssertionError("FAILED: " + name)


def rand_base(shape, seed):
    return np.random.default_rng(seed).integers(0, P, size=shape, dtype=np.uint64)


def rand_ext(n, seed):
    return rand_base((n, 2), seed)


def bump(a, pos, delta=1):
    """a[pos] += delta (mod p), in place."""
    a[pos] = U64((int(a[pos]) + delta) % P)


def claim_of(table, W):
    """sum_x W[x] table[x], computed independently of the module (python integers)."""
    c0 = sum(int(w) * int(t) for w, t in zip(W[:, 0].tolist(), table.tolist())) % P
    c1 = sum(int(w) * int(t) for w, t in zip(W[:, 1].tolist(), table.tolist())) % P
    return np.array([c0, c1], dtype=U64)


def prove(table, W, params, label=b"t", claim=None):
    com, st = bf.commit(table, params)
    claim = claim_of(table, W) if claim is None else claim
    proof = bf.open_linear(st, W, claim, Transcript(label))
    return com, st, claim, proof


def ver(com, claim, proof, W, params, label=b"t"):
    """Verify with w_eval = the MLE of the table W (or W itself if it is callable)."""
    w_eval = W if callable(W) else (lambda r: mle_eval(W, r))
    return bf.verify_linear(com, claim, proof, Transcript(label), w_eval, params, k=getattr(com, "k", -1))


def commit_word(word, table, k, params):
    """A prover state for an ARBITRARY committed word (not necessarily a codeword): cheating provers."""
    steps, _ = bf._schedule(k, params)
    tree = bf.merkle_layers(bf._leaf_cols(word, steps[0]))
    com = bf.Commitment(bf._tree_root(tree), k, params)
    return com, bf.ProverState(com, table, word, tree)


def open_as(st, other_codeword, W, claim, label):
    """Cheating prover: the first oracle is the one committed in `st`; every later oracle is the honest
    fold of `other_codeword` (normally the encoding of st.table), which is the prover's best continuation."""
    orig, calls = bf.fold_codeword_ref, []

    def patched(code, r, s):
        calls.append(1)
        return orig(other_codeword if len(calls) == 1 else code, r, s)

    bf.fold_codeword_ref = patched
    try:
        return bf.open_linear(st, W, claim, Transcript(label))
    finally:
        bf.fold_codeword_ref = orig


# ----------------------------------------------------------------------------
# the reference hooks against independent computations
# ----------------------------------------------------------------------------
def test_reference_hooks():
    from zkprobe.pcs import _gl
    from zkprobe import sumcheck as sc
    # (1) rs_encode: direct evaluation with python integers, then the Ligero module's encoder
    t = rand_base(8, 1)
    for lb in (1, 2, 3):
        N = 8 << lb
        w = pow(7, (P - 1) // N, P)
        direct = [sum(int(t[i]) * pow(w, i * j, P) for i in range(8)) % P for j in range(N)]
        check(bf.rs_encode_ref(t, lb).tolist() == direct, "rs_encode = direct evaluation (lb=%d)" % lb)
    for k, lb in [(1, 1), (1, 3), (5, 2), (9, 3), (12, 1)]:
        t = rand_base(1 << k, 2 + k)
        check(np.array_equal(bf.rs_encode_ref(t, lb), _gl.rs_encode(t, 1 << lb)), "rs_encode = _gl.rs_encode (k=%d)" % k)
    # (2) merkle_layers: by hand
    cols = rand_base((3, 4), 3)
    leaf = [hashlib.sha256(b"\x00" + cols[:, j].astype("<u8").tobytes()).digest() for j in range(4)]
    n01 = hashlib.sha256(b"\x01" + leaf[0] + leaf[1]).digest()
    n23 = hashlib.sha256(b"\x01" + leaf[2] + leaf[3]).digest()
    root = hashlib.sha256(b"\x01" + n01 + n23).digest()
    tree = bf.merkle_layers_ref(cols)
    check(tree.shape == (7, 32) and tree.tobytes() == b"".join(leaf) + n01 + n23 + root, "merkle_layers layout")
    check(bf.merkle_layers_ref(rand_base((5, 1), 4)).shape == (1, 32), "merkle_layers single leaf")
    # (3) fold_codeword: the fold of the encoding is the encoding of the folded message
    for k, lb, s in [(1, 1, 1), (3, 2, 1), (4, 1, 3), (6, 3, 2), (7, 2, 4), (8, 3, 5), (10, 3, 3)]:
        m = rand_base(1 << k, 10 + k)
        r = rand_ext(s, 20 + k)
        msg = m
        for l in range(s):
            msg = bf.fold_table_ref(msg, r[l])
        want = bf._rs_encode_ext_host(msg, lb)
        got = bf.fold_codeword_ref(bf.rs_encode_ref(m, lb), r, s)
        check(np.array_equal(got, want), "fold(enc(m)) = enc(fold(m)), base (k=%d, s=%d)" % (k, s))
        # E codeword input, one variable at a time == all at once, and chunking does not matter
        me = rand_ext(1 << k, 30 + k)
        ce = bf._rs_encode_ext_host(me, lb)
        msg = me
        step = ce
        for l in range(s):
            msg = bf.fold_table_ref(msg, r[l])
            step = bf.fold_codeword_ref(step, r[l:l + 1], 1)
        got = bf.fold_codeword_ref(ce, r, s)
        check(np.array_equal(got, bf._rs_encode_ext_host(msg, lb)) and np.array_equal(got, step),
              "fold(enc(m)) = enc(fold(m)), E (k=%d, s=%d)" % (k, s))
        check(np.array_equal(got, bf._fold_codeword_generic(ce, r, s, chunk=2)), "fold chunking (k=%d)" % k)
    # (4), (5) sumcheck round and table fold against the repo's sumcheck prover and python integers
    for n, base in [(2, True), (2, False), (64, True), (64, False), (1024, True)]:
        f = rand_base(n, 40) if base else rand_ext(n, 41)
        W = rand_ext(n, 42)
        h = bf.sumcheck_round_ref(f, W)
        tot = F.e_sum(F.e_mul_base(W, f), 0) if base else F.e_sum(F.e_mul(W, f), 0)
        msgs, rs, _, _ = sc.prove_product_sumcheck(f, W, tot, Transcript(b"x"))
        check(np.array_equal(h, msgs[0]) and np.array_equal(F.e_add(h[0], h[1]), tot), "sumcheck_round (n=%d)" % n)
        if base:
            check(np.array_equal(tot, claim_of(f, W)), "inner product (n=%d)" % n)
        r = rand_ext(1, 43)[0]
        fe = F.e_from_base(f) if base else f
        want = F.e_add(fe[0::2], F.e_mul(F.e_sub(fe[1::2], fe[0::2]), r[None, :]))
        check(np.array_equal(bf.fold_table_ref(f, r), want), "fold_table (n=%d)" % n)
        if n > 2:
            nxt = bf.sumcheck_round_ref(bf.fold_table_ref(f, r), bf.fold_table_ref(W, r))
            check(np.array_equal(bf._interp3(h, r), F.e_add(nxt[0], nxt[1])), "h(r) = next round sum (n=%d)" % n)
    # Merkle multiproof against plain per-leaf paths
    rng = np.random.default_rng(5)
    for depth in (0, 1, 3, 6):
        M = 1 << depth
        tree = bf.merkle_layers_ref(rand_base((2, M), 50 + depth))
        hashes = [tree[i].tobytes() for i in range(M)]
        for count in (1, 2, 5, M):
            U = np.unique(rng.integers(0, M, size=count))
            nodes = bf._multiproof_nodes(U, depth)
            flat, off = [], 0
            for lvl, nd in enumerate(nodes):
                flat.extend((off + nd).tolist())
                off += M >> lvl
            path = tree[flat].tobytes() if flat else b""
            got = bf._multiproof_root(U, [hashes[i] for i in U], path, depth)
            check(got == tree[-1].tobytes(), "multiproof root (depth=%d, %d leaves)" % (depth, len(U)))
            check(bf._multiproof_root(U, [hashes[i] for i in U], path + bytes(32), depth) is None, "multiproof: extra hash")
            if path:
                check(bf._multiproof_root(U, [hashes[i] for i in U], path[:-32], depth) is None, "multiproof: missing hash")
                bad = bytearray(path); bad[0] ^= 1
                check(bf._multiproof_root(U, [hashes[i] for i in U], bytes(bad), depth) != tree[-1].tobytes(), "multiproof: wrong hash")
    print("  reference hooks OK")


def test_soundness_figures_of_the_review():
    """Review finding A9: the conservative formula and the finite folded-length sum."""
    P = bf.P
    want = {20: 100.379, 24: 99.692, 25: 99.203, 26: 98.547, 27: 97.756, 28: 96.873}
    for k, v in want.items():
        check(abs(bf.soundness_bits(k, Params())["total"] - v) < 1e-3, "soundness_bits k=%d" % k)
    steps, fv = bf._schedule(25, Params())
    check((steps, fv) == ([3] * 5, 10), "k=25 schedule")
    folded = sum(1 << (25 + 3 - 3 * i - j) for i, s_ in enumerate(steps) for j in range(1, s_ + 1))
    check(folded == (1 << 28) - (1 << (3 + fv)), "folded lengths sum to N0 - 2^(b + fv)")
    f = lambda q: 2 ** 100 * ((folded + 50) / P ** 2 + (9 / 16) ** q)
    check(f(139) < 1 < f(138), "finite sum: 100 bits at 139 queries for k=25")
    try:
        Params.for_security(100, k=25)
        check(False, "for_security(100, k=25) should refuse with the conservative formula")
    except ValueError:
        pass


def test_params():
    for regime, lb, want in [("unique", 3, 121), ("unique", 2, 148), ("unique", 1, 241), ("johnson", 3, 67),
                             ("johnson", 2, 100), ("conjectured", 3, 34), ("conjectured", 2, 50)]:
        p = Params.for_security(100, lb, regime)
        check(p.queries == want and p.log_blowup == lb, "for_security(100, %d, %s) = %d queries" % (lb, regime, want))
        check(bf.soundness_bits(20, p, regime)["query"] >= 100, "query phase >= 100 bits")
        check(bf.soundness_bits(20, replace(p, queries=want - 1), regime)["query"] < 100, "one query fewer < 100 bits")
    check(Params() == Params.for_security(100), "Params() is the 100-bit unique-decoding default")
    check(Params.for_security(128).queries == 155 and Params.for_security(80).queries == 97, "other security levels")
    sb = bf.soundness_bits(20, Params())
    check(abs(sb["commit"] - 105) < 1e-6 and 100 < sb["total"] < sb["query"], "soundness_bits k=20")
    check(bf.soundness_bits(26, Params())["total"] < 99, "k=26: field-size term caps the total below 99 bits")
    check(bf.soundness_bits(20, Params(), "johnson")["total"] is None, "no proven total outside the unique regime")
    try:
        Params.for_security(100, 3, "nope")
        check(False, "unknown regime raises")
    except ValueError:
        pass
    check(bf._schedule(24, Params()) == ([3, 3, 3, 3, 3], 9), "schedule k=24")
    check(bf._schedule(3, Params()) == ([3], 0) and bf._schedule(1, Params()) == ([1], 0), "schedule small k")
    check(bf._schedule(11, Params(arity_log=2, final_log=4)) == ([2, 2, 2, 2], 3), "schedule k=11")
    print("  parameters OK")


# ----------------------------------------------------------------------------
# completeness
# ----------------------------------------------------------------------------
def roundtrip(table, W, params, w_eval=None, label=b"c"):
    k = table.shape[0].bit_length() - 1
    com, st, claim, proof = prove(table, W, params, label)
    check(ver(com, claim, proof, w_eval or W, params, label), "completeness k=%d %s" % (k, params))
    raw = bf.to_bytes(proof)
    check(len(raw) == bf.proof_size_bytes(proof), "proof_size_bytes = len(to_bytes)")
    proof2 = bf.from_bytes(raw, k, params)
    check(ver(com, claim, proof2, w_eval or W, params, label), "from_bytes(to_bytes(proof)) verifies")
    steps, _ = bf._schedule(k, params)
    got = {}                      # replay the verifier to recover the query positions
    bf.verify_linear(com, claim, proof, _Spy(Transcript(label), got), w_eval or (lambda r: mle_eval(W, r)), params, k=com.k)
    idx0 = np.array(got["idx0"], dtype=np.uint64) & U64((1 << (k + params.log_blowup - steps[0])) - 1)
    size = bf.proof_size_for_queries(k, params, idx0.astype(np.int64))
    check(size == len(raw) and size <= bf.proof_size_bound(k, params), "size formula = measured size")
    return com, st, claim, proof


class _Spy:
    """Transcript wrapper recording the query indices the verifier draws."""

    def __init__(self, tr, out):
        self.tr, self.out, self.on = tr, out, False

    def absorb(self, label, data):
        if label == b"basefold/queries":
            self.on = True
            self.out["idx0"] = []
        self.tr.absorb(label, data)

    def challenge_ext(self):
        c = self.tr.challenge_ext()
        if self.on:
            self.out["idx0"].append(int(c[0]))
        return c


def test_completeness():
    t0 = time.time()
    if True:
        # every k from 1 to 12 with several parameter sets, then the default at 14 and 16
        grid = [Params(), Params(log_blowup=2, queries=20, arity_log=1, final_log=0),
                Params(log_blowup=1, queries=30, arity_log=2, final_log=3),
                Params(log_blowup=3, queries=15, arity_log=4, final_log=5),
                Params(log_blowup=2, queries=10, arity_log=5, final_log=2)]
        for k in range(1, 13):
            for pi, params in enumerate(grid):
                roundtrip(rand_base(1 << k, 100 * k + pi), rand_ext(1 << k, 100 * k + pi + 50), params)
        for k in (14, 16):
            roundtrip(rand_base(1 << k, k), rand_ext(1 << k, k + 1), Params())
        roundtrip(rand_base(1 << 13, 7), rand_ext(1 << 13, 8), Params.for_security(100, 2, "johnson", arity_log=2, final_log=6))
        # small entries (signed), all-zero table, constant table
        for k, params in [(6, Params()), (11, Params(final_log=4)), (12, Params(arity_log=2, final_log=6))]:
            small = F.from_int(np.random.default_rng(k).integers(-8, 8, size=1 << k, dtype=np.int64))
            roundtrip(small, rand_ext(1 << k, 3), params)
            bits = np.random.default_rng(k).integers(0, 2, size=1 << k, dtype=np.uint64)
            roundtrip(bits, rand_ext(1 << k, 4), params)
            roundtrip(np.zeros(1 << k, dtype=U64), rand_ext(1 << k, 5), params)
            roundtrip(np.full(1 << k, 5, dtype=U64), rand_ext(1 << k, 6), params)
        # structured W: a base-field W, an all-zero W, a sum of tensor products with a structured w_eval
        k, params = 10, Params(final_log=5)
        table = rand_base(1 << k, 60)
        roundtrip(table, F.e_from_base(rand_base(1 << k, 61)), params)
        roundtrip(table, np.zeros((1 << k, 2), dtype=U64), params)
        lo, hi = 4, 6
        A = [rand_ext(1 << lo, 62 + c) for c in range(3)]
        B = [rand_ext(1 << hi, 65 + c) for c in range(3)]
        W = np.zeros((1 << k, 2), dtype=U64)
        for a, b in zip(A, B):       # W[i + 2^lo * t] = sum_c a_c[i] * b_c[t]
            W = F.e_add(W, F.e_mul(b[:, None, :], a[None, :, :]).reshape(1 << k, 2))

        def w_tensor(r):
            acc = np.zeros(2, dtype=U64)
            for a, b in zip(A, B):
                acc = F.e_add(acc, F.e_mul(mle_eval(a, r[:lo]), mle_eval(b, r[lo:])))
            return acc

        roundtrip(table, W, params, w_eval=w_tensor)
        # eq tables: open_point / verify_point against the direct MLE evaluation
        for k, params in [(1, Params()), (5, Params()), (9, Params(arity_log=2, final_log=2)), (12, Params())]:
            table = rand_base(1 << k, 70 + k)
            z = rand_ext(k, 80 + k)
            com, st = bf.commit(table, params)
            value, proof = bf.open_point(st, z, Transcript(b"p"))
            check(np.array_equal(value, mle_eval(table, z)), "open_point value = MLE(table)(z) (k=%d)" % k)
            check(bf.verify_point(com, z, value, proof, Transcript(b"p"), params, k=com.k), "verify_point (k=%d)" % k)
            check(np.array_equal(bf._eq_eval(z, rand_ext(k, 1)), mle_eval(eq_table(z), rand_ext(k, 1))), "eq(z, r)")
            bad = value.copy(); bump(bad, 1)
            check(not bf.verify_point(com, z, bad, proof, Transcript(b"p"), params, k=com.k), "verify_point: wrong value")
            z2 = z.copy(); bump(z2, (k - 1, 0))
            check(not bf.verify_point(com, z2, value, proof, Transcript(b"p"), params, k=com.k), "verify_point: other point")
            check(not bf.verify_point(com, z[:-1], value, proof, Transcript(b"p"), params, k=com.k), "verify_point: short point")
            # the same state opens several times
            W2 = rand_ext(1 << k, 90 + k)
            c2 = claim_of(table, W2)
            check(ver(com, c2, bf.open_linear(st, W2, c2, Transcript(b"q")), W2, params, b"q"), "second opening")
    print("  completeness OK (%.1fs)" % (time.time() - t0))


# ----------------------------------------------------------------------------
# rejections: every one must be the verifier RETURNING False
# ----------------------------------------------------------------------------
def test_rejections():
    t0 = time.time()
    k = 10
    params = Params(log_blowup=2, queries=24, arity_log=2, final_log=3)     # steps 2,2,2,2 -> final 2^2
    steps, fv = bf._schedule(k, params)
    check(len(steps) == 4 and fv == 2, "test schedule")
    table = rand_base(1 << k, 1)
    W = rand_ext(1 << k, 2)
    com, st, claim, proof = prove(table, W, params)
    check(ver(com, claim, proof, W, params), "honest proof accepted")
    # review A8: the verifier's OWN k is required and must match the commitment's
    w_ev = lambda r: mle_eval(W, r)
    check(bf.verify_linear(com, claim, proof, Transcript(b"t"), w_ev, params, k=k), "expected k accepted")
    for kk in (k - 1, k + 1, None, float(k)):
        check(bf.verify_linear(com, claim, proof, Transcript(b"t"), w_ev, params, k=kk) is False, "other k %r" % (kk,))
    try:
        bf.verify_linear(com, claim, proof, Transcript(b"t"), w_ev, params)
        check(False, "verify_linear without k must not run")
    except TypeError:
        pass

    def rejects(name, label=b"t", **over):
        """over: com_, claim_, proof_, W_, params_ replace the honest objects (None is a legal replacement)."""
        ok = ver(over.get("com_", com), over.get("claim_", claim), over.get("proof_", proof),
                 over.get("W_", W), over.get("params_", params), label)
        check(ok is False, "rejected: " + name)

    def mod(fn):
        p = copy.deepcopy(proof)
        fn(p)
        return p

    # statement
    for pos in (0, 1):
        bad = claim.copy(); bump(bad, pos)
        rejects("wrong claim (coordinate %d)" % pos, claim_=bad)
        _, _, _, pbad = prove(table, W, params, claim=bad)
        rejects("wrong claim, prover run with it", claim_=bad, proof_=pbad)
    W2 = W.copy(); bump(W2, (7, 0))
    rejects("proof for a different W (one entry)", W_=W2)
    rejects("proof for a different W (random)", W_=rand_ext(1 << k, 3))
    rejects("different transcript label", label=b"other")
    # sumcheck messages
    for pos in [(0, 0, 0), (0, 1, 1), (0, 2, 0), (4, 2, 1), (k - 1, 0, 0), (k - 1, 2, 1)]:
        rejects("tampered sumcheck message %s" % (pos,), proof_=mod(lambda p: bump(p.sumcheck, pos)))

    def shift_h(p):       # keeps h(0) + h(1): only the later rounds can notice
        bump(p.sumcheck, (0, 0, 0), 1)
        bump(p.sumcheck, (0, 1, 0), -1)
    rejects("tampered sumcheck message keeping h(0)+h(1)", proof_=mod(shift_h))
    # roots
    for i in range(len(proof.roots)):
        def flip(p, i=i):
            r = bytearray(p.roots[i]); r[3] ^= 0x10; p.roots[i] = bytes(r)
        rejects("tampered oracle root %d" % (i + 1), proof_=mod(flip))
    r0 = bytearray(com.root); r0[0] ^= 1
    rejects("tampered commitment root", com_=bf.Commitment(bytes(r0), k, params))
    rejects("swapped oracle roots", proof_=mod(lambda p: p.roots.reverse()))
    # leaves, paths, final message
    for i in range(len(steps)):
        pos = (0, 0) if i == 0 else (0, 0, 0)
        last = (-1, -1) if i == 0 else (-1, -1, 1)
        rejects("tampered leaf, oracle %d (first)" % i, proof_=mod(lambda p: bump(p.leaves[i], pos)))
        rejects("tampered leaf, oracle %d (last)" % i, proof_=mod(lambda p: bump(p.leaves[i], last)))

        def flip_path(p, i=i):
            p.paths[i][0, 5] ^= 4
        if len(proof.paths[i]):
            rejects("tampered Merkle path, oracle %d" % i, proof_=mod(flip_path))
        rejects("swapped leaves, oracle %d" % i, proof_=mod(lambda p: p.leaves[i].__setitem__(slice(None), p.leaves[i][::-1].copy())))
    for pos in [(0, 0), (1, 1), ((1 << fv) - 1, 0)]:
        rejects("tampered final message %s" % (pos,), proof_=mod(lambda p: bump(p.final, pos)))
    # truncated / padded proofs, wrong counts
    rejects("leaf row dropped", proof_=mod(lambda p: p.leaves.__setitem__(0, p.leaves[0][:-1])))
    rejects("leaf row added", proof_=mod(lambda p: p.leaves.__setitem__(1, np.concatenate([p.leaves[1], p.leaves[1][:1]]))))
    rejects("path hash dropped", proof_=mod(lambda p: p.paths.__setitem__(0, p.paths[0][:-1])))
    rejects("path hash added", proof_=mod(lambda p: p.paths.__setitem__(2, np.concatenate([p.paths[2], np.zeros((1, 32), np.uint8)]))))
    rejects("oracle dropped (root)", proof_=mod(lambda p: p.roots.pop()))
    rejects("oracle dropped (leaves, paths)", proof_=mod(lambda p: (p.leaves.pop(), p.paths.pop())))
    rejects("oracle added", proof_=mod(lambda p: (p.roots.append(bytes(32)), p.leaves.append(p.leaves[-1]), p.paths.append(p.paths[-1]))))
    rejects("sumcheck round dropped", proof_=mod(lambda p: setattr(p, "sumcheck", p.sumcheck[:-1])))
    rejects("sumcheck round added", proof_=mod(lambda p: setattr(p, "sumcheck", np.concatenate([p.sumcheck, p.sumcheck[:1]]))))
    rejects("final message too long (higher degree)", proof_=mod(lambda p: setattr(p, "final", np.concatenate([p.final, np.zeros_like(p.final)]))))
    rejects("final message too short", proof_=mod(lambda p: setattr(p, "final", p.final[:2])))
    rejects("short root", proof_=mod(lambda p: p.roots.__setitem__(0, p.roots[0][:31])))
    # wrong number of queries: the proof was made with one query fewer
    p_less = replace(params, queries=params.queries - 1)
    com_l, _, claim_l, proof_l = prove(table, W, p_less)
    check(ver(com_l, claim_l, proof_l, W, p_less), "the 23-query proof is valid for a 23-query verifier")
    rejects("fewer queries (commitment echoes the weaker parameters)", com_=com_l, proof_=proof_l)
    rejects("fewer queries (commitment echo forged)", com_=bf.Commitment(com_l.root, k, params), proof_=proof_l)
    # verifier pins params: any difference between the prover's and the verifier's parameters
    for field, val in [("log_blowup", 3), ("log_blowup", 1), ("queries", 25), ("queries", 1), ("arity_log", 1),
                       ("arity_log", 3), ("final_log", 2), ("final_log", 5)]:
        other = replace(params, **{field: val})
        rejects("params mismatch: verifier has %s=%d" % (field, val), params_=other)
        rejects("params mismatch with forged echo (%s=%d)" % (field, val), com_=bf.Commitment(com.root, k, other), params_=other)
    for bad_params in [replace(params, queries=0), replace(params, log_blowup=0), replace(params, arity_log=0),
                       replace(params, arity_log=9), replace(params, final_log=-1), replace(params, queries=True), None,
                       (2, 24, 2, 3)]:
        rejects("invalid verifier params %r" % (bad_params,), params_=bad_params, com_=bf.Commitment(com.root, k, bad_params))
    for bad_k in (0, 9, 11, 31, -1, 10.0, True):
        rejects("wrong k=%r in the commitment" % (bad_k,), com_=bf.Commitment(com.root, bad_k, params))
    # malformed objects
    rejects("commitment is not a Commitment", com_=(com.root, k, params))
    rejects("claim of wrong shape", claim_=claim.reshape(1, 2))
    rejects("claim of wrong dtype", claim_=claim.astype(np.int64))
    rejects("leaves of wrong dtype", proof_=mod(lambda p: p.leaves.__setitem__(0, p.leaves[0].astype(np.int64))))
    rejects("leaves as a list", proof_=mod(lambda p: p.leaves.__setitem__(0, p.leaves[0].tolist())))
    rejects("paths of wrong dtype", proof_=mod(lambda p: p.paths.__setitem__(0, p.paths[0].astype(np.int8))))
    rejects("proof is None", proof_=0)
    rejects("w_eval raises", W_=lambda r: 1 // 0)
    rejects("w_eval returns a non-canonical element", W_=lambda r: np.array([P, 0], dtype=U64))
    rejects("w_eval returns a wrong shape", W_=lambda r: np.zeros(3, dtype=U64))
    # misbehaving Python objects (zkprobe/canon.py): the verifier only accepts exact builtin types, plain
    # NumPy arrays and the genuine classes of this package, and uses its own Params
    class LiarInt(int):                       # compares equal to anything, hashes and converts as its value
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = int.__hash__

    class ShortList(list):                    # len() says t, iteration yields nothing
        def __iter__(self):
            return iter(())

    class LongLen(list):                      # len() lies
        def __len__(self):
            return len(steps)

    class FakeArray(np.ndarray):              # reports the expected shape whatever it holds
        pass

    class Duck:                               # same attributes as an OpeningProof, foreign class
        def __init__(self, p):
            self.__dict__.update(p.__dict__)

    class Shifty:                             # an attribute that changes between two reads
        def __init__(self, p):
            self._p, self._n = p, 0

        def __getattr__(self, name):
            return getattr(self._p, name)

    rejects("int subclass as k in the commitment", com_=bf.Commitment(com.root, LiarInt(k), params))
    rejects("int subclass in the commitment's parameter echo",
            com_=bf.Commitment(com.root, k, Params(params.log_blowup, LiarInt(1), params.arity_log, params.final_log)))
    weak = replace(params, queries=1)
    com_w, _, claim_w, proof_w = prove(table, W, weak)
    check(ver(com_w, claim_w, proof_w, W, weak), "(sanity) the 1-query proof is valid for a 1-query verifier")
    forged = bf.Commitment(com_w.root, k, Params(params.log_blowup, LiarInt(1), params.arity_log, params.final_log))
    rejects("1-query proof under an echo that claims to equal the verifier's parameters", com_=forged, claim_=claim_w, proof_=proof_w)
    rejects("int subclass in the verifier's params", params_=Params(params.log_blowup, LiarInt(params.queries), params.arity_log, params.final_log))
    rejects("NumPy integer as k", com_=bf.Commitment(com.root, np.int64(k), params))
    rejects("bool as k", com_=bf.Commitment(com.root, True, params))
    rejects("str root", com_=bf.Commitment(com.root.decode("latin1"), k, params))
    rejects("Commitment subclass", com_=type("Commitment", (bf.Commitment,), {})(com.root, k, params))
    for field in ("leaves", "paths", "roots"):
        rejects("short-iterating list subclass for %s" % field, proof_=mod(lambda p: setattr(p, field, ShortList(getattr(p, field)))))
        rejects("list subclass with a lying len() for %s" % field, proof_=mod(lambda p: setattr(p, field, LongLen(getattr(p, field)[:1]))))
        rejects("tuple instead of list for %s" % field, proof_=mod(lambda p: setattr(p, field, tuple(getattr(p, field)))))
    rejects("ndarray subclass for the sumcheck messages", proof_=mod(lambda p: setattr(p, "sumcheck", p.sumcheck.view(FakeArray))))
    rejects("ndarray subclass for a leaf", proof_=mod(lambda p: p.leaves.__setitem__(0, p.leaves[0].view(FakeArray))))
    rejects("int subclass inside the proof", proof_=mod(lambda p: setattr(p, "final", LiarInt(3))))
    rejects("object array in the proof", proof_=mod(lambda p: setattr(p, "final", p.final.astype(object))))
    rejects("duck-typed proof object", proof_=Duck(proof))
    rejects("proof object with dynamic attributes", proof_=Shifty(proof))
    rejects("proof is a dict", proof_=dict(proof.__dict__))
    rejects("claim is an ndarray subclass", claim_=claim.view(FakeArray))
    rejects("claim is a list", claim_=claim.tolist())
    check(ver(com, claim, mod(lambda p: p.roots.__setitem__(0, bytearray(p.roots[0]))), W, params),
          "bytearray root is accepted (canonicalised to bytes)")
    # non-canonical field elements: the all-zero table gives a proof full of zeros; replacing a 0 by p
    # is the same field element in a non-canonical representation and must be refused
    zt = np.zeros(1 << k, dtype=U64)
    com_z, _, claim_z, proof_z = prove(zt, W, params)
    check(ver(com_z, claim_z, proof_z, W, params) and not claim_z.any(), "zero table accepted")

    def noncanon(name, fn):
        p = copy.deepcopy(proof_z)
        fn(p)
        check(ver(com_z, claim_z, p, W, params) is False, "rejected: non-canonical " + name)
    noncanon("sumcheck value", lambda p: p.sumcheck.__setitem__((3, 1, 0), U64(P)))
    noncanon("final message entry", lambda p: p.final.__setitem__((0, 1), U64(P)))
    noncanon("leaf entry (base)", lambda p: p.leaves[0].__setitem__((0, 0), U64(P)))
    noncanon("leaf entry (extension)", lambda p: p.leaves[2].__setitem__((0, 1, 1), U64(P + 5)))
    check(ver(com_z, np.array([P, 0], dtype=U64), proof_z, W, params) is False, "rejected: non-canonical claim")
    # serialisation
    raw = bf.to_bytes(proof)
    for cut in (1, 31, 32, 100, len(raw) - 1):
        try:
            bf.from_bytes(raw[:-cut], k, params)
            check(False, "from_bytes refuses a truncated proof (-%d bytes)" % cut)
        except ValueError:
            N_CHECKS[0] += 1
    try:
        bf.from_bytes(raw + b"\x00", k, params)
        check(False, "from_bytes refuses trailing bytes")
    except ValueError:
        N_CHECKS[0] += 1
    rng = np.random.default_rng(9)
    for _ in range(40):          # any single flipped bit of the serialised proof is rejected
        pos = int(rng.integers(0, len(raw)))
        b = bytearray(raw); b[pos] ^= 1 << int(rng.integers(0, 8))
        try:
            p = bf.from_bytes(bytes(b), k, params)
        except ValueError:
            N_CHECKS[0] += 1
            continue
        rejects("bit flip at byte %d of the serialised proof" % pos, proof_=p)
    # commit refuses bad tables (prover-side errors are exceptions)
    for bad in [np.zeros(3, dtype=U64), np.zeros(1, dtype=U64), np.zeros((4, 2), dtype=U64),
                np.zeros(4, dtype=np.int64), np.full(4, P, dtype=U64)]:
        try:
            bf.commit(bad, params)
            check(False, "commit refuses a bad table")
        except ValueError:
            N_CHECKS[0] += 1
    print("  rejections OK (%.1fs)" % (time.time() - t0))


# ----------------------------------------------------------------------------
# cheating provers
# ----------------------------------------------------------------------------
def test_cheating_provers():
    t0 = time.time()
    k = 9
    params = Params(log_blowup=2, queries=30, arity_log=2, final_log=3)
    steps, fv = bf._schedule(k, params)
    A = rand_base(1 << k, 1)
    B = A.copy(); bump(B, 5)
    W = rand_ext(1 << k, 2)
    com_a, st_a = bf.commit(A, params)
    com_b, st_b = bf.commit(B, params)
    cl_a, cl_b = claim_of(A, W), claim_of(B, W)

    # 1. the table is changed after the commitment: the sumcheck runs on B, the oracle is A's
    st = bf.ProverState(com_a, B, st_a.codeword, st_a.tree)
    proof = bf.open_linear(st, W, cl_b, Transcript(b"t"))
    check(ver(com_a, cl_b, proof, W, params) is False, "table changed after commitment (claim of the new table)")
    proof = bf.open_linear(st, W, cl_a, Transcript(b"t"))
    check(ver(com_a, cl_a, proof, W, params) is False, "table changed after commitment (claim of the old table)")
    # 2. everything is B's except the commitment the verifier holds
    proof = bf.open_linear(st_b, W, cl_b, Transcript(b"t"))
    check(ver(com_b, cl_b, proof, W, params), "(sanity) B's own proof")
    check(ver(com_a, cl_b, proof, W, params) is False, "proof of another table against the commitment")
    st = bf.ProverState(com_a, B, st_b.codeword, st_b.tree)     # prover even uses A's commitment in its transcript
    proof = bf.open_linear(st, W, cl_b, Transcript(b"t"))
    check(ver(com_a, cl_b, proof, W, params) is False, "B's oracle under A's commitment")
    # 3. the committed word is B's except in the first oracle, which is A's (later oracles are honest folds of B's
    #    table): caught at the link between oracle 0 and oracle 1
    st = bf.ProverState(com_a, B, st_a.codeword, st_a.tree)
    proof = open_as(st, st_b.codeword, W, cl_b, b"t")
    check(ver(com_a, cl_b, proof, W, params) is False, "later oracles from another table")

    # 4. the committed word has too high a degree: it encodes 2^(k+1) coefficients on the same domain
    big = rand_base(1 << (k + 1), 3)
    word = bf.rs_encode_ref(big, params.log_blowup - 1)
    check(word.shape[0] == st_a.codeword.shape[0], "(sanity) same domain")
    for tab in (big[: 1 << k], big[0::2], A):
        com_h, st_h = commit_word(word, tab, k, params)
        cl = claim_of(tab, W)
        proof = bf.open_linear(st_h, W, cl, Transcript(b"t"))
        check(ver(com_h, cl, proof, W, params) is False, "committed word of too high degree")
    # ... and a final message carrying the extra degree is refused by its length alone
    proof.final = np.concatenate([proof.final, rand_ext(1 << fv, 4)])
    check(ver(com_h, cl, proof, W, params) is False, "final message of too high degree")

    # 5. a random word (far from every codeword)
    com_r, st_r = commit_word(rand_base(st_a.codeword.shape[0], 5), A, k, params)
    proof = bf.open_linear(st_r, W, cl_a, Transcript(b"t"))
    check(ver(com_r, cl_a, proof, W, params) is False, "random committed word")

    # 6. corrupted leaves: with 1/8 of the leaves changed the word is still within the unique-decoding radius
    #    (3/8 at rate 1/4) of enc(A), so the opening of A's claim (later oracles honest for A) is accepted
    #    exactly when no query opens a corrupted leaf
    M0 = st_a.codeword.shape[0] >> steps[0]
    small = replace(params, queries=6)
    honest = set(st_a.codeword[:M0].tolist())
    hit = miss = 0
    for trial in range(40):
        word = st_a.codeword.copy()
        bad = np.random.default_rng(trial).choice(M0, size=M0 // 8, replace=False)
        word[bad] = F.add(word[bad], U64(1))            # one value of each chosen leaf
        com_c, st_c = commit_word(word, A, k, small)
        proof = open_as(st_c, st_a.codeword, W, cl_a, b"c%d" % trial)
        opened_bad = set(proof.leaves[0][:, 0].tolist()) - honest
        ok = ver(com_c, cl_a, proof, W, small, b"c%d" % trial)
        check(ok == (len(opened_bad) == 0), "corrupted leaves: accepted iff none is queried")
        hit += not ok
        miss += ok
    check(hit > 0 and miss > 0, "(sanity) both outcomes occurred (%d rejected, %d accepted)" % (hit, miss))

    # 7. the attack that makes the query bound tight.  B = A + D where enc(D) vanishes on 2^(k-s) - 1 whole
    #    leaves (a rho-fraction of them, minus one leaf), so enc(A) and enc(B) agree there.  The committed word
    #    equals enc(B) on half of the other leaves and enc(A) on the rest, and all later oracles are the
    #    honest folds of enc(B).  B's claim then passes each query
    #    with probability (1 + rho')/2, rho' = rho - 1/#leaves: the proven per-query bound (1 + rho)/2.
    s0 = steps[0]
    for q, lb in [(1, 2), (2, 2), (3, 1)]:
        pq = replace(params, queries=q, log_blowup=lb)
        N = 1 << (k + lb)
        M0 = N >> s0
        n_agree = (1 << (k - s0)) - 1
        agree = range(M0 - n_agree, M0)
        w = pow(7, (P - 1) // N, P)
        coef = [1]                                       # prod_j (Z - w^(j 2^s)) in Z = Y^(2^s)
        for j in agree:
            c = pow(w, j << s0, P)
            coef = [((coef[i - 1] if i else 0) - c * (coef[i] if i < len(coef) else 0)) % P for i in range(len(coef) + 1)]
        D = np.zeros(1 << k, dtype=U64)
        D[np.arange(len(coef)) << s0] = np.array(coef, dtype=U64)
        Bq = F.add(A, D)
        ca, cb = bf.rs_encode_ref(A, lb), bf.rs_encode_ref(Bq, lb)
        leaf = np.arange(N) % M0                         # leaf j = positions congruent to j mod M0
        check(np.array_equal(ca[leaf >= M0 - n_agree], cb[leaf >= M0 - n_agree]) and not np.array_equal(ca, cb),
              "(sanity) the two codewords agree on the chosen leaves only")
        word = np.where(leaf < (M0 - n_agree) // 2, cb, ca)
        com_m, st_m = commit_word(word, Bq, k, pq)
        cl = claim_of(Bq, W)
        check(not np.array_equal(cl, cl_a), "(sanity) the two tables have different claims")
        trials, acc = 300, 0
        for trial in range(trials):
            proof = open_as(st_m, cb, W, cl, b"m%d" % trial)
            acc += ver(com_m, cl, proof, W, pq, b"m%d" % trial)
        per = (n_agree + (M0 - n_agree) // 2) / M0
        want = per ** q
        sd = (want * (1 - want) / trials) ** 0.5
        bound = ((1 + 2.0 ** -lb) / 2) ** q
        check(abs(acc / trials - want) < 5 * sd and want <= bound, "tight attack: acceptance %.3f vs %.3f expected (q=%d)" % (acc / trials, want, q))
        print("    tightness attack, rate 2^-%d, %d quer%s: accepted %d/%d = %.3f (predicted %.3f, proven bound %.3f)"
              % (lb, q, "y" if q == 1 else "ies", acc, trials, acc / trials, want, bound))
    print("  cheating provers OK (%.1fs)" % (time.time() - t0))


# ----------------------------------------------------------------------------
# GPU: hook validation and identical proofs
# ----------------------------------------------------------------------------
def _cupy():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            return None
        cp.zeros(1, dtype=cp.uint64) + 1
        return cp
    except Exception:
        return None


def check_hooks(impls=None, xp=None, max_log=14, verbose=True):
    """Check hook implementations against the NumPy references on random inputs.

    impls: dict hook name -> callable (any subset of bf.HOOK_NAMES); default: what the module
    currently runs for arrays of module `xp` (the registered GPU_HOOKS, else the built-in path).
    xp: array module the inputs are created in (default: CuPy if a device is available, else NumPy).
    Raises AssertionError on the first mismatch; returns the number of comparisons made.
    A replacement GPU kernel is correct for the protocol iff it passes this (outputs must be
    bit-identical to the reference: canonical field elements and SHA-256 digests).
    """
    if xp is None:
        xp = _cupy() or np
    if impls is None:
        impls = {name: getattr(bf, name) for name in bf.HOOK_NAMES}
    unknown = set(impls) - set(bf.HOOK_NAMES)
    if unknown:
        raise ValueError("unknown hook(s): %s" % sorted(unknown))
    dev = lambda a: xp.asarray(a)                                           # noqa: E731
    host = lambda a: np.ascontiguousarray(to_np(a))                         # noqa: E731
    n0 = N_CHECKS[0]

    def same(name, got, want, what):
        got = host(got)
        check(got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got, want),
              "hook %s differs from the reference: %s" % (name, what))

    edge = np.array([0, 1, P - 1, P - 2, (1 << 32) - 1, 1 << 32, (1 << 63) % P, 5], dtype=U64)   # carries and borders

    def base(n, seed):
        a = rand_base(n, seed)
        a[: min(n, len(edge))] = edge[: min(n, len(edge))]
        return a

    def ext(n, seed):
        a = rand_ext(n, seed)
        m = min(n, len(edge))
        a[:m, 0] = edge[:m]
        a[:m, 1] = edge[:m][::-1]
        return a

    if "rs_encode" in impls:
        for k in sorted({1, 2, 3, 5, 8, 11, max_log - 3}):
            for lb in (1, 2, 3):
                t = base(1 << k, 1000 + k)
                same("rs_encode", impls["rs_encode"](dev(t), lb), bf.rs_encode_ref(t, lb), "k=%d log_blowup=%d" % (k, lb))
    if "merkle_layers" in impls:
        for L, M in [(1, 1), (1, 2), (2, 2), (3, 4), (7, 8), (8, 16), (16, 64), (64, 8), (8, 1 << 10), (16, 1 << 9),
                     (32, 256), (2, 1 << (max_log - 2))]:
            cols = base(L * M, 2000 + L + M).reshape(L, M)
            same("merkle_layers", impls["merkle_layers"](dev(cols)), bf.merkle_layers_ref(cols), "L=%d M=%d" % (L, M))
    if "fold_codeword" in impls:
        for logn in sorted({1, 2, 4, 7, 10, max_log}):
            for s in range(1, min(logn, bf.MAX_ARITY_LOG) + 1):
                r = ext(s, 3000 + s)
                c = base(1 << logn, 3100 + logn)
                same("fold_codeword", impls["fold_codeword"](dev(c), r, s), bf.fold_codeword_ref(c, r, s), "base N=2^%d s=%d" % (logn, s))
                c = ext(1 << logn, 3200 + logn)
                same("fold_codeword", impls["fold_codeword"](dev(c), r, s), bf.fold_codeword_ref(c, r, s), "E N=2^%d s=%d" % (logn, s))
    for logn in sorted({1, 2, 3, 6, 9, 12, max_log}):
        n = 1 << logn
        W = ext(n, 4000 + logn)
        r = ext(1, 4100 + logn)[0]
        for f in (base(n, 4200 + logn), ext(n, 4300 + logn)):
            kind = "base" if f.ndim == 1 else "E"
            if "sumcheck_round" in impls:
                same("sumcheck_round", impls["sumcheck_round"](dev(f), dev(W)), bf.sumcheck_round_ref(f, W), "%s n=2^%d" % (kind, logn))
            if "fold_table" in impls:
                same("fold_table", impls["fold_table"](dev(f), r), bf.fold_table_ref(f, r), "%s n=2^%d" % (kind, logn))
    done = N_CHECKS[0] - n0
    if verbose:
        print("  hooks %s: %d comparisons with the NumPy reference OK (inputs on %s)" % (sorted(impls), done, xp.__name__))
    return done


def hooks_main(module_name):
    """python3 tests/test_basefold.py --hooks MODULE: MODULE defines HOOKS = {name: callable} or functions
    named like the hooks.  They are checked alone, then installed (MODULE.install() if it exists, else
    bf.GPU_HOOKS) for an end-to-end comparison of GPU proofs with NumPy proofs."""
    mod = importlib.import_module(module_name)
    impls = getattr(mod, "HOOKS", None) or {n: getattr(mod, n) for n in bf.HOOK_NAMES if hasattr(mod, n)}
    if not impls:
        raise SystemExit("no hooks found in %s (expected HOOKS = {...} or functions named %s)" % (module_name, ", ".join(bf.HOOK_NAMES)))
    cp = _cupy()
    if cp is None:
        raise SystemExit("CuPy / CUDA device not available")
    check_hooks(impls, cp, max_log=18)
    if hasattr(mod, "install"):          # the module's own installer (may also tune the prover loop)
        mod.install()
    else:
        bf.GPU_HOOKS.update(impls)
    test_gpu()
    print("HOOKS OK: %s" % sorted(impls))


def test_gpu():
    cp = _cupy()
    if cp is None:
        print("  GPU tests SKIPPED (no CuPy / CUDA device)")
        return
    t0 = time.time()
    cp.get_default_memory_pool().set_limit(size=int(os.environ.get("BASEFOLD_GPU_LIMIT_GB", "20")) << 30)
    check_hooks(xp=cp)
    cases = [(1, Params()), (2, Params()), (5, Params(log_blowup=1, queries=9, arity_log=1, final_log=0)),
             (9, Params(log_blowup=2, queries=20, arity_log=2, final_log=3)), (12, Params()),
             (13, Params(log_blowup=3, queries=40, arity_log=4, final_log=6)),
             (14, Params(log_blowup=2, queries=17, arity_log=5, final_log=2)), (16, Params()), (18, Params())]
    for k, params in cases:
        table, W = rand_base(1 << k, k), rand_ext(1 << k, k + 1)
        com, st, claim, proof = prove(table, W, params)
        com_g, st_g = bf.commit(cp.asarray(table), params, xp=cp)
        check(com_g == com and st_g.xp is cp, "GPU commitment = NumPy commitment (k=%d)" % k)
        proof_g = bf.open_linear(st_g, cp.asarray(W), claim, Transcript(b"t"))
        check(bf.to_bytes(proof_g) == bf.to_bytes(proof), "GPU proof bytes = NumPy proof bytes (k=%d)" % k)
        check(ver(com_g, claim, proof_g, W, params), "GPU proof verifies (k=%d)" % k)
        z = rand_ext(k, k + 2)
        v_g, p_g = bf.open_point(st_g, z, Transcript(b"p"))
        v_n, p_n = bf.open_point(st, z, Transcript(b"p"))
        check(np.array_equal(v_g, v_n) and bf.to_bytes(p_g) == bf.to_bytes(p_n), "GPU open_point = NumPy open_point (k=%d)" % k)
        check(bf.verify_point(com, z, v_g, p_g, Transcript(b"p"), params, k=com.k), "GPU open_point verifies (k=%d)" % k)
        # mixed inputs: NumPy W with a GPU state, NumPy table with xp=cupy
        com_m, st_m = bf.commit(table, params, xp=cp)
        check(com_m == com and bf.to_bytes(bf.open_linear(st_m, W, claim, Transcript(b"t"))) == bf.to_bytes(proof),
              "NumPy inputs with xp=cupy (k=%d)" % k)
    print("  GPU OK: proofs identical to NumPy for k in %s (%.1fs)" % ([c[0] for c in cases], time.time() - t0))


# ----------------------------------------------------------------------------
# proof-size tables and timings (bench/basefold.md is produced from these)
# ----------------------------------------------------------------------------
def ligero_size(k, queries=241, blowup=4):
    """Size of one Ligero opening of zkprobe/pcs/ligero.py for a 2^k table (its size_bytes formula:
    u and u_prox (E^{2^m2} each), `queries` columns of 2^m1 base elements, `queries` Merkle paths)."""
    m1 = k // 2
    m2 = k - m1
    depth = m2 + (blowup.bit_length() - 1)
    return 2 * (1 << m2) * 16 + queries * (1 << m1) * 8 + queries * depth * 32


def measure_size(k, params, seed=0):
    table, W = rand_base(1 << k, seed), rand_ext(1 << k, seed + 1)
    com, st, claim, proof = prove(table, W, params, b"size")
    assert ver(com, claim, proof, W, params, b"size")
    return bf.proof_size_bytes(proof)


def sizes_main(argv):
    """python3 tests/test_basefold.py --sizes [--measure 12,16,20] [--formula 20,22,24,26] [--out bench/basefold_sizes.json]

    Measured sizes come from real proofs (NumPy).  Formula sizes are bf.expected_proof_size: the exact
    size function proof_size_for_queries averaged over random query sets (the size depends on the query
    positions only through shared leaves and path nodes)."""
    def arg(name, default):
        return argv[argv.index(name) + 1] if name in argv else default
    measure = [int(x) for x in arg("--measure", "12,16").split(",") if x]
    formula = [int(x) for x in arg("--formula", "12,16,20,22,24,26").split(",") if x]
    trials = int(arg("--trials", "200"))
    out = arg("--out", "")
    rows = []
    for regime in bf.REGIMES:
        for lb in (2, 3):
            for a in (1, 2, 3, 4):
                for fl in ((10,) if "--final-grid" not in argv else (4, 6, 8, 9, 10, 11, 12)):
                    params = Params.for_security(100, lb, regime, arity_log=a, final_log=fl)
                    row = {"regime": regime, "log_blowup": lb, "arity_log": a, "final_log": fl, "queries": params.queries,
                           "formula": {}, "measured": {}}
                    for k in formula:
                        e = bf.expected_proof_size(k, params, trials=trials, seed=k)
                        row["formula"][k] = e
                    if regime == "unique" or "--measure-all" in argv:
                        for k in measure:
                            t0 = time.time()
                            row["measured"][k] = measure_size(k, params)
                            row.setdefault("measure_seconds", {})[k] = round(time.time() - t0, 2)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    if out:
        with open(out, "w") as fh:
            json.dump({"rows": rows, "ligero": {k: ligero_size(k) for k in sorted(set(formula + measure))}}, fh, indent=1)


def bench_main(argv):
    """python3 tests/test_basefold.py --bench [--gpu [--kernels]] [--profile] [--k 12,16,20] [--log-blowup 3]
                                          [--arity 3] [--reps 1] [--gpu-limit-gb 20] [--out file.json]

    One opening of the multilinear at a random point (W = eq(z, .)) per configuration, at the 100-bit
    "unique" parameters.  Times: commit, open (including the inner product), verify (always host NumPy).
    --gpu: table and W are CuPy arrays, the CuPy memory pool is capped at --gpu-limit-gb, one untimed
    warm-up pass per configuration, best of --reps.  gpu_pool_gb is the pool size after the run (a
    proxy for the peak).  --kernels installs zkprobe.cuda.fri_kernels (dedicated CUDA kernels for the
    five hooks); without it the generic CuPy path runs.  --profile adds the time spent in each hook
    (synchronised)."""
    def arg(name, default):
        return argv[argv.index(name) + 1] if name in argv else default
    ks = [int(x) for x in arg("--k", "12,16").split(",")]
    lbs = [int(x) for x in arg("--log-blowup", "3").split(",")]
    arities = [int(x) for x in arg("--arity", "3").split(",")]
    reps = int(arg("--reps", "1"))
    out = arg("--out", "")
    xp = np
    if "--gpu" in argv:
        xp = _cupy()
        if xp is None:
            raise SystemExit("CuPy / CUDA device not available")
        limit = int(arg("--gpu-limit-gb", "20")) << 30
        xp.get_default_memory_pool().set_limit(size=limit)
        if "--kernels" in argv:                    # the dedicated CUDA kernels instead of the generic CuPy path
            from zkprobe.cuda import fri_kernels
            fri_kernels.install()
    device = "numpy" if xp is np else ("gpu+fri_kernels" if "--kernels" in argv else "gpu")

    def sync():
        if xp is not np:
            xp.cuda.get_current_stream().synchronize()

    spent = {}
    if "--profile" in argv and xp is not np:       # time every hook call (synchronised), per hook
        current = {n: bf.GPU_HOOKS.get(n) for n in bf.HOOK_NAMES}
        defaults = {"rs_encode": bf._rs_encode_cupy, "merkle_layers": bf._merkle_layers_cupy,
                    "fold_codeword": bf._fold_codeword_generic, "sumcheck_round": bf._sumcheck_round_cupy,
                    "fold_table": bf._fold_table_cupy}

        def timed(name, fn):
            def run(*args):
                sync()
                t = time.time()
                out = fn(*args)
                sync()
                spent[name] = spent.get(name, 0.0) + time.time() - t
                return out
            return run
        for n in bf.HOOK_NAMES:
            bf.GPU_HOOKS[n] = timed(n, current[n] or defaults[n])

    rows = []
    for k in ks:
        for lb in lbs:
            for a in arities:
                params = Params.for_security(100, lb, "unique", arity_log=a)
                rng = np.random.default_rng(k)
                table = rng.integers(0, P, size=1 << k, dtype=np.uint64)
                z = rand_ext(k, k + 1)
                best = None
                try:
                    for rep in range(reps + (1 if xp is not np else 0)):      # first GPU pass warms kernels up
                        tab = xp.asarray(table)
                        W = eq_table(xp.asarray(z))
                        sync()
                        spent.clear()
                        t0 = time.time()
                        com, st = bf.commit(tab, params, xp=xp)
                        sync()
                        t1 = time.time()
                        value = bf.inner_product(st.table, W)
                        proof = bf.open_linear(st, W, value, Transcript(b"bench"))
                        sync()
                        t2 = time.time()
                        ok = bf.verify_linear(com, value, proof, Transcript(b"bench"), lambda r: bf._eq_eval(z, r), params, k=com.k)
                        t3 = time.time()
                        assert ok
                        got = {}          # replay to recover the query positions and cross-check the size formula
                        assert bf.verify_linear(com, value, proof, _Spy(Transcript(b"bench"), got), lambda r: bf._eq_eval(z, r), params, k=com.k)
                        steps, _ = bf._schedule(k, params)
                        idx0 = np.array(got["idx0"], dtype=np.uint64) & U64((1 << (k + lb - steps[0])) - 1)
                        assert bf.proof_size_for_queries(k, params, idx0.astype(np.int64)) == bf.proof_size_bytes(proof) == len(bf.to_bytes(proof))
                        row = {"k": k, "log_blowup": lb, "arity_log": a, "final_log": params.final_log, "queries": params.queries,
                               "device": device, "commit_s": round(t1 - t0, 4),
                               "open_s": round(t2 - t1, 4), "verify_s": round(t3 - t2, 4),
                               "proof_bytes": bf.proof_size_bytes(proof), "size_formula_exact": True,
                               "soundness_bits": round(bf.soundness_bits(k, params)["total"], 2)}
                        if xp is not np:
                            row["gpu_pool_gb"] = round(xp.get_default_memory_pool().total_bytes() / 2**30, 2)
                        if spent:
                            row["hook_s"] = {n: round(v, 4) for n, v in spent.items()}
                        del st, proof, tab, W
                        if xp is not np:
                            xp.get_default_memory_pool().free_all_blocks()
                        if xp is not np and rep == 0:
                            continue
                        if best is None or row["commit_s"] + row["open_s"] < best["commit_s"] + best["open_s"]:
                            best = row
                except Exception as exc:           # typically the CuPy memory-pool limit
                    if xp is np or "OutOfMemory" not in type(exc).__name__:
                        raise
                    st = proof = tab = W = None
                    xp.get_default_memory_pool().free_all_blocks()
                    best = {"k": k, "log_blowup": lb, "arity_log": a, "final_log": params.final_log, "queries": params.queries,
                            "device": device, "error": "exceeds the GPU memory cap (%s)" % str(exc)[:120]}
                rows.append(best)
                print(json.dumps(best), flush=True)
    if out:
        with open(out, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    if "--hooks" in sys.argv:
        hooks_main(sys.argv[sys.argv.index("--hooks") + 1])
    elif "--sizes" in sys.argv:
        sizes_main(sys.argv)
    elif "--bench" in sys.argv:
        bench_main(sys.argv)
    else:
        t0 = time.time()
        test_reference_hooks()
        test_soundness_figures_of_the_review()
        test_params()
        test_completeness()
        test_rejections()
        test_cheating_provers()
        check_hooks(xp=np, verbose=False)        # the dispatchers themselves, on NumPy inputs
        test_gpu()
        print("ALL BASEFOLD TESTS PASSED (%d checks) in %.1fs" % (N_CHECKS[0], time.time() - t0))
