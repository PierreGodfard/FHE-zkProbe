"""Regression tests for the re-review of 15 December 2026 (evening): verifier weaknesses
S1-S8 (summarised in docs/LIMITATIONS.md, section 3).

Run:  PYTHONPATH=. python3 tests/test_hardening.py            (about a minute, numpy only)

Three parts.
 (a) ReviewerScripts: one test per negative-test script of the review (a01 ... a07).
     Each builds the SAME misbehaving proof (the helpers below are ported from the
     review's rc_common.py, adapted only where a transcript or a signature changed) and
     asserts that the verifier now rejects.  Before the fixes every one of these was
     ACCEPTED (the review's scripts, run against the earlier code, are the evidence).
     Each test also runs the same forgery with HONEST types (plain ints, plain lists), to
     show that the rejection does not rest on the type check alone.
 (b) DoubleRead: an object whose attribute answers differently on successive reads.
 (c) RoundTrip: for every proof type of the old modules, the honest proof survives
     zkprobe.canon.canon unchanged, the verifier accepts the canonical copy, and the
     verifier REJECTS (never accepts, never crashes) every copy of the proof in which one
     value was replaced by a subclass of its builtin type that behaves identically.  A
     verifier that did not canonicalise that part of its input would accept such a copy,
     so this is the test that "canon is applied at the entry of every verifier".
"""
import copy
import dataclasses
import os
import sys
import time
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, pcs, pooling, meanpool                       # noqa: E402
from zkprobe import rangeproof as RP                                    # noqa: E402
from zkprobe import delegate as D                                       # noqa: E402
from zkprobe import zkproof as zp                                       # noqa: E402
from zkprobe import toy_inference as ti                                 # noqa: E402
from zkprobe.canon import canon, CanonError                             # noqa: E402
from zkprobe.claims import EvalClaim                                    # noqa: E402
from zkprobe.committed import CommittedTensor, CommittedOpening         # noqa: E402
from zkprobe.errors import VerificationError                            # noqa: E402
from zkprobe.field import (P, to_np, from_int, to_centered, e_inv, e_mul, e_sub, e_add,   # noqa: E402
                           e_from_base, e_sum, e_mul_base, e_powers)
from zkprobe.inference_stub import TransparentActivations, _tensor_hash  # noqa: E402
from zkprobe.mle import eq_table, mle_eval, pad_pow2                    # noqa: E402
from zkprobe.pcs import ligero as L, ligero_zk as zk, _gl as g          # noqa: E402
from zkprobe.pcs.activations import CommittedActivations                # noqa: E402
from zkprobe.pcs.ligero import PCSParams                                # noqa: E402
from zkprobe.probe import (ProbeContext, prove_probe, verify_probe, _verify_probe_nocontext,   # noqa: E402
                           prove_run, verify_run, batch_columns, DOMAIN as PROBE_DOMAIN, hash_b)
from zkprobe.sumcheck import prove_product_sumcheck                     # noqa: E402
from zkprobe.transcript import Transcript                               # noqa: E402

U64 = np.uint64


# =====================================================================================
# misbehaving objects (ported from the review's rc_common.py)
# =====================================================================================
class Q(int):
    """An int subclass of VALUE 0 that converts and compares like ``shown``:
    int(Q) == shown, Q == anything is True, Q >= shown is True, but min(Q, N), range(Q)
    and Q >= N use the real value 0: a verifier that uses it opens zero columns."""

    def __new__(cls, shown=241):
        o = int.__new__(cls, 0)
        o.shown = shown
        return o

    def __int__(self):
        return self.shown

    def __eq__(self, other):
        return True

    def __ge__(self, other):
        return type(other) is int and other == self.shown

    __hash__ = int.__hash__


class FakePaths(list):
    """A list whose len() is whatever the verifier wants and whose iteration yields
    nothing: ``len(proof.paths) == n_open`` passes and ``zip(idx, cols, proof.paths)``
    runs zero Merkle checks."""

    def __init__(self, n):
        super().__init__()
        self._n = n

    def __len__(self):
        return self._n


class H(bytes):
    """A bytes subclass that says it equals everything."""

    def __ne__(self, other):
        return False

    def __eq__(self, other):
        return True

    __hash__ = bytes.__hash__


def zero_query_commitment(com, shown=None):
    """Same root / layout, queries replaced by Q (value 0, looks like ``shown``)."""
    return L.Commitment(com.root, com.m, com.m1, com.m2, com.blowup,
                        Q(int(com.queries) if shown is None else shown))


def forge_zero_query_opening(com, point, value, transcript):
    """Opening 'proof' of ANY value against a commitment whose queries field is a Q:
    a verifier that uses the object checks only <u, eq_lo> == value."""
    R, K, N = 1 << com.m1, 1 << com.m2, com.blowup << com.m2
    point = np.asarray(point, dtype=U64).reshape(-1, 2)
    value = np.asarray(value, dtype=U64)
    L._absorb_statement(transcript, com, point)
    eq_lo = g.eq_table(point[:com.m2])
    L._draw_rho(transcript, R)
    u = np.zeros((K, 2), dtype=U64)
    u[0] = e_mul(value, e_inv(eq_lo[0]))
    u_prox = np.zeros((K, 2), dtype=U64)
    L._absorb_rows(transcript, u, u_prox, value)
    L._draw_indices(transcript, com.queries, N)
    return L.OpeningProof(u, u_prox, np.zeros((0, R), dtype=U64), [])


def _shifted_table(state, shift):
    X = np.ascontiguousarray(state.M).reshape(-1)
    return ((X.astype(object) + shift) % P).astype(U64) if shift else X


def in_range(state, bits, shift=0):
    X = _shifted_table(state, shift)
    half = 1 << (bits - 1)
    with np.errstate(over="ignore"):
        shifted = X + U64(half)
        shifted = np.where(X >= U64(P - half), shifted - U64(P), shifted)
    return bool((shifted < U64(1 << bits)).all())


def forge_range(state, transcript, bits=8, params=None, shift=0):
    """A range 'proof' for ANY committed table.  Honest h = 1/(alpha - X) and honest
    zero-check; S := sum h; the multiplicity side is faked: com_mult carries
    queries = Q(...) so its opening is unsound for a verifier that uses the object, and
    the 'multiplicity' sumcheck runs on an E-valued table with the right sum.
    (``shift``: the public shift the range proof absorbs since the fix of S7.)"""
    com_X = state.commitment
    X = _shifted_table(state, shift)
    m = com_X.m
    nv = 1 << bits
    RP._absorb_head(transcript, com_X, bits, shift)
    com_m_real, _ = L.commit(np.zeros(nv, dtype=U64), params)
    com_m = zero_query_commitment(com_m_real)
    transcript.absorb("range/com_mult", com_m.to_bytes())
    alpha = transcript.challenge_ext()
    vals, back = np.unique(X, return_inverse=True)
    inv_vals = e_inv(e_sub(alpha[None, :], e_from_base(vals)))
    h = np.ascontiguousarray(inv_vals[back.reshape(-1)])
    tvals = e_inv(e_sub(alpha[None, :], e_from_base(RP.allowed_values(bits))))
    S = e_sum(h, 0)
    com_h0, st_h0 = L.commit(np.ascontiguousarray(h[:, 0]), params)
    com_h1, st_h1 = L.commit(np.ascontiguousarray(h[:, 1]), params)
    transcript.absorb("range/com_h0", com_h0.to_bytes())
    transcript.absorb("range/com_h1", com_h1.to_bytes())
    transcript.absorb("range/S", S)
    rho = transcript.challenge_ext_vec(m)
    lam = transcript.challenge_ext()
    A = e_sub(alpha[None, :], e_from_base(X))
    msgs, z, _hz, _az = RP._prove_cubic(h, eq_table(rho), A, lam, S, transcript, "range/zerocheck")
    Xz, open_X = L.open(state, z, transcript)
    h0z, open_h0 = L.open(st_h0, z, transcript)
    h1z, open_h1 = L.open(st_h1, z, transcript)
    transcript.absorb("range/evals", np.stack([Xz, h0z, h1z]))
    fake = np.zeros((nv, 2), dtype=U64)                 # one E entry carrying the whole sum
    fake[0] = e_mul(S, e_inv(tvals[0]))
    mmsgs, zp_, my, _ = prove_product_sumcheck(fake, tvals, S, transcript, label="range/mult")
    transcript.absorb("range/mult_y", my)
    open_m = forge_zero_query_opening(com_m, zp_, my, transcript)
    return RP.RangeProof(bits, com_m, com_h0, com_h1, S, msgs, np.asarray(Xz), np.asarray(h0z),
                         np.asarray(h1z), open_X, open_h0, open_h1, mmsgs, np.asarray(my), open_m)


def cheating_range_prover(state, transcript, bits=8, params=None, shift=0, **kw):
    """Drop-in for rangeproof.prove_range: honest when the (shifted) table is in range,
    forged (helper-commitment int subclass) when it is not."""
    if in_range(state, bits, shift):
        return RP.prove_range(state, transcript, bits=bits, params=params, shift=shift)
    return forge_range(state, transcript, bits=bits, params=params, shift=shift)


def forge_opening_other_table(com, fake_table, point, transcript):
    """An HONEST Ligero opening of ``fake_table`` (another table of the same size),
    presented against ``com``: the only thing wrong is the Merkle paths, and FakePaths
    makes a zip-based verifier skip them.  Returns (value, OpeningProof)."""
    R, K, N = 1 << com.m1, 1 << com.m2, com.blowup << com.m2
    point = np.asarray(point, dtype=U64).reshape(-1, 2)
    M = np.ascontiguousarray(np.asarray(fake_table, dtype=U64).reshape(R, K))
    L._absorb_statement(transcript, com, point)
    eq_lo = g.eq_table(point[:com.m2])
    eq_hi = g.eq_table(point[com.m2:])
    rho = L._draw_rho(transcript, R)
    u = g.ext_combine_rows(eq_hi, M)
    u_prox = g.ext_combine_rows(rho, M)
    value = g.edot(u, eq_lo)
    L._absorb_rows(transcript, u, u_prox, value)
    idx = L._draw_indices(transcript, com.queries, N)
    enc_t = np.ascontiguousarray(g.rs_encode(M, com.blowup).T)
    cols = np.ascontiguousarray(enc_t[idx]).astype(U64)
    return value, L.OpeningProof(u, u_prox, cols, FakePaths(len(idx)))


def solve2(eq0, eq1, target):
    """Base-field (d0, d1) with eq0 * d0 + eq1 * d1 == target (all in E)."""
    a0, a1 = int(eq0[0]), int(eq0[1])
    b0, b1 = int(eq1[0]), int(eq1[1])
    t0, t1 = int(target[0]), int(target[1])
    det = (a0 * b1 - a1 * b0) % P
    di = pow(det, P - 2, P)
    return ((t0 * b1 - t1 * b0) * di) % P, ((a0 * t1 - a1 * t0) * di) % P


def garbage_paths(n, depth):
    """An ordinary list of n ordinary paths (wrong hashes): the honest-typed control."""
    return [[bytes(32)] * depth for _ in range(n)]


class Base(unittest.TestCase):
    def rejects(self, fn, needle=None, msg=None):
        """fn must raise VerificationError (optionally mentioning ``needle``)."""
        with self.assertRaises(VerificationError, msg=msg) as cm:
            fn()
        if needle is not None:
            self.assertIn(needle, str(cm.exception), msg)
        return str(cm.exception)


# =====================================================================================
# (a) the review's scripts
# =====================================================================================
class ReviewerScripts(Base):

    # ---------------------------------------------------------------- a01 (S1)
    def test_a01_range_helper_commitment_int_subclass(self):
        rng = np.random.default_rng(20261215)
        # (a) the range proof alone, strict mode: a table with 300 and 2^62
        X = rng.integers(-128, 128, size=(4, 8)).astype(np.int64)
        X[1, 3] = 300
        X[2, 5] = 1 << 62
        ten = CommittedTensor.commit(X)                       # default: 241 queries, blow-up 4
        with self.assertRaises(ValueError):                   # the honest prover refuses
            RP.prove_range(ten.state, Transcript(b"x"), bits=8)

        def forged():
            tp = Transcript(b"a01")
            ten.bind(tp)
            return forge_range(ten.state, tp, bits=8)

        def alice(proof, **kw):
            ver = CommittedTensor.for_verifier(ten.commitment, 4, 8)
            tv = Transcript(b"a01")
            ver.bind(tv)
            if kw:
                return RP.verify_range(ten.commitment, proof, tv, bits=8, **kw)
            return ver.verify_range(proof, bits=8)
        proof = forged()
        self.assertEqual(int(proof.com_mult.queries), 241)             # what int() shows
        self.assertEqual(int.__repr__(proof.com_mult.queries), "0")    # the real value
        self.rejects(lambda: alice(proof), "not allowed in a proof")
        self.rejects(lambda: alice(proof, strict=True))
        self.rejects(lambda: alice(proof, strict=False))               # legacy mode too
        # the same forgery with HONEST types in the helper commitment
        lie0 = dataclasses.replace(proof, com_mult=dataclasses.replace(proof.com_mult, queries=0))
        self.rejects(lambda: alice(lie0), "multiplicity commitment")   # declared != verifier's
        self.rejects(lambda: alice(lie0, strict=False), "multiplicity commitment")
        lie241 = dataclasses.replace(proof, com_mult=dataclasses.replace(proof.com_mult, queries=241))
        self.rejects(lambda: alice(lie241), "mult(z')")                # zero columns opened
        self.rejects(lambda: alice(dataclasses.replace(proof, com_mult=proof.com_mult.root)), "mult(z')")
        for name in ("com_h0", "com_h1"):                              # the other two helpers
            c = getattr(proof, name)
            for bad in (dataclasses.replace(c, queries=Q(241)), dataclasses.replace(c, queries=1),
                        dataclasses.replace(c, blowup=2), dataclasses.replace(c, m1=c.m1 + 1, m2=c.m2 - 1),
                        dataclasses.replace(c, root=H(c.root))):
                self.rejects(lambda: alice(dataclasses.replace(lie241, **{name: bad})))
        # an honest range proof of an in-range table still verifies in both modes
        Xok = np.clip(X, -128, 127)
        t2 = CommittedTensor.commit(Xok)
        tp = Transcript(b"a01")
        t2.bind(tp)
        good = RP.prove_range(t2.state, tp, bits=8)
        for kw in ({}, {"strict": False}):
            v2 = CommittedTensor.for_verifier(t2.commitment.root, 4, 8)   # only the root is needed
            tv = Transcript(b"a01")
            v2.bind(tv)
            self.assertTrue(RP.verify_range(v2.commitment, good, tv, bits=8, **kw))

        # (b) meanpool: ciphertext of an xbar unrelated to the committed X
        T, d, n = 3, 8, 16
        prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(d, w_bound=127, x_bound=128, n=n))
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d).astype(np.int64)
        A = lwe.expand_matrix(b"a01-seed", d, n)
        pc = lwe.encrypt_probe(w, S, b"a01-seed", prm, rng, A=A)
        ctx = meanpool.mean_context(pc, prm, b"a01-meanpool-nonce-0001", T)
        Xm = rng.integers(-128, 128, size=(T, d)).astype(np.int64)
        honest_xbar, _ = meanpool.mean_round(Xm)
        fake_xbar = (127 * np.sign(w)).astype(np.int64)        # maximises the score
        fake_xbar[fake_xbar == 0] = 1
        fake_rem = Xm.sum(axis=0) - T * fake_xbar              # relation holds; rem far out of range
        st = meanpool.commit_meanpool(Xm, xbar=fake_xbar, rem=fake_rem)
        ct = lwe.eval_probe(A, pc.b, fake_xbar)
        orig = meanpool.prove_range
        meanpool.prove_range = cheating_range_prover            # prover side only
        try:
            mp = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"a01-mp"), context=ctx, cheat=True)
        finally:
            meanpool.prove_range = orig
        self.assertNotEqual(lwe.decrypt_score(S, ct, prm), int(w @ honest_xbar))
        self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, mp, T, d, Transcript(b"a01-mp"), ctx),
                     "not allowed in a proof")
        for q in (0, 241):                                      # honest-typed variants
            bad = mp
            for name in ("range_rem", "range_rem_hi"):
                rp = getattr(bad, name)
                if rp is not None and type(rp.com_mult.queries) is not int:
                    bad = dataclasses.replace(bad, **{name: dataclasses.replace(
                        rp, com_mult=dataclasses.replace(rp.com_mult, queries=q))})
            self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, bad, T, d, Transcript(b"a01-mp"), ctx))

    # ---------------------------------------------------------------- a02 (S2)
    def test_a02_merkle_paths_len_vs_iteration(self):
        rng = np.random.default_rng(2)
        # (a) PCS: commitment to t0, opening of t1 (default 241 queries, blow-up 4)
        t0 = rng.integers(0, 100, size=1 << 12).astype(np.uint64)
        t1 = rng.integers(0, 100, size=1 << 12).astype(np.uint64)
        com, state = pcs.commit(t0)
        r = Transcript(b"pt").challenge_ext_vec(12)
        val, op = forge_opening_other_table(com, t1, r, Transcript(b"a02"))
        self.assertFalse(np.array_equal(np.asarray(pcs.evaluate(t0, r)), val))
        self.assertEqual((len(op.paths), len(list(op.paths))), (241, 0))    # the lie
        kw = dict(min_queries=241, min_blowup=4)
        self.assertIs(pcs.verify(com, r, val, op, Transcript(b"a02"), **kw), False)
        self.assertIs(pcs.verify(com, r, val, op, Transcript(b"a02")), False)
        depth = (com.blowup << com.m2).bit_length() - 1
        for paths in (garbage_paths(241, depth), [], garbage_paths(240, depth), tuple(garbage_paths(241, depth)),
                      [FakePaths(depth) for _ in range(241)], [tuple(p) for p in garbage_paths(241, depth)],
                      [[bytearray(32)] * depth for _ in range(241)], None):
            bad = L.OpeningProof(op.u, op.u_prox, op.columns, paths)
            self.assertIs(pcs.verify(com, r, val, bad, Transcript(b"a02"), **kw), False)
        # an honest opening of the committed table verifies; with a lying path list it does not,
        # even though every path the list CONTAINS is right
        hv, hop = pcs.open(state, r, Transcript(b"a02"))
        self.assertIs(pcs.verify(com, r, hv, hop, Transcript(b"a02"), **kw), True)

        class Lying(list):                                    # honest content, lying type
            pass
        self.assertIs(pcs.verify(com, r, hv, dataclasses.replace(hop, paths=Lying(hop.paths)),
                                 Transcript(b"a02"), **kw), False)

        # (b) toy inference: ciphertext of a hidden vector that is not W1 h0
        k0, k1, k2, n = 64, 64, 4, 32
        h0 = rng.integers(-4, 5, size=k0).astype(np.int64)
        W1 = rng.integers(-1, 2, size=(k1, k0)).astype(np.int64)
        W2 = rng.integers(-3, 4, size=(k2, k1)).astype(np.int64)
        w = rng.integers(-127, 128, size=k1).astype(np.int64)
        prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(k1, w_bound=127, x_bound=4 * k0, n=n))
        S = lwe.keygen(rng, prm)
        A = lwe.expand_matrix(b"a02-toy", k1, n)
        pc = lwe.encrypt_probe(w, S, b"a02-toy", prm, rng, A=A)
        alice_nonce = b"alice-fresh-nonce-0001"
        stmt, wit = ti.commit_model(h0, W1, W2, nonce=alice_nonce)
        fake_h1 = (4 * k0 // 8 * np.sign(w)).astype(np.int64)
        ct_fake = lwe.eval_probe(A, pc.b, fake_h1)
        rec = {}
        real_sc = ti.prove_product_sumcheck

        def rec_sc(f, gt, claim, tr, label="sumcheck"):
            out = real_sc(f, gt, claim, tr, label=label)
            rec[label] = out
            return out

        class PcsShim:
            """Prover side: the h0 opening is replaced by an opening of another table."""

            def __getattr__(self, k):
                return getattr(pcs, k)

            def open(self, st, point, tr):
                if st is not wit.st_h0:
                    return pcs.open(st, point, tr)
                h0v = rec["toy/merge/input"][2]
                tab = from_int(h0).copy()
                eq = g.eq_table(np.asarray(point, dtype=U64))
                gap = e_sub(np.asarray(h0v), np.asarray(to_np(mle_eval(tab, point, base=True))))
                d0, d1 = solve2(eq[0], eq[1], gap)
                tab[0] = (int(tab[0]) + d0) % P
                tab[1] = (int(tab[1]) + d1) % P
                v, op_ = forge_opening_other_table(st.commitment, tab, point, tr)
                assert np.array_equal(v, h0v)
                return v, op_
        ti.prove_product_sumcheck, ti.pcs = rec_sc, PcsShim()
        try:
            proof = ti.prove_composition(stmt, wit, pc, A, ct_fake, Transcript(b"a02-comp"),
                                         probe_vector=fake_h1, adaptive_cheat=True)
        finally:
            ti.prove_product_sumcheck, ti.pcs = real_sc, pcs
        self.assertNotEqual(lwe.decrypt_score(S, ct_fake, prm), int(w @ wit.h1))
        self.assertIs(type(proof.h0_open.paths), FakePaths)
        self.rejects(lambda: ti.verify_composition(stmt, pc, A, ct_fake, proof, Transcript(b"a02-comp"),
                                                   alice_nonce), "not allowed in a proof")
        honest_typed = dataclasses.replace(proof, h0_open=dataclasses.replace(
            proof.h0_open, paths=garbage_paths(len(proof.h0_open.columns), 6)))
        self.rejects(lambda: ti.verify_composition(stmt, pc, A, ct_fake, honest_typed, Transcript(b"a02-comp"),
                                                   alice_nonce), "PCS opening of h0 rejected")
        hp = ti.prove_composition(stmt, wit, pc, A, lwe.eval_probe(A, pc.b, wit.h1), Transcript(b"a02-comp"))
        self.assertTrue(ti.verify_composition(stmt, pc, A, lwe.eval_probe(A, pc.b, wit.h1), hp,
                                              Transcript(b"a02-comp"), alice_nonce))

        # (c) delegation: ciphertext that is not x^T [A | b], commitment computed by Alice
        d, n = 16, 7
        prm = lwe.LweParams(n=n, delta_bits=30)
        S = lwe.keygen(rng, prm)
        sd = b"a02-delegate"
        A = lwe.expand_matrix(sd, d, n)
        wv = rng.integers(-127, 128, size=d)
        pc = lwe.encrypt_probe(wv, S, sd, prm, rng, A=A)
        x = rng.integers(1, 128, size=d)
        ct = lwe.eval_probe(A, pc.b, x)
        handle = D.verify_delegation_setup(pc)                  # ALICE computes it herself
        com = handle.commitment()
        bad_ct = (ct[0], np.asarray((int(np.asarray(ct[1]).reshape(())) + (1000 << 30)) % P, dtype=U64))
        b_fake = np.asarray(pc.b).copy()                        # [A | b'] with x^T [A | b'] = bad_ct
        b_fake[0] = (int(b_fake[0]) + (1000 << 30) * pow(int(x[0]), P - 2, P)) % P
        self.assertEqual(int(np.asarray(lwe.eval_probe(A, b_fake, x)[1]).reshape(())), int(bad_ct[1]))
        fake_state = D.commit_chunked(D.matrix_table(A, b_fake), L.PCSParams(queries=241, m1=com.m1))[1]
        tr = Transcript(b"a02-del")
        D.absorb_commitment(tr, com)
        a_host = np.asarray(to_np(bad_ct[0]))
        b_host = np.asarray(to_np(bad_ct[1])).reshape(())
        tr.absorb("domain", PROBE_DOMAIN); tr.absorb("shape", (d, n)); tr.absorb("poly_id", "activations"); tr.absorb("seed", pc.seed)
        tr.absorb("b", pc.b); tr.absorb("a_out", a_host); tr.absorb("b_out", b_host)
        gamma = tr.challenge_ext()
        gp = e_powers(np.asarray(gamma), n + 1)
        v = to_np(e_add(e_sum(e_mul_base(gp[:n], a_host), 0), e_mul_base(gp[n], b_host)))
        c = pad_pow2(batch_columns(A, b_fake, gp), axis=0)      # c for the FAKE matrix
        xf = pad_pow2(from_int(np.asarray(x)), axis=0)
        msgs, rr, y, c_r = prove_product_sumcheck(xf, c, v, tr, label="probe/sumcheck")
        tr.absorb("probe/y", y)
        w_row, w_col = D._weights(com, d, n, gamma, rr)
        R, N = 1 << com.m1, com.n_cols
        u = g.ext_combine_rows(w_row, fake_state.M)
        self.assertTrue(np.array_equal(g.edot(u, w_col), c_r))
        D._absorb_open(tr, com, c_r)
        rho = L._draw_rho(tr, R)
        u_prox = g.ext_combine_rows(rho, fake_state.M)
        D._absorb_rows(tr, u, u_prox)
        idx = L._draw_indices(tr, com.queries, N)
        cols = np.ascontiguousarray(fake_state.enc_t[idx]).astype(U64)
        pf = D.DelegatedProbeProof(msgs, y, c_r, L.OpeningProof(u, u_prox, cols, FakePaths(len(idx))))
        self.assertEqual(lwe.decrypt_score(S, bad_ct, prm), int(wv @ x) + 1000)   # the false statement
        vnc = D._verify_probe_delegated_nocontext              # (the script ran without a context)
        self.rejects(lambda: vnc(pc, bad_ct, pf, handle, Transcript(b"a02-del")), "not allowed in a proof")
        pf2 = D.DelegatedProbeProof(msgs, y, c_r, L.OpeningProof(
            u, u_prox, cols, garbage_paths(len(idx), N.bit_length() - 1)))
        self.rejects(lambda: vnc(pc, bad_ct, pf2, handle, Transcript(b"a02-del")), "bad Merkle path")

    # ---------------------------------------------------------------- a02b (S2)
    def test_a02b_paths_and_salts_masked_backend(self):
        rng = np.random.default_rng(22)
        t0 = rng.integers(0, 200, size=1 << 8).astype(np.uint64)
        t1 = rng.integers(0, 200, size=1 << 8).astype(np.uint64)
        com0, st0 = zk.commit(t0)
        com1, st1 = zk.commit(t1)
        st1.commitment = com0                                  # the opening is presented against com0
        r = Transcript(b"pt").challenge_ext_vec(8)
        val1, op = zk.open(st1, r, Transcript(b"a02b"))
        honest_val, hop = zk.open(st0, r, Transcript(b"a02b"))
        self.assertFalse(np.array_equal(honest_val, val1))
        kw = dict(min_queries=241, min_blowup=4)
        self.assertIs(zk.verify(com0, r, honest_val, hop, Transcript(b"a02b"), **kw), True)
        n_open = len(op.columns)
        depth = com0.n_cols.bit_length() - 1
        for name, val in (("paths", FakePaths(n_open)), ("salts", FakePaths(n_open)),
                          ("paths", garbage_paths(n_open, depth)), ("paths", tuple(op.paths)),
                          ("salts", tuple(op.salts)), ("salts", [bytearray(s) for s in op.salts]),
                          ("salts", [H(s) for s in op.salts]), ("paths", [FakePaths(depth)] * n_open)):
            bad = dataclasses.replace(op, **{name: val})
            self.assertIs(zk.verify(com0, r, val1, bad, Transcript(b"a02b"), **kw), False, name)
        both = dataclasses.replace(op, paths=FakePaths(n_open), salts=FakePaths(n_open))
        self.assertIs(zk.verify(com0, r, val1, both, Transcript(b"a02b"), **kw), False)
        # the generalised opening of zkproof.py (pcs_verify) has the same loop
        w_row, w_col = g.eq_table(r[com0.m2:]), g.eq_table(r[:com0.m2])
        st1.opened = False
        v2, op2 = zp.pcs_open(st1, w_row, w_col, Transcript(b"a02b-g"))
        st0.opened = False
        v0, op0 = zp.pcs_open(st0, w_row, w_col, Transcript(b"a02b-g"))
        self.assertIs(zp.pcs_verify(com0, w_row, w_col, v0, op0, Transcript(b"a02b-g")), True)
        for bad in (dataclasses.replace(op2, paths=FakePaths(n_open)),
                    dataclasses.replace(op2, salts=FakePaths(n_open)),
                    dataclasses.replace(op2, paths=FakePaths(n_open), salts=FakePaths(n_open)),
                    dataclasses.replace(op2, paths=garbage_paths(n_open, depth))):
            self.assertIs(zp.pcs_verify(com0, w_row, w_col, v2, bad, Transcript(b"a02b-g")), False)

    # ---------------------------------------------------------------- a03 (S3)
    def test_a03_zkproof_commitment_int_subclass(self):
        rng = np.random.default_rng(3)
        T_rows, T, d, n = 4, 3, 8, 16
        prm = lwe.LweParams(n=n, delta_bits=30)
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d)
        pc = lwe.encrypt_probe(w, S, b"a03-seed", prm, rng)
        A = lwe.expand_matrix(pc.seed, d, n)
        X = rng.integers(-127, 128, size=(T_rows, d))
        x = X[:T].sum(axis=0)
        ct = lwe.eval_probe(A, pc.b, x)
        ctx = ProbeContext.build(pc, prm, b"a03-alice-nonce-0001", T=T, T_max=T_rows, pooling="sum")
        bad_ct = (ct[0], np.asarray((int(np.asarray(ct[1]).reshape(())) + (1000 << 30)) % P, dtype=U64))

        def forge(queries_field):
            """No witness, no commitment content: free y and q(r), zero columns opened."""
            params = PCSParams()
            Tp, Dp, md, mt, k = zp._shape(T_rows, d, True)
            tr = Transcript(b"a03")
            zp._absorb_statement(tr, pc, T, T_rows, d, n, True, True, params, ctx)
            m1 = k // 2
            com_x = zk.ZKCommitment(bytes(32), k, m1, k - m1, params.blowup, queries_field(params.queries))
            tr.absorb("zk/com_x", com_x.to_bytes())
            kq = zp.log2_exact(zp._q_len(k)) + 1
            com_q = zk.ZKCommitment(bytes(32), kq, 1, kq - 1, params.blowup, queries_field(params.queries))
            Qv = (5, 7)
            tr.absorb("zk/com_q", com_q.to_bytes())
            tr.absorb("zk/Q", zp._a(Qv))
            a_host, b_host = zp._check_ct(bad_ct, n)
            tr.absorb("zk/a_out", a_host)
            tr.absorb("zk/b_out", b_host)
            gamma = tr.challenge_ext()
            c_pad, v = zp._batch(pc, A, a_host, b_host, gamma, 512)
            rho = zp._t(tr.challenge_ext())
            claim = zp._ea(v, zp._em(rho, Qv))
            tr.absorb("zk/k", k)
            tr.absorb("zk/claim", zp._a(claim))
            rounds = np.zeros((k, 3, 2), dtype=U64)
            rs = np.zeros((k, 2), dtype=U64)
            for j in range(k):
                h0, h2 = (11 + j, 3), (17, 19 + j)
                h = [h0, zp._es(claim, h0), h2]
                rounds[j] = np.stack([zp._a(t) for t in h])
                tr.absorb("zk/round", rounds[j])
                rs[j] = tr.challenge_ext()
                claim = zp._interp3(h, zp._t(rs[j]))
            w_r = zp.weight_eval(c_pad, T, md, mt, rs, True)
            y = (123456789, 987654321)
            qr = zp._em(zp._es(claim, zp._em(y, w_r)), zp._einv(rho))
            tr.absorb("zk/y", zp._a(y))
            tr.absorb("zk/qr", zp._a(qr))

            def fake_open(com, w_row, w_col, value):
                R, K = 1 << com.m1, 1 << com.m2
                w_row = np.asarray(w_row, dtype=U64).reshape(R, 2)
                w_col = np.asarray(w_col, dtype=U64).reshape(K, 2)
                s = np.zeros(2, dtype=U64)
                zp._absorb_open(tr, com, w_row, w_col, value, s)
                alpha = zp._t(tr.challenge_ext())
                L._draw_rho(tr, R)
                row_len = K + 0                                # row_len computed with the real value 0
                us = np.zeros((row_len, 2), dtype=U64)
                us[0] = zp._a(zp._em(zp._em(alpha, zp._t(value)), zp._einv(zp._t(w_col[0]))))
                up = np.zeros((row_len, 2), dtype=U64)
                zk._absorb_rows(tr, us, up)
                return zk.ZKOpeningProof(s, us, up, np.zeros((0, R + zk.N_MASK), dtype=U64), [], [])
            open_x = fake_open(com_x, zp.g.eq_table(rs[com_x.m2:]), zp.g.eq_table(rs[:com_x.m2]), zp._a(y))
            w_row, w_col = zp._q_weights(rs, k)
            open_q = fake_open(com_q, w_row, w_col, zp._a(qr))
            return zp.ZKProbeProof(com_x, com_q, zp._a(Qv), rounds, zp._a(y), zp._a(qr), open_x, open_q)

        def alice(proof):
            return zp.verify_zk_probe(pc, A, T, T_rows, bad_ct, proof, Transcript(b"a03"), ctx)
        self.assertEqual(lwe.decrypt_score(S, bad_ct, prm), int(w @ x) + 1000)   # the false statement
        proof = forge(Q)
        self.assertTrue(type(proof.com_x.queries) is Q and proof.com_x == proof.com_x)
        self.rejects(lambda: alice(proof), "not allowed in a proof")
        # honest-typed variants of the same forgery
        p241 = dataclasses.replace(proof, com_x=dataclasses.replace(proof.com_x, queries=241),
                                   com_q=dataclasses.replace(proof.com_q, queries=241))
        self.rejects(lambda: alice(p241))                       # zero columns for 241 queries
        p0 = forge(lambda q: 0)                                 # the commitments DECLARE zero queries
        self.rejects(lambda: alice(p0), "the verifier requires")
        self.rejects(lambda: alice(dataclasses.replace(proof, com_x=proof.com_x.root, com_q=proof.com_q.root)))
        # the honest prover's proof for the true ciphertext is accepted, and not for the false one
        good, ct2 = zp.prove_zk_probe(pc, A, X, T, Transcript(b"a03"), ct_out=ct, context=ctx)
        self.assertTrue(zp.verify_zk_probe(pc, A, T, T_rows, ct, good, Transcript(b"a03"), ctx))
        self.rejects(lambda: alice(good))

    # ---------------------------------------------------------------- a04 (S4)
    def test_a04_delegation_registry(self):
        rng = np.random.default_rng(4)
        d, n = 16, 7
        prm = lwe.LweParams(n=n, delta_bits=30)
        S = lwe.keygen(rng, prm)
        sd = b"a04-seed"
        A = lwe.expand_matrix(sd, d, n)
        w = rng.integers(-127, 128, size=d)
        pc = lwe.encrypt_probe(w, S, sd, prm, rng, A=A)
        x = rng.integers(1, 128, size=d)
        ctx = ProbeContext.build(pc, prm, b"a04-alice-nonce-0001")
        self.assertFalse(hasattr(D, "_VERIFIED") or hasattr(D, "_register"))     # no registry
        # (1) Bob's own setup call must not make a commitment to another matrix acceptable
        k0 = int(np.flatnonzero(S != 0)[0])
        A_evil = A.copy()
        A_evil[0, k0] = (int(A_evil[0, k0]) + (1000 << 30) * pow(int(x[0]), P - 2, P)) % P
        key_bob = D.setup_delegation(A_evil, pc.b)              # Bob, prover side, same process
        ct_evil = lwe.eval_probe(A_evil, pc.b, x)
        pf, _ = D.prove_probe_delegated(pc, A_evil, x, ct_evil, key_bob, Transcript(b"a04"), context=ctx)
        self.assertEqual(lwe.decrypt_score(S, ct_evil, prm), int(w @ x) - 1000 * int(S[k0]))   # false
        for h in (key_bob.com, key_bob, key_bob.com.root, None):
            self.rejects(lambda: D.verify_probe_delegated(pc, ct_evil, pf, h, Transcript(b"a04"), ctx),
                         "VerifiedDelegation handle is required")
        self.rejects(lambda: D.verify_delegation_setup(pc, None, key_bob.com), "not a commitment to [A | b]")
        self.rejects(lambda: D.verify_delegation_setup(pc, A_evil, key_bob.com), "not the expansion")
        with self.assertRaises(TypeError):                      # no handle without the recomputation
            D.VerifiedDelegation(object(), sd, d, n, hash_b(pc.b), 4, 241, key_bob.com.m1, key_bob.com.root)
        handle = D.verify_delegation_setup(pc)                  # Alice's own (for the true matrix)
        self.rejects(lambda: D.verify_probe_delegated(pc, ct_evil, pf, handle, Transcript(b"a04"), ctx))
        with self.assertRaises(AttributeError):
            handle.root = key_bob.com.root
        # (2) the handle is bound to the seed, (d, n), b and the PCS parameters, not to b alone
        key = D.setup_delegation(A, pc.b)
        self.assertEqual(D.verify_delegation_setup(pc, A, key.com).root, handle.root)
        pc2 = lwe.ProbeCiphertext(seed=b"a04-OTHER-seed", b=pc.b, d=d, n=n, delta_bits=30)
        ct = lwe.eval_probe(A, pc.b, x)                          # computed with expand(pc.seed)
        pf2, _ = D.prove_probe_delegated(pc2, A, x, ct, key, Transcript(b"a04b"))
        self.rejects(lambda: D._verify_probe_delegated_nocontext(pc2, ct, pf2, handle, Transcript(b"a04b")),
                     "another probe ciphertext")
        self.rejects(lambda: D.verify_delegation_setup(pc2, None, key.com))
        for other in (lwe.ProbeCiphertext(seed=sd, b=pc.b, d=d, n=n - 1, delta_bits=30),
                      lwe.ProbeCiphertext(seed=sd, b=np.roll(np.asarray(pc.b), 1), d=d, n=n, delta_bits=30)):
            self.assertFalse(handle.matches(other))
        h8 = D.verify_delegation_setup(pc, blowup=8)            # another blow-up: another handle, root
        self.assertNotEqual((h8.blowup, h8.root), (handle.blowup, handle.root))
        pf_ok, _ = D.prove_probe_delegated(pc, A, x, ct, key, Transcript(b"a04c"), context=ctx)
        self.rejects(lambda: D.verify_probe_delegated(pc, ct, pf_ok, h8, Transcript(b"a04c"), ctx))
        # (3) the context is required; with it, a second nonce is refused
        D.verify_probe_delegated(pc, ct, pf_ok, handle, Transcript(b"a04c"), ctx)
        with self.assertRaises(TypeError):
            D.verify_probe_delegated(pc, ct, pf_ok, handle, Transcript(b"a04c"))
        self.rejects(lambda: D.verify_probe_delegated(pc, ct, pf_ok, handle, Transcript(b"a04c"), None))
        ctx2 = ProbeContext.build(pc, prm, b"a04-alice-nonce-0002")
        self.rejects(lambda: D.verify_probe_delegated(pc, ct, pf_ok, handle, Transcript(b"a04c"), ctx2))

    # ---------------------------------------------------------------- a05 (S7)
    def test_a05_meanpool_rounding_and_context(self):
        rng = np.random.default_rng(5)
        d, n = 16, 16
        prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(d, w_bound=127, x_bound=128, n=n))
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d).astype(np.int64)
        w[w == 0] = 1
        A = lwe.expand_matrix(b"a05-seed", d, n)
        pc = lwe.encrypt_probe(w, S, b"a05-seed", prm, rng, A=A)

        def run(X, xbar, rem, cheat):
            T = X.shape[0]
            ctx = meanpool.mean_context(pc, prm, b"a05-nonce-0000000001", T)
            st = meanpool.commit_meanpool(X, xbar=xbar, rem=rem)
            ct = lwe.eval_probe(A, pc.b, st["xbar"])
            proof = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"a05"), context=ctx, cheat=cheat)
            meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05"), ctx)
            return lwe.decrypt_score(S, ct, prm), proof, ct, ctx

        for T in (1, 2, 4, 5, 129):
            X = rng.integers(-100, 100, size=(T, d)).astype(np.int64)
            xbar, rem = meanpool.mean_round(X)
            honest, proof, ct, ctx = run(X, xbar, rem, False)
            self.assertEqual(honest, int(w @ xbar))
            b, c_lo, c_hi = meanpool.rem_shifts(T)
            lo, hi = meanpool.rem_interval(T)
            self.assertEqual((proof.range_rem_hi is None), c_lo == c_hi == 0)
            self.assertEqual(meanpool.slack(T)["cheatable_residues"], 0)
            # the honest prover cannot even produce the other rounding ...
            for step in (+1, -1):
                xb2, rm2 = xbar + step, rem - T * step
                self.assertTrue(np.array_equal(T * xb2 + rm2, X.sum(axis=0)))
                with self.assertRaises(ValueError):
                    run(X, xb2, rm2, False)
                # ... and a cheating one (range proofs run on the out-of-range table) is rejected
                self.rejects(lambda: run(X, xb2, rm2, True), "range proof", (T, step))
            # the review's exact shifts: every coordinate the OLD one-sided range admitted
            old_lo, old_hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
            up, dn = rem - T >= old_lo, rem + T <= old_hi
            for stepv in (np.where(up & (w > 0), 1, 0) + np.where(dn & (w < 0), -1, 0),
                          np.where(up, 1, 0), np.where(dn, -1, 0)):
                if not stepv.any():
                    continue
                self.rejects(lambda: run(X, xbar + stepv, rem - T * stepv, True), "range proof", T)
            if T == 1:
                self.assertTrue(up.all())                      # old code: xbar = X + 1 everywhere
                self.assertTrue(np.array_equal(xbar, X[0]) and not rem.any())
            # the second range proof cannot be dropped, moved or added
            if proof.range_rem_hi is not None:
                for bad in (dataclasses.replace(proof, range_rem_hi=None),
                            dataclasses.replace(proof, range_rem=proof.range_rem_hi, range_rem_hi=proof.range_rem)):
                    self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, bad, T, d, Transcript(b"a05"), ctx))
            else:
                bad = dataclasses.replace(proof, range_rem_hi=proof.range_rem)
                self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, bad, T, d, Transcript(b"a05"), ctx))

        # (3) context: required; replay under another nonce refused; a context that does not
        #     say what is verified (pooling mode, bit width, T) refused
        T = 5
        X = rng.integers(-100, 100, size=(T, d)).astype(np.int64)
        st = meanpool.commit_meanpool(X)
        ct = lwe.eval_probe(A, pc.b, st["xbar"])
        ctx1 = meanpool.mean_context(pc, prm, b"alice-nonce-000000001", T)
        proof = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"a05r"), context=ctx1)
        self.assertTrue(meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05r"), ctx1))
        with self.assertRaises(TypeError):
            meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05r"))
        self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05r"), None))
        ctx2 = meanpool.mean_context(pc, prm, b"alice-nonce-000000002", T)
        self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05r"), ctx2))
        odd = ProbeContext.build(pc, prm, b"alice-nonce-000000003", T=1, T_max=1, pooling="none",
                                 quant_bits=4, layer_id="unrelated layer, says nothing about T")
        proof_odd = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"a05r"), context=odd)
        self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, proof_odd, T, d, Transcript(b"a05r"), odd),
                     "quant_bits")
        for kw, needle in ((dict(quant_bits=8, layer_id="no T here"), "not bound to T"),
                           (dict(quant_bits=8, layer_id="x|meanpool:T=6"), "not bound to T"),
                           (dict(quant_bits=8, layer_id="x|meanpool:T=5", pooling="sum"), "pooling")):
            c = ProbeContext.build(pc, prm, b"alice-nonce-000000004", **dict(dict(T=1, T_max=1), **kw))
            self.rejects(lambda: meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"a05r"), c), needle)
        # without a context the test-only entry point still shows the replay the review found
        p0 = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"a05r"))
        for _ in range(2):
            self.assertTrue(meanpool._verify_meanpool_nocontext(pc, A, ct, p0, T, d, Transcript(b"a05r")))

    # ---------------------------------------------------------------- a06 (S5, S6, S8)
    def test_a06_core_defaults_and_object_lies(self):
        rng = np.random.default_rng(6)
        d, n, T, T_max = 32, 16, 3, 4
        prm = lwe.LweParams(n=n, delta_bits=30)
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d).astype(np.int64)
        pc = lwe.encrypt_probe(w, S, b"a06-seed", prm, rng)
        A = lwe.expand_matrix(pc.seed, d, n)
        X = rng.integers(-128, 128, size=(T_max, d)).astype(np.int64)
        x = pooling.pool_sum(X, T)
        ct = lwe.eval_probe(A, pc.b, x)
        ctx = ProbeContext.build(pc, prm, b"a06-alice-nonce-0001", T=T, T_max=T_max, pooling="sum",
                                 model_id="model-A", layer_id="layer-12")

        # Part 1: the defaults that used to accept silently (or with a warning only)
        x1 = rng.integers(-128, 128, size=d).astype(np.int64)
        ct1 = lwe.eval_probe(A, pc.b, x1)
        stub = TransparentActivations(x1)
        tp = Transcript(b"p1")
        stub.bind(tp)
        pr1, cl1 = prove_probe(pc, A, x1, ct1, tp)

        def tv1():
            tv = Transcript(b"p1")
            tv.absorb("activations/commitment", stub.commitment)
            return tv
        with self.assertRaises(TypeError):                      # context is a required argument
            verify_probe(pc, A, ct1, pr1, tv1())
        self.rejects(lambda: verify_probe(pc, A, ct1, pr1, tv1(), None), "ProbeContext")
        self.rejects(lambda: verify_probe(pc, A, ct1, pr1, tv1(), "activations"), "ProbeContext")
        self.rejects(lambda: TransparentActivations(commitment=stub.commitment).verify(cl1, x1),
                     "no activation range")
        with self.assertRaises(TypeError):
            TransparentActivations.for_verifier(stub.commitment)
        self.rejects(lambda: TransparentActivations.for_verifier(stub.commitment, None), "ProbeContext")
        sp = TransparentActivations(X)
        tpp = Transcript(b"p1b")
        sp.bind(tpp)
        xs = pooling.pool_sum(X)
        cts = lwe.eval_probe(A, pc.b, xs)
        prp, clp = prove_probe(pc, A, xs, cts, tpp)
        ppf, clx = pooling.prove_pooled_claim(X, clp, tpp)

        def pool(**kw):
            tv = Transcript(b"p1b")
            tv.absorb("activations/commitment", sp.commitment)
            c = _verify_probe_nocontext(pc, A, cts, prp, tv)
            return pooling.verify_pooled_claim(T_max, 32, c, ppf, tv, **kw)
        self.rejects(lambda: pool(), "token count")             # no context, no n_tokens: refused
        self.assertIsInstance(pool(n_tokens=T_max), EvalClaim)  # stated explicitly: fine
        self.assertIsInstance(pool(n_tokens=None), EvalClaim)   # "all padded rows", said explicitly
        self.rejects(lambda: pool(n_tokens=T))
        self.rejects(lambda: pool(n_tokens=True))

        # Part 2: one verify_run proof replayed under 14 modified contexts
        ps = TransparentActivations(X)
        proof, pl, opening, claim = prove_run(ctx, pc, X, ct, ps, Transcript(b"run"))
        vs = TransparentActivations.for_verifier(ps.commitment, ctx)
        verify_run(ctx, pc, ct, proof, pl, vs, opening, Transcript(b"run"))
        self.assertEqual(lwe.decrypt_score(S, ct, prm), int(w @ x))
        for name, val in (("nonce", b"a06-alice-nonce-0002"), ("model_id", "model-B"), ("layer_id", "layer-13"),
                          ("T", 2), ("T", 4), ("T_max", 3), ("quant_bits", 9), ("quant_scale", 2.0),
                          ("quant_clip", 1.0), ("w_bound", 126), ("error_bound", 21), ("prover_id", "bob-2"),
                          ("verifier_id", "alice-2"), ("pooling", "none")):
            c2 = dataclasses.replace(ctx, **{name: val})

            def replay():
                v2 = TransparentActivations.for_verifier(ps.commitment, c2)
                verify_run(c2, pc, ct, proof, pl, v2, opening, Transcript(b"run"))
            self.rejects(replay, msg=name)
        self.rejects(lambda: verify_run(None, pc, ct, proof, pl, vs, opening, Transcript(b"run")))

        # Part 3: activations near 2^62 through what used to be the legacy path
        xb = rng.integers(-128, 128, size=d).astype(np.int64)
        xb[0] = (1 << 62) + 12345
        a_out = np.array([sum(int(A[i, k]) * int(xb[i]) for i in range(d)) % P for k in range(n)], dtype=U64)
        b_out = np.asarray(sum(int(pc.b[i]) * int(xb[i]) for i in range(d)) % P, dtype=U64)
        ctb = (a_out, b_out)
        sb = TransparentActivations(xb)
        tpb = Transcript(b"p3")
        sb.bind(tpb)
        prb, clb = prove_probe(pc, A, xb, ctb, tpb)
        vb = TransparentActivations(commitment=sb.commitment)      # the plain constructor
        tvb = Transcript(b"p3")
        vb.bind(tvb)
        cb = _verify_probe_nocontext(pc, A, ctb, prb, tvb)          # (the public one needs a context)
        self.rejects(lambda: vb.verify(cb, xb), "no activation range")
        cx = ProbeContext.build(pc, prm, b"a06-alice-nonce-0003")
        tpr = Transcript(b"p3r")
        cx.absorb(tpr)
        sb.bind(tpr)
        prr, _ = prove_probe(pc, A, xb, ctb, tpr, context=cx)
        for vr in (TransparentActivations.for_verifier(sb.commitment, cx),
                   TransparentActivations(commitment=sb.commitment)):
            self.rejects(lambda: verify_run(cx, pc, ctb, prr, None, vr, xb, Transcript(b"p3r")), "range")

        # Part 4: CommittedTensor: int(com.queries) was compared, the raw object used
        Xc = rng.integers(-128, 128, size=(1, d)).astype(np.int64)
        ten = CommittedTensor.commit(Xc)
        com_q0 = zero_query_commitment(ten.commitment)             # same root, queries = Q(0)
        x_fake = (127 * np.sign(w)).astype(np.int64)
        x_fake[x_fake == 0] = 1
        ct_fake = lwe.eval_probe(A, pc.b, x_fake)
        cxc = ProbeContext.build(pc, prm, b"a06-alice-nonce-0004")
        tpc = Transcript(b"p4")
        cxc.absorb(tpc)
        tpc.absorb(b"pcs/activations/commitment", com_q0.to_bytes())
        tpc.absorb(b"pcs/activations/shape", np.array([1, d], dtype=np.uint64))
        prc, clc = prove_probe(pc, A, x_fake, ct_fake, tpc, context=cxc)
        tpc.absorb("committed/claim", clc.to_bytes())
        opn = CommittedOpening(np.asarray(clc.value, dtype=np.uint64),
                               forge_zero_query_opening(com_q0, clc.point, clc.value, tpc))
        self.assertNotEqual(lwe.decrypt_score(S, ct_fake, prm), int(w @ Xc[0]))
        self.rejects(lambda: CommittedTensor.for_verifier(com_q0, 1, d), "not allowed in a proof")

        def alice4(com_like, ctor=CommittedTensor.for_verifier):
            vt = ctor(com_like, 1, d)
            tvc = Transcript(b"p4")
            cxc.absorb(tvc)
            vt.bind(tvc)
            cv = verify_probe(pc, A, ct_fake, prc, tvc, cxc)
            return vt.verify(cv, opn)
        self.rejects(lambda: alice4(ten.commitment.root), "opening does not verify")   # root only
        self.rejects(lambda: alice4(ten.commitment), "opening does not verify")        # honest object
        # the plain constructor, handed the lying object, does not use it either
        self.rejects(lambda: alice4(com_q0, lambda c, T_, d_: CommittedTensor(
            CommittedActivations(c, T_, d_))), "not allowed in a proof")
        self.rejects(lambda: CommittedActivations.from_commitment(com_q0, 1, d))
        self.assertIs(CommittedActivations(com_q0, 1, d).verify(
            np.asarray(clc.point), np.asarray(clc.value), opn.proof, Transcript(b"x")), False)
        self.assertIs(L.check_params(com_q0, 241, 4), False)
        self.assertIs(L.check_params(com_q0), False)

        # Part 5: a bytes-subclass commitment 'matches' every opening
        xa = rng.integers(-128, 128, size=d).astype(np.int64)
        xc2 = rng.integers(-128, 128, size=d).astype(np.int64)
        hA = H(_tensor_hash(xa))                                # "commitment" to xa
        self.assertTrue(hA == _tensor_hash(xc2))                # the lie
        cx5 = ProbeContext.build(pc, prm, b"a06-alice-nonce-0005")
        self.rejects(lambda: TransparentActivations.for_verifier(hA, cx5), "32 bytes")
        self.rejects(lambda: TransparentActivations(commitment=hA), "32 bytes")
        self.rejects(lambda: TransparentActivations._for_verifier_nocontext(hA), "32 bytes")
        for bad in (bytearray(bytes(hA)), bytes(hA)[:31], "x" * 32, 5):
            self.rejects(lambda: TransparentActivations.for_verifier(bad, cx5))
        # a lying object smuggled in after construction is refused when it is used
        v5 = TransparentActivations.for_verifier(bytes(hA), cx5)
        v5.commitment = hA
        ct5 = lwe.eval_probe(A, pc.b, xc2)
        tp5 = Transcript(b"p5")
        cx5.absorb(tp5)
        tp5.absorb("activations/commitment", hA)
        pr5, cl5 = prove_probe(pc, A, xc2, ct5, tp5, context=cx5)
        self.rejects(lambda: verify_run(cx5, pc, ct5, pr5, None, v5, xc2, Transcript(b"p5")), "32 bytes")
        vplain = TransparentActivations.for_verifier(bytes(hA), cx5)
        self.rejects(lambda: verify_run(cx5, pc, ct5, pr5, None, vplain, xc2, Transcript(b"p5")),
                     "does not match the bound commitment")
        # openings are canonicalised: an array subclass or a non-int64 array is refused
        good = TransparentActivations(xa)
        tp6 = Transcript(b"p6")
        cx5.absorb(tp6)
        good.bind(tp6)
        ct6 = lwe.eval_probe(A, pc.b, xa)
        pr6, _ = prove_probe(pc, A, xa, ct6, tp6, context=cx5)

        class Arr(np.ndarray):
            pass
        for opening6 in (xa.view(Arr), xa.astype(np.int32), xa.astype(np.float64), xa.tolist(),
                         xa.astype(">i8"), xa.astype(object)):
            v6 = TransparentActivations.for_verifier(good.commitment, cx5)
            self.rejects(lambda: verify_run(cx5, pc, ct6, pr6, None, v6, opening6, Transcript(b"p6")))
        v6 = TransparentActivations.for_verifier(good.commitment, cx5)
        verify_run(cx5, pc, ct6, pr6, None, v6, xa, Transcript(b"p6"))

    # ---------------------------------------------------------------- a07 (S2 through simple_probe)
    def test_a07_simple_probe_wrong_bit_through_paths(self):
        """Part 4 of the review's a07: true score < 0, accepted bit z = 1, through the
        Merkle-path hole of pcs/ligero.py.  If the internal helpers of
        zkprobe/simple_probe.py move, the test is skipped
        (the PCS-level hole itself is covered by test_a02)."""
        try:
            from zkprobe import simple_probe as sp
            from zkprobe import sc_helpers as gc
            from zkprobe.mle import log2_exact
            names = (sp._check_w, sp._absorb_bit, sp._lin_target, sp._bit_weights, sp._bit_comp,
                     sp._bit_size, sp.BitProof, sp.verify_bit, sp.plain_score)
        except Exception as e:                                  # pragma: no cover
            self.skipTest("simple_probe internals not available (%s)" % type(e).__name__)
        del names
        INV2 = (P + 1) // 2

        def fp_sqrt(a):
            a %= P
            if a == 0:
                return 0
            if pow(a, (P - 1) // 2, P) != 1:
                return None
            q, ss = P - 1, 0
            while q % 2 == 0:
                q //= 2
                ss += 1
            z = pow(7, q, P)
            m_, c_, t_, r_ = ss, z, pow(a, q, P), pow(a, (q + 1) // 2, P)
            while t_ != 1:
                i, t2 = 0, t_
                while t2 != 1:
                    t2 = t2 * t2 % P
                    i += 1
                b = pow(c_, 1 << (m_ - i - 1), P)
                m_, c_, t_, r_ = i, b * b % P, t_ * b * b % P, r_ * b % P
            return r_

        def emul(a, b):
            return ((a[0] * b[0] + 7 * a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)

        def einv(a):
            nrm = pow((a[0] * a[0] - 7 * a[1] * a[1]) % P, P - 2, P)
            return (a[0] * nrm % P, -a[1] * nrm % P)

        def e_sqrt(a):
            a0, a1 = a[0] % P, a[1] % P
            if a1 == 0:
                r = fp_sqrt(a0)
                if r is not None:
                    return (r, 0)
                r = fp_sqrt(a0 * pow(7, P - 2, P))
                return None if r is None else (0, r)
            nn = fp_sqrt((a0 * a0 - 7 * a1 * a1) % P)
            if nn is None:
                return None
            for sgn in (1, -1):
                x0 = fp_sqrt((a0 + sgn * nn) * INV2 % P)
                if x0:
                    x1 = a1 * pow(2 * x0, P - 2, P) % P
                    if emul((x0, x1), (x0, x1)) == (a0, a1):
                        return (x0, x1)
            return None

        def T2(a):
            a = np.asarray(a).reshape(2)
            return (int(a[0]), int(a[1]))
        rng = np.random.default_rng(7)
        d = 64
        w = rng.integers(-127, 128, size=d).astype(np.int64)
        x = rng.integers(-128, 128, size=d).astype(np.int64)
        c = -sp.plain_score(w, 0, x) - 1000                      # true score = -1000 < 0
        s = sp.plain_score(w, c, x)
        k, z_claim = 30, 1
        try:
            nb = sp._bit_size(k)
            mb = log2_exact(nb)
            wh = sp._check_w(w)
            forged = None
            for attempt in range(64):
                com, state = L.commit(np.array([attempt] + [0] * (nb - 1), dtype=U64))   # any table
                t = Transcript(b"bitforge")
                sp._absorb_bit(t, wh, c, k, z_claim, *sp._verifier_rows(None, None), "activations", sp.ACT_BITS, com)
                xx = pad_pow2(from_int(x), axis=0)
                gg = e_from_base(pad_pow2(from_int(wh.astype(np.int64)), axis=0))
                v = np.array([(s - c) % P, 0], dtype=U64)
                msgs, r, y, _ = prove_product_sumcheck(xx, gg, v, t, label="bit/sumcheck")
                t.absorb("bit/y", y)
                tau = t.challenge_ext_vec(mb)
                alpha = t.challenge_ext()
                beta = t.challenge_ext()
                claim = e_mul(alpha, sp._lin_target(v, c, z_claim))
                eqt = eq_table(np.asarray(tau))
                wt = sp._bit_weights(k, nb, alpha, beta)
                A_, al, C_ = T2(eqt[0]), T2(alpha), T2(claim)
                B_ = ((al[0] - A_[0]) % P, (al[1] - A_[1]) % P)
                disc = emul(B_, B_)
                fourAC = emul((4 * A_[0] % P, 4 * A_[1] % P), C_)
                disc = ((disc[0] + fourAC[0]) % P, (disc[1] + fourAC[1]) % P)
                rt = e_sqrt(disc)
                if rt is None:
                    continue                                    # other commitment -> other challenges
                num = ((rt[0] - B_[0]) % P, (rt[1] - B_[1]) % P)
                u = emul(num, einv((2 * A_[0] % P, 2 * A_[1] % P)))
                btab = np.zeros((nb, 2), dtype=U64)
                btab[0] = u
                bm, rb, fin = gc.prove_sumcheck([eqt, btab, wt], sp._bit_comp(), 3, claim, t, "bit/check")
                yb = np.asarray(fin[1], dtype=U64)
                t.absorb("bit/yb", yb)
                eqb = g.eq_table(np.asarray(rb, dtype=U64))
                d0, d1 = solve2(eqb[0], eqb[1], yb)
                tab = np.zeros(nb, dtype=U64)
                tab[0], tab[1] = d0, d1
                val, op = forge_opening_other_table(com, tab, rb, t)
                assert np.array_equal(val, yb)
                forged = (com, msgs, y, bm, yb, op)
                break
        except (AttributeError, TypeError) as e:                # the other module's internals changed
            self.skipTest("simple_probe internals changed (%s: %s)" % (type(e).__name__, e))
        self.assertIsNotNone(forged, "no solvable instance in 64 tries")
        com, msgs, y, bm, yb, op = forged
        self.assertEqual(sp.plain_decision(w, c, x), 0)
        self.rejects(lambda: sp.verify_bit(w, c, z_claim, sp.BitProof(com, msgs, y, bm, yb, op, None),
                                           Transcript(b"bitforge"), k=k))
        op2 = L.OpeningProof(op.u, op.u_prox, op.columns, garbage_paths(len(op.columns), 5))
        self.rejects(lambda: sp.verify_bit(w, c, z_claim, sp.BitProof(com, msgs, y, bm, yb, op2, None),
                                           Transcript(b"bitforge"), k=k))


# =====================================================================================
# (b) double read: an attribute that answers differently on successive reads
# =====================================================================================
class FlipCommitment:
    """Looks like a ligero.Commitment.  ``queries`` answers 241 on the FIRST read (the
    policy check) and 0 on every later read (the opening code): the double-read case."""

    def __init__(self, com, first=241, later=0):
        self._c, self._first, self._later, self.reads = com, first, later, 0

    root = property(lambda self: self._c.root)
    m = property(lambda self: self._c.m)
    m1 = property(lambda self: self._c.m1)
    m2 = property(lambda self: self._c.m2)
    blowup = property(lambda self: self._c.blowup)
    n_cols = property(lambda self: self._c.blowup << self._c.m2)

    @property
    def queries(self):
        self.reads += 1
        return self._first if self.reads == 1 else self._later

    def to_bytes(self):
        return self._c.to_bytes()


class FlipList(list):
    """len() is honest the first time it is asked and 0 afterwards."""
    asked = 0

    def __len__(self):
        FlipList.asked += 1
        return list.__len__(self) if FlipList.asked == 1 else 0


class DoubleRead(Base):
    def test_double_read_objects_are_rejected(self):
        rng = np.random.default_rng(8)
        t0 = rng.integers(0, 100, size=1 << 8).astype(np.uint64)
        com, state = pcs.commit(t0)
        r = Transcript(b"pt").challenge_ext_vec(8)
        # the object: passes "int(com.queries) >= 241" on the first read, is 0 afterwards
        flip = FlipCommitment(com)
        self.assertTrue(int(flip.queries) >= 241 and flip.queries == 0 and flip.queries == 0)
        # an opening of ANY value that a verifier opening zero columns would take
        wrong = np.array([123, 456], dtype=U64)
        self.assertFalse(np.array_equal(wrong, np.asarray(pcs.evaluate(t0, r))))
        op0 = forge_zero_query_opening(zero_query_commitment(com), r, wrong, Transcript(b"dr"))
        kw = dict(min_queries=241, min_blowup=4)
        for first, later in ((241, 0), (241, 1), (0, 241), (241, 241)):
            self.assertIs(pcs.verify(FlipCommitment(com, first, later), r, wrong, op0, Transcript(b"dr"), **kw),
                          False)
        # the same object where a verifier takes a commitment from the prover
        self.rejects(lambda: CommittedTensor.for_verifier(FlipCommitment(com), 1, 256))
        self.rejects(lambda: L.pinned_commitment(FlipCommitment(com), 8))
        self.assertIs(L.check_params(FlipCommitment(com), 241, 4), False)
        self.assertIs(CommittedActivations(FlipCommitment(com), 1, 256).verify(r, wrong, op0, Transcript(b"dr")),
                      False)
        # ... and inside a range proof (helper commitment), strict and non-strict
        ten = CommittedTensor.commit(rng.integers(-128, 128, size=(4, 8)))
        tp = Transcript(b"dr2")
        ten.bind(tp)
        rp = RP.prove_range(ten.state, tp, bits=8)
        for name in ("com_mult", "com_h0", "com_h1"):
            bad = dataclasses.replace(rp, **{name: FlipCommitment(getattr(rp, name))})
            for kw2 in ({}, {"strict": False}):
                ver = CommittedTensor.for_verifier(ten.commitment, 4, 8)
                tv = Transcript(b"dr2")
                ver.bind(tv)
                self.rejects(lambda: RP.verify_range(ver.commitment, bad, tv, bits=8, **kw2),
                             "not allowed in a proof")
        # a list whose length changes between two reads
        hv, hop = pcs.open(state, r, Transcript(b"dr3"))
        n_open = len(hop.paths)
        FlipList.asked = 0
        fl = FlipList(hop.paths)
        self.assertTrue(len(fl) == n_open > 0 and len(fl) == 0)
        FlipList.asked = 0
        self.assertIs(pcs.verify(com, r, hv, dataclasses.replace(hop, paths=fl), Transcript(b"dr3"),
                                 min_queries=241, min_blowup=4), False)
        self.assertIs(pcs.verify(com, r, hv, hop, Transcript(b"dr3"), min_queries=241, min_blowup=4), True)
        # canon itself: what it returns never changes again
        with self.assertRaises(CanonError):
            canon(FlipCommitment(com))
        c2 = canon(com)
        self.assertTrue(c2 == com and c2 is not com and type(c2.queries) is int and type(c2.root) is bytes)


# =====================================================================================
# (c) round trip through canon + "one value replaced by a look-alike subclass"
# =====================================================================================
class IntSub(int):
    pass


class BytesSub(bytes):
    pass


class StrSub(str):
    pass


class FloatSub(float):
    pass


class ListSub(list):
    pass


class TupleSub(tuple):
    pass


class DictSub(dict):
    pass


class ArrSub(np.ndarray):
    pass


_LOOKALIKE = {int: IntSub, bytes: BytesSub, str: StrSub, float: FloatSub, list: ListSub,
              tuple: TupleSub, dict: DictSub}


def same(a, b):
    """Deep equality with exact types (the canonical copy must be THE SAME value)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
    if isinstance(a, dict):
        return list(a.keys()) == list(b.keys()) and all(same(a[k], b[k]) for k in a)
    if hasattr(a, "__dict__") and not isinstance(a, (type, types.FunctionType)):
        return same(vars(a), vars(b))
    return bool(a == b)


def _children(obj):
    """(setter-free) list of (key, child) pairs of a container or package object."""
    if type(obj) in (list, tuple):
        return list(enumerate(obj))
    if type(obj) is dict:
        return list(obj.items())
    if isinstance(obj, tuple):                                  # named tuple of the package
        return list(enumerate(tuple(obj)))
    if hasattr(obj, "__dict__") and type(obj).__module__.split(".")[0] == "zkprobe":
        return list(vars(obj).items())
    return []


def _replace_child(obj, key, new):
    """A shallow copy of obj with child ``key`` replaced."""
    if type(obj) is list:
        out = list(obj)
        out[key] = new
        return out
    if type(obj) is tuple:
        return obj[:key] + (new,) + obj[key + 1:]
    if type(obj) is dict:
        out = dict(obj)
        out[key] = new
        return out
    if isinstance(obj, tuple):                                  # named tuple
        vals = list(tuple(obj))
        vals[key] = new
        return type(obj)(*vals)
    out = copy.copy(obj)
    object.__setattr__(out, key, new)
    return out


def lookalikes(obj, path=()):
    """Yield (path, copy of obj) with ONE value replaced by a subclass instance that
    behaves exactly like the original (same value, same length, same iteration), or a
    package object replaced by a SimpleNamespace with the same attributes."""
    t = type(obj)
    if t in _LOOKALIKE:
        yield path + ("<%s>" % t.__name__,), _LOOKALIKE[t](obj)
    elif t is np.ndarray:
        yield path + ("<ndarray>",), obj.view(ArrSub)
    elif hasattr(obj, "__dict__") and t.__module__.split(".")[0] == "zkprobe" and not isinstance(obj, tuple):
        yield path + ("<namespace>",), types.SimpleNamespace(**vars(obj))
    for key, child in _children(obj):
        for p2, new_child in lookalikes(child, path + (key,)):
            yield p2, _replace_child(obj, key, new_child)


def pick(variants, cap):
    """At most ``cap`` variants, spread over the kinds of replaced value."""
    by_kind = {}
    for p, v in variants:
        by_kind.setdefault(p[-1], []).append((p, v))
    out, kinds = [], sorted(by_kind)
    i = 0
    while len(out) < cap and any(by_kind.values()):
        lst = by_kind[kinds[i % len(kinds)]]
        if lst:
            out.append(lst.pop((7 * len(out)) % len(lst)))
        i += 1
    return out


class RoundTrip(Base):
    """One entry per verifier: (objects received from the prover, verify(objects))."""
    CAP = 40            # look-alike variants tried per verifier

    def check(self, name, objs, verify, cap=None):
        """verify(objs) returns True / a claim on acceptance; raises VerificationError or
        returns False / None on rejection."""
        def accepted(o):
            try:
                res = verify(o)
            except VerificationError:
                return False
            if isinstance(res, tuple):
                res = res[0]
            return res is not False and res is not None
        self.assertTrue(accepted(objs), name + ": honest proof rejected")
        c = canon(objs)
        self.assertTrue(same(objs, c), name + ": canon changed the value")
        self.assertTrue(same(c, canon(c)), name + ": canon is not idempotent")
        self.assertTrue(accepted(c), name + ": canonical copy rejected")
        self.assertTrue(accepted(objs), name + ": the verifier modified the proof it was given")
        tried = 0
        # (``objs`` itself is this test's own tuple: the look-alikes are made inside its members)
        variants = [(path, objs[:i] + (bad,) + objs[i + 1:])
                    for i in range(len(objs)) for path, bad in lookalikes(objs[i], (i,))]
        for path, bad in pick(variants, self.CAP if cap is None else cap):
            tried += 1
            try:
                ok = accepted(bad)
            except Exception as e:                              # anything but a clean rejection
                self.fail("%s: %s made the verifier raise %s: %s" % (name, path, type(e).__name__, e))
            self.assertFalse(ok, "%s: look-alike at %s was ACCEPTED" % (name, path))
        self.assertGreater(tried, 0, name)
        RoundTrip.report.append((name, tried))

    report = []

    @classmethod
    def tearDownClass(cls):
        print("\n  round trip + look-alike rejection: %d verifiers, %d misreporting copies, all rejected"
              % (len(cls.report), sum(n for _, n in cls.report)))
        print("   " + ", ".join("%s (%d)" % r for r in cls.report))

    # ---- small shared instance
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.rng = rng
        cls.d, cls.n = 16, 16
        cls.prm = lwe.LweParams(n=cls.n, delta_bits=30)
        cls.S = lwe.keygen(rng, cls.prm)
        cls.w = rng.integers(-127, 128, size=cls.d).astype(np.int64)
        cls.pc = lwe.encrypt_probe(cls.w, cls.S, b"rt-seed", cls.prm, rng)
        cls.A = lwe.expand_matrix(cls.pc.seed, cls.d, cls.n)
        cls.pp = PCSParams(queries=24)                          # small PCS for speed

    def test_pcs_plain_and_masked(self):
        t = self.rng.integers(0, P, size=1 << 6, dtype=np.uint64)
        r = Transcript(b"pt").challenge_ext_vec(6)
        com, st = pcs.commit(t, self.pp)
        val, op = pcs.open(st, r, Transcript(b"o"))
        self.check("pcs.ligero.verify", (com, val, op),
                   lambda o: pcs.verify(o[0], r, o[1], o[2], Transcript(b"o"), min_queries=24, min_blowup=4))
        self.check("CommittedActivations.verify", (com, val, op),
                   lambda o: CommittedActivations.from_commitment(o[0], 4, 16, params=self.pp).verify(
                       r, o[1], o[2], Transcript(b"o")))
        comz, stz = zk.commit(t, self.pp)
        valz, opz = zk.open(stz, r, Transcript(b"o"))
        self.check("pcs.ligero_zk.verify", (comz, valz, opz),
                   lambda o: zk.verify(o[0], r, o[1], o[2], Transcript(b"o"), min_queries=24, min_blowup=4))
        w_row, w_col = g.eq_table(r[comz.m2:]), g.eq_table(r[:comz.m2])
        stz.opened = False
        vg, og = zp.pcs_open(stz, w_row, w_col, Transcript(b"g"))
        self.check("zkproof.pcs_verify", (comz, vg, og),
                   lambda o: zp.pcs_verify(o[0], w_row, w_col, o[1], o[2], Transcript(b"g")))

    def test_range_and_committed_tensor(self):
        X = self.rng.integers(-128, 128, size=(4, 8)).astype(np.int64)
        ten = CommittedTensor.commit(X, params=self.pp)
        tp = Transcript(b"c")
        ten.bind(tp)
        pt = Transcript(b"p").challenge_ext_vec(5)
        claim = EvalClaim("activations", pt, np.asarray(mle_eval(from_int(X.reshape(-1)), pt, base=True)))
        op = ten.discharge(claim)
        rp = RP.prove_range(ten.state, tp, bits=8)
        rp2 = RP.prove_range(ten.state, tp, bits=9, shift=-100)   # X - 100 in [-256, 256)

        def alice(o):
            com, opening, r1, r2 = o
            vt = CommittedTensor.for_verifier(com, 4, 8, pcs_params=self.pp)
            tv = Transcript(b"c")
            vt.bind(tv)
            vt.verify(claim, opening)
            vt.verify_range(r1, bits=8)
            return RP.verify_range(vt.commitment, r2, tv, bits=9, shift=-100, min_queries=24)
        self.check("CommittedTensor.verify + verify_range", (ten.commitment, op, rp, rp2), alice, cap=60)
        # the shift is part of the statement
        self.rejects(lambda: alice((ten.commitment, op, rp, dataclasses.replace(rp2, bits=8))))
        vt = CommittedTensor.for_verifier(ten.commitment, 4, 8, pcs_params=self.pp)
        tv = Transcript(b"c")
        vt.bind(tv)
        vt.verify(claim, op)
        vt.verify_range(rp, bits=8)
        self.rejects(lambda: RP.verify_range(vt.commitment, rp2, tv, bits=9, shift=-99, min_queries=24))

    def test_probe_run_with_stub(self):
        T, Tmax = 3, 4
        X = self.rng.integers(-128, 128, size=(Tmax, self.d)).astype(np.int64)
        ctx = ProbeContext.build(self.pc, self.prm, b"rt-nonce-0000000001", T=T, T_max=Tmax, pooling="sum")
        ct = lwe.eval_probe(self.A, self.pc.b, pooling.pool_sum(X, T))
        ps = TransparentActivations(X)
        proof, pl, opening, _ = prove_run(ctx, self.pc, X, ct, ps, Transcript(b"run"))

        def alice(o):
            com, ct_, proof_, pool_, opening_ = o
            vs = TransparentActivations.for_verifier(com, ctx)
            return verify_run(ctx, self.pc, ct_, proof_, pool_, vs, opening_, Transcript(b"run"))
        self.check("probe.verify_run (probe + pooling + stub)", (ps.commitment, ct, proof, pl, opening), alice)
        # the three verifiers of that run on their own (their claim arguments included)
        tp = Transcript(b"solo")
        pr, c1 = prove_probe(self.pc, self.A, pooling.pool_sum(X, T), ct, tp, context=ctx)
        pp, c2 = pooling.prove_pooled_claim(X, c1, tp, context=ctx)
        self.check("probe.verify_probe", (ct, pr),
                   lambda o: verify_probe(self.pc, self.A, o[0], o[1], Transcript(b"solo"), ctx))

        def pool_only(o):
            tv = Transcript(b"solo")
            verify_probe(self.pc, self.A, ct, pr, tv, ctx)
            return pooling.verify_pooled_claim(Tmax, self.d, o[0], o[1], tv, context=ctx)
        self.check("pooling.verify_pooled_claim", (c1, pp), pool_only)
        self.check("TransparentActivations.verify", (ps.commitment, c2, opening),
                   lambda o: TransparentActivations.for_verifier(o[0], ctx).verify(o[1], o[2]))
        x1 = X[0]
        ctn = lwe.eval_probe(self.A, self.pc.b, x1)
        prn, _ = prove_probe(self.pc, self.A, x1, ctn, Transcript(b"nc"))
        self.check("probe._verify_probe_nocontext", (ctn, prn),
                   lambda o: _verify_probe_nocontext(self.pc, self.A, o[0], o[1], Transcript(b"nc")))

    def test_meanpool(self):
        T = 5
        X = self.rng.integers(-128, 128, size=(T, self.d)).astype(np.int64)
        ctx = meanpool.mean_context(self.pc, self.prm, b"rt-nonce-0000000002", T)
        st = meanpool.commit_meanpool(X, pcs_params=self.pp)
        ct = lwe.eval_probe(self.A, self.pc.b, st["xbar"])
        proof = meanpool.prove_meanpool(self.pc, self.A, st, ct, Transcript(b"mp"), context=ctx)
        self.check("meanpool.verify_meanpool", (ct, proof),
                   lambda o: meanpool.verify_meanpool(self.pc, self.A, o[0], o[1], T, self.d, Transcript(b"mp"),
                                                      ctx, pcs_params=self.pp), cap=60)

    def test_delegate(self):
        x = self.rng.integers(-127, 128, size=self.d)
        ct = lwe.eval_probe(self.A, self.pc.b, x)
        ctx = ProbeContext.build(self.pc, self.prm, b"rt-nonce-0000000003")
        key = D.setup_delegation(self.A, self.pc.b)
        handle = D.verify_delegation_setup(self.pc, None, key.com)
        proof, _ = D.prove_probe_delegated(self.pc, self.A, x, ct, key, Transcript(b"d"), context=ctx)
        self.check("delegate.verify_probe_delegated", (ct, proof),
                   lambda o: D.verify_probe_delegated(self.pc, o[0], o[1], handle, Transcript(b"d"), ctx))
        self.check("delegate.verify_delegation_setup", (key.com,),
                   lambda o: D.verify_delegation_setup(self.pc, None, o[0]) is not None, cap=8)

    def test_zkproof_modes(self):
        T_rows, T = 4, 3
        X = self.rng.integers(-127, 128, size=(T_rows, self.d))
        ctx = ProbeContext.build(self.pc, self.prm, b"rt-nonce-0000000004", T=T, T_max=T_rows, pooling="sum")
        for mode, (me, mr) in (("transparent", (False, False)), ("masked-eval", (True, False)),
                               ("zk", (True, True))):
            proof, ct = zp.prove_zk_probe(self.pc, self.A, X, T, Transcript(b"z"), mask_eval=me,
                                          mask_rounds=mr, pcs_params=self.pp, context=ctx)
            self.check("zkproof.verify_zk_probe [%s]" % mode, (ct, proof),
                       lambda o: zp.verify_zk_probe(self.pc, self.A, T, T_rows, o[0], o[1], Transcript(b"z"),
                                                    ctx, mask_eval=me, mask_rounds=mr, pcs_params=self.pp),
                       cap=10)

    def test_toy_composition(self):
        rng = self.rng
        k0, k1, k2 = 16, 16, 4
        h0 = rng.integers(-4, 5, size=k0).astype(np.int64)
        W1 = rng.integers(-1, 2, size=(k1, k0)).astype(np.int64)
        W2 = rng.integers(-3, 4, size=(k2, k1)).astype(np.int64)
        nonce = b"rt-alice-nonce-00005"
        stmt, wit = ti.commit_model(h0, W1, W2, nonce=nonce, pcs_params=self.pp)
        ct = lwe.eval_probe(self.A, self.pc.b, wit.h1)
        proof = ti.prove_composition(stmt, wit, self.pc, self.A, ct, Transcript(b"t"))
        self.check("toy_inference.verify_composition", (stmt, ct, proof),
                   lambda o: ti.verify_composition(o[0], self.pc, self.A, o[1], o[2], Transcript(b"t"),
                                                   nonce, pcs_params=self.pp), cap=60)


if __name__ == "__main__":
    t0 = time.time()
    prog = unittest.main(verbosity=2, exit=False)
    ok = prog.result.wasSuccessful()
    print("test_hardening %s (%d tests, %d skipped, %.1f s)"
          % ("PASSED" if ok else "FAILED", prog.result.testsRun, len(prog.result.skipped), time.time() - t0))
    sys.exit(0 if ok else 1)
