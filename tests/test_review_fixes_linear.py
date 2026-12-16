"""Regression tests for the external review findings on the linear proofs, the range
proof, mean pooling, LWE evaluation and the activation stand-in (A1, A4, A10, A11, A12,
E2, E7).  The zkproof / simple_probe parts live in tests/test_zkproof.py (TestReviewFixes)
and tests/test_simple_probe.py (test_review_*).  Run:
    PYTHONPATH=. python3 tests/test_review_fixes_linear.py
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, meanpool, rangeproof                      # noqa: E402
from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.inference_stub import TransparentActivations          # noqa: E402
from zkprobe.pcs import ligero, ligero_zk                          # noqa: E402
from zkprobe.probe import (ProbeContext, prove_probe, verify_probe, prove_run)  # noqa: E402
from zkprobe.transcript import Transcript                          # noqa: E402

NONCE = b"review-fix-nonce-0001"


def _inst(d=8, n=16, seed=4):
    rng = np.random.default_rng(seed)
    prm = lwe.LweParams(n=n, delta_bits=30)
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(w, S, b"s" * 32, prm, rng)
    return rng, prm, S, w, pc, lwe.expand_matrix(pc.seed, d, n)


class PoleTranscript(Transcript):
    """Returns a table value as the first challenge after the multiplicity commitment."""

    def __init__(self, label, pole):
        super().__init__(label)
        self._armed, self._pole = False, pole

    def absorb(self, label, data):
        if label == "range/com_mult":
            self._armed = True
        return super().absorb(label, data)

    def challenge_ext(self):
        v = super().challenge_ext()
        if self._armed:
            self._armed = False
            return np.array([self._pole % P, 0], dtype=np.uint64)
        return v


class TestRangeProofPoles(unittest.TestCase):
    """A11: the public side's poles are refused explicitly (e_inv maps 0 to 0)."""

    def test_alpha_is_pole(self):
        for b in (1, 4, 8):
            h = 1 << (b - 1)
            for v in (-h, -1, 0, h - 1):
                self.assertTrue(rangeproof.alpha_is_pole(np.array([v % P, 0], dtype=np.uint64), b))
            for v in (h, -h - 1):
                self.assertFalse(rangeproof.alpha_is_pole(np.array([v % P, 0], dtype=np.uint64), b))
            self.assertFalse(rangeproof.alpha_is_pole(np.array([0, 1], dtype=np.uint64), b))

    def test_pole_challenge_rejected(self):
        X = np.random.default_rng(1).integers(-128, 128, size=64).astype(np.int64)
        com, st = ligero.commit(X)
        proof = rangeproof.prove_range(st, Transcript(b"r"), bits=8)
        rangeproof.verify_range(com, proof, Transcript(b"r"), bits=8)
        with self.assertRaises(VerificationError):
            rangeproof.verify_range(com, proof, PoleTranscript(b"r", 5), bits=8)
        with self.assertRaises(ValueError):                         # the honest prover aborts
            rangeproof.prove_range(st, PoleTranscript(b"r", -3), bits=8)
        with self.assertRaises(ValueError):                         # checked before any table
            rangeproof.prove_range(st, Transcript(b"r"), bits=rangeproof.MAX_BITS + 1)


class TestSizeCaps(unittest.TestCase):
    """A12: the mean-pooling cap is derived from the range-proof backend."""

    def test_meanpool_cap(self):
        self.assertLessEqual(meanpool.rem_bits(meanpool.T_MAX), rangeproof.MAX_BITS)
        self.assertGreater(meanpool.rem_bits(meanpool.T_MAX + 1), rangeproof.MAX_BITS)
        _rng, prm, _S, _w, pc, A = _inst()
        with self.assertRaises(VerificationError):                  # refused before any table
            meanpool._verify_meanpool_nocontext(pc, A, None, None, meanpool.T_MAX + 1, pc.d,
                                                Transcript(b"m"))


class TestEvalProbeIntegers(unittest.TestCase):
    """E2: extrema checked in the source representation before any cast."""

    def test_eval_probe_inputs(self):
        _rng, _prm, _S, _w, pc, A = _inst()
        x = np.zeros(pc.d, dtype=np.int64)
        lwe.eval_probe(A, pc.b, x)
        bad = x.copy()
        bad[0] = np.iinfo(np.int64).min                             # abs() of this stays negative
        for arr in (bad, np.full(pc.d, 2 ** 64 - 1, dtype=np.uint64), x.astype(np.float64) + 0.5,
                    np.full(pc.d, 1 << 17, dtype=np.int64), np.full(pc.d, -(1 << 17), dtype=np.int64)):
            with self.assertRaises(ValueError):
                lwe.eval_probe(A, pc.b, arr)
        lwe.eval_probe(A, pc.b, np.full(pc.d, (1 << 17) - 1, dtype=np.int64))


class TestStricterBits(unittest.TestCase):
    """E7: a stricter local width is not widened to the context's quant_bits."""

    def test_bits_kept(self):
        _rng, prm, _S, _w, pc, _A = _inst()
        ctx = ProbeContext.build(pc, prm, NONCE)                    # quant_bits 8
        x = np.zeros(pc.d, dtype=np.int64)
        x[0] = 100                                                  # 8-bit, not 6-bit
        com = TransparentActivations(x).commitment
        v = TransparentActivations.for_verifier(com, ctx, bits=6)
        self.assertEqual(v.bits, 6)
        self.assertEqual(TransparentActivations.for_verifier(com, ctx).bits, 8)
        with self.assertRaises(VerificationError):
            TransparentActivations.for_verifier(com, ctx, bits=9)
        for b in (True, 6.5, 0):
            with self.assertRaises(VerificationError):
                TransparentActivations.for_verifier(com, ctx, bits=b)


class TestProbeHeader(unittest.TestCase):
    """A4 (probe.py): the claim's label is in the header; A1: an unpooled run takes one vector."""

    def test_poly_id_bound(self):
        _rng, prm, _S, _w, pc, A = _inst()
        ctx = ProbeContext.build(pc, prm, NONCE)
        x = np.arange(pc.d, dtype=np.int64) - 4
        ct = lwe.eval_probe(A, pc.b, x)
        proof, _ = prove_probe(pc, A, x, ct, Transcript(b"p"), poly_id="layer3", context=ctx)
        verify_probe(pc, A, ct, proof, Transcript(b"p"), ctx, poly_id="layer3")
        with self.assertRaises(VerificationError):
            verify_probe(pc, A, ct, proof, Transcript(b"p"), ctx, poly_id="layer4")
        with self.assertRaises(ValueError):                         # floats are not activations
            prove_probe(pc, A, x.astype(np.float64), ct, Transcript(b"p"), context=ctx)

    def test_prove_run_unpooled_needs_a_vector(self):
        _rng, prm, _S, _w, pc, A = _inst()
        ctx = ProbeContext.build(pc, prm, NONCE)
        X = np.ones((2, pc.d), dtype=np.int64)
        ct = lwe.eval_probe(A, pc.b, X.sum(0))
        with self.assertRaises(ValueError):
            prove_run(ctx, pc, X, ct, TransparentActivations(X), Transcript(b"r"), A=A)


class TestPcsDefaultPolicy(unittest.TestCase):
    """A10: the public verify entry points default to the scheme parameters."""

    def test_defaults(self):
        v = np.arange(1 << 10, dtype=np.uint64)
        r = Transcript(b"pt").challenge_ext_vec(10)
        for backend in (ligero, ligero_zk):
            weak, st = backend.commit(v, ligero.PCSParams(blowup=2, queries=8))
            val, op = backend.open(st, r, Transcript(b"o"))
            self.assertFalse(backend.verify(weak, r, val, op, Transcript(b"o")), backend.__name__)
            self.assertTrue(backend.verify(weak, r, val, op, Transcript(b"o"), min_queries=8,
                                           min_blowup=2), backend.__name__)
        self.assertEqual((ligero.VERIFIER_MIN_QUERIES, ligero.VERIFIER_MIN_BLOWUP),
                         (ligero.DEFAULT_QUERIES, ligero.DEFAULT_BLOWUP))


if __name__ == "__main__":
    unittest.main(verbosity=2)
