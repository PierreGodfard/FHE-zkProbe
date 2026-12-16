"""Regression tests for the follow-up review of the deferred route (B2, B3, B4,
A12 / F07, F01, F02, F04, F15, F18; see docs/DEFERRED.md section 7.2).

    PYTHONPATH=. python3 tests/test_deferred_fix2.py     (numpy only, toy sizes)
"""
import math
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from zkprobe.field import P                                        # noqa: E402
from zkprobe.deferred import keyproof as kp                        # noqa: E402
from zkprobe.deferred import keys as K                             # noqa: E402
from zkprobe.deferred import proof as dp                           # noqa: E402
from zkprobe.deferred import protocol as PR                        # noqa: E402
from zkprobe.deferred.relation import build_relation               # noqa: E402

DELTA = K.DELTA


def _H(probs):
    return -sum(float(q) * math.log2(float(q)) for q in probs if q)


def _mi(joint):
    """I(A; B) in bits for a dict {(a, b): Fraction}."""
    pa, pb = {}, {}
    for (a, b), q in joint.items():
        pa[a] = pa.get(a, 0) + q
        pb[b] = pb.get(b, 0) + q
    return _H(pa.values()) + _H(pb.values()) - _H(joint.values())


class TestLeakageBoundsF04(unittest.TestCase):
    prm = K.preset("sec128")

    def test_error_bound_from_the_key_proof_policy(self):
        lb = K.leakage_bounds(3584, self.prm, key_proof_params=kp.KeyProofParams())
        self.assertEqual(lb["error_bound"], 32)
        self.assertEqual(lb["B"], 14877696)
        self.assertAlmostEqual(lb["auth_bits_per_ciphertext"], 0.8867798152, places=9)
        self.assertAlmostEqual(lb["slot0_tv"], 2.3865141e-7, places=13)
        # eight error bits allow -128: the figure is four times larger
        lb8 = K.leakage_bounds(3584, self.prm, key_proof_params=kp.KeyProofParams(error_bits=8))
        self.assertEqual(lb8["error_bound"], 128)
        self.assertAlmostEqual(lb8["auth_bits_per_ciphertext"], 3.5471, places=4)
        # the default is the honest-key figure and says so
        hon = K.leakage_bounds(3584, self.prm)
        self.assertEqual(hon["error_bound"], 20)
        self.assertIn("honest", hon["error_bound_source"])
        self.assertAlmostEqual(hon["auth_bits_per_ciphertext"], 0.5542373957, places=9)
        self.assertIn("joint view", lb["covers"])

    def test_inputs_checked_exactly(self):
        for kw in ({"error_bound": -1}, {"error_bound": True}, {"error_bound": 32.0},
                   {"error_bound": np.int64(32)}, {"x_bound": 0},
                   {"error_bound": 32, "key_proof_params": kp.KeyProofParams()}):
            with self.assertRaises(ValueError, msg=str(kw)):
                K.leakage_bounds(3584, self.prm, **kw)
        for d in (0, -5, 3584.0, np.int64(3584), True):
            with self.assertRaises(ValueError):
                K.leakage_bounds(d, self.prm, error_bound=32)
        with self.assertRaises(ValueError):          # span above DELTA
            K.leakage_bounds(3584, self.prm, error_bound=1 << 20)


class TestSlot0IsMarginalF01(unittest.TestCase):
    def test_given_R_the_phase_is_far_from_uniform(self):
        """Small analogue (M = 2^6, p_s = M D + 1, D = M - 1): averaged over a
        fresh r the slot-0 phase is close to uniform; for a FIXED r only the
        low pad varies, D of the p_s points are hit, TV = 1 - D / p_s (with the
        real sizes 1 - DELTA / p = 0.99999999976...)."""
        M = 1 << 6
        D = M - 1
        ps = M * D + 1
        shift = lambda r: (r & 1)                     # an r-dependent unit displacement
        marg = np.zeros(ps)
        for r in range(M):
            for u in range(D):
                marg[(D * r + u + shift(r)) % ps] += 1.0 / (M * D)
        tv_marg = 0.5 * np.abs(marg - 1.0 / ps).sum()
        self.assertLessEqual(tv_marg, 1.0 / ps + 1.0 / D + 1e-12)   # 1/p + E_r|h| / D
        cond = np.zeros(ps)
        for u in range(D):
            cond[(D * 5 + u + shift(5)) % ps] += 1.0 / D
        tv_cond = 0.5 * np.abs(cond - 1.0 / ps).sum()
        self.assertAlmostEqual(tv_cond, 1 - D / ps, places=12)
        self.assertAlmostEqual(1 - DELTA / P, 0.9999999997671694, places=15)


class TestLowPartDependsOnPayloadF02(unittest.TestCase):
    def test_dependence_and_conditional_bound(self):
        """Small exact model of one authentication slot: chunk of b bits,
        R uniform, mu uniform, y = (R Dc + mu) mod 2^b, j = [R Dc + mu >= 2^b],
        H = eta(R) - j, l = nu + H with nu uniform on [0, Dl).  The payload y is
        uniform but I(y; l) > 0 (the reviewer's F02); I(l; R | y) is still at most
        span / Dl, the conditional statement docs/DEFERRED.md 7.2.3 now makes."""
        b, Dc, Dl = 4, 1 << 3, 64
        eta = {0: 0, 1: 3}                            # Alice-chosen noise depending on R
        joint_yl, joint_by_y = {}, {}
        for R in (0, 1):
            for mu in range(1 << b):
                h = R * Dc + mu
                y, j = h % (1 << b), int(h >= (1 << b))
                H = eta[R] - j
                for nu in range(Dl):
                    q = Fraction(1, 2 * (1 << b) * Dl)
                    key = (y, nu + H)
                    joint_yl[key] = joint_yl.get(key, 0) + q
                    joint_by_y.setdefault(y, {})
                    k2 = (R, nu + H)
                    joint_by_y[y][k2] = joint_by_y[y].get(k2, 0) + q
        self.assertGreater(_mi(joint_yl), 0.0)
        span = max(eta.values()) - (min(eta.values()) - 1)
        for y, jt in joint_by_y.items():
            tot = sum(jt.values())
            cond = {k: v / tot for k, v in jt.items()}
            self.assertLessEqual(_mi(cond), span / Dl + 1e-12)
        # uniform payload
        py = {}
        for (y, _), q in joint_yl.items():
            py[y] = py.get(y, 0) + q
        self.assertTrue(all(v == Fraction(1, 1 << b) for v in py.values()))


class TestShiftLeakBitsF18(unittest.TestCase):
    def test_span_condition(self):
        with self.assertRaises(ValueError):
            PR.shift_leak_bits(np.array([0, 2 * DELTA]))          # was 2.0 bits, truth 1 bit
        self.assertAlmostEqual(PR.shift_leak_bits(np.array([0, DELTA])), 1.0, places=12)
        for bad in (np.array([], dtype=np.int64), np.array([0.0, 1.0]), np.array([True, False])):
            with self.assertRaises(ValueError):
                PR.shift_leak_bits(bad)
        hi = np.array([(1 << 64) - 1, (1 << 64) - 2], dtype=np.uint64)
        self.assertGreater(PR.shift_leak_bits(hi), 0.0)            # uint64 near the top, exact
        self.assertEqual(PR.shift_leak_bits(np.array([7, 7])), 0.0)


class TestLayoutMatchesBackendF07(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prm = K.preset("toy")
        rng = np.random.default_rng(3)
        _, pk = K.keygen(rng.integers(-127, 128, size=16), prm, rng, seed=b"\x07" * 32)
        cls.key = dp.prepare(build_relation(pk))

    def test_blowup_and_queries(self):
        dp.make_layout(self.key, 1, dp.DeferredParams(blowup=64))
        for prm in (dp.DeferredParams(blowup=128), dp.DeferredParams(queries=1 << 32),
                    dp.DeferredParams(queries=0), dp.DeferredParams(blowup=6)):
            self.assertFalse(dp.pcs_params_ok(prm.blowup, prm.queries))
            with self.assertRaises(ValueError):
                dp.make_layout(self.key, 1, prm)
        self.assertTrue(dp.pcs_params_ok(64, (1 << 32) - 1))

    def test_query_count_exact(self):
        dp.make_layout(self.key, np.int64(2), dp.DeferredParams())
        for Q in (1.9, "2", None):
            with self.assertRaises(ValueError):
                dp.make_layout(self.key, Q, dp.DeferredParams())


class TestNoNarrowingF15(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prm = K.preset("toy")
        rng = np.random.default_rng(4)
        cls.w = rng.integers(-127, 128, size=16)
        cls.sk, cls.pk = K.keygen(cls.w, prm, rng, seed=b"\x08" * 32)
        cls.bob = PR.Bob._without_key_proof(cls.pk, prm, rng=rng)
        cls.alice = PR.Alice(cls.sk, cls.pk, rng=rng)
        cls.rng = rng

    def test_activations(self):
        X = np.zeros((2, 16), dtype=np.uint64)
        X[0, 0] = np.uint64((1 << 64) - 1)                    # astype(int64) would read -1
        with self.assertRaises(ValueError):
            self.bob.phase1(X)
        Xf = np.zeros((2, 16))
        Xf[1, 3] = 1.9                                        # astype(int64) would read 1
        with self.assertRaises(ValueError):
            self.bob.phase1(Xf)
        for bad in (np.zeros((2, 16), dtype=bool), np.full((2, 16), np.nan)):
            with self.assertRaises(ValueError):
                self.bob.phase1(bad)
        cts, _ = self.bob.phase1(np.full((2, 16), 3.0))        # integral floats are fine
        self.assertEqual(cts.a.shape[0], 2)

    def test_sizes_and_thresholds(self):
        X = self.rng.integers(-128, 128, size=(3, 16))
        for sizes in ([1.9, 1.1], [2.0, 1.5], np.array([1, (1 << 64) - 1], dtype=np.uint64), [3, 0]):
            with self.assertRaises(ValueError):
                self.bob.phase1(X, sizes)
        cts, _ = self.bob.phase1(X, [2, 1])
        with self.assertRaises(PR.ProtocolError):
            self.alice.garble_unverified(cts, np.array([0, 0, (1 << 64) - 1], dtype=np.uint64), [2, 1])
        with self.assertRaises(PR.ProtocolError):
            self.alice.garble_unverified(cts, [0.5, 0, 0], [2, 1])
        dec, _, _, _ = PR.run_unverified(self.alice, self.bob, cts, np.array([0, 0, 0], dtype=np.uint64), [2, 1])
        s = X @ self.w
        self.assertEqual(list(dec), list(PR.plain_decisions(s, 0, [2, 1])))

    def test_dimension_pinned_before_the_copy(self):
        prm = K.preset("toy")
        bad = K.PublicKey(seed=self.pk.seed, d=self.pk.d, params=prm, bodies=object())
        with self.assertRaises(ValueError) as cm:            # the copy would fail differently
            K.receive_public_key(bad, prm, expected_d=self.pk.d + 1)
        self.assertIn("dimension", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            K.receive_public_key(bad, prm, expected_d=self.pk.d)
        self.assertIn("bodies", str(cm.exception))
        self.assertEqual(K.receive_public_key(self.pk, prm, expected_d=self.pk.d).d, self.pk.d)


if __name__ == "__main__":
    unittest.main()
