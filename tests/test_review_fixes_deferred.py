"""Regression tests for the external review's findings on the deferred route
(B2, B3, B5, A5, A6, B6, E2, E3; see docs/DEFERRED.md section 7).

    PYTHONPATH=. python3 tests/test_review_fixes_deferred.py     (numpy only, toy sizes)
"""
import copy
import math
import os
import sys
import threading
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from zkprobe.field import P                                        # noqa: E402
from zkprobe.deferred import gc                                    # noqa: E402
from zkprobe.deferred import keyproof as kp                        # noqa: E402
from zkprobe.deferred import keys as K                             # noqa: E402
from zkprobe.deferred import proof as dp                           # noqa: E402
from zkprobe.deferred import protocol as PR                        # noqa: E402
from zkprobe.deferred.relation import build_relation               # noqa: E402
from test_deferred_e2e import World, D_TOY, REFUSED                # noqa: E402

U64 = np.uint64
DELTA = K.DELTA
M32 = 1 << 32


def _tv(q1, q2):
    return float(np.abs(q1 - q2).sum() / 2)


def _small_slot0(M, h_of_r, offset=0):
    """Exact distribution of  M_small analogue of the slot-0 phase:
    D r + (r-dependent shift h(r)) + U + offset mod p, p = M D + 1, D = M - 1,
    r uniform on [0, M), U uniform on [0, D)."""
    D = M - 1
    p = M * D + 1
    counts = np.bincount([(r * D + h_of_r(r) + u + offset) % p for r in range(M) for u in range(D)],
                         minlength=p)
    return counts / counts.sum(), p, D


class TestSlot0B2(unittest.TestCase):
    def test_review_exact_count(self):
        """B2: the review's enumeration, M = 16, shift (r mod 2)."""
        q, p, D = _small_slot0(16, lambda r: r % 2)
        counts = np.bincount([r * D + r % 2 + u for r in range(16) for u in range(D)], minlength=p)
        self.assertEqual(np.bincount(counts).tolist(), [8, 226, 7])
        self.assertAlmostEqual(_tv(q, np.full(p, 1 / p)), 0.0331950207469, places=12)
        self.assertAlmostEqual(_tv(q, np.roll(q, 1)), 0.0625, places=12)

    def test_bound_with_displacement_and_reduction_quotient(self):
        """The bound of keys.leakage_bounds (slot0_tv): TV <= 1/p + E_r|h(r)| / D for any
        r-dependent integer shift h, including a wrap quotient of the score."""
        rng = np.random.default_rng(5)
        for M in (8, 16, 32):
            D = M - 1
            for _ in range(20):
                H = int(rng.integers(0, 4))
                tab = rng.integers(-H, H + 1, size=M)          # <R, e''[:, 0]>, r-dependent
                s = int(rng.integers(-M // 2, M // 2))         # G s
                p = M * D + 1
                counts = np.bincount([(D * (s + r) + int(tab[r]) + u) % p for r in range(M) for u in range(D)],
                                     minlength=p)
                q = counts / counts.sum()
                # D (s + r) = D r' - j (mod p) with r' = (s + r) mod M, j = floor((s + r) / M)
                shift = [int(tab[r]) - (s + r) // M for r in range(M)]
                bound = 1 / p + np.mean(np.abs(shift)) / D
                self.assertLessEqual(_tv(q, np.full(p, 1 / p)), bound + 1e-12)

    def test_real_parameter_figure(self):
        lb = K.leakage_bounds(3584, K.preset("sec128"), error_bound=32)
        self.assertAlmostEqual(lb["slot0_tv"], 1 / P + 1025 / DELTA, places=20)
        self.assertLess(lb["slot0_tv"], 2.0 ** -21.9)


class TestAuthSlotsB3(unittest.TestCase):
    def test_review_example_carry_minus_one(self):
        """B3: zero noise, R_t = 1, D_c = 2^29, mu = 2^29: the reduction modulo p alone makes the
        carry -1 (payload still exact)."""
        h = (1 << 29) + (1 << 29)
        phase = (4 * DELTA * h) % P                       # nu = eta = 0
        v = (((phase + 2 * DELTA) % P) // DELTA) % M32     # the decoder adds 2 DELTA in F_p
        self.assertEqual(((4 * DELTA * (1 << 30) + 2 * DELTA) % P) // DELTA - 2, -1)
        self.assertEqual((v >> 2) % (1 << 30), h % (1 << 30))
        self.assertEqual((v & 3) - 2, -1)

    def test_observation_is_nu_plus_eta_minus_quotient(self):
        """For random h < 2^31, nu in [0, DELTA), |eta| <= B: v = 4 (h mod 2^30) + 2 +
        floor((nu + eta - j) / DELTA) with j = [h >= 2^30] (Python integers)."""
        rng = np.random.default_rng(3)
        B = 16974848
        for _ in range(4000):
            h = int(rng.integers(0, 1 << 31))
            nu = int(rng.integers(0, DELTA))
            if rng.random() < 0.3:
                nu = int(rng.choice([0, 1, DELTA - 1, DELTA - 2]))
            eta = int(rng.integers(-B, B + 1))
            if rng.random() < 0.3:
                eta = int(rng.choice([0, 1, -1]))
            phase = (4 * DELTA * h + nu + eta) % P
            v = (((phase + 2 * DELTA) % P) // DELTA) % M32     # the decoder adds 2 DELTA in F_p
            j = int(h >= 1 << 30)
            self.assertEqual(v, (4 * (h % (1 << 30)) + 2 + (nu + eta - j) // DELTA) % M32)

    def test_edge_pairing_formula_is_exact(self):
        """I(H ; H + nu) = sum_i H_b(F(i)) / D  <=  span / D, checked by brute force with a
        small D, for several distributions of H (protocol.shift_leak_bits uses D = DELTA)."""
        rng = np.random.default_rng(4)
        D = 61
        for _ in range(10):
            lo = int(rng.integers(-6, 1))
            vals = np.arange(lo, lo + int(rng.integers(1, 9)))
            pr = rng.random(vals.size)
            pr /= pr.sum()
            # brute force
            py = {}
            for hv, ph in zip(vals, pr):
                for nu in range(D):
                    py[hv + nu] = py.get(hv + nu, 0.0) + ph / D
            hy = -sum(v * math.log2(v) for v in py.values() if v > 0)
            mi = hy - math.log2(D)
            F = np.cumsum(pr)[:-1]
            F = F[(F > 0) & (F < 1)]
            formula = float((-(F * np.log2(F) + (1 - F) * np.log2(1 - F))).sum()) / D
            self.assertAlmostEqual(mi, formula, places=10)
            self.assertLessEqual(mi, (vals[-1] - vals[0]) / D + 1e-12)
        # protocol.shift_leak_bits on samples equals the formula at D = DELTA
        H = np.array([-3, -3, 0, 2, 2, 2, 5])
        F = np.array([2, 2, 2, 3, 3, 6, 6, 6]) / 7          # F(i) for i = -3 .. 4
        want = float((-(F * np.log2(F) + (1 - F) * np.log2(1 - F))).sum()) / DELTA
        self.assertAlmostEqual(PR.shift_leak_bits(H) / want, 1.0, places=12)

    def test_real_parameter_bounds(self):
        """The review's figures: 0.887 bit (d = 3584) and 1.012 bit (d = 4096) per ciphertext
        over 128 slots for any key with a valid key proof (errors up to 32), n = 3072."""
        prm = K.preset("sec128")
        b1 = K.leakage_bounds(3584, prm, error_bound=32)
        b2 = K.leakage_bounds(4096, prm, error_bound=32)
        self.assertEqual((b1["B"], b2["B"]), (14877696, 16974848))
        self.assertAlmostEqual(b1["auth_bits_per_ciphertext"], 0.88679, places=4)
        self.assertAlmostEqual(b2["auth_bits_per_ciphertext"], 1.01176, places=4)

    def test_measured_shifts_on_a_toy_run(self):
        """auth_shifts gives H = eta - j; the carries Alice observes are floor((nu + H) / DELTA)."""
        prm = K.preset("toy")
        rng = np.random.default_rng(11)
        w = rng.integers(-127, 128, size=16)
        sk, pk = K.keygen(w, prm, rng, seed=b"\x05" * 32, keep_errors=True)
        bob = PR.Bob._without_key_proof(pk, prm, rng=rng)
        alice = PR.Alice(sk, pk, rng=rng)
        X = rng.integers(-128, 128, size=(64, 16))
        cts, wit = bob.phase1(X)
        H = PR.auth_shifts(sk, pk, wit)
        nu = (wit.nu.astype(np.int64) << np.arange(32, dtype=np.int64)).sum(axis=-1)
        _, _, _, carries = alice.decode_slots(cts, np.zeros(64, dtype=np.int64))
        self.assertTrue(((nu + H) // DELTA == carries.reshape(64, -1)).all())
        j = PR.auth_shifts(sk, pk, wit) - PR.slot_noise(sk, pk, wit)[:, 1:]
        self.assertTrue(set(np.unique(j).tolist()) <= {-1, 0})
        self.assertTrue((j != 0).any())                  # the quotient does occur


class TestOutputCommitmentsB5(unittest.TestCase):
    def setUp(self):
        prm = K.preset("toy")
        rng = np.random.default_rng(2)
        w = rng.integers(-127, 128, size=16)
        sk, pk = K.keygen(w, prm, rng, seed=b"\x06" * 32)
        self.bob = PR.Bob._without_key_proof(pk, prm, rng=rng)
        self.alice = PR.Alice(sk, pk, rng=rng)
        self.X = rng.integers(-128, 128, size=(6, 16))
        self.cts, _ = self.bob.phase1(self.X)
        self.scores = self.X @ w

    def test_full_length_and_domain_separated(self):
        msg, st = self.alice.garble_unverified(self.cts, self.scores)
        self.assertEqual(msg.out_hashes.shape, (6, 2, gc.OUT_WORDS))
        self.assertEqual(gc.OUT_WORDS * 64, 256)
        lab = st.root0[:1]
        c = gc.output_commit(msg.session, np.zeros(1, dtype=U64), lab)
        h = gc.hash_labels(msg.session, gc.tweak(gc.KIND_OUTPUT, np.zeros(1, dtype=U64)), lab)
        self.assertFalse((c[..., :2] == h).all())        # not the gate hash
        reply = self.bob.phase2(msg)
        self.assertTrue(reply.ok.all())
        self.assertEqual(self.alice.decode(st, reply).tolist(), [1] * 6)

    def test_upper_words_are_checked(self):
        """A change in words 2..3 (outside any 128-bit truncation) makes Bob abort."""
        msg, st = self.alice.garble_unverified(self.cts, self.scores)
        msg.out_hashes[2, :, 3] ^= U64(1)
        reply = self.bob.phase2(msg)
        self.assertEqual(reply.ok.tolist(), [i != 2 for i in range(6)])

    def test_old_short_hashes_are_refused(self):
        msg, _ = self.alice.garble_unverified(self.cts, self.scores)
        bad = copy.copy(msg)
        bad.out_hashes = np.ascontiguousarray(msg.out_hashes[..., :2])
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(bad)


class TestWeightRangeA5(unittest.TestCase):
    def test_bounds_use_the_proven_range(self):
        prm = K.preset("sec128")
        for d in (64, 3584, 4096, 8191):
            b = K.bounds(d, prm)
            pb = kp.proven_bounds(d, prm)
            self.assertEqual(b["score_max"], pb["score_max"])
            self.assertEqual(b["score_max"], d * 128 * 128)
            self.assertTrue(pb["score_ok"])
        # the review's case: d = 8192 passed the old bounds and failed the proven check
        with self.assertRaises(ValueError):
            K.bounds(8192, prm)
        self.assertFalse(kp.proven_bounds(8192, prm)["score_ok"])

    def test_extreme_proven_score_is_compared_exactly(self):
        """All w = x = -128 (allowed by the key proof, refused by keygen) gives the score
        d * 128 * 128 = score_max: a threshold clamped to t_max = score_max + 1 still says 0,
        t = score_max says 1 (plain arithmetic of the comparison, G = 8)."""
        prm = K.preset("toy")
        d = 64
        b = K.bounds(d, prm)
        s = d * 128 * 128
        self.assertEqual(s, b["score_max"])
        G = prm.guard
        for t, want in ((b["t_max"], 0), (s, 1), (10 ** 12, 0), (-(10 ** 12), 1)):
            tc = max(-b["t_max"], min(b["t_max"], t))
            for carry in (-1, 0, 1):
                for r in (0, 1, M32 - 1, 12345):
                    z = (G * s + r + carry) % M32
                    uA = (z - G * tc + G // 2) % M32
                    self.assertEqual(int(((uA - r) % M32) >> 31 == 0), want)

    def test_keygen_keeps_the_honest_range(self):
        with self.assertRaises(ValueError):
            K.keygen(np.full(8, -128), K.preset("toy"), np.random.default_rng(0))


class TestIntegerInputsE2(unittest.TestCase):
    def test_keygen_refuses_extreme_and_non_integer_weights(self):
        prm = K.preset("toy")
        rng = np.random.default_rng(0)
        for w in (np.array([0, -2 ** 63], dtype=np.int64), np.array([2 ** 63 + 5], dtype=np.uint64),
                  np.array([0.5, 1.0]), np.array([True, False]), np.array([1 << 40])):
            with self.assertRaises(ValueError):
                K.keygen(w, prm, rng)
        err = np.zeros((8 + prm.m_rows + K.WIRES, K.SLOTS), dtype=np.int64)
        err[0, 0] = -2 ** 63
        with self.assertRaises(ValueError):
            K.keygen(np.zeros(8, dtype=np.int64), prm, rng, errors=err)


class TestSingleUseStateA6E3(unittest.TestCase):
    def setUp(self):
        prm = K.preset("toy")
        rng = np.random.default_rng(8)
        w = rng.integers(-127, 128, size=16)
        sk, pk = K.keygen(w, prm, rng, seed=b"\x07" * 32)
        self.pk, self.prm = pk, prm
        self.bob = PR.Bob._without_key_proof(pk, prm, rng=rng)
        self.alice = PR.Alice(sk, pk, rng=rng)
        X = rng.integers(-128, 128, size=(5, 16))
        self.cts, _ = self.bob.phase1(X)
        self.thr = X @ w

    def test_masks_forgotten_replay_record_kept(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        self.assertEqual(self.bob.stored_bytes_each(), 484)
        self.assertEqual(self.bob.held_bytes_each(), 576)
        self.assertTrue(self.bob.phase2(msg).ok.all())
        for cid in self.cts.ids:
            self.assertNotIn(cid, self.bob.store)
            self.assertNotIn(cid, self.bob.group)
            self.assertIn(cid, self.bob.used)
        with self.assertRaisesRegex(PR.ProtocolError, "already evaluated"):
            self.bob.phase2(msg)

    def test_concurrent_phase2_evaluates_once(self):
        msg, _ = self.alice.garble_unverified(self.cts, self.thr)
        barrier = threading.Barrier(6)
        results = []

        def run():
            barrier.wait()
            try:
                self.bob.phase2(copy.deepcopy(msg))
                results.append("ok")
            except PR.ProtocolError:
                results.append("refused")
        th = [threading.Thread(target=run) for _ in range(6)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        self.assertEqual(sorted(results), ["ok"] + ["refused"] * 5)

    def test_expected_d_is_pinned_first(self):
        with self.assertRaisesRegex(ValueError, "dimension"):
            K.receive_public_key(self.pk, self.prm, expected_d=17)
        bad = copy.copy(self.pk)
        bad.bodies = None                     # would fail validate(); the dimension check comes first
        with self.assertRaisesRegex(ValueError, "dimension"):
            K.receive_public_key(bad, self.prm, expected_d=17)
        self.assertEqual(K.receive_public_key(self.pk, self.prm, expected_d=16).d, 16)

    def test_session_accept_concurrently_accepts_once(self):
        wd = World(seed=21)
        X, _ = wd.data(3)
        sub = wd.honest(X)
        barrier = threading.Barrier(3)
        results = []

        def run():
            barrier.wait()
            try:
                wd.alice.accept(copy.deepcopy(sub))
                results.append("ok")
            except REFUSED:
                results.append("refused")
        th = [threading.Thread(target=run) for _ in range(3)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        self.assertEqual(sorted(results), ["ok", "refused", "refused"])

    def test_session_bob_pins_dimension(self):
        wd = World(seed=22)
        with self.assertRaises(REFUSED):
            type(wd.bob)(wd.alice.public_key, wd.key_proof, wd.prm, "toy-model", "L20",
                         key_proof_params=kp.KeyProofParams(queries=24), expected_d=D_TOY + 1)


class TestIndependentMasksB6(unittest.TestCase):
    def test_equal_masks_refused(self):
        prm = K.preset("toy")
        rng = np.random.default_rng(1)
        w = rng.integers(-127, 128, size=16)
        sk, pk = K.keygen(w, prm, rng, seed=b"\x08" * 32)
        bob = PR.Bob._without_key_proof(pk, prm, rng=rng)
        X = rng.integers(-128, 128, size=(2, 16))
        cts, wit = bob.phase1(X)
        rel = build_relation(bob.pk)
        params = dp.DeferredParams(queries=24, mask_x=True)
        m = dp.new_x_mask(rel)
        tails = [rel.tail(*wit.one(i)[1:]) for i in range(2)]
        outs = np.concatenate([cts.a, cts.b], axis=1)
        from zkprobe.transcript import Transcript
        with self.assertRaisesRegex(ValueError, "equal"):
            dp.prove_deferred_batch(rel, [b"c0", b"c1"], [X[0], X[1]], tails, Transcript(b"t"),
                                    outs=list(outs), x_masks=[m, m.copy()], params=params)


if __name__ == "__main__":
    unittest.main()
