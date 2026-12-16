"""Tests for the encryption and garbled-circuit layer of zkprobe/deferred
(keys, relation, gc, protocol): numpy only, fast.
Run: PYTHONPATH=. python3 tests/test_deferred.py

Bob verifies Alice's key proof (zkprobe/deferred/keyproof.py, 24 PCS queries at
test size) whenever a key can have one; the tests with errors far beyond the
proven range use the test-only door Bob._without_key_proof.

Bob's zero-knowledge proof (zkprobe/deferred/proof.py) is NOT exercised here:
these tests garble with Alice.garble_unverified, which checks no proof, and
Relation.check_witness (a plain check of the same statement) shows where the
proof would refuse.  The two parties' real entry points (session.py: Alice
garbles only for ciphertexts whose proof she verified) are tested in
tests/test_deferred_e2e.py, where the forgeries below fail at verification.
"""
import copy
import math
import unittest

import numpy as np

from zkprobe.errors import VerificationError
from zkprobe.field import P
from zkprobe.deferred import gc
from zkprobe.deferred import keyproof as KP
from zkprobe.deferred import keys as K
from zkprobe.deferred import protocol as PR
from zkprobe.deferred.relation import build_relation

U64 = np.uint64
DELTA = K.DELTA
D_TOY = 64


KPP = KP.KeyProofParams(queries=24)             # Alice's key proof at test size (speed, not security)
_KEY_PROOFS = {}                                # digest of the public key -> its proof (keys are deterministic)


def _key_proof(sk, pk, w):
    dg = pk.digest()
    if dg not in _KEY_PROOFS:
        _KEY_PROOFS[dg] = KP.prove_key(sk, pk, w, params=KPP)
    return _KEY_PROOFS[dg]


def _setup(seed=1, params=None, errors=None, keep_errors=True, d=D_TOY):
    """Alice's key and both parties.  Bob verifies Alice's key proof, as he must,
    except for the keys that cannot have one: the worst-case tests use errors far
    beyond the range the proof allows (params / errors given), and go through the
    test-only door Bob._without_key_proof."""
    rng = np.random.default_rng(seed)
    prm = params or K.preset("toy")
    w = rng.integers(-prm.w_bound, prm.w_bound + 1, size=d)
    sk, pk = K.keygen(w, prm, rng, seed=bytes([seed]) * 32, keep_errors=keep_errors, errors=errors)
    if params is None and errors is None:
        bob = PR.Bob(pk, _key_proof(sk, pk, w), prm, key_proof_params=KPP, expected_d=d, rng=rng)
    else:
        bob = PR.Bob._without_key_proof(pk, rng=rng)
    return rng, w, sk, pk, bob, PR.Alice(sk, pk, rng=rng)


def _clone(bob):
    """A second Bob with the same key and the same stored masks (a cheating copy)."""
    b = PR.Bob._without_key_proof(bob.pk, rng=np.random.default_rng(99))
    b.store = {k: (r, mu.copy()) for k, (r, mu) in bob.store.items()}
    b.group = dict(bob.group)
    b.used = set(bob.used)
    return b


def _rename(bob, old_ids, new_ids):
    """A cheating Bob files his masks under the names of modified ciphertexts."""
    for old, new in zip(old_ids, new_ids):
        bob.store[new] = bob.store[old]
        bob.group[new] = bob.group[old]


def _out(cts, i):
    return np.concatenate([cts.a[i], cts.b[i]])


class TestArithmetic(unittest.TestCase):
    def test_small_dot_matches_python_integers(self):
        rng = np.random.default_rng(0)
        M = rng.integers(0, P, size=(50, 7), dtype=np.uint64)
        M[0, 0], M[1, 1] = U64(P - 1), U64(0)
        for lo, hi in ((-128, 128), (0, 2), (-(1 << 20), 1 << 20)):     # the last one needs 16-bit limbs
            W = rng.integers(lo, hi, size=(5, 50))
            ref = (W.astype(object) @ M.astype(object)) % P
            self.assertTrue((K.small_dot(W, M).astype(object) == ref).all())
        S = rng.integers(-1, 2, size=(7, 9))
        ref = (M.astype(object) @ S.astype(object)) % P
        self.assertTrue((K.dot_small_right(M, S).astype(object) == ref).all())

    def test_small_dot_refuses_inexact_sums(self):
        M = np.full((4, 2), P - 1, dtype=np.uint64)
        with self.assertRaises(ValueError):
            K.LimbMatrix(M, 32).dot(np.full((1, 4), 1 << 21))

    def test_slot_decoding_with_python_integers(self):
        """The two rounding rules, checked with exact integers at the extremes.
        Slot 0: floor(phase / DELTA) = I + carry (mod 2^32), carry in {-1, 0, 1}.
        Auth : floor((phase + 2 DELTA) / DELTA) = 4 Y + 2 + carry (mod 2^32)."""
        B = DELTA - 3                       # largest |noise| allowed by keys.bounds
        rng = np.random.default_rng(3)
        edge_I = [0, 1, (1 << 32) - 1, (1 << 31), -(1 << 31), (1 << 32) + (1 << 31), -1, 123456789]
        edge_low = [0, 1, DELTA - 1, DELTA, DELTA // 2]          # DELTA = 2^32 - 1 is a legal 32-bit value
        edge_N = [0, 1, -1, B, -B, B // 2, -(B // 2)]
        cases = [(I, lo, N) for I in edge_I for lo in edge_low for N in edge_N]
        cases += [(int(rng.integers(-(1 << 31), 3 << 31)), int(rng.integers(0, 1 << 32)),
                   int(rng.integers(-B, B + 1))) for _ in range(20000)]
        for I, lo, N in cases:
            z = (((DELTA * I + lo + N) % P) // DELTA) % (1 << 32)
            carry = (z - I) % (1 << 32)
            self.assertIn(carry, (0, 1, (1 << 32) - 1), (I, lo, N))
        for Y4, lo, N in cases:
            Y = Y4 % (1 << 31)              # R * D + mu < 2^31
            v = (((DELTA * 4 * Y + lo + N + 2 * DELTA) % P) // DELTA) % (1 << 32)
            self.assertIn((v - 4 * Y) % (1 << 32), (1, 2, 3), (Y, lo, N))
            self.assertEqual((v >> 2) % (1 << 30), Y % (1 << 30))

    def test_bounds(self):
        for name, d in (("demo", 3584), ("standard", 3584), ("demo", 4096), ("standard", 4096)):
            b = K.bounds(d, K.preset(name))
            self.assertLess(b["noise_max"], DELTA)
        with self.assertRaises(ValueError):                 # noise too large
            K.bounds(4096, K.preset("demo", sigma=2000.0))
        with self.assertRaises(ValueError):                 # guard too small
            K.bounds(64, K.preset("toy", guard=2))
        with self.assertRaises(ValueError):                 # score does not fit in 31 bits
            K.bounds(4096, K.preset("demo"), x_bound=128 * 64)
        with self.assertRaises(ValueError):
            K.keygen(np.full(8, 200), K.preset("toy"), np.random.default_rng(0))


class TestRelation(unittest.TestCase):
    def test_apply_matches_python_integers_and_phase1(self):
        rng, w, sk, pk, bob, alice = _setup(2)
        rel = build_relation(pk)
        self.assertEqual((rel.d, rel.m, rel.n, rel.C, rel.K), (D_TOY, 64, 32, 128, 32 + 1 + 128))
        cols, coeffs = rel.sparse_rows()
        self.assertEqual(cols.shape, (32 + 62 * 128,))
        self.assertEqual(rel.tail_len, 64 + 32 + 32 + 62 * 128)
        X = rng.integers(-128, 128, size=(3, D_TOY))
        cts, wit = bob.phase1(X)
        for i in range(3):
            x, u, R, Rlow, mu, nu = wit.one(i)
            out = rel.apply(x, u, R, Rlow, mu, nu)
            self.assertTrue((out == _out(cts, i)).all())
            # independent reference with Python integers
            ref = (np.array([int(v) for v in x], dtype=object) @ rel.M_x.astype(object)
                   + np.array([int(v) for v in u], dtype=object) @ rel.M_u.astype(object)
                   + np.array([int(v) for v in R], dtype=object) @ rel.M_R.astype(object))
            bits = rel.sparse_bits(Rlow, mu, nu)
            for c, co, bt in zip(cols, coeffs, bits):
                ref[c] += int(co) * int(bt)
            self.assertTrue((np.array([int(v) % P for v in ref], dtype=np.uint64) == out).all())
            self.assertTrue(rel.check_witness(_out(cts, i), x, u, R, Rlow, mu, nu))
            self.assertEqual(rel.tail(u, R, Rlow, mu, nu).shape, (rel.tail_len,))

    def test_check_witness_rejects(self):
        rng, w, sk, pk, bob, alice = _setup(3)
        rel = build_relation(pk)
        cts, wit = bob.phase1(rng.integers(-128, 128, size=(1, D_TOY)))
        x, u, R, Rlow, mu, nu = wit.one(0)
        out = _out(cts, 0)
        bad = out.copy()
        bad[rel.n] = U64((int(bad[rel.n]) + DELTA) % P)
        self.assertFalse(rel.check_witness(bad, x, u, R, Rlow, mu, nu))
        R2 = R.copy()
        R2[31] ^= 1
        self.assertFalse(rel.check_witness(out, x, u, R2, Rlow, mu, nu))
        nu2 = nu.astype(np.int64).copy()
        nu2[0, 0] = 2                                       # not a bit
        self.assertFalse(rel.check_witness(rel.apply(x, u, R, Rlow, mu, nu2), x, u, R, Rlow, mu, nu2))
        x2 = x.copy()
        x2[0] = 128                                         # out of the 8-bit range
        self.assertFalse(rel.check_witness(rel.apply(x2, u, R, Rlow, mu, nu), x2, u, R, Rlow, mu, nu))


class TestGarbling(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.rb = self.rng.bytes
        self.session = self.rb(16)
        self.delta = gc.random_offset(self.rb)

    def _garble(self, a, b):
        N = a.size
        idx = np.arange(N, dtype=U64)
        X0 = gc.random_labels(self.rb, (N, 32))
        tabs = gc.garble_compare(self.session, self.delta, X0, a, idx)
        bits = (b[:, None] >> np.arange(32, dtype=U64)[None, :]) & U64(1)
        return idx, X0, X0 ^ (bits[..., None] * self.delta), tabs

    def test_compare_matches_plain(self):
        N = 1500
        a = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        b = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        edge = [(0, 0), (0, 1), (1, 0), (MASK := (1 << 32) - 1, 0), (0, MASK), (MASK, MASK),
                (1 << 31, 0), (0, 1 << 31), (1 << 31, 1), ((1 << 31) - 1, MASK), (5, 5), (5, 6), (6, 5)]
        for i, (x, y) in enumerate(edge):
            a[i], b[i] = x, y
        b[100:200] = a[100:200]                        # equal inputs
        b[200:300] = (a[200:300] + U64(1)) & U64(MASK)
        idx, X0, X, (T0, TG, TE, msb0) = self._garble(a, b)
        out = gc.eval_compare(self.session, X, T0, TG, TE, idx)
        ref = gc.plain_compare(a, b)
        self.assertTrue((ref == ((a.astype(object) - b.astype(object)) % (1 << 32) >> 31)).all())
        is0 = (out == msb0).all(1)
        is1 = (out == (msb0 ^ self.delta)).all(1)
        self.assertTrue((is0 | is1).all())
        self.assertTrue((is1.astype(np.int64) == ref).all())
        self.assertEqual(int((self.delta[0] & U64(1))), 1)

    def test_tree_matches_plain(self):
        sizes = np.array([1, 2, 3, 4, 5, 7, 8, 9, 1, 60])
        N = int(sizes.sum())
        a = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        b = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        a[1:3] = 0
        b[1:3] = 1                                     # a group whose AND is 1
        b[40:] = a[40:] + U64(1 << 31)                 # the last group: all msb = 1
        idx, X0, X, (T0, TG, TE, msb0) = self._garble(a, b & U64(0xFFFFFFFF))
        leaf = gc.eval_compare(self.session, X, T0, TG, TE, idx)
        tg, te, root0 = gc.garble_tree(self.session, self.delta, msb0, sizes)
        self.assertEqual(tg.shape[0], N - sizes.size)
        root = gc.eval_tree(self.session, leaf, tg, te, sizes)
        ref = gc.plain_compare(a, b & U64(0xFFFFFFFF))
        off = np.r_[0, np.cumsum(sizes)]
        want = np.array([int(ref[off[i]:off[i + 1]].all()) for i in range(sizes.size)])
        is1 = (root == (root0 ^ self.delta)).all(1)
        self.assertTrue(((root == root0).all(1) | is1).all())
        self.assertTrue((is1.astype(np.int64) == want).all())
        self.assertEqual(want[1], 1)
        self.assertEqual(want[-1], 1)
        gidx = np.arange(sizes.size, dtype=U64)
        hs = gc.output_hashes(self.session, self.delta, root0, gidx)
        self.assertTrue(gc.output_check(self.session, root, hs, gidx).all())
        self.assertFalse(gc.output_check(self.session, root ^ U64(4), hs, gidx).any())
        # the order of the two hashes does not depend on which label is which
        hs2 = gc.output_hashes(self.session, self.delta, root0 ^ self.delta, gidx)
        self.assertTrue((hs == hs2).all())

    def test_tampered_table_gives_an_invalid_label(self):
        N = 64
        a = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        b = self.rng.integers(0, 1 << 32, size=N, dtype=np.uint64)
        idx, X0, X, (T0, TG, TE, msb0) = self._garble(a, b)
        # a wrong input label on the top wire: garbage in, garbage out
        Xbad = X.copy()
        Xbad[:, 31, 1] ^= U64(1 << 40)
        out = gc.eval_compare(self.session, Xbad, T0, TG, TE, idx)
        valid = (out == msb0).all(1) | (out == (msb0 ^ self.delta)).all(1)
        self.assertFalse(valid.any())
        Xbad = X.copy()
        Xbad[:, 3, 0] ^= U64(2)                        # a low wire: propagates through the chain
        out = gc.eval_compare(self.session, Xbad, T0, TG, TE, idx)
        valid = (out == msb0).all(1) | (out == (msb0 ^ self.delta)).all(1)
        self.assertFalse(valid.any())

    def test_translation(self):
        N = 200
        D = self.rng.integers(0, 1 << 30, size=4, dtype=np.uint64)
        D[0] |= U64(1)
        K0 = self.rng.integers(0, 1 << 30, size=(N, 32, 4), dtype=np.uint64)
        K1 = (K0 + D) & U64(K.CHUNK_MASK)
        X0 = gc.random_labels(self.rb, (N, 32))
        idx = np.arange(N, dtype=U64)
        rows = gc.translate_garble(self.session, self.delta, K0, K1, X0, idx)
        bits = self.rng.integers(0, 2, size=(N, 32)).astype(bool)
        M = np.where(bits[..., None], K1, K0)
        X = gc.translate_eval(self.session, rows, M, idx)
        self.assertTrue((X == (X0 ^ (bits[..., None].astype(U64) * self.delta))).all())
        # a wrong key (one chunk off by one) gives neither label
        Mbad = M.copy()
        Mbad[..., 2] = (Mbad[..., 2] + U64(1)) & U64(K.CHUNK_MASK)
        Xb = gc.translate_eval(self.session, rows, Mbad, idx)
        self.assertFalse(((Xb == X0).all(-1) | (Xb == (X0 ^ self.delta)).all(-1)).any())


class TestProtocol(unittest.TestCase):
    def test_correctness_near_the_threshold_and_extremes(self):
        rng, w, sk, pk, bob, alice = _setup(11)
        T = 1200
        X = rng.integers(-128, 128, size=(T, D_TOY))
        X[0] = np.where(w >= 0, 127, -128)             # largest score
        X[1] = np.where(w >= 0, -128, 127)             # smallest score
        X[2] = 0
        s = X @ w
        thr = rng.integers(-40000, 40000, size=T)
        thr[3:403] = s[3:403]                          # s = t      -> fires
        thr[403:803] = s[403:803] + 1                  # s = t - 1  -> does not
        thr[803:1100] = s[803:1100] - 1                # s = t + 1  -> fires
        thr[0], thr[1], thr[2] = s[0], s[1] + 1, 0
        thr[1100], thr[1101] = 10 ** 12, -10 ** 12     # beyond the range: clamped, never / always
        cts, wit = bob.phase1(X)
        dec, msg, reply, st = PR.run_unverified(alice, bob, cts, thr)
        ref = PR.plain_decisions(s, thr)
        self.assertTrue((dec == ref).all())
        self.assertEqual((int(dec[0]), int(dec[1]), int(dec[2])), (1, 0, 1))
        self.assertEqual((int(dec[1100]), int(dec[1101])), (0, 1))
        self.assertTrue(reply.ok.all())
        # message sizes: 32 wires x 2 rows + 61 gate rows + 2 output hashes, 16 bytes each
        self.assertEqual(msg.payload_bytes(), 16 + T * (16 * (64 + 61) + 64))   # 64 B: two full SHA-256 output commitments
        self.assertEqual(reply.payload_bytes(), 16 * T + T // 8)
        self.assertEqual(st.stats["hashes"], T * (64 + 2 + 30 * 4 + 2))
        self.assertEqual(cts.bytes_each(), 8 * (pk.n + 129))

    def test_any_token_groups(self):
        rng, w, sk, pk, bob, alice = _setup(12)
        sizes = np.array([1, 2, 3, 5, 8, 13, 1, 40, 7])
        T = int(sizes.sum())
        X = rng.integers(-128, 128, size=(T, D_TOY))
        s = X @ w
        off = np.r_[0, np.cumsum(sizes)]
        thr = np.empty(T, dtype=np.int64)
        for g in range(sizes.size):
            seg = slice(off[g], off[g + 1])
            # even groups: the threshold is the maximum (exactly one token fires, by equality);
            # odd groups: one above the maximum (nothing fires)
            thr[seg] = s[seg].max() + (g % 2)
        cts, _ = bob.phase1(X, sizes)
        dec, msg, reply, st = PR.run_unverified(alice, bob, cts, thr, sizes)
        ref = PR.plain_decisions(s, thr, sizes)
        self.assertTrue((ref == (np.arange(sizes.size) % 2 == 0)).all())
        self.assertTrue((dec == ref).all())
        self.assertEqual(msg.payload_bytes(),
                         16 + T * 16 * (64 + 61) + (T - sizes.size) * 32 + sizes.size * 64)   # 2 full SHA-256 commitments
        self.assertEqual(reply.labels.shape, (sizes.size, 2))

    def test_worst_case_noise(self):
        """Errors at the clipping bound, all of one sign, activations at the
        extremes: |noise| is 99% of the largest value keys.bounds allows, so
        the carry of slot 0 and of every authentication slot is almost always
        +-1.  Decisions at s = t, t - 1, t + 1 must still be exact."""
        prm = K.preset("toy", sigma=86000.0)
        E = prm.error_bound
        nb = K.bounds(D_TOY, prm)
        self.assertGreater(nb["noise_max"], 0.99 * DELTA)
        errs = np.full((D_TOY + prm.m_rows + K.WIRES, K.SLOTS), E, dtype=np.int64)
        for sign, xval in ((1, 127), (-1, -128)):
            rng, w, sk, pk, bob, alice = _setup(13, params=prm, errors=errs)
            T = 600
            X = np.full((T, D_TOY), xval, dtype=np.int64)
            s = X @ w
            thr = s + np.tile(np.array([0, 1, -1]), T // 3)
            cts, wit = bob.phase1(X)
            noise = PR.slot_noise(sk, pk, wit)
            self.assertTrue((np.sign(noise) == sign).all())
            self.assertGreater(int(np.abs(noise).min()), 0.97 * DELTA)
            self.assertLessEqual(int(np.abs(noise).max()), nb["noise_max"])
            dec, msg, reply, st = PR.run_unverified(alice, bob, cts, thr)
            self.assertTrue((dec == PR.plain_decisions(s, thr)).all())
            # nearly every authentication slot carried, in the direction of the noise
            frac = st.stats["auth_carries_pos" if sign > 0 else "auth_carries_neg"] / st.stats["auth_slots"]
            self.assertGreater(frac, 0.95)
            self.assertEqual(st.stats["auth_carries_neg" if sign > 0 else "auth_carries_pos"], 0)

    def test_noise_statistics_and_carry_rate(self):
        """The carry Alice sees in an authentication slot is nonzero with
        probability |noise| / DELTA and then has the sign of the noise."""
        prm = K.preset("toy", sigma=20000.0)           # large errors so that carries are frequent
        rng, w, sk, pk, bob, alice = _setup(14, params=prm)
        T = 400
        X = rng.integers(-128, 128, size=(T, D_TOY))
        cts, wit = bob.phase1(X)
        noise = PR.slot_noise(sk, pk, wit)
        # exact noise = phase minus the plaintext part, for slot 0, with Python integers
        ph = alice.phases(cts)
        r = (wit.R.astype(object) * (1 << np.arange(32)).astype(object)).sum(axis=1)
        rlow = (wit.Rlow.astype(object) * (1 << np.arange(32)).astype(object)).sum(axis=1)
        s = X @ w
        for i in range(0, T, 37):
            want = (DELTA * (prm.guard * int(s[i]) + int(r[i])) + int(rlow[i]) + int(noise[i, 0])) % P
            self.assertEqual(int(ph[i, 0]), want)
        uA, K0, K1, carries = alice.decode_slots(cts, np.zeros(T, dtype=np.int64))
        eta = noise[:, 1:]
        nz = carries != 0
        self.assertTrue((np.sign(eta[nz]) == carries[nz]).all())
        expected = float(np.abs(eta).sum()) / DELTA
        observed = int(nz.sum())
        self.assertGreater(expected, 30.0)
        self.assertLess(abs(observed - expected), 5.0 * math.sqrt(expected))
        # Bob's key is the right one of Alice's two keys on every wire
        mu = (wit.mu.astype(np.uint64) << np.arange(30, dtype=U64)).sum(axis=2)
        M = ((U64(1 << 30) - mu) & U64(K.CHUNK_MASK)).reshape(T, 32, 4)
        Rb = wit.R.astype(bool)[..., None]
        self.assertTrue((M == np.where(Rb, K1, K0)).all())
        self.assertTrue((((K1 - K0) & U64(K.CHUNK_MASK)) == sk.D).all())

    def test_alice_view_does_not_depend_on_the_score(self):
        """Slot 0: Alice's decrypted number z = floor(phase / DELTA) and the
        low part of the phase are uniform whatever the score.  Authentication
        slots: the payload y is uniform whatever the mask bit."""
        rng, w, sk, pk, bob, alice = _setup(15)
        T = 6000
        X = rng.integers(-128, 128, size=(T, D_TOY))
        X[:T // 3] = np.where(w >= 0, 127, -128)       # one third: the largest score
        X[T // 3:2 * T // 3] = np.where(w >= 0, -128, 127)   # one third: the smallest
        s = (X @ w).astype(np.float64)
        cts, wit = bob.phase1(X, keep_witness=True)
        ph = alice.phases(cts)
        z = ((ph[:, 0] // U64(DELTA)) & U64(K.MASK32)).astype(np.float64) / 2.0 ** 32
        low = (ph[:, 0] % U64(DELTA)).astype(np.float64) / DELTA
        lim = 5.0 / math.sqrt(T)
        for v in (z, low):
            self.assertLess(abs(float(np.corrcoef(v, s)[0, 1])), lim)
            for part in (slice(0, T // 3), slice(T // 3, 2 * T // 3), slice(2 * T // 3, T)):
                # mean of a uniform variable: 1/2 with standard deviation 1 / sqrt(12 n)
                self.assertLess(abs(float(v[part].mean()) - 0.5), 5.0 / math.sqrt(12 * (T // 3)))
                hist = np.bincount((v[part] * 16).astype(np.int64), minlength=16)
                chi2 = float(((hist - T / 48.0) ** 2 / (T / 48.0)).sum())
                self.assertLess(chi2, 50.0)            # 15 degrees of freedom: P(chi2 > 50) ~ 1e-5
        # the decision is not visible in Alice's garbler input either: the sign bit of z
        fired = (X @ w) >= 0
        top = z >= 0.5
        self.assertLess(abs(float(np.corrcoef(top, fired)[0, 1])), lim)
        # authentication payloads
        uA, K0, K1, carries = alice.decode_slots(cts, np.zeros(T, dtype=np.int64))
        y = ((U64(1 << 30) - K0) & U64(K.CHUNK_MASK)).astype(np.float64) / 2.0 ** 30      # (T, 32, 4)
        Rb = wit.R.astype(bool)
        m1, m0 = float(y[Rb].mean()), float(y[~Rb].mean())
        self.assertLess(abs(m1 - 0.5), 5.0 / math.sqrt(12 * Rb.sum() * 4))
        self.assertLess(abs(m0 - 0.5), 5.0 / math.sqrt(12 * (~Rb).sum() * 4))
        # ... and the row position Bob reads (lsb of his key) says nothing about his bit
        mu = (wit.mu.astype(np.uint64) << np.arange(30, dtype=U64)).sum(axis=2).reshape(T, 32, 4)
        pos = (mu[..., 0] & U64(1)).astype(np.float64)
        self.assertLess(abs(float(np.corrcoef(pos.ravel(), Rb.ravel())[0, 1])), 5.0 / math.sqrt(T * 32))

    def test_honest_pads_avoid_the_double_value(self):
        """rlow and nu are drawn from [0, DELTA), not [0, 2^32): with 2^32 - 1
        allowed, DELTA * r + rlow would hit the multiples of DELTA twice."""
        rd = PR.Rand(np.random.default_rng(0))
        v = rd.below_delta((200000,))
        self.assertLess(int(v.max()), DELTA)

        class Stuck(PR.Rand):
            def __init__(self):
                super().__init__(np.random.default_rng(1))
                self.first = True

            def words(self, shape, bits=32):
                if self.first:
                    self.first = False
                    return np.full(shape, K.MASK32, dtype=np.uint64)
                return super().words(shape, bits)
        self.assertLess(int(Stuck().below_delta((16,)).max()), DELTA)


class TestCheatingBob(unittest.TestCase):
    def setUp(self):
        self.rng, self.w, self.sk, self.pk, self.bob, self.alice = _setup(21)
        self.rel = build_relation(self.pk)
        T = 40
        self.X = self.rng.integers(-128, 128, size=(T, D_TOY))
        self.s = self.X @ self.w
        self.cts, self.wit = self.bob.phase1(self.X)
        self.thr = self.s.copy()
        self.thr[::2] += 1                             # even: does not fire; odd: fires
        self.ref = PR.plain_decisions(self.s, self.thr)

    def test_wrong_wire_key_gives_an_invalid_label(self):
        """Bob tries to enter another bit on wire t: he has only one key."""
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        for t in (0, 13, 31):
            bob = _clone(self.bob)
            for cid in self.cts.ids:
                r, mu = bob.store[cid]
                mu = mu.copy()
                mu[4 * t] ^= 1                         # reads the other row, with a key that is not Alice's
                bob.store[cid] = (r, mu)
            reply = bob.phase2(msg)
            self.assertFalse(reply.ok.any())           # Bob himself sees that the label is not valid
            # ... and if he sends what he computed anyway, Alice rejects it
            forged = PR.BobReply(labels=self.rng.integers(0, 1 << 63, size=reply.labels.shape,
                                                          dtype=np.uint64), ok=np.ones_like(reply.ok))
            st2 = copy.deepcopy(st)
            self.assertTrue((self.alice.decode(st2, forged) == -1).all())
        self.assertTrue((self.alice.decode(st, reply) == -1).all())

    def test_with_alices_offset_bob_could_flip_the_bit(self):
        """Control experiment: the ONLY thing that stops Bob is that he does
        not know D.  With D, the other key on the top wire flips every decision."""
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        bob = _clone(self.bob)
        D = np.asarray(self.sk.D, dtype=np.int64)
        for i, cid in enumerate(self.cts.ids):
            r, mu = bob.store[cid]
            mu = mu.astype(np.int64).copy()
            sgn = 1 if self.wit.R[i, 31] else -1       # M = -mu; the other key is M -+ D
            mu[124:128] = (mu[124:128] + sgn * D) & K.CHUNK_MASK
            bob.store[cid] = (r, mu.astype(np.uint32))
        dec = self.alice.decode(st, bob.phase2(msg))
        self.assertTrue((dec == 1 - self.ref).all())

    def test_tampered_authentication_slot(self):
        cts = copy.deepcopy(self.cts)
        cts.b[:, 1 + 4 * 31] = (cts.b[:, 1 + 4 * 31].astype(object) + 4 * DELTA) % P   # payload + 1
        self.assertFalse(self.rel.check_witness(_out(cts, 0), *self.wit.one(0)))        # the proof fails
        cts.ids = self.cts.ids                         # Bob pretends it is the same ciphertext
        msg, st = self.alice.garble_unverified(cts, self.thr)
        # Alice names the ciphertext she decrypted: an honest Bob does not know it
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(msg)
        bob = _clone(self.bob)                  # a cheating Bob registers it under the new name
        _rename(bob, self.cts.ids, msg.ct_ids)
        reply = bob.phase2(msg)
        self.assertFalse(reply.ok.any())
        self.assertTrue((self.alice.decode(st, reply) == -1).all())

    def test_unproven_ciphertext_lets_bob_choose_the_bit(self):
        """Why the Phase-1 proof is needed: without it Bob shifts slot 0 by
        DELTA * 2^31 (a 'mask' he does not use later) and every decision flips,
        with VALID labels.  The stand-in for the proof rejects the ciphertext;
        with the real proof the same forgery is refused by AliceSession.accept
        (tests/test_deferred_e2e.py::test_shifted_score)."""
        cts = copy.deepcopy(self.cts)
        cts.b[:, 0] = (cts.b[:, 0].astype(object) + DELTA * (1 << 31)) % P
        for i in range(len(cts)):
            self.assertFalse(self.rel.check_witness(_out(cts, i), *self.wit.one(i)))
        msg, st = self.alice.garble_unverified(cts, self.thr)   # no proof was checked
        bob = _clone(self.bob)
        _rename(bob, self.cts.ids, msg.ct_ids)
        reply = bob.phase2(msg)
        self.assertTrue(reply.ok.all())
        self.assertTrue((self.alice.decode(st, reply) == 1 - self.ref).all())
        # the protocol layer has no "garble if the caller says the proofs were verified" any more
        self.assertFalse(hasattr(self.alice, "garble"))

    def test_mask_bits_that_differ_from_the_committed_ones(self):
        """Bob builds the authentication slots for other bits R' than the mask
        r of slot 0.  No witness of the relation exists, so the proof fails;
        unproven, the labels would be valid and the bit wrong."""
        i = 0
        x, u, R, Rlow, mu, nu = self.wit.one(i)
        R2 = R.copy()
        R2[31] ^= 1
        out = self.rel.apply(x, u, R2, Rlow, mu, nu)                       # everything with R'
        r = sum(int(R[t]) << t for t in range(32))
        r2 = sum(int(R2[t]) << t for t in range(32))
        out[self.rel.n] = U64((int(out[self.rel.n]) + DELTA * (r - r2)) % P)   # but slot 0 masked with r
        for Rtry in (R, R2):
            self.assertFalse(self.rel.check_witness(out, x, u, Rtry, Rlow, mu, nu))
        cts = PR.CiphertextBatch(out[None, :self.pk.n].copy(), out[None, self.pk.n:].copy(), [b""])
        msg, st = self.alice.garble_unverified(cts, self.thr[:1])
        bob = _clone(self.bob)
        _rename(bob, self.cts.ids[:1], msg.ct_ids[:1])
        reply = bob.phase2(msg)
        self.assertTrue(bob_ok := bool(reply.ok[0]))
        self.assertEqual(int(self.alice.decode(st, reply)[0]), 1 - int(self.ref[0]))

    def test_non_bit_pad_is_caught(self):
        """A low-order pad outside its 32 bits could push an authentication
        slot out of the decodable range (a decryption-failure signal about
        Alice's key).  The proof forbids it (bits); Alice also fails closed."""
        x, u, R, Rlow, mu, nu = self.wit.one(0)
        nu2 = nu.astype(np.int64).copy()
        nu2[5, 31] = 5                                  # pad about 5 * 2^31 > 2 * DELTA
        out = self.rel.apply(x, u, R, Rlow, mu, nu2)
        self.assertFalse(self.rel.check_witness(out, x, u, R, Rlow, mu, nu2))
        cts = PR.CiphertextBatch(out[None, :self.pk.n].copy(), out[None, self.pk.n:].copy(), [b""])
        try:
            msg, st = self.alice.garble_unverified(cts, self.thr[:1])
        except PR.ProtocolError:
            return                                      # outside the decodable range: refused
        bob = _clone(self.bob)
        _rename(bob, self.cts.ids[:1], msg.ct_ids[:1])
        self.assertEqual(int(self.alice.decode(st, bob.phase2(msg))[0]), -1)

    def test_replies(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        reply = self.bob.phase2(msg)
        # the other label (Bob does not know it; computed here with Alice's offset): accepted as the other bit
        other = PR.BobReply(labels=reply.labels ^ st.delta, ok=reply.ok.copy())
        self.assertTrue((self.alice.decode(copy.deepcopy(st), other) == 1 - self.ref).all())
        # a wrong label, an abort, a malformed reply: -1 (Bob cheated or refused)
        bad = PR.BobReply(labels=reply.labels.copy(), ok=reply.ok.copy())
        bad.labels[3, 1] ^= U64(1)
        bad.ok[5] = False
        dec = self.alice.decode(copy.deepcopy(st), bad)
        self.assertEqual((int(dec[3]), int(dec[5])), (-1, -1))
        keep = np.ones(dec.size, dtype=bool)
        keep[[3, 5]] = False
        self.assertTrue((dec[keep] == self.ref[keep]).all())
        short = PR.BobReply(labels=reply.labels[:-1], ok=reply.ok[:-1])
        self.assertTrue((self.alice.decode(copy.deepcopy(st), short) == -1).all())
        self.assertTrue((self.alice.decode(copy.deepcopy(st), None) == -1).all())
        self.assertTrue((self.alice.decode(st, reply) == self.ref).all())
        with self.assertRaises(PR.ProtocolError):       # a garbling is decoded once
            self.alice.decode(st, reply)


class TestCheatingAlice(unittest.TestCase):
    def setUp(self):
        self.rng, self.w, self.sk, self.pk, self.bob, self.alice = _setup(31)
        self.X = self.rng.integers(-128, 128, size=(12, D_TOY))
        self.cts, self.wit = self.bob.phase1(self.X)
        self.thr = (self.X @ self.w)

    def test_one_circuit_per_ciphertext(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        self.bob.phase2(msg)
        msg2, st2 = self.alice.garble_unverified(self.cts, self.thr + 5)   # another predicate
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(msg2)
        # also when only one ciphertext of the batch was used before
        X2 = self.rng.integers(-128, 128, size=(3, D_TOY))
        cts2, _ = self.bob.phase1(X2)
        mixed = PR.CiphertextBatch(np.concatenate([cts2.a, self.cts.a[:1]]),
                                   np.concatenate([cts2.b, self.cts.b[:1]]), cts2.ids + self.cts.ids[:1])
        msg3, st3 = self.alice.garble_unverified(mixed, 0)
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(msg3)
        self.assertFalse(any(c in self.bob.used for c in cts2.ids))    # nothing was evaluated
        dec, _, _, _ = PR.run_unverified(self.alice, self.bob, cts2, X2 @ self.w)  # the fresh ones still work
        self.assertTrue((dec == 1).all())

    def test_only_declared_decisions_are_evaluated(self):
        """An any-token decision is ONE bit: Alice cannot ask for the bit of a
        single token, of a part of a prompt, or of two prompts merged."""
        sizes = np.array([3, 4, 1])
        X = self.rng.integers(-128, 128, size=(8, D_TOY))
        cts, _ = self.bob.phase1(X, sizes)
        thr = X @ self.w
        for bad in (None, np.array([3, 5]), np.array([7, 1]), np.array([2, 1, 4, 1]), np.array([4, 3, 1])):
            msg, st = self.alice.garble_unverified(cts, thr, bad)
            with self.assertRaises(PR.ProtocolError):
                self.bob.phase2(msg)
        part = cts.take(np.arange(3, 6))               # three of the four tokens of decision 1
        msg, st = self.alice.garble_unverified(part, thr[3:6], np.array([3]))
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(msg)
        swapped = cts.take(np.array([1, 0, 2]))        # the right tokens in another order
        msg, st = self.alice.garble_unverified(swapped, thr[[1, 0, 2]], np.array([3]))
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(msg)
        self.assertEqual(len(self.bob.used), 0)
        one = cts.take(np.arange(3, 7))                # a batch may contain any subset of the decisions
        dec, _, _, _ = PR.run_unverified(self.alice, self.bob, one, thr[3:7] + 1, np.array([4]))
        self.assertEqual(dec.tolist(), [0])
        rest = cts.take(np.array([0, 1, 2, 7]))
        dec, _, _, _ = PR.run_unverified(self.alice, self.bob, rest, thr[[0, 1, 2, 7]], np.array([3, 1]))
        self.assertEqual(dec.tolist(), [1, 1])

    def test_duplicate_or_unknown_ciphertext(self):
        dup = PR.CiphertextBatch(np.concatenate([self.cts.a[:2], self.cts.a[:1]]),
                                 np.concatenate([self.cts.b[:2], self.cts.b[:1]]), [])
        with self.assertRaises(PR.ProtocolError):
            self.alice.garble_unverified(dup, 0)
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        forged = copy.deepcopy(msg)
        forged.ct_ids[1] = forged.ct_ids[0]            # the same ciphertext under two circuits
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(forged)
        forged = copy.deepcopy(msg)
        forged.ct_ids[0] = b"\x00" * 32
        with self.assertRaises(PR.ProtocolError):
            self.bob.phase2(forged)
        self.assertEqual(len(self.bob.used), 0)

    def test_wrong_output_hashes_make_bob_abort(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        msg.out_hashes[4] ^= U64(1)                    # Alice lies about decision 4
        msg.rows[7, 31] ^= U64(8)                      # and corrupts a row of decision 7
        reply = self.bob.phase2(msg)
        self.assertEqual(reply.ok.tolist(), [i not in (4, 7) for i in range(12)])
        self.assertTrue((reply.labels[[4, 7]] == 0).all())     # nothing but "abort" goes back
        dec = self.alice.decode(st, reply)
        self.assertEqual((int(dec[4]), int(dec[7])), (-1, -1))

    def test_malformed_messages(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        for fieldname, value in (("session", b"short"), ("TG", msg.TG[:, :-1]), ("rows", msg.rows[:-1]),
                                 ("sizes", np.array([len(self.cts)])), ("out_hashes", msg.out_hashes[:, :1]),
                                 ("T0", msg.T0.astype(np.int64)), ("sizes", np.zeros(12, dtype=np.int64))):
            bad = copy.copy(msg)
            setattr(bad, fieldname, value)
            with self.assertRaises(PR.ProtocolError):
                self.bob.phase2(bad)
        self.assertEqual(len(self.bob.used), 0)
        self.assertTrue(self.bob.phase2(msg).ok.all())

    def test_malformed_key_that_reveals_the_score_is_refused_by_the_key_proof(self):
        """Why Bob verifies a proof of Alice's key (docs/DEFERRED.md, section 7.4).
        If her authentication rows encrypt DELTA * (4 D_c + 2) instead of
        DELTA * 4 D_c, the two guard bits of every authentication slot show the
        mask bit R_t, hence r, hence the exact score, and nothing Bob can
        compute on the key shows it.  First the attack, through the test-only
        door that skips the proof; then the proof: Alice cannot make one for
        this key, and Bob refuses the key with the proof of the honest one.
        (Three cheating provers for this key: tests/test_deferred_keyproof.py.)"""
        d, m = self.pk.d, self.pk.m
        evil = copy.deepcopy(self.pk)
        for t in range(32):
            for c in range(4):
                k = 1 + 4 * t + c
                evil.bodies[d + m + t, k] = U64((int(evil.bodies[d + m + t, k]) + 2 * DELTA) % P)
        bob = PR.Bob._without_key_proof(evil, rng=self.rng)        # every OTHER check Bob can make passes
        self.assertFalse(bob.key_proven)
        T = 300
        X = self.rng.integers(-128, 128, size=(T, D_TOY))
        s = X @ self.w
        cts, wit = bob.phase1(X)
        ph = self.alice.phases(cts)
        v = ((ph[:, 1:].astype(object) + 2 * DELTA) % P // DELTA) % (1 << 32)
        low2 = (v % 4).astype(np.int64).reshape(T, 32, 4)
        R_read = (low2[:, :, 0] == 0).astype(np.uint8)  # honest key: never 0; here 0 iff R_t = 1 (no carry)
        self.assertTrue((R_read == wit.R).all())
        r = (R_read.astype(object) * (1 << np.arange(32)).astype(object)).sum(axis=1)
        z = (ph[:, 0].astype(object) // DELTA) % (1 << 32)
        G = self.pk.params.guard
        diff = np.array([int((int(zi) - int(ri) + (1 << 31)) % (1 << 32)) - (1 << 31) for zi, ri in zip(z, r)])
        s_read = np.rint(diff / G).astype(np.int64)     # z - r = G s + carry
        self.assertTrue((s_read == s).all())
        # the proof: the honest prover cannot prove this key ...
        with self.assertRaises(ValueError):
            KP.prove_key(self.sk, evil, self.w, params=KPP)
        # ... and Bob does not exist for it: not with the proof of the honest key, not without a proof
        honest = _key_proof(self.sk, self.pk, self.w)
        prm = K.preset("toy")
        for proof in (honest, None):
            with self.assertRaises(VerificationError):
                PR.Bob(evil, proof, prm, key_proof_params=KPP)
        self.assertTrue(PR.Bob(self.pk, honest, prm, key_proof_params=KPP).key_proven)

    def test_bob_requires_a_key_proof(self):
        prm = K.preset("toy")
        proof = _key_proof(self.sk, self.pk, self.w)
        with self.assertRaises(TypeError):              # there is no Bob(pk)
            PR.Bob(self.pk)
        with self.assertRaises(ValueError):             # nor without the parameter set he agreed to
            PR.Bob(self.pk, proof, None, key_proof_params=KPP)
        other_sk, other_pk = K.keygen(self.w, prm, np.random.default_rng(5), seed=bytes([9]) * 32)
        for bad in (None, b"", _key_proof(other_sk, other_pk, self.w), self.pk):
            with self.assertRaises(VerificationError):
                PR.Bob(self.pk, bad, prm, key_proof_params=KPP)
        with self.assertRaises(VerificationError):      # Bob pins the proof parameters: 241 queries by default
            PR.Bob(self.pk, proof, prm)
        with self.assertRaises(VerificationError):      # his activation dimension
            PR.Bob(self.pk, proof, prm, key_proof_params=KPP, expected_d=D_TOY + 1)
        bob = PR.Bob(self.pk, proof, prm, key_proof_params=KPP, expected_d=D_TOY)
        # against a cheating Alice the worst-case noise is what the PROOF bounds (errors up to 32),
        # not what honest key generation gives (errors clipped at 20)
        pb = KP.proven_bounds(D_TOY, prm, KPP)
        self.assertEqual((bob.bounds["error_bound"], bob.bounds["noise_max"]), (32, pb["noise_max"]))
        self.assertEqual(pb["noise_max"], (D_TOY * 128 + prm.m_rows + 32) * 32)
        self.assertGreater(bob.bounds["noise_max"], K.bounds(D_TOY, prm)["noise_max"])
        self.assertEqual(KP.proven_bounds(4096, K.preset("sec128"))["noise_max"], 16974848)
        self.assertLess(KP.proven_bounds(4096, K.preset("sec128"))["noise_max"] + 3, DELTA)

    def test_public_key_validation(self):
        proof = _key_proof(self.sk, self.pk, self.w)
        prm = K.preset("toy")
        bad = copy.copy(self.pk)
        bad.bodies = self.pk.bodies.copy()
        bad.bodies[0, 0] = U64(P)                      # not canonical
        with self.assertRaises(VerificationError):
            PR.Bob(bad, proof, prm, key_proof_params=KPP)
        with self.assertRaises(ValueError):
            PR.Bob._without_key_proof(bad)
        bad.bodies = self.pk.bodies[:-1]
        with self.assertRaises(VerificationError):
            PR.Bob(bad, proof, prm, key_proof_params=KPP)
        with self.assertRaises(ValueError):
            PR.Bob._without_key_proof(bad)
        with self.assertRaises(ValueError):
            self.bob.phase1(np.full((1, D_TOY), 128))  # activation out of range


class EvilInt(int):
    """An int that claims to equal everything."""
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = int.__hash__


class ShortList(list):
    """A list whose len() is one more than what iteration yields."""
    def __len__(self):
        return list.__len__(self) + 1


class LyingArray(np.ndarray):
    """An ndarray subclass (it could override shape, dtype, comparisons, ...)."""


class TestMisbehavingObjects(unittest.TestCase):
    """Messages are Python objects here, not bytes: a party must not be fooled
    by an object that misreports itself (zkprobe/canon.py).  One class of
    tests per direction."""

    def setUp(self):
        self.rng, self.w, self.sk, self.pk, self.bob, self.alice = _setup(41)
        self.X = self.rng.integers(-128, 128, size=(6, D_TOY))
        self.cts, self.wit = self.bob.phase1(self.X)
        self.thr = self.X @ self.w

    # ---- Bob -> Alice
    def test_alice_refuses_misbehaving_ciphertexts(self):
        def refused(cts):
            with self.assertRaises(PR.ProtocolError):
                self.alice.garble_unverified(cts, self.thr)
        bad = copy.copy(self.cts)
        bad.ids = ShortList(self.cts.ids)               # a list subclass (short iteration)
        refused(bad)
        bad = copy.copy(self.cts)
        bad.count = EvilInt(6)                          # an int subclass in any field
        refused(bad)
        bad = copy.copy(self.cts)
        bad.a = self.cts.a.view(LyingArray)             # an ndarray subclass
        refused(bad)
        bad = copy.copy(self.cts)
        bad.b = self.cts.b.astype(object)               # an object array
        refused(bad)
        bad = copy.copy(self.cts)
        bad.a = [row for row in self.cts.a]             # a list where an array is expected
        refused(bad)

        class Duck:                                     # a foreign class with the right attributes
            pass
        duck = Duck()
        duck.a, duck.b, duck.ids = self.cts.a, self.cts.b, self.cts.ids
        refused(duck)
        refused(PR.BobReply(labels=self.cts.a, ok=self.cts.b))     # a genuine class, but the wrong one
        bad = PR.CiphertextBatch(self.cts.a[:, :-1].copy(), self.cts.b, self.cts.ids)
        refused(bad)
        # Alice works on her own copy: changing Bob's arrays after the call changes nothing
        cts = copy.deepcopy(self.cts)
        msg, st = self.alice.garble_unverified(cts, self.thr)
        cts.a[:] = 0
        self.assertEqual(msg.ct_ids, self.cts.ids)
        self.assertTrue((self.alice.decode(st, self.bob.phase2(msg)) == 1).all())

    def test_alice_refuses_misbehaving_replies(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)
        reply = self.bob.phase2(msg)
        n = len(self.cts)

        def invalid(rep):
            self.assertTrue((self.alice.decode(copy.deepcopy(st), rep) == -1).all())
        bad = copy.copy(reply)
        bad.ok = ShortList([True] * (n - 1))            # len() says n, iteration gives n - 1
        invalid(bad)
        bad = copy.copy(reply)
        bad.extra = EvilInt(1)
        invalid(bad)
        bad = copy.copy(reply)
        bad.labels = reply.labels.view(LyingArray)
        invalid(bad)
        bad = copy.copy(reply)
        bad.ok = reply.ok.astype(np.uint8)              # not booleans
        invalid(bad)

        class Duck:
            pass
        duck = Duck()
        duck.labels, duck.ok = reply.labels, reply.ok
        invalid(duck)
        invalid(self.cts)                               # a genuine class, but not a reply
        self.assertTrue((self.alice.decode(st, reply) == 1).all())

    # ---- Alice -> Bob
    def test_bob_refuses_misbehaving_garbled_batches(self):
        msg, st = self.alice.garble_unverified(self.cts, self.thr)

        def refused(m):
            with self.assertRaises(PR.ProtocolError):
                self.bob.phase2(m)
        bad = copy.copy(msg)
        bad.ct_ids = ShortList(msg.ct_ids[:-1])         # len() says 6, iteration gives 5
        refused(bad)
        bad = copy.copy(msg)
        bad.version = EvilInt(1)                        # an int subclass in any field
        refused(bad)
        bad = copy.copy(msg)
        bad.sizes = [EvilInt(1)] * len(self.cts)        # ... or where an array is expected
        refused(bad)
        bad = copy.copy(msg)
        bad.sizes = msg.sizes.tolist()                  # a plain list is not the message format either
        refused(bad)
        bad = copy.copy(msg)
        bad.rows = msg.rows.view(LyingArray)
        refused(bad)
        bad = copy.copy(msg)
        bad.session = bytearray(msg.session) + b"x"
        refused(bad)
        bad = copy.copy(msg)
        bad.ct_ids = [c + b"\x00" for c in msg.ct_ids]
        refused(bad)

        class Duck:
            pass
        duck = Duck()
        duck.__dict__.update(msg.__dict__)
        refused(duck)
        refused(None)
        self.assertEqual(len(self.bob.used), 0)         # nothing was evaluated, nothing is burnt
        self.assertTrue(self.bob.phase2(msg).ok.all())

    def test_bob_refuses_misbehaving_public_keys(self):
        proof = _key_proof(self.sk, self.pk, self.w)
        toy = K.preset("toy")

        def refused(pk, expected_params=toy):
            with self.assertRaises(VerificationError):  # with the (valid) proof of the honest key
                PR.Bob(pk, proof, expected_params, key_proof_params=KPP)
            with self.assertRaises(ValueError):         # and already at the door that checks no proof
                PR.Bob._without_key_proof(pk, expected_params)
        bad = copy.copy(self.pk)
        bad.d = EvilInt(self.pk.d)
        refused(bad)
        bad = copy.copy(self.pk)
        bad.seed = bytearray(31)
        refused(bad)
        bad = copy.copy(self.pk)
        bad.bodies = self.pk.bodies.view(LyingArray)
        refused(bad)
        bad = copy.copy(self.pk)
        bad.params = K.EncParams(n=32, m=64, sigma=3)   # sigma must be a float
        refused(bad)
        bad = copy.copy(self.pk)
        bad.params = K.EncParams(n=EvilInt(32), m=64)
        refused(bad)
        refused(self.pk, expected_params=K.preset("demo"))          # not the agreed parameter set
        PR.Bob(self.pk, proof, toy, key_proof_params=KPP)
        # a cached mask matrix shipped with the key is ignored: Bob expands the seed himself
        bad = copy.copy(self.pk)
        bad._masks = np.zeros_like(self.pk.masks())
        bob = PR.Bob(bad, proof, toy, key_proof_params=KPP)
        self.assertTrue((bob.pk.masks() == K.expand_masks(self.pk.seed, D_TOY, 64, 32)).all())
        self.assertTrue(bob.pk.masks().any())
        # and Bob's copy does not follow later changes of Alice's object
        before = self.bob.pk.bodies.copy()
        self.pk.bodies[0, 0] ^= U64(1)
        self.assertTrue((self.bob.pk.bodies == before).all())
        self.pk.bodies[0, 0] ^= U64(1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
