"""Tests and benchmark driver for zkprobe/deferred/keyproof.py (Alice's one-time
zero-knowledge proof that her deferred-comparison public key is well formed).

    python3 tests/test_deferred_keyproof.py                 # the tests (numpy, toy sizes)
    python3 tests/test_deferred_keyproof.py --bench [--configs 4096:3072:6144:6,...]
            [--backends numpy,native,gpu] [--threads N] [--out PREFIX] [--scratch DIR]
                                                            # measurements at the real sizes -> PREFIX.json
"""
import copy
import dataclasses
import json
import os
import pickle
import subprocess
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe.deferred import keyproof as kp                        # noqa: E402
from zkprobe.deferred import keys as ky                            # noqa: E402
from zkprobe.deferred import proof as dp                           # noqa: E402
from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.mle import mle_eval                                   # noqa: E402
from zkprobe.pcs import _gl as g                                   # noqa: E402
from zkprobe.pcs import ligero_zk                                  # noqa: E402
from zkprobe import native                                         # noqa: E402

U64 = np.uint64
TQ = 24                                         # PCS queries in the tests (speed)
PRM = kp.KeyProofParams(queries=TQ)
DELTA, SLOTS, WIRES, CHUNKS = ky.DELTA, ky.SLOTS, ky.WIRES, ky.CHUNKS
INV2 = (P + 1) // 2
ENC = ky.EncParams(n=16, m=24, name="keyproof-test")       # tiny LWE dimension: tests only
D_TOY = 12


def bump(arr, idx, by=1):
    arr = np.array(arr, copy=True)
    arr[idx] = (int(arr[idx]) + by) % P
    return arr


class EvilInt(int):
    """An int that claims to be equal to anything."""

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = int.__hash__


class ShortList(list):
    """len() tells the truth, iteration yields nothing."""

    def __iter__(self):
        return iter(())


def make_key(S, E, w, D, enc, seed=bytes(32)):
    """A PublicKey from ARBITRARY integer secrets, with Python integers
    (independent of keys.keygen and of keyproof.py): B = A S + E + DELTA pay."""
    S, E, w = (np.asarray(v).astype(object) for v in (S, E, w))
    d, n, m = int(w.shape[0]), enc.n, enc.m_rows
    A = ky.expand_masks(seed, d, m, n)
    B = A.astype(object) @ S + E
    B[:d, 0] += DELTA * enc.guard * w
    for t in range(WIRES):
        for c in range(CHUNKS):
            B[d + m + t, 1 + CHUNKS * t + c] += DELTA * 4 * int(D[c])
    return ky.PublicKey(seed=bytes(seed), d=d, params=enc, bodies=np.array(B % P, dtype=U64), _masks=A)


def add_body(pk, edits):
    """A copy of pk with integer amounts added to some bodies: [(row, slot, amount)]."""
    evil = copy.deepcopy(pk)
    for (i, k, amount) in edits:
        evil.bodies[i, k] = U64((int(evil.bodies[i, k]) + amount) % P)
    return evil


class Key:
    """An honest key with its secrets kept for the tests."""

    def __init__(self, d=D_TOY, enc=ENC, seed=1):
        rng = np.random.default_rng(seed)
        self.enc, self.d = enc, d
        self.w = rng.integers(-enc.w_bound, enc.w_bound + 1, size=d)
        self.sk, self.pk = ky.keygen(self.w, enc, rng, seed=bytes([seed]) * 32, keep_errors=True)
        self.lay = kp.make_layout(d, enc, PRM)
        self.S = self.sk.S.astype(np.int64)
        self.E = self.sk.errors
        self.D = [int(v) for v in self.sk.D]
        self.rows = d + enc.m_rows + WIRES
        self.auth0 = d + enc.m_rows

    def X(self):
        return kp.pack_witness(self.lay, self.S, self.E, self.w, self.D)


KEY = Key()


def prove(key, **kw):
    kw.setdefault("params", PRM)
    if "_secrets" in kw:
        return kp.prove_key_table(key.pk, key.X(), **kw)
    return kp.prove_key(key.sk, key.pk, key.w, **kw)


def verify(pk, proof, expected_params=ENC, **kw):
    kw.setdefault("params", PRM)
    return kp.verify_key(pk, proof, expected_params, **kw)


class no_bit_check:
    """Context manager: both sides draw lambda = 0, i.e. the bit check is
    switched off.  A proof that verifies ONLY inside this block is one whose
    linear relation holds and that the bit check alone refuses."""

    def __enter__(self):
        self.orig = kp._draw_challenges

        def patched(transcript, lay):
            ch = self.orig(transcript, lay)
            ch["lam"] = (0, 0)
            return ch
        kp._draw_challenges = patched

    def __exit__(self, *exc):
        kp._draw_challenges = self.orig


# ===================================================================== helpers
class TestLayoutAndWitness(unittest.TestCase):
    def test_layout(self):
        lay = KEY.lay
        self.assertEqual(lay.rows, D_TOY + 24 + 32)
        self.assertEqual((lay.eb, lay.wb), (6, 8))
        self.assertEqual(lay.nlm, 2 * 16 + 6 * lay.rows)
        self.assertEqual(lay.n_misc, lay.nlm + 8 * D_TOY + 119)
        self.assertEqual(lay.nlr, lay.nlm + -(-lay.n_misc // 128))
        self.assertGreaterEqual(lay.nl, lay.nlr + 1)                 # at least the mask line
        self.assertEqual(lay.nl & (lay.nl - 1), 0)
        self.assertEqual(lay.k, lay.kh + 7)
        # all positions are distinct and inside the constrained region
        pos = [lay.s_pos(h, j, k) for h in range(2) for j in range(lay.n) for k in range(SLOTS)]
        pos += [lay.e_pos(b, i, k) for b in range(lay.eb) for i in range(lay.rows) for k in range(SLOTS)]
        pos += [lay.w_pos(b, i) for b in range(lay.wb) for i in range(lay.d)]
        pos += [lay.d_pos(c, b) for c in range(4) for b in range(1 if c == 0 else 0, 30)]
        self.assertEqual(len(set(pos)), len(pos))
        self.assertEqual(len(pos), lay.real_bits)
        self.assertEqual(sorted(pos), list(range(lay.real_bits)))
        self.assertRaises(ValueError, lay.d_pos, 0, 0)
        # the real sizes of the brief
        big = kp.make_layout(4096, ky.EncParams(n=3072, m=6144), kp.KeyProofParams())
        self.assertEqual((big.rows, big.k), (10272, 24))
        self.assertEqual(kp.make_layout(3584, ky.EncParams(n=3072, m=6144), kp.KeyProofParams()).k, 23)
        self.assertEqual(kp.make_layout(4096, ky.EncParams(n=2560, m=5120), kp.KeyProofParams()).k, 23)

    def test_bad_parameters(self):
        for bad in (kp.KeyProofParams(blowup=3), kp.KeyProofParams(queries=0), kp.KeyProofParams(error_bits=1),
                    kp.KeyProofParams(blowup=EvilInt(4)), kp.KeyProofParams(queries=True), "x"):
            self.assertRaises(ValueError, kp.make_layout, D_TOY, ENC, bad)
        # 5 error bits cannot hold errors clipped at 20
        self.assertRaises(ValueError, kp.make_layout, D_TOY, ENC, kp.KeyProofParams(error_bits=5))
        kp.make_layout(D_TOY, dataclasses.replace(ENC, tail=4.68), kp.KeyProofParams(error_bits=5))
        self.assertRaises(ValueError, kp.make_layout, EvilInt(D_TOY), ENC, PRM)
        self.assertRaises(ValueError, kp.make_layout, D_TOY, "enc", PRM)

    def test_proven_bounds(self):
        b = kp.proven_bounds(4096, ky.EncParams(n=3072, m=6144), kp.KeyProofParams())
        self.assertEqual(b["error_bound"], 32)
        self.assertEqual(b["w_bound"], 128)
        self.assertEqual(b["noise_max"], (4096 * 128 + 6144 + 32) * 32)
        self.assertTrue(b["noise_ok"] and b["score_ok"])
        # the honest bounds of keys.py are inside the proven ones
        hb = ky.bounds(4096, ky.EncParams(n=3072, m=6144))
        self.assertLess(hb["noise_max"], b["noise_max"])
        # the score bound and the threshold clamp use the PROVEN weight range (review finding A5)
        self.assertEqual(hb["score_max"], b["score_max"])

    def test_pack_unpack(self):
        lay = KEY.lay
        X = KEY.X()
        self.assertEqual(X.shape, (lay.nlr, 128))
        self.assertLessEqual(int(X.max()), 1)
        S, E, w, D = kp.unpack_witness(lay, X)
        self.assertTrue(np.array_equal(S, KEY.S) and np.array_equal(E, KEY.E) and np.array_equal(w, KEY.w))
        self.assertEqual(D, KEY.D)
        self.assertTrue(kp.check_key(KEY.pk, lay, S, E, w, D))
        self.assertTrue(np.array_equal(kp.derive_errors(KEY.pk, lay, KEY.S, KEY.w, KEY.D), KEY.E))
        # the padding of the slot-0 block is zero
        self.assertEqual(int(X.reshape(-1)[lay.real_bits:].max(initial=0)), 0)
        # extreme values of every range
        rng = np.random.default_rng(3)
        S2 = rng.integers(-1, 2, size=KEY.S.shape)
        E2 = rng.integers(-32, 32, size=KEY.E.shape)
        E2[0, 0], E2[1, 1], E2[-1, -1], E2[-1, 0] = -32, 31, -32, 31
        w2 = rng.integers(-128, 128, size=lay.d)
        w2[0], w2[1] = -128, 127
        for D2 in ([1, 0, 0, 0], [(1 << 30) - 1] * 4, [3, 1 << 29, 5, 1]):
            got = kp.unpack_witness(lay, kp.pack_witness(lay, S2, E2, w2, D2))
            self.assertTrue(np.array_equal(got[0], S2) and np.array_equal(got[1], E2)
                            and np.array_equal(got[2], w2))
            self.assertEqual(got[3], D2)
        # the strict packer refuses every out-of-range secret
        for (S3, E3, w3, D3) in [(bump_int(S2, (2, 5), 2), E2, w2, KEY.D), (S2, bump_int(E2, (4, 7), 32), w2, KEY.D),
                                 (S2, bump_int(E2, (4, 0), -33), w2, KEY.D), (S2, E2, bump_int(w2, 3, 128), KEY.D),
                                 (S2, E2, bump_int(w2, 3, -129), KEY.D), (S2, E2, w2, [2, 1, 1, 1]),
                                 (S2, E2, w2, [1, 1 << 30, 1, 1]), (S2, E2, w2, [1, 1, -1, 1])]:
            self.assertRaises(ValueError, kp.pack_witness, lay, S3, E3, w3, D3)
            Xb = kp.pack_witness(lay, S3, E3, w3, D3, strict=False)
            self.assertGreater(int(Xb.max()), 1)             # some entry is not a bit ...
            self.assertEqual(int((Xb > U64(1)).sum()), 1)    # ... exactly one

    def test_linear_form_matches_the_key_equations(self):
        """sum_idx W(idx) T(idx) - V  ==  sum_{i,k} rho^i gamma^k (A S + E + DELTA pay - B)[i, k]
        for ANY table of bits (S, E, w, D := the integers it encodes), with the
        right-hand side computed from Python integers."""
        lay, pk = KEY.lay, KEY.pk
        rng = np.random.default_rng(5)
        A = pk.masks().astype(object)
        B = pk.bodies.astype(object)
        for trial, X in enumerate([KEY.X(), rng.integers(0, 2, size=(lay.nlr, 128)).astype(U64)]):
            S, E, w, D = kp.unpack_witness(lay, X)
            ch = dict(rho=rng.integers(0, P, size=2, dtype=U64), gamma=rng.integers(0, P, size=2, dtype=U64))
            pub = kp._public(lay, pk.masks(), pk.bodies, ch)
            W = kp.coeff_table(lay, pub)
            T = np.zeros(lay.nl * 128, dtype=U64)
            T[:lay.nlr * 128] = X.reshape(-1)
            lhs = dp._es(dp._t(g.edot_base(W, T)), pub["V"])
            resid = A @ S.astype(object) + E.astype(object) - B
            resid[:lay.d, 0] += DELTA * lay.guard * w.astype(object)
            for t in range(WIRES):
                for c in range(CHUNKS):
                    resid[lay.d + lay.m + t, 1 + CHUNKS * t + c] += DELTA * 4 * D[c]
            resid = resid % P
            rho, gam = dp._t(ch["rho"]), dp._t(ch["gamma"])
            rhs, rp = (0, 0), (1, 0)
            for i in range(lay.rows):
                row, gk = (0, 0), (1, 0)
                for k in range(SLOTS):
                    row = dp._ea(row, dp._esc(gk, int(resid[i, k])))
                    gk = dp._em(gk, gam)
                rhs = dp._ea(rhs, dp._em(rp, row))
                rp = dp._em(rp, rho)
            self.assertEqual(lhs, rhs, trial)
            if trial == 0:
                self.assertEqual(lhs, (0, 0))               # the honest key satisfies every equation
            else:
                self.assertNotEqual(lhs, (0, 0))

    def test_weights_at_match_dense_tables(self):
        lay, pk = KEY.lay, KEY.pk
        rng = np.random.default_rng(6)
        ch = dict(rho=rng.integers(0, P, size=2, dtype=U64), gamma=rng.integers(0, P, size=2, dtype=U64),
                  rho_b=rng.integers(0, P, size=(lay.k, 2), dtype=U64))
        pub = kp._public(lay, pk.masks(), pk.bodies, ch)
        rs = rng.integers(0, P, size=(lay.k, 2), dtype=U64)
        w_lin, w_zc = kp._weights_at(lay, pub, ch, rs)
        self.assertEqual(w_lin, dp._t(mle_eval(kp.coeff_table(lay, pub), rs, base=False)))
        Z = g.eq_table(ch["rho_b"])
        Z[lay.nlr * 128:] = 0
        self.assertEqual(w_zc, dp._t(mle_eval(Z, rs, base=False)))

    def test_sumcheck_matches_the_dense_definition(self):
        """The structured prover (rank-one weights, separate slot-0 block,
        mask line outside the loops) against the textbook sumcheck on dense
        tables, for a table with arbitrary field elements."""
        lay, pk = KEY.lay, KEY.pk
        rng = np.random.default_rng(7)
        ch = dict(rho=rng.integers(0, P, size=2, dtype=U64), gamma=rng.integers(0, P, size=2, dtype=U64),
                  rho_b=rng.integers(0, P, size=(lay.k, 2), dtype=U64),
                  lam=tuple(int(v) for v in rng.integers(0, P, size=2, dtype=U64)), rho_g=(0, 0))
        pub = kp._public(lay, pk.masks(), pk.bodies, ch)
        rs = rng.integers(0, P, size=(lay.k, 2), dtype=U64)
        for X in (KEY.X(), rng.integers(0, P, size=(lay.nlr, 128), dtype=U64)):
            mask_line = rng.integers(0, P, size=128, dtype=U64)
            T = np.zeros((lay.nl, 128), dtype=U64)
            T[:lay.nlr], T[-1] = X, mask_line
            T = g.base_to_ext(T.reshape(-1))
            W = kp.coeff_table(lay, pub)
            Z = g.eq_table(ch["rho_b"])
            Z[lay.nlr * 128:] = 0
            one = g.e_one()
            lam = dp._a(ch["lam"])

            def total(Tz, Wz, Zz):
                return g.eadd(g.edot(Tz, Wz), g.emul(lam, g.edot(Zz, g.emul(Tz, g.esub(Tz, one)))))
            claim = dp._t(total(T, W, Z))
            rounds, rs_out, y, q_r = kp._run_rounds(lay, pub, ch, X, mask_line, None, claim, rs)
            self.assertIsNone(q_r)
            self.assertTrue(np.array_equal(rs_out, rs))
            for j in range(lay.k):
                t0, t1 = (T[0::2], W[0::2], Z[0::2]), (T[1::2], W[1::2], Z[1::2])
                for z in range(4):
                    cur = [g.eadd(a, g.emul(g.esub(b, a), np.array([z, 0], dtype=U64))) for a, b in zip(t0, t1)]
                    self.assertEqual(dp._t(total(*cur)), dp._t(rounds[j, z]), (j, z))
                T, W, Z = (g.eadd(a, g.emul(g.esub(b, a), rs[j])) for a, b in zip(t0, t1))
            self.assertEqual(y, dp._t(T[0]))
            # ... and the verifier's final check closes on it
            w_lin, w_zc = kp._weights_at(lay, pub, ch, rs)
            kp.algebraic_checks(lay, rounds, claim, rs, w_lin, w_zc, ch["lam"], None, dp._a(y), None)


def bump_int(a, idx, to):
    a = np.array(a, copy=True)
    a[idx] = to
    return a


# ================================================================= completeness
class TestComplete(unittest.TestCase):
    def test_honest_keygen(self):
        proof = prove(KEY)
        pk = verify(KEY.pk, proof)
        self.assertIsNot(pk, KEY.pk)                               # the canonical copy
        self.assertEqual(pk.digest(), KEY.pk.digest())
        self.assertEqual(proof.size_bytes(), sum(proof.breakdown().values()))
        self.assertEqual(proof.rounds.shape, (KEY.lay.k, 4, 2))
        verify(KEY.pk, proof, expected_d=D_TOY)
        self.assertRaises(VerificationError, verify, KEY.pk, proof, expected_d=D_TOY + 1)
        self.assertRaises(TypeError, verify, KEY.pk, proof, None)          # the agreed parameters are required
        self.assertRaises(TypeError, verify, KEY.pk, proof, "toy")
        self.assertRaises(TypeError, verify, KEY.pk, proof, expected_d=EvilInt(D_TOY))
        # sk without the errors (the default of keygen): the prover re-derives them
        sk2 = dataclasses.replace(KEY.sk, errors=None)
        verify(KEY.pk, kp.prove_key(sk2, KEY.pk, KEY.w, params=PRM))

    def test_other_shapes(self):
        # the "toy" preset of keys.py, d not a power of two, another guard factor, 5 error bits
        for (d, enc, prm) in [(48, ky.preset("toy"), PRM), (5, ky.EncParams(n=7, m=9), PRM),
                              (20, ky.EncParams(n=16, m=24, guard=4), PRM),
                              (9, ky.EncParams(n=8, m=16, tail=4.68), kp.KeyProofParams(queries=TQ, error_bits=5))]:
            rng = np.random.default_rng(d)
            w = rng.integers(-127, 128, size=d)
            sk, pk = ky.keygen(w, enc, rng, seed=bytes([d]) * 32)
            proof = kp.prove_key(sk, pk, w, params=prm)
            kp.verify_key(pk, proof, enc, params=prm, expected_d=d)
            evil = add_body(pk, [(d + enc.m_rows + 1, 1 + 4 + 2, 2 * DELTA)])
            self.assertRaises(VerificationError, kp.verify_key, evil, proof, enc, params=prm)

    def test_boundary_values_are_accepted(self):
        """Errors at -32 and 31, weights at -128 and 127, extreme D: inside the
        proven ranges (keygen itself never produces them)."""
        rng = np.random.default_rng(8)
        lay = KEY.lay
        S = rng.integers(-1, 2, size=KEY.S.shape)
        E = rng.integers(-32, 32, size=KEY.E.shape)
        E[0, 0], E[1, 5], E[lay.d + 2, 0], E[-1, -1] = -32, 31, 31, -32
        w = rng.integers(-128, 128, size=lay.d)
        w[0], w[1] = -128, 127
        for D in ([1, 0, 0, 0], [(1 << 30) - 1] * 4):
            pk = make_key(S, E, w, D, ENC)
            self.assertTrue(kp.check_key(pk, lay, S, E, w, D))
            sk = ky.SecretKey(S=S.astype(np.int8), D=np.array(D, dtype=U64), params=ENC)
            verify(pk, kp.prove_key(sk, pk, w, params=PRM))

    def test_backends(self):
        big = Key(d=48, enc=ky.preset("toy"), seed=3)              # large enough for the worker processes
        proof = prove(big, threads=4)
        verify(big.pk, proof, big.enc)
        if native.available():
            proof = prove(KEY, backend="native", threads=2)
            verify(KEY.pk, proof)
            verify(KEY.pk, proof, backend="native")
            verify(KEY.pk, prove(KEY), backend="native")
        else:
            self.skipTest("zkprobe/native/libgl.so not built")

    def test_host_commitment_equals_the_reference(self):
        """keyproof._commit_host (rows encoded in chunks / threads) returns the
        commitment and the state of ligero_zk.commit when both are fed the same
        random bytes."""
        import zkprobe.deferred.keyproof as mod
        rng = np.random.default_rng(11)
        real = os.urandom

        class Fake:
            def __init__(self):
                self.gen = np.random.default_rng(99)

            def __call__(self, n):
                return self.gen.bytes(n)
        for (m, m1, threads) in [(10, 5, 1), (12, 3, 4), (9, 0, 3), (11, 11, 2), (18, 9, 1), (18, 9, 4)]:
            v = rng.integers(0, P, size=1 << m, dtype=U64)
            v[: 1 << (m - 1)] = rng.integers(0, 2, size=1 << (m - 1))
            pcs = ligero_zk.PCSParams(queries=TQ, m1=m1)
            try:
                os.urandom = Fake()
                com_a, st_a = ligero_zk.commit(v, pcs)
                os.urandom = Fake()
                com_b, st_b = mod._commit_host(v, pcs, threads)
            finally:
                os.urandom = real
            self.assertEqual(com_a, com_b)
            self.assertTrue(np.array_equal(st_a.Mx, st_b.Mx) and np.array_equal(st_a.enc_t, st_b.enc_t))
            self.assertEqual(st_a.salts, st_b.salts)
            self.assertEqual(st_a.layers, st_b.layers)

    def test_native_rounds_equal_numpy(self):
        if not native.available():
            self.skipTest("zkprobe/native/libgl.so not built")
        sec = {}
        proof = prove(KEY, _secrets=sec)
        lay, ch, pub = sec["lay"], sec["ch"], sec["pub"]
        res = []
        for backend in (None, "native"):
            lc = np.zeros((lay.nlr, 2), dtype=U64)
            lc[:lay.nlm] = pub["lc"]
            it = iter(sec["rs"])
            res.append(kp.sumcheck_rounds(KEY.X(), sec["T"][-1], lc, pub["gv"], g.eq_table(ch["rho_b"][:kp.KC]),
                                          g.eq_table(ch["rho_b"][kp.KC:])[:lay.nlr],
                                          pub["Wm"].reshape(lay.nm, 128, 2), ch["lam"], lay, sec["q"],
                                          ch["rho_g"], sec["claim"], lambda m: next(it), backend=backend))
        self.assertTrue(np.array_equal(res[0][0], res[1][0]))
        self.assertEqual(res[0][2:], res[1][2:])
        self.assertTrue(np.array_equal(res[0][0], proof.rounds))
        pub_n = kp._public(lay, KEY.pk.masks(), KEY.pk.bodies, ch, "native")
        for name in ("c", "lc", "gv", "Wm"):
            self.assertTrue(np.array_equal(pub[name], pub_n[name]), name)
        self.assertEqual(pub["V"], pub_n["V"])


# ============================================================== malformed keys
class TestMalformedKeys(unittest.TestCase):
    """For every malformed key: the honest prover refuses it, and three
    cheating provers are rejected by the verifier:
      A  a table of honest BITS (the nearest well-formed secrets): the linear
         relation is false;
      B  the table that makes the linear relation TRUE over F_p (the excess is
         written into non-bit entries); checked to verify when the bit check
         is switched off, so the rejection is the bit check's;
      C  the honest proof of the honest key, presented with the malformed key."""

    @classmethod
    def setUpClass(cls):
        cls.honest_proof = prove(KEY)
        cls.seen = set()
        verify(KEY.pk, cls.honest_proof)

    def reject(self, evil, S=None, w=None, D=None):
        """The first malformed key of every test gets the full treatment (the
        prover's self-checks and the control runs without the bit check); the
        others the three rejections only."""
        full = self._testMethodName not in self.seen
        self.seen.add(self._testMethodName)
        key, lay = KEY, KEY.lay
        S = key.S if S is None else np.asarray(S)
        w = key.w if w is None else np.asarray(w)
        D = key.D if D is None else list(D)
        e_max, w_max = 1 << (lay.eb - 1), 1 << (lay.wb - 1)
        E = kp.derive_errors(evil, lay, S, w, D)
        self.assertFalse(kp.check_key(evil, lay, S, E, w, D))                  # not a well-formed key
        # the honest prover refuses
        sk = ky.SecretKey(S=S.astype(np.int8), D=np.array([v % (1 << 62) for v in D], dtype=U64), params=key.enc)
        self.assertRaises(ValueError, kp.prove_key, sk, evil, w, params=PRM)
        # A: nearest well-formed secrets
        Dn = [v % (1 << 30) for v in D]
        Dn[0] |= 1
        Xa = kp.pack_witness(lay, np.clip(S, -1, 1), np.clip(E, -e_max, e_max - 1),
                             np.clip(w, -w_max, w_max - 1), Dn)
        pa = kp.prove_key_table(evil, Xa, params=PRM, _unsafe=True)
        self.assertRaises(VerificationError, verify, evil, pa)
        # B: linear relation true, some entries are not bits
        Xb = kp.pack_witness(lay, S, E, w, D, strict=False)
        self.assertGreater(int(Xb.max()), 1)
        self.assertRaises(ValueError, kp.prove_key_table, evil, Xb, params=PRM)
        pb = kp.prove_key_table(evil, Xb, params=PRM, _unsafe=True)
        self.assertRaises(VerificationError, verify, evil, pb)
        if full:
            self.assertRaises(ValueError, kp.prove_key_table, evil, Xa, params=PRM)   # self-check of the prover
            with no_bit_check():
                verify(evil, kp.prove_key_table(evil, Xb, params=PRM, _unsafe=True))
                self.assertRaises(VerificationError, verify, evil,
                                  kp.prove_key_table(evil, Xa, params=PRM, _unsafe=True))
        # C: the honest proof does not carry over
        self.assertRaises(VerificationError, verify, evil, self.honest_proof)
        return Xb

    def test_guard_bit_key_of_the_known_limitation(self):
        """The key of tests/test_deferred.py::
        test_malformed_key_that_reveals_the_score_is_refused_by_the_key_proof:
        every authentication payload is DELTA * (4 D_c + 2)."""
        key, lay = KEY, KEY.lay
        evil = add_body(key.pk, [(key.auth0 + t, 1 + 4 * t + c, 2 * DELTA) for t in range(32) for c in range(4)])
        self.reject(evil)
        # a third cheat for this key: D_c + 1/2 in the D bits (4 non-bit entries among all of them)
        X = key.X().reshape(-1)
        X[lay.d_pos(0, 1)] = (int(X[lay.d_pos(0, 1)]) + pow(4, P - 2, P)) % P      # weight 2
        for c in (1, 2, 3):
            X[lay.d_pos(c, 0)] = (int(X[lay.d_pos(c, 0)]) + INV2) % P
        X = X.reshape(lay.nlr, 128)
        self.assertEqual(int((X > U64(1)).sum()), 4)
        pr = kp.prove_key_table(evil, X, params=PRM, _unsafe=True)
        self.assertRaises(VerificationError, verify, evil, pr)
        with no_bit_check():
            verify(evil, kp.prove_key_table(evil, X, params=PRM, _unsafe=True))
        # one wire only, one chunk only
        self.reject(add_body(key.pk, [(key.auth0 + 17, 1 + 4 * 17 + 3, 2 * DELTA)]))
        self.reject(add_body(key.pk, [(key.auth0 + 0, 1, DELTA)]))

    def test_authentication_payload_in_a_wrong_slot(self):
        key = KEY
        t, c = 5, 2
        amount = 4 * DELTA * key.D[c]
        # moved to the same chunk of the next wire, to another chunk of the same wire, to slot 0
        for dst in (1 + 4 * (t + 1) + c, 1 + 4 * t + 3, 0):
            self.reject(add_body(key.pk, [(key.auth0 + t, 1 + 4 * t + c, -amount), (key.auth0 + t, dst, amount)]))
        # an extra copy in a foreign slot, and the payload of wire t in row t + 1
        self.reject(add_body(key.pk, [(key.auth0 + t, 1 + 4 * 9 + c, amount)]))
        self.reject(add_body(key.pk, [(key.auth0 + t, 1 + 4 * t + c, -amount),
                                      (key.auth0 + t + 1, 1 + 4 * t + c, amount)]))

    def test_different_offsets_on_different_wires(self):
        key = KEY
        self.reject(add_body(key.pk, [(key.auth0 + 3, 1 + 4 * 3 + 1, 4 * DELTA)]))        # D_1 + 1 on wire 3
        self.reject(add_body(key.pk, [(key.auth0 + 31, 1 + 4 * 31, 8 * DELTA)]))          # D_0 + 2 on wire 31

    def test_payload_in_a_rerandomisation_row(self):
        key, d = KEY, KEY.d
        for (j, k, amount) in [(5, 7, 4 * DELTA * 123), (0, 0, 8 * DELTA), (key.enc.m_rows - 1, 128, DELTA),
                               (3, 1, 2 * DELTA)]:
            self.reject(add_body(key.pk, [(d + j, k, amount)]))

    def test_payload_elsewhere(self):
        key = KEY
        self.reject(add_body(key.pk, [(3, 9, 5 * DELTA)]))                       # probe row, slot >= 1
        self.reject(add_body(key.pk, [(0, 0, DELTA)]))                           # G w + 1: not a multiple of G
        self.reject(add_body(key.pk, [(key.auth0 + 2, 0, DELTA)]))               # authentication row, slot 0

    def test_error_outside_the_bound(self):
        key = KEY
        for (i, k, target) in [(0, 0, 32), (2, 77, -33), (key.d + 4, 0, -33), (key.d + 9, 128, 32),
                               (key.auth0 + 6, 0, 32), (key.auth0 + 6, 1 + 24 + 1, -33), (key.auth0 + 6, 100, 32)]:
            self.reject(add_body(key.pk, [(i, k, target - int(key.E[i, k]))]))
        self.reject(add_body(key.pk, [(1, 1, 1 << 20)]))
        self.reject(add_body(key.pk, [(1, 1, (P - 1) // 2)]))
        # control: the same entries at 31 and -32 are fine
        pk = add_body(key.pk, [(2, 77, 31 - int(key.E[2, 77])), (key.d + 4, 0, -32 - int(key.E[key.d + 4, 0]))])
        verify(pk, kp.prove_key(key.sk, pk, key.w, params=PRM))

    def test_non_ternary_key_entry(self):
        key = KEY
        for (j, k, val) in [(0, 0, 2), (3, 17, -2), (key.enc.n - 1, 128, 2), (5, 0, 3)]:
            S = bump_int(key.S, (j, k), val)
            self.reject(make_key(S, key.E, key.w, key.D, key.enc, seed=key.pk.seed), S=S)

    def test_weight_outside_8_bits(self):
        key = KEY
        for (i, val) in [(0, 128), (key.d - 1, -129), (4, 1000), (4, -(1 << 20))]:
            w = bump_int(key.w, i, val)
            self.reject(make_key(key.S, key.E, w, key.D, key.enc, seed=key.pk.seed), w=w)
        # control: -128 is inside the proven range (keygen's own bound is 127)
        w = bump_int(key.w, 2, -128)
        pk = make_key(key.S, key.E, w, key.D, key.enc, seed=key.pk.seed)
        verify(pk, kp.prove_key(key.sk, pk, w, params=PRM))

    def test_offset_chunks_out_of_range_or_d0_even(self):
        key = KEY
        for D in ([key.D[0] - 1] + key.D[1:], [key.D[0] + 1] + key.D[1:], [0, 0, 0, 0],
                  key.D[:2] + [1 << 30] + key.D[3:], key.D[:3] + [(1 << 31) + 5],
                  [key.D[0] + (1 << 30)] + key.D[1:]):
            self.reject(make_key(key.S, key.E, key.w, D, key.enc, seed=key.pk.seed), D=D)

    def test_non_bit_caught_only_by_the_bit_check(self):
        # one entry of the table is 2 and the key is the matching (malformed) one
        key, lay = KEY, KEY.lay
        cases = [(lay.s_pos(1, 3, 40), 2), (lay.s_pos(0, 0, 0), P - 1), (lay.e_pos(5, 7, 12), INV2),
                 (lay.e_pos(0, lay.rows - 1, 0), 2), (lay.w_pos(7, 2), P - 1), (lay.d_pos(0, 1), 2),
                 (lay.d_pos(3, 29), INV2), (lay.real_bits - 1, 3)]
        for (pos, val) in cases:
            X = key.X().reshape(-1)
            X[pos] = val
            X = X.reshape(lay.nlr, 128)
            # the key (same seed) whose equations this table satisfies over F_p
            evil = key_for_table(key, lay, X)
            pr = kp.prove_key_table(evil, X, params=PRM, _unsafe=True)
            self.assertRaises(VerificationError, verify, evil, pr)
            with no_bit_check():
                verify(evil, kp.prove_key_table(evil, X, params=PRM, _unsafe=True))
        # an entry of the zero padding of the slot-0 block set to 1: still a bit, weight zero, accepted
        X = key.X().reshape(-1)
        self.assertLess(lay.real_bits, lay.nlr * 128)
        X[lay.real_bits] = 1
        verify(key.pk, kp.prove_key_table(key.pk, X.reshape(lay.nlr, 128), params=PRM))
        X[lay.real_bits] = 2                                 # ... but it is under the bit check
        pr = kp.prove_key_table(key.pk, X.reshape(lay.nlr, 128), params=PRM, _unsafe=True)
        self.assertRaises(VerificationError, verify, key.pk, pr)


def key_for_table(key, lay, X):
    """The public key (same seed) whose equations hold over F_p for the table
    X with ARBITRARY field entries: bodies = the linear image of X, computed
    with Python integers from the digit weights."""
    Xo = np.asarray(X).astype(object)
    misc = Xo[lay.nlm:].reshape(-1)
    full = np.concatenate([misc[:lay.nlm, None], Xo[:lay.nlm]], axis=1)
    n, rows, d = lay.n, lay.rows, lay.d
    S = full[:n] + full[n:2 * n] - 1
    E = -(1 << (lay.eb - 1)) + sum(full[2 * n + b * rows:2 * n + (b + 1) * rows] * (1 << b) for b in range(lay.eb))
    w = -(1 << (lay.wb - 1)) + sum(misc[lay.nlm + b * d:lay.nlm + (b + 1) * d] * (1 << b) for b in range(lay.wb))
    base = lay.nlm * 128
    D = [(1 if c == 0 else 0) + sum(int(misc[lay.d_pos(c, b) - base]) << b for b in range(1 if c == 0 else 0, 30))
         for c in range(4)]
    return make_key(S, E, w, D, key.enc, seed=key.pk.seed)


# ===================================================================== binding
class TestBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = prove(KEY)
        verify(KEY.pk, cls.proof)

    def test_body_changed_after_the_proof(self):
        pk = KEY.pk
        for (i, k) in [(0, 0), (KEY.d, 3), (KEY.auth0, 1), (KEY.rows - 1, 128), (7, 64)]:
            for by in (1, P - 1, DELTA):
                self.assertRaises(VerificationError, verify, add_body(pk, [(i, k, by)]), self.proof)
        evil = copy.deepcopy(pk)
        evil.bodies[[0, 1]] = evil.bodies[[1, 0]]                  # two probe rows swapped
        self.assertRaises(VerificationError, verify, evil, self.proof)

    def test_other_seed_or_parameters(self):
        pk = KEY.pk
        evil = copy.deepcopy(pk)
        evil.seed = bytes([2]) * 32
        evil._masks = None
        self.assertRaises(VerificationError, verify, evil, self.proof)
        # a stale mask cache shipped with the key is ignored (the masks come from the seed)
        evil = copy.deepcopy(pk)
        evil._masks = pk.masks().copy()
        evil._masks[0, 0] ^= U64(1)
        verify(evil, self.proof)
        for field, val in (("guard", 4), ("w_bound", 255), ("w_bound", 63), ("n", 15), ("m", 25), ("name", "x")):
            evil = copy.deepcopy(pk)
            evil.params = dataclasses.replace(pk.params, **{field: val})
            evil._masks = None
            self.assertRaises(VerificationError, verify, evil, self.proof)           # not the agreed parameters
            if field == "name":              # a label only: not part of the statement
                verify(evil, self.proof, evil.params)
            else:                            # ... and the proof is not a proof for those parameters
                self.assertRaises(VerificationError, verify, evil, self.proof, evil.params)
        self.assertRaises(VerificationError, verify, pk, self.proof, ky.preset("toy"))
        self.assertRaises(VerificationError, verify, pk, self.proof, dataclasses.replace(ENC, guard=4))

    def test_context_and_verifier_parameters(self):
        pk = KEY.pk
        pr = prove(KEY, context=b"session-1")
        verify(pk, pr, context=b"session-1")
        self.assertRaises(VerificationError, verify, pk, pr, context=b"session-2")
        self.assertRaises(VerificationError, verify, pk, pr)
        self.assertRaises(TypeError, verify, pk, pr, context="session-1")
        # weaker PCS parameters than the verifier's, or another error range
        weak = kp.KeyProofParams(queries=8)
        pw = prove(KEY, params=weak)
        verify(pk, pw, params=weak)
        self.assertRaises(VerificationError, verify, pk, pw)
        self.assertRaises(VerificationError, verify, pk, prove(KEY, params=kp.KeyProofParams(queries=TQ, blowup=2)))
        p7 = prove(KEY, params=kp.KeyProofParams(queries=TQ, error_bits=7))      # proves only |e| <= 64
        self.assertRaises(VerificationError, verify, pk, p7)
        self.assertRaises(ValueError, verify, pk, self.proof, params="x")
        self.assertRaises(ValueError, verify, pk, self.proof, backend="fpga")     # the caller's mistake, not a rejection
        self.assertRaises(ValueError, prove, KEY, backend="fpga")

    def test_proof_of_another_key(self):
        other = Key(seed=2)
        po = prove(other)
        verify(other.pk, po)
        self.assertRaises(VerificationError, verify, KEY.pk, po)
        self.assertRaises(VerificationError, verify, other.pk, self.proof)

    def test_noise_requirement_is_enforced_with_the_proven_bound(self):
        # d * 128 * 32 close to DELTA: keys.bounds (clipping at 20) accepts, the proven bound does not
        self.assertFalse(kp.proven_bounds(1 << 20, ky.EncParams(n=16, m=24, guard=4, w_bound=1, act_bits=8),
                                          kp.KeyProofParams())["noise_ok"])


# ====================================================================== tamper
class TestTamper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = prove(KEY)
        verify(KEY.pk, cls.proof)

    def bad(self, **changes):
        proof = copy.deepcopy(self.proof)
        for name, val in changes.items():
            setattr(proof, name, val(getattr(proof, name)) if callable(val) else val)
        self.assertRaises(VerificationError, verify, KEY.pk, proof)

    def test_scalars_and_rounds(self):
        k = self.proof.rounds.shape[0]
        for j in (0, 1, kp.KC - 1, kp.KC, k // 2, k - 1):
            for z in range(4):
                for c in range(2):
                    self.bad(rounds=lambda a, j=j, z=z, c=c: bump(a, (j, z, c)))
        for c in range(2):
            self.bad(q_sum=lambda a, c=c: bump(a, c))
            self.bad(y=lambda a, c=c: bump(a, c))
            self.bad(q_r=lambda a, c=c: bump(a, c))

        def shift(a):                               # h(0) + h(1) unchanged
            a = bump(a, (0, 0, 0))
            return bump(a, (0, 1, 0), by=P - 1)
        self.bad(rounds=shift)

    def test_commitments(self):
        lay = KEY.lay
        flip = lambda com: dataclasses.replace(com, root=bytes([com.root[0] ^ 1]) + com.root[1:])
        self.bad(com_t=flip)
        self.bad(com_q=flip)
        other, _ = ligero_zk.commit(np.zeros(1 << lay.k, dtype=U64), kp._pcs_table(lay, PRM))
        self.bad(com_t=other)
        for field, val in (("queries", 0), ("queries", 8), ("queries", 25), ("blowup", 2), ("m1", lay.m1 + 1),
                           ("m", lay.k + 1), ("m2", 0), ("queries", True), ("root", b"short")):
            self.bad(com_t=lambda com, f=field, v=val: dataclasses.replace(com, **{f: v}))
        for field, val in (("queries", 0), ("queries", 8), ("blowup", 2), ("m1", 0), ("m", lay.kq - 1)):
            self.bad(com_q=lambda com, f=field, v=val: dataclasses.replace(com, **{f: v}))
        self.bad(com_t=self.proof.com_q)
        self.bad(com_t=None)
        self.bad(com_q="x")

    def test_openings(self):
        for name in ("open_t", "open_q"):
            def edit(field, fn, name=name):
                def apply(op):
                    setattr(op, field, fn(getattr(op, field)))
                    return op
                self.bad(**{name: apply})
            edit("s", lambda a: bump(a, 0))
            edit("u_star", lambda a: bump(a, (0, 0)))
            edit("u_star", lambda a: bump(a, (a.shape[0] - 1, 1)))
            edit("u_prox", lambda a: bump(a, (1, 0)))
            edit("columns", lambda a: bump(a, (0, 0)))
            edit("columns", lambda a: bump(a, (a.shape[0] - 1, a.shape[1] - 1)))
            edit("salts", lambda s: [bytes(32)] + s[1:])
            edit("paths", lambda p: [[bytes(32)] + p[0][1:]] + p[1:])
            edit("paths", lambda p: p[:-1])
            edit("columns", lambda a: a[:-1])
            edit("u_star", lambda a: a[:-1])
        self.bad(open_t=self.proof.open_q)
        self.bad(open_q=self.proof.open_t)
        self.bad(open_t=None)

    def test_wrong_sizes_types_and_garbage(self):
        self.bad(rounds=lambda a: a[:-1])
        self.bad(rounds=lambda a: a[:, :3])
        self.bad(rounds=lambda a: a.astype(np.int64))
        self.bad(rounds=lambda a: a.tolist())
        self.bad(y=lambda a: a.reshape(1, 2))
        self.bad(q_r=None)
        self.assertRaises(VerificationError, verify, KEY.pk, "not a proof")
        self.assertRaises(VerificationError, verify, KEY.pk, None)
        self.assertRaises(VerificationError, verify, "not a key", self.proof)
        self.assertRaises(VerificationError, verify, None, self.proof)
        # fail closed: whatever sits in a field, the verifier answers VerificationError
        junk = [None, 0, 1.5, "x", b"\x00" * 32, [], [[1, 2]], np.zeros(0, dtype=U64), np.zeros(3, dtype=U64),
                np.zeros((2,), dtype=np.float64), np.array([1, 2], dtype=object), np.zeros((1 << 12, 2), dtype=U64),
                np.zeros((2, 4, 2), dtype=U64), {"a": 1}, (1, 2)]
        for f in dataclasses.fields(kp.KeyProof):
            for v in junk:
                self.bad(**{f.name: v})
        for name in ("open_t", "open_q"):
            for field in ("s", "u_star", "u_prox", "columns", "salts", "paths"):
                for v in junk:
                    def apply(op, field=field, v=v):
                        setattr(op, field, v)
                        return op
                    self.bad(**{name: apply})

        class Sub(kp.KeyProof):
            pass
        sub = Sub(*(getattr(self.proof, f.name) for f in dataclasses.fields(kp.KeyProof)))
        self.assertRaises(VerificationError, verify, KEY.pk, sub)
        # a proof of the ciphertext relation is not a key proof
        fake = dp.DeferredProof(self.proof.com_t, self.proof.com_q, self.proof.q_sum, self.proof.rounds,
                                self.proof.y, np.zeros((1, 2), dtype=U64), self.proof.q_r, self.proof.open_t,
                                self.proof.open_q)
        self.assertRaises(VerificationError, verify, KEY.pk, fake)

    def test_misreporting_objects_are_refused(self):
        """Every object below wraps the HONEST proof or the HONEST key, so the
        only reason to reject is the object itself (zkprobe/canon.py)."""
        pr = self.proof
        for name in ("com_t", "com_q"):
            for field in ("queries", "blowup", "m", "m1", "m2"):
                self.bad(**{name: lambda com, f=field: dataclasses.replace(com, **{f: EvilInt(getattr(com, f))})})
        self.bad(com_t=lambda com: dataclasses.replace(com, queries=EvilInt(0)))
        self.bad(com_t=lambda com: dataclasses.replace(com, queries=np.int64(com.queries)))
        self.bad(com_t=lambda com: dataclasses.replace(com, root=bytearray(com.root) + b"x"))
        for name in ("open_t", "open_q"):
            for field in ("paths", "salts"):
                def wrap(op, field=field):
                    setattr(op, field, ShortList(getattr(op, field)))
                    return op
                self.bad(**{name: wrap})

            def wrap_inner(op):
                op.paths = [ShortList(pth) for pth in op.paths]
                return op
            self.bad(**{name: wrap_inner})

            def wrap_cols(op):
                op.columns = ShortList(list(op.columns))
                return op
            self.bad(**{name: wrap_cols})

        class Arr(np.ndarray):
            pass
        self.bad(rounds=lambda a: a.view(Arr))
        self.bad(y=lambda a: a.view(Arr))

        class Flip:
            def __init__(self, proof):
                self.__dict__.update({f.name: getattr(proof, f.name) for f in dataclasses.fields(proof)})
                self.reads = 0

            @property
            def y(self):
                self.reads += 1
                return pr.y if self.reads == 1 else bump(pr.y, 0)
        self.assertRaises(VerificationError, verify, KEY.pk, Flip(pr))
        # the public key object
        pk = KEY.pk
        for change in (dict(d=EvilInt(pk.d)), dict(d=np.int64(pk.d)), dict(bodies=pk.bodies.view(Arr)),
                       dict(bodies=pk.bodies.tolist()), dict(bodies=ShortList(pk.bodies.tolist())),
                       dict(seed=bytearray(pk.seed) + b"x"), dict(seed=ShortList(pk.seed)),
                       dict(params=dataclasses.replace(pk.params, n=EvilInt(pk.params.n))),
                       dict(params=dataclasses.replace(pk.params, guard=EvilInt(pk.params.guard))),
                       dict(params=dataclasses.replace(pk.params, w_bound=EvilInt(pk.params.w_bound))),
                       dict(bodies=pk.bodies[:-1]), dict(bodies=pk.bodies.astype(np.int64))):
            evil = copy.copy(pk)
            for name, val in change.items():
                setattr(evil, name, val)
            self.assertRaises(VerificationError, verify, evil, pr)

        class FakeKey:                                   # a look-alike of PublicKey
            def __init__(self):
                self.__dict__.update(pk.__dict__)
        self.assertRaises(VerificationError, verify, FakeKey(), pr)
        # the verifier works on copies: the caller's objects are not modified and still verify
        before, bodies = pr.rounds.copy(), pk.bodies.copy()
        verify(pk, pr)
        self.assertTrue(np.array_equal(before, pr.rounds) and np.array_equal(bodies, pk.bodies))

    def test_non_canonical(self):
        big, top = U64(P), U64(2**64 - 1)

        def setv(idx, v):
            def f(a):
                a = np.array(a, copy=True)
                a[idx] = v
                return a
            return f
        for v in (big, top):
            self.bad(rounds=setv((0, 2, 1), v))
            self.bad(y=setv(0, v))
            self.bad(q_sum=setv(1, v))
            self.bad(q_r=setv(0, v))
        k = (0, 2, 0)
        v = int(self.proof.rounds[k])
        if v < 2**64 - P:
            self.bad(rounds=setv(k, U64(v + P)))
        for name in ("open_t", "open_q"):
            def apply(op):
                op.u_prox = setv((0, 0), big)(op.u_prox)
                return op
            self.bad(**{name: apply})
        evil = copy.deepcopy(KEY.pk)
        evil.bodies[3, 3] = big
        self.assertRaises(VerificationError, verify, evil, self.proof)

    def test_unbound_commitment(self):
        """A prover that is not bound to its table: the root it sends is
        unrelated to the columns it opens."""
        orig = kp._commit_table

        def unbound(v, pcs_params, backend, threads):
            com, st = orig(v, pcs_params, backend, threads)
            fake = dataclasses.replace(com, root=os.urandom(32))
            st.commitment = fake                    # the transcript is consistent with the fake root
            return fake, st
        kp._commit_table = unbound
        try:
            pr = prove(KEY)
        finally:
            kp._commit_table = orig
        self.assertRaises(VerificationError, verify, KEY.pk, pr)
        pr.open_t.paths = ShortList(pr.open_t.paths)
        pr.open_t.salts = ShortList(pr.open_t.salts)
        self.assertRaises(VerificationError, verify, KEY.pk, pr)


# ============================================================== zero knowledge
class TestZeroKnowledge(unittest.TestCase):
    def test_fresh_randomness_changes_every_revealed_value(self):
        a, b = prove(KEY), prove(KEY)
        verify(KEY.pk, a)
        verify(KEY.pk, b)
        self.assertNotEqual(a.com_t.root, b.com_t.root)
        self.assertNotEqual(a.com_q.root, b.com_q.root)
        for name in ("q_sum", "y", "q_r"):
            self.assertFalse(np.array_equal(getattr(a, name), getattr(b, name)), name)
        for j in range(KEY.lay.k):                       # every round, every free value
            for z in (0, 2, 3):
                self.assertFalse(np.array_equal(a.rounds[j, z], b.rounds[j, z]), (j, z))
        for name in ("s", "u_star", "u_prox", "columns"):
            self.assertFalse(np.array_equal(getattr(a.open_t, name), getattr(b.open_t, name)), name)
            self.assertFalse(np.array_equal(getattr(a.open_q, name), getattr(b.open_q, name)), name)

    def test_no_revealed_value_is_an_unmasked_evaluation(self):
        key, lay = KEY, KEY.lay
        sec = {}
        proof = prove(key, _secrets=sec)
        verify(key.pk, proof)
        rs, T, X = sec["rs"], sec["T"], key.X()
        # the committed table: witness bits, zeros, then one line of uniform field elements
        self.assertTrue(np.array_equal(T[:lay.nlr], X))
        self.assertEqual(int(T[lay.nlr:lay.nl - 1].max(initial=0)), 0)
        self.assertEqual(len(set(T[-1].tolist())), 128)
        self.assertGreater(int(T[-1].min()), 1 << 40)
        eq = g.eq_table(rs)
        self.assertTrue(np.array_equal(g.edot_base(eq, T.reshape(-1)), proof.y))
        T0 = T.copy()
        T0[-1] = 0
        unmasked = g.edot_base(eq, T0.reshape(-1))                 # the evaluation of the witness alone
        self.assertFalse(np.array_equal(unmasked, proof.y))
        seen = set(int(v) for v in proof.y) | set(int(v) for v in proof.q_r) | set(int(v) for v in proof.q_sum) \
            | set(int(v) for v in proof.rounds.reshape(-1))
        for name in ("s", "u_star", "u_prox", "columns"):
            seen |= set(int(v) for v in np.asarray(getattr(proof.open_t, name)).reshape(-1))
        # candidates: evaluations of the whole witness and of each part of it (S, E, w, D) at r
        cand = [unmasked]
        eq_lo, eq_hi = g.eq_table(rs[:kp.KC]), g.eq_table(rs[kp.KC:])
        per_line = np.stack([g.dot(X, eq_lo[None, :, c], axis=1) for c in range(2)], axis=-1)
        cand.append(per_line)                                      # every line of bits at r_lo
        for lo, hi in ((0, 2 * lay.n), (2 * lay.n, lay.nlm), (lay.nlm, lay.nlr)):
            cand.append(g.edot(eq_hi[lo:hi], per_line[lo:hi]))
        cand.append(g.edot_base(g.eq_table(sec["ch"]["rho_b"]), T0.reshape(-1)))
        for c in cand:
            for v in np.asarray(c).reshape(-1):
                if int(v) not in (0, 1):                           # an all-zero line evaluates to 0
                    self.assertNotIn(int(v), seen)
        # no opened column of the table commitment is a column of bits
        self.assertGreater(int(np.asarray(proof.open_t.columns).min()), 1)
        # rounds: none of the sent values equals the unmasked round polynomial
        plain, _, y_plain, _ = kp._run_rounds(lay, sec["pub"], sec["ch"], X, T[-1], None, sec["pub"]["V"], rs)
        for j in range(lay.k):
            for z in range(4):
                self.assertFalse(np.array_equal(plain[j, z], proof.rounds[j, z]), (j, z))
        # honest witness: the unmasked sum is V (the bit-check part is 0)
        self.assertEqual(dp._ea(dp._t(plain[0, 0]), dp._t(plain[0, 1])), sec["pub"]["V"])
        self.assertEqual(y_plain, dp._t(proof.y))

    def test_simulator_matches_real_view_distribution(self):
        """Two different witnesses for the SAME public key do not exist here
        (the key determines its secrets), so the test is: for a simulated view,
        made without any secret, the honest prover has randomness that
        produces exactly that view, for two keys of the same shape."""
        for key in (KEY, Key(seed=4)):
            for _ in range(2):
                view = kp.simulate_view(key.pk, PRM)               # made WITHOUT a witness
                self.assertTrue(kp.check_simulated_view(view))
                rounds, y, q_r, G = kp.explain_simulated_view(view, key.X())
                self.assertTrue(np.array_equal(rounds, view["rounds"]))
                self.assertTrue(np.array_equal(y, view["y"]))
                self.assertTrue(np.array_equal(q_r, view["q_r"]))
                self.assertEqual(G, view["G"])
            view["y"] = bump(view["y"], 0)
            self.assertRaises(VerificationError, kp.check_simulated_view, view)

    def test_one_opening_per_commitment(self):
        sec = {}
        prove(KEY, _secrets=sec)
        # every proof makes its own commitments, and the hiding PCS refuses a second opening
        com, st = ligero_zk.commit(np.zeros(16, dtype=U64), ligero_zk.PCSParams(queries=TQ))
        pt = np.zeros((4, 2), dtype=U64)
        from zkprobe.transcript import Transcript
        ligero_zk.open(st, pt, Transcript(b"o"))
        self.assertRaises(RuntimeError, ligero_zk.open, st, pt, Transcript(b"o"))


# ====================================================================== GPU
class TestGpuBackend(unittest.TestCase):
    """backend="gpu" of the prover and of the verifier's rho^T A (CuPy).
    Skipped without a CUDA device."""

    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            cp.zeros(1, dtype=cp.uint64) + 1
        except Exception as exc:
            raise unittest.SkipTest("no usable CuPy / CUDA device: %s" % type(exc).__name__)
        cp.get_default_memory_pool().set_limit(size=8 * 1024 ** 3)
        cls.cp = cp

    def test_gpu_prover_host_verifier(self):
        for key in (KEY, Key(d=48, enc=ky.preset("toy"), seed=3)):
            prm = PRM
            proof = kp.prove_key(key.sk, key.pk, key.w, params=prm, backend="gpu")
            kp.verify_key(key.pk, proof, key.enc, params=prm)
            kp.verify_key(key.pk, proof, key.enc, params=prm, backend="gpu")
            evil = add_body(key.pk, [(key.auth0 + t, 1 + 4 * t + c, 2 * DELTA) for t in range(32) for c in range(4)])
            self.assertRaises(VerificationError, kp.verify_key, evil, proof, key.enc, params=prm, backend="gpu")
            E = kp.derive_errors(evil, key.lay, key.S, key.w, key.D)
            Xb = kp.pack_witness(key.lay, key.S, E, key.w, key.D, strict=False)
            pb = kp.prove_key_table(evil, Xb, params=prm, backend="gpu", _unsafe=True)
            self.assertRaises(VerificationError, kp.verify_key, evil, pb, key.enc, params=prm)

    def test_gpu_sumcheck_equals_host(self):
        sec = {}
        proof = prove(KEY, _secrets=sec)
        lay, ch, pub = sec["lay"], sec["ch"], sec["pub"]
        res = []
        for backend, xp in ((None, np), ("gpu", self.cp), (None, self.cp)):
            lc = np.zeros((lay.nlr, 2), dtype=U64)
            lc[:lay.nlm] = pub["lc"]
            it = iter(sec["rs"])
            res.append(kp.sumcheck_rounds(xp.asarray(KEY.X()), sec["T"][-1], lc, pub["gv"],
                                          g.eq_table(ch["rho_b"][:kp.KC]),
                                          g.eq_table(ch["rho_b"][kp.KC:])[:lay.nlr],
                                          pub["Wm"].reshape(lay.nm, 128, 2), ch["lam"], lay, sec["q"],
                                          ch["rho_g"], sec["claim"], lambda m: next(it), backend=backend))
        for other in res[1:]:
            self.assertTrue(np.array_equal(res[0][0], other[0]))
            self.assertEqual(res[0][2:], other[2:])
        self.assertTrue(np.array_equal(res[0][0], proof.rounds))
        pub_g = kp._public(lay, self.cp.asarray(KEY.pk.masks()), KEY.pk.bodies, ch, "gpu")
        for name in ("c", "lc", "Wm"):
            self.assertTrue(np.array_equal(pub[name], pub_g[name]), name)
        self.assertEqual(pub["V"], pub_g["V"])


# ===================================================================== bench
def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _maxrss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _bench_key(d, n, m, eb):
    """Real key generation at the given sizes (deterministic)."""
    name = {(3072, 6144): "sec128", (2560, 5120): "standard", (1024, 2048): "demo"}.get((n, m))
    enc = ky.preset(name) if name else ky.EncParams(n=n, m=m, name="bench")
    if eb < 6:                                   # clip the errors at 15 instead of 20 (keygen parameter)
        enc = dataclasses.replace(enc, tail=4.68)
    rng = np.random.default_rng(d * 7 + n)
    w = rng.integers(-127, 128, size=d)
    sk, pk = ky.keygen(w, enc, rng, seed=bytes([n % 251]) * 32)
    return enc, w, sk, pk


def bench_prove(argv):
    """One prover run in its own process (peak memory is per process)."""
    d, n, m, eb = (int(v) for v in argv[argv.index("--prove-one") + 1].split(":"))
    backend = argv[argv.index("--backend") + 1]
    threads = int(argv[argv.index("--threads") + 1])
    scratch = argv[argv.index("--scratch") + 1]
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 1
    params = kp.KeyProofParams(error_bits=eb)
    if backend == "native":
        native.set_threads(threads)
    gpu_info = None
    if backend == "gpu":
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=20 * 1024 ** 3)
    t0 = time.perf_counter()
    enc, w, sk, pk = _bench_key(d, n, m, eb)
    t_keygen = time.perf_counter() - t0
    rss_keygen = _maxrss_mb()
    lay = kp.make_layout(d, enc, params)
    be = None if backend == "numpy" else backend
    if backend == "gpu":                               # warm-up: kernel compilation
        tiny = Key(d=48, enc=ky.preset("toy"), seed=3)
        kp.prove_key(tiny.sk, tiny.pk, tiny.w, backend="gpu")
    best = None
    for _ in range(reps):
        tp = {}
        t0 = time.perf_counter()
        proof = kp.prove_key(sk, pk, w, params=params, backend=be, threads=threads, timings=tp)
        tp["total"] = time.perf_counter() - t0
        if best is None or tp["total"] < best["total"]:
            best = tp
    if backend == "gpu":
        import cupy as cp
        pool = cp.get_default_memory_pool()
        gpu_info = dict(pool_total_bytes=int(pool.total_bytes()), pool_limit_bytes=int(pool.get_limit()))
    out = dict(d=d, n=n, m=m, error_bits=eb, rows=lay.rows, layout=dataclasses.asdict(lay),
               witness_bits=lay.real_bits, table_entries=lay.nl * 128, backend=backend, threads=threads,
               keygen_s=t_keygen, prover_s=best, prover_reps=reps, proof_bytes=proof.size_bytes(),
               proof_breakdown=proof.breakdown(), public_key_bytes=pk.size_bytes(),
               peak_rss_mb_after_keygen=rss_keygen, peak_rss_mb=_maxrss_mb(), gpu=gpu_info,
               proven_bounds=kp.proven_bounds(d, enc, params))
    pk._masks = None
    with open(os.path.join(scratch, "keyproof_%d_%d_%d_%d.pkl" % (d, n, m, eb)), "wb") as f:
        pickle.dump(dict(pk=pk, proof=proof, enc=enc, eb=eb), f, protocol=4)
    print("RESULT " + json.dumps(out), flush=True)


def bench_verify(argv):
    """One verifier configuration in its own process."""
    d, n, m, eb = (int(v) for v in argv[argv.index("--verify-one") + 1].split(":"))
    backend = argv[argv.index("--backend") + 1]
    threads = int(argv[argv.index("--threads") + 1])
    scratch = argv[argv.index("--scratch") + 1]
    with open(os.path.join(scratch, "keyproof_%d_%d_%d_%d.pkl" % (d, n, m, eb)), "rb") as f:
        blob = pickle.load(f)
    pk, proof, enc = blob["pk"], blob["proof"], blob["enc"]
    params = kp.KeyProofParams(error_bits=eb)
    be = None if backend == "numpy" else backend
    if backend == "native":
        native.set_threads(threads)
    if backend == "gpu":
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=20 * 1024 ** 3)
        tiny = Key(d=48, enc=ky.preset("toy"), seed=3)
        kp.verify_key(tiny.pk, kp.prove_key(tiny.sk, tiny.pk, tiny.w), tiny.enc, backend="gpu")
    best = None
    for _ in range(3):
        tv = {}
        t0 = time.perf_counter()
        kp.verify_key(pk, proof, enc, params=params, expected_d=d, backend=be, timings=tv)
        tv["total"] = time.perf_counter() - t0
        if best is None or tv["total"] < best["total"]:
            best = tv
    # a malformed key must be rejected at these sizes too (the guard-bit key of the known limitation)
    auth0 = d + enc.m_rows
    evil = add_body(pk, [(auth0 + t, 1 + 4 * t + c, 2 * DELTA) for t in range(32) for c in range(4)])
    try:
        kp.verify_key(evil, proof, enc, params=params, expected_d=d, backend=be)
        raise SystemExit("BENCH: the guard-bit key was accepted")
    except VerificationError:
        pass
    evil = add_body(pk, [(5, 77, 1)])
    try:
        kp.verify_key(evil, proof, enc, params=params, expected_d=d, backend=be)
        raise SystemExit("BENCH: a changed body was accepted")
    except VerificationError:
        pass
    print("RESULT " + json.dumps(dict(backend=backend, threads=threads, verifier_s=best,
                                      peak_rss_mb=_maxrss_mb(), rejected_malformed=True)), flush=True)


def _child(args):
    cmd = [sys.executable, os.path.abspath(__file__)] + args
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if line.startswith("RESULT "):
            out = json.loads(line[7:])
            out["process_wall_s"] = time.perf_counter() - t0
            return out
    raise SystemExit("bench child failed: %s\n%s\n%s" % (" ".join(cmd), res.stdout[-2000:], res.stderr[-4000:]))


def bench(argv):
    import platform
    out = "bench/deferred_keyproof"
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    scratch = argv[argv.index("--scratch") + 1] if "--scratch" in argv else "."
    os.makedirs(scratch, exist_ok=True)
    configs = "4096:3072:6144:6,3584:3072:6144:6,4096:2560:5120:6"
    if "--configs" in argv:
        configs = argv[argv.index("--configs") + 1]
    backends = ["numpy"] + (["native"] if native.available() else [])
    if "--backends" in argv:
        backends = argv[argv.index("--backends") + 1].split(",")
    threads = int(argv[argv.index("--threads") + 1]) if "--threads" in argv else min(32, os.cpu_count() or 1)
    reps = argv[argv.index("--reps") + 1] if "--reps" in argv else "1"
    res = dict(date=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), machine=platform.node(),
               cpu=_cpu_name(), cpu_threads=os.cpu_count(), numpy=np.__version__,
               python=platform.python_version(), params=dataclasses.asdict(kp.KeyProofParams()), runs=[])
    for cfg in configs.split(","):
        for bp in backends:
            th = 1 if bp == "numpy" else threads
            row = _child(["--prove-one", cfg, "--backend", bp, "--threads", str(th), "--scratch", scratch,
                          "--reps", reps])
            ver = []
            vlist = [("numpy", 1)] + ([("native", 1), ("native", 8)] if native.available() else [])
            if bp == "gpu":
                vlist.append(("gpu", 1))
            for (bv, tv) in vlist:
                ver.append(_child(["--verify-one", cfg, "--backend", bv, "--threads", str(tv),
                                   "--scratch", scratch]))
            row["verifiers"] = ver
            res["runs"].append(row)
            print("%s prover %-6s (%2d threads) %.1fs  proof %d B  peak RSS %.0f MB | verifier %s"
                  % (cfg, bp, th, row["prover_s"]["total"], row["proof_bytes"], row["peak_rss_mb"],
                     "  ".join("%s/%d %.2fs" % (v["backend"], v["threads"], v["verifier_s"]["total"])
                               for v in ver)), flush=True)
            with open(out + ".json", "w") as f:
                json.dump(res, f, indent=1)
    print("wrote", out + ".json")


if __name__ == "__main__":
    if "--prove-one" in sys.argv:
        bench_prove(sys.argv[1:])
    elif "--verify-one" in sys.argv:
        bench_verify(sys.argv[1:])
    elif "--bench" in sys.argv:
        bench(sys.argv[1:])
    else:
        unittest.main(verbosity=1)
