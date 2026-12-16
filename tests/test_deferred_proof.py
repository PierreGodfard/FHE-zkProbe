"""Tests and benchmark driver for zkprobe/deferred/proof.py.

    python3 tests/test_deferred_proof.py                 # the tests (numpy, toy sizes)
    python3 tests/test_deferred_proof.py --bench [--gpu] [--quick] [--backends numpy,native,gpu]
            [--qs 1,16,64,256] [--reps 3] [--threads N] [--out PREFIX]
                                                         # measurements at the real sizes -> PREFIX.json

The tests use a local random relation with the interface of
zkprobe/deferred/relation.py (ToyRelation); when the real module is present the
last test class also runs the proof on the real Relation.
"""
import copy
import dataclasses
import json
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe.canon import canon                                    # noqa: E402
from zkprobe.committed import CommittedTensor                       # noqa: E402
from zkprobe.deferred import proof as dp                           # noqa: E402
from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.inference_stub import TransparentActivations          # noqa: E402
from zkprobe.pcs import _gl as g                                   # noqa: E402
from zkprobe.pcs import ligero_zk                                  # noqa: E402
from zkprobe.pcs.activations import CommittedActivations           # noqa: E402
from zkprobe.pcs.ligero import PCSParams                           # noqa: E402
from zkprobe.probe import ProbeContext                             # noqa: E402
from zkprobe.transcript import Transcript                          # noqa: E402
from zkprobe import native                                         # noqa: E402

U64 = np.uint64
TQ = 24                                         # PCS queries in the tests (speed)
PRM = dp.DeferredParams(queries=TQ)             # zero-knowledge mode (masked x-claim)
PRM_T = dp.DeferredParams(queries=TQ, mask_x=False)
PCS_X = PCSParams(queries=TQ)                   # commitment to the activation table


class ToyRelation:
    """Random public matrices with the interface of deferred/relation.py:
    tail = u (m bits), R (32), Rlow (32), then per auth slot mu (30), nu (32)."""
    DELTA = 1 << 20

    def __init__(self, d=64, n=32, C=8, seed=0, dup_u_rows=False):
        rng = np.random.default_rng(seed)
        self.d, self.n, self.C, self.m, self.K = d, n, C, 2 * n, n + 1 + C
        self.M_x = rng.integers(0, P, size=(d, self.K), dtype=U64)
        self.M_u = rng.integers(0, P, size=(self.m, self.K), dtype=U64)
        self.M_R = rng.integers(0, P, size=(32, self.K), dtype=U64)
        if dup_u_rows:
            self.M_u[1] = self.M_u[0]
        cols = [n] * 32
        coeffs = [1 << t for t in range(32)]
        for k in range(C):
            cols += [n + 1 + k] * 62
            coeffs += [(4 * self.DELTA << i) % P for i in range(30)] + [1 << i for i in range(32)]
        self._cols = np.array(cols, dtype=np.int64)
        self._coeffs = np.array(coeffs, dtype=U64)

    def sparse_rows(self):
        return self._cols, self._coeffs

    def apply(self, x, u, R, Rlow, mu, nu):
        """Reference evaluation with Python integers (independent of proof.py)."""
        out = [0] * self.K
        for vec, M in ((x, self.M_x), (u, self.M_u), (R, self.M_R)):
            for i, v in enumerate(np.asarray(vec).tolist()):
                if v:
                    row = M[i].tolist()
                    for k in range(self.K):
                        out[k] += int(v) * row[k]
        for t in range(32):
            out[self.n] += int(Rlow[t]) << t
        for k in range(self.C):
            for i in range(30):
                out[self.n + 1 + k] += int(mu[k][i]) * 4 * self.DELTA * (1 << i)
            for i in range(32):
                out[self.n + 1 + k] += int(nu[k][i]) << i
        return np.array([v % P for v in out], dtype=U64)


def witness(rel, rng):
    x = rng.integers(-128, 128, size=rel.d)
    parts = dict(u=rng.integers(0, 2, size=rel.m), R=rng.integers(0, 2, size=32),
                 Rlow=rng.integers(0, 2, size=32), mu=rng.integers(0, 2, size=(rel.C, 30)),
                 nu=rng.integers(0, 2, size=(rel.C, 32)))
    return x, parts


def flat(rel, parts):
    # sparse_rows() order: Rlow, then PER SLOT k: mu[k] (30 bits), nu[k] (32 bits)
    return dp.pack_tail(rel, parts["u"], parts["R"], parts["Rlow"],
                        np.concatenate([parts["mu"], parts["nu"]], axis=1))


def context(rel, nonce=None, layer="L12"):
    return ProbeContext(n=rel.n, d=rel.d, delta_bits=20, seed=b"toy-seed", b_hash=bytes(32),
                        nonce=os.urandom(16) if nonce is None else nonce, model_id="toy-model",
                        layer_id=layer)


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
    """len() tells the truth, iteration yields nothing: a loop such as
    ``for j, col, path in zip(idx, cols, proof.paths)`` then checks nothing."""

    def __iter__(self):
        return iter(())


class Run:
    """Q queries on the committed-activation path (zero-knowledge mode): every
    query has its own context, its own masked activation table [x | mask]
    committed with ligero_zk, and its own discharger."""

    def __init__(self, rel, Q=1, seed=1, params=PRM):
        self.rel, self.key, self.Q, self.params = rel, dp.prepare(rel), Q, params
        rng = np.random.default_rng(seed)
        ws = [witness(rel, rng) for _ in range(Q)]
        self.xs = [w[0] for w in ws]
        self.parts = [w[1] for w in ws]
        self.tails = [flat(rel, p) for p in self.parts]
        self.ctxs = [context(rel) for _ in range(Q)]
        self.pids = ["act/%d" % q for q in range(Q)]
        self.masks = [dp.new_x_mask(rel) for _ in range(Q)] if params.mask_x else None
        self.bound_xs = list(self.xs)            # what the "inference proof" binds

    def dischargers(self):
        out = []
        for q in range(self.Q):
            if self.params.mask_x:
                tab = dp.masked_activation_table(self.bound_xs[q], self.masks[q])
                out.append(CommittedTensor(CommittedActivations.commit(tab, params=PCS_X, zk=True), self.pids[q]))
            else:
                out.append(TransparentActivations(tensor=np.asarray(self.bound_xs[q]), poly_id=self.pids[q]))
        return out

    def verifier_dischargers(self, prover_dis, ctxs=None):
        ctxs = self.ctxs if ctxs is None else ctxs
        out = []
        for q, dis in enumerate(prover_dis):
            if self.params.mask_x:
                out.append(CommittedTensor.for_verifier(canon(dis.commitment), 2, self.rel.d, self.pids[q],
                                                        min_queries=TQ, min_blowup=4))
            else:
                out.append(TransparentActivations.for_verifier(dis.commitment, poly_id=self.pids[q],
                                                               context=ctxs[q]))
        return out

    def prove(self, label=b"deferred-test", **kw):
        dis = self.dischargers()
        kw.setdefault("x_masks", self.masks)
        kw.setdefault("params", self.params)
        kw.setdefault("poly_ids", self.pids)
        xs = kw.pop("xs", self.xs)
        tails = kw.pop("tails", self.tails)
        proof, outs, openings, claims = dp.prove_deferred_run(self.rel, self.ctxs, xs, tails, dis,
                                                              Transcript(label), **kw)
        return dict(proof=proof, outs=outs, openings=openings, claims=claims, dis=dis)

    def verify(self, r, label=b"deferred-test", proof=None, outs=None, ctxs=None, rel=None, params=None,
               openings=None, pids=None):
        ctxs = self.ctxs if ctxs is None else ctxs
        return dp.verify_deferred_run(self.rel if rel is None else rel, ctxs,
                                      r["outs"] if outs is None else outs,
                                      r["proof"] if proof is None else proof,
                                      self.verifier_dischargers(r["dis"], ctxs),
                                      r["openings"] if openings is None else openings, Transcript(label),
                                      params=self.params if params is None else params,
                                      poly_ids=self.pids if pids is None else pids)


REL = ToyRelation()


class TestHelpers(unittest.TestCase):
    def test_prefix_eq_dot(self):
        rng = np.random.default_rng(5)
        for k in range(0, 5):
            a = rng.integers(0, P, size=(k, 2), dtype=U64)
            b = rng.integers(0, P, size=(k, 2), dtype=U64)
            ea, eb = g.eq_table(a), g.eq_table(b)
            for n in range(0, (1 << k) + 1):
                ref = dp._t(g.edot(ea[:n], eb[:n])) if n else (0, 0)
                self.assertEqual(ref, dp._prefix_eq_dot(n, [dp._t(v) for v in a], [dp._t(v) for v in b]))

    def test_interp4(self):
        rng = np.random.default_rng(6)
        co = [tuple(int(v) for v in rng.integers(0, P, size=2, dtype=U64)) for _ in range(4)]

        def ev(z):
            acc = (0, 0)
            for c in reversed(co):
                acc = dp._ea(dp._em(acc, z), c)
            return acc
        h = [ev((z, 0)) for z in range(4)]
        r = tuple(int(v) for v in rng.integers(0, P, size=2, dtype=U64))
        self.assertEqual(dp._interp4(h, r), ev(r))

    def test_apply_matches_relation(self):
        rng = np.random.default_rng(7)
        for rel in (REL, ToyRelation(d=20, n=5, C=3, seed=3)):
            x, parts = witness(rel, rng)
            ref = rel.apply(x, parts["u"], parts["R"], parts["Rlow"], parts["mu"], parts["nu"])
            self.assertTrue(np.array_equal(dp.apply_relation(rel, x, flat(rel, parts)), ref))
            key = dp.prepare(rel)
            self.assertEqual(key.L, rel.m + 32 + 32 + 62 * rel.C)
            self.assertRaises(ValueError, dp.pack_tail, rel, parts["u"], parts["R"], parts["Rlow"])
            # the order of the sparse groups matters: "all mu, then all nu" is a different tail,
            # and the prover refuses a ciphertext that does not match the tail it is given
            wrong = dp.pack_tail(rel, parts["u"], parts["R"], parts["Rlow"], parts["mu"], parts["nu"])
            if not np.array_equal(wrong, flat(rel, parts)):
                self.assertFalse(np.array_equal(dp.apply_relation(rel, x, wrong), ref))
                self.assertRaises(ValueError, dp.prove_deferred, rel, b"ctx", x, wrong, Transcript(b"o"),
                                  out=ref, x_mask=dp.new_x_mask(rel), params=PRM)

    def test_layout_mask_room(self):
        # every row keeps >= 4 uniform entries; L + 4 may cross a power of two
        for (n, C) in [(32, 8), (5, 3), (8, 1), (97, 0), (95, 0)]:
            rel = ToyRelation(d=16, n=n, C=C, seed=2)
            key = dp.prepare(rel)
            lay = dp.make_layout(key, 3, PRM)
            self.assertGreaterEqual(lay.L_pad - lay.L, dp.MASK_MIN)
            self.assertEqual(lay.L_pad & (lay.L_pad - 1), 0)
        rel = ToyRelation(d=16, n=95, C=0, seed=2)          # L = 190 + 64 = 254 -> 512
        self.assertEqual(dp.make_layout(dp.prepare(rel), 1, PRM).L_pad, 512)

    def test_key_rejects_bad_relation(self):
        rel = ToyRelation(d=8, n=4, C=1)
        rel.M_x = rel.M_x.copy()
        rel.M_x[0, 0] = U64(P)                         # non-canonical
        self.assertRaises(ValueError, dp.prepare, rel)
        rel = ToyRelation(d=8, n=4, C=1)
        rel._cols = rel._cols.copy()
        rel._cols[0] = rel.K
        self.assertRaises(ValueError, dp.prepare, rel)
        a, b = dp.prepare(ToyRelation(d=8, n=4, C=1)), dp.prepare(ToyRelation(d=8, n=4, C=1, seed=9))
        self.assertNotEqual(a.digest, b.digest)


class TestComplete(unittest.TestCase):
    def test_single_committed(self):
        run = Run(REL)
        r = run.prove()
        claims = run.verify(r)
        p = run.parts[0]
        ref = REL.apply(run.xs[0], p["u"], p["R"], p["Rlow"], p["mu"], p["nu"])
        self.assertTrue(np.array_equal(r["outs"][0], ref))
        lay = dp.make_layout(run.key, 1, PRM)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].poly_id, "act/0")
        self.assertEqual(np.asarray(claims[0].point).shape, (lay.md + 1, 2))
        self.assertTrue(np.array_equal(claims[0].value, r["proof"].y_x[0]))

    def test_single_wrappers(self):
        rng = np.random.default_rng(3)
        x, parts = witness(REL, rng)
        ctx, mask = context(REL), dp.new_x_mask(REL)
        proof, out, claim = dp.prove_deferred(REL, ctx, x, flat(REL, parts), Transcript(b"w"), x_mask=mask,
                                              params=PRM)
        got = dp.verify_deferred(REL, ctx, out, proof, Transcript(b"w"), params=PRM)
        self.assertTrue(np.array_equal(got.point, claim.point) and np.array_equal(got.value, claim.value))
        # the claim is the masked evaluation of [x | mask] at the returned point
        tab = np.zeros(128, dtype=U64)
        tab[:64], tab[64:] = dp._as_field(x), mask
        self.assertTrue(np.array_equal(g.edot_base(g.eq_table(claim.point), tab), claim.value))
        self.assertRaises(VerificationError, dp.verify_deferred, REL, ctx, bump(out, 3), proof,
                          Transcript(b"w"), params=PRM)

    def test_transparent_stub(self):
        run = Run(REL, params=PRM_T)
        r = run.prove()
        claims = run.verify(r)
        self.assertEqual(np.asarray(claims[0].point).shape[0], 6)
        # the stub enforces the 8-bit range of the opened activations
        run2 = Run(REL, params=PRM_T)
        run2.xs[0] = run2.xs[0].copy()
        run2.xs[0][5] = 300
        run2.bound_xs = list(run2.xs)
        r2 = run2.prove()
        self.assertRaises(VerificationError, run2.verify, r2)

    def test_batches_and_shapes(self):
        # (d, n, C): kx > ell, kx < ell, d not a power of two
        for (d, n, C, Q) in [(64, 32, 8, 2), (64, 32, 8, 3), (48, 8, 2, 5), (1024, 8, 1, 2), (20, 5, 3, 4)]:
            rel = ToyRelation(d=d, n=n, C=C, seed=d + Q)
            run = Run(rel, Q=Q, seed=Q)
            r = run.prove()
            claims = run.verify(r)
            self.assertEqual(len(claims), Q)
            for q in range(Q):
                p = run.parts[q]
                ref = rel.apply(run.xs[q], p["u"], p["R"], p["Rlow"], p["mu"], p["nu"])
                self.assertTrue(np.array_equal(r["outs"][q], ref), (d, n, C, Q, q))

    def test_native_backend(self):
        if not native.available():
            self.skipTest("zkprobe/native/libgl.so not built")
        run = Run(REL, Q=2)
        a = run.prove(backend="native")
        run.verify(a)
        tr = Transcript(b"deferred-test")
        dp._absorb_and_bind(run.ctxs, run.verifier_dischargers(a["dis"]), tr)
        dp.verify_deferred_batch(REL, run.ctxs, a["outs"], a["proof"], tr, params=PRM, poly_ids=run.pids,
                                 backend="native")
        gp = dp.e_powers(np.array([3, 5], dtype=U64), REL.K)
        self.assertTrue(np.array_equal(dp.row_combine(REL.M_x, gp), dp.row_combine(REL.M_x, gp, "native")))
        x = dp._as_field(run.xs[0])
        self.assertTrue(np.array_equal(dp._matvec_t(REL.M_x, x), dp._matvec_t(REL.M_x, x, "native")))


class TestCheatingProver(unittest.TestCase):
    """The prover code is run on a bad witness or a bad ciphertext (_unsafe
    switches off its own sanity checks); the verifier must reject."""

    def _non_bit(self, Q, q, pos, val):
        run = Run(REL, Q=Q, seed=11)
        tails = [t.copy() for t in run.tails]
        tails[q][pos] = val % P
        # the ciphertext is the honest linear image of the bad tail: only the
        # bit check can catch this
        r = run.prove(tails=tails, _unsafe=True)
        self.assertTrue(np.array_equal(r["outs"][q], dp.apply_relation(REL, run.xs[q], tails[q])))
        self.assertRaises(VerificationError, run.verify, r)

    def test_tail_entry_not_a_bit(self):
        m = REL.m
        for pos in (0, m - 1, m + 3, m + 32 + 5, m + 64 + 17, m + 64 + 30 + 31, dp.prepare(REL).L - 1):
            for val in (2, P - 1):
                self._non_bit(1, 0, pos, val)
        self._non_bit(3, 2, m + 1, 2)
        self._non_bit(3, 1, 7, P - 1)
        self._non_bit(1, 0, 4, (P + 1) // 2)

    def test_non_bit_caught_only_by_zero_check(self):
        # same run, but the verifier's zero-check weight is forced to 0: the
        # proof then verifies, i.e. the rejection above is due to the bit check
        run = Run(REL, seed=11)
        tails = [run.tails[0].copy()]
        tails[0][3] = 2
        orig = dp._draw_challenges

        def no_zero_check(transcript, lay):
            ch = orig(transcript, lay)
            ch["lam"] = (0, 0)
            return ch
        dp._draw_challenges = no_zero_check
        try:
            r = run.prove(tails=tails, _unsafe=True)
            run.verify(r)
        finally:
            dp._draw_challenges = orig
        self.assertRaises(VerificationError, run.verify, r)

    def test_wrong_out_coordinate(self):
        run = Run(REL, Q=2, seed=12)
        r = run.prove()
        run.verify(r)
        n = REL.n
        for q, k in [(0, 0), (0, n - 1), (1, n), (0, n + 1), (1, n + REL.C)]:
            outs = r["outs"].copy()
            outs[q, k] = (int(outs[q, k]) + 1) % P
            self.assertRaises(VerificationError, run.verify, r, outs=outs)          # honest proof, other ct
            r2 = run.prove(outs=outs, _unsafe=True)                                  # proof made for it
            self.assertRaises(VerificationError, run.verify, r2)

    def test_ciphertext_with_different_R(self):
        run = Run(REL, seed=13)
        other = dict(run.parts[0])
        other["R"] = 1 - run.parts[0]["R"]
        outs = dp.apply_relation(REL, run.xs[0], flat(REL, other))[None]
        r = run.prove(outs=outs, _unsafe=True)           # committed R != the R inside the ciphertext
        self.assertRaises(VerificationError, run.verify, r)
        other["R"] = run.parts[0]["R"].copy()
        other["R"][31] ^= 1                              # a single bit of R
        outs = dp.apply_relation(REL, run.xs[0], flat(REL, other))[None]
        r = run.prove(outs=outs, _unsafe=True)
        self.assertRaises(VerificationError, run.verify, r)

    def test_x_differs_from_bound_activations(self):
        for params in (PRM, PRM_T):
            run = Run(REL, seed=14, params=params)
            x_bad = run.xs[0].copy()
            x_bad[7] += 1
            # (a) proof and ciphertext use x_bad, the inference proof bound x
            r = run.prove(xs=[x_bad])
            self.assertRaises(VerificationError, run.verify, r)
            # (b) ciphertext from x_bad, sumcheck run on the bound x
            outs = dp.apply_relation(REL, x_bad, run.tails[0])[None]
            r = run.prove(outs=outs, _unsafe=True)
            self.assertRaises(VerificationError, run.verify, r)

    def test_unbound_commitment_with_short_iterating_lists(self):
        """A prover that is not bound to its tail table: the root it sends is
        unrelated to the columns it opens, and the Merkle paths are hidden in
        lists that iterate over nothing.  Rejected with and without the trick."""
        run = Run(REL, seed=16)
        orig = dp._commit_tail

        def unbound(v, pcs_params, backend=None):
            com, st = orig(v, pcs_params, backend)
            fake = dataclasses.replace(com, root=os.urandom(32))
            st.commitment = fake                    # the transcript is consistent with the fake root
            return fake, st
        dp._commit_tail = unbound
        try:
            r = run.prove()
        finally:
            dp._commit_tail = orig
        self.assertRaises(VerificationError, run.verify, r)
        proof = copy.deepcopy(r["proof"])
        proof.open_t.paths = ShortList(proof.open_t.paths)
        proof.open_t.salts = ShortList(proof.open_t.salts)
        self.assertRaises(VerificationError, run.verify, r, proof=proof)
        proof.open_t.columns = ShortList(list(proof.open_t.columns))
        self.assertRaises(VerificationError, run.verify, r, proof=proof)
        # and a commitment that lies about its number of queries while comparing equal to 24
        proof = copy.deepcopy(r["proof"])
        proof.com_t = dataclasses.replace(proof.com_t, queries=EvilInt(0))
        self.assertRaises(VerificationError, run.verify, r, proof=proof)

    def test_weaker_parameters(self):
        run = Run(REL, seed=15)
        weak = dp.DeferredParams(queries=8)
        r = run.prove(params=weak)
        run.verify(r, params=weak)                               # self-consistent ...
        self.assertRaises(VerificationError, run.verify, r)      # ... refused by a verifier asking for 24
        r = run.prove(params=dp.DeferredParams(queries=TQ, blowup=2))
        self.assertRaises(VerificationError, run.verify, r)
        # unmasked x-claim mode offered to a verifier that requires the masked one
        rng = np.random.default_rng(2)
        x, parts = witness(REL, rng)
        ctx = context(REL)
        proof, out, _ = dp.prove_deferred(REL, ctx, x, flat(REL, parts), Transcript(b"m"), params=PRM_T)
        dp.verify_deferred(REL, ctx, out, proof, Transcript(b"m"), params=PRM_T)
        self.assertRaises(VerificationError, dp.verify_deferred, REL, ctx, out, proof, Transcript(b"m"),
                          params=PRM)


class TestBinding(unittest.TestCase):
    def test_replay_other_context(self):
        run = Run(REL, seed=21)
        r = run.prove()
        run.verify(r)
        other = [context(REL)]                                    # fresh nonce
        self.assertRaises(VerificationError, run.verify, r, ctxs=other)
        same_nonce_other_layer = [dataclasses.replace(run.ctxs[0], layer_id="L13")]
        self.assertRaises(VerificationError, run.verify, r, ctxs=same_nonce_other_layer)
        self.assertRaises(VerificationError, run.verify, r, label=b"other-session")
        self.assertRaises(VerificationError, run.verify, r, pids=["other-poly"])

    def test_swap_between_queries(self):
        run = Run(REL, Q=2, seed=22)
        r = run.prove()
        run.verify(r)
        self.assertRaises(VerificationError, run.verify, r, ctxs=run.ctxs[::-1])
        self.assertRaises(VerificationError, run.verify, r, outs=r["outs"][::-1].copy())
        # a proof for query A does not verify as a proof for query B
        a, b = Run(REL, seed=23), Run(REL, seed=24)
        ra, rb = a.prove(), b.prove()
        b.verify(rb)
        mixed = dict(rb, proof=ra["proof"])
        self.assertRaises(VerificationError, b.verify, mixed)
        mixed = dict(rb, proof=ra["proof"], outs=ra["outs"])
        self.assertRaises(VerificationError, b.verify, mixed)

    def test_other_relation(self):
        run = Run(REL, seed=25)
        r = run.prove()
        rel2 = ToyRelation()
        rel2.M_R = rel2.M_R.copy()
        rel2.M_R[31, 0] = (int(rel2.M_R[31, 0]) + 1) % P
        self.assertRaises(VerificationError, run.verify, r, rel=rel2)
        rel3 = ToyRelation()
        rel3._coeffs = rel3._coeffs.copy()
        rel3._coeffs[40] = (int(rel3._coeffs[40]) + 1) % P
        self.assertRaises(VerificationError, run.verify, r, rel=rel3)

    def test_x_must_be_bound_first(self):
        # the run wrappers absorb the binding before the proof: a proof made
        # for another committed table (same x, fresh mask) does not verify
        run = Run(REL, seed=26)
        r = run.prove()
        r2 = run.prove()                      # new commitments of the same tables
        mixed = dict(r, dis=r2["dis"], openings=r2["openings"])
        self.assertRaises(VerificationError, run.verify, mixed)


class TestTamper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_ = Run(REL, Q=2, seed=31)
        cls.r = cls.run_.prove()
        cls.run_.verify(cls.r)

    def bad(self, **changes):
        proof = copy.deepcopy(self.r["proof"])
        for name, val in changes.items():
            setattr(proof, name, val(getattr(proof, name)) if callable(val) else val)
        self.assertRaises(VerificationError, self.run_.verify, self.r, proof=proof)

    def test_scalars_and_rounds(self):
        k = self.r["proof"].rounds.shape[0]
        for j in (0, 1, k // 2, k - 1):
            for z in range(4):
                for c in range(2):
                    self.bad(rounds=lambda a, j=j, z=z, c=c: bump(a, (j, z, c)))
        for c in range(2):
            self.bad(q_sum=lambda a, c=c: bump(a, c))
            self.bad(y_tail=lambda a, c=c: bump(a, c))
            self.bad(q_r=lambda a, c=c: bump(a, c))
            self.bad(y_x=lambda a, c=c: bump(a, (0, c)))
            self.bad(y_x=lambda a, c=c: bump(a, (1, c)))
        # consistent-looking change: shift h(0) and h(1) so that the sum check still holds
        def shift(a):
            a = bump(a, (0, 0, 0))
            return bump(a, (0, 1, 0), by=P - 1)
        self.bad(rounds=shift)

    def test_commitments(self):
        flip = lambda com: dataclasses.replace(com, root=bytes([com.root[0] ^ 1]) + com.root[1:])
        self.bad(com_t=flip)
        self.bad(com_q=flip)
        # a well-formed commitment to another table
        lay = dp.make_layout(self.run_.key, 2, PRM)
        other, _ = ligero_zk.commit(np.zeros(1 << lay.kt, dtype=U64), dp._pcs_tail(lay, PRM))
        self.bad(com_t=other)
        for field, val in (("queries", 0), ("queries", 8), ("queries", 25), ("blowup", 2), ("m1", lay.m1 + 1),
                           ("m", lay.kt + 1), ("m2", 0), ("queries", True), ("root", b"short")):
            self.bad(com_t=lambda com, f=field, v=val: dataclasses.replace(com, **{f: v}))
        for field, val in (("queries", 0), ("queries", 8), ("blowup", 2), ("m1", 0), ("m", lay.kq - 1)):
            self.bad(com_q=lambda com, f=field, v=val: dataclasses.replace(com, **{f: v}))
        self.bad(com_t=self.r["proof"].com_q)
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
        self.bad(open_t=self.r["proof"].open_q)
        self.bad(open_q=self.r["proof"].open_t)
        self.bad(open_t=None)

    def test_wrong_sizes_and_types(self):
        self.bad(rounds=lambda a: a[:-1])
        self.bad(rounds=lambda a: a[:, :3])
        self.bad(rounds=lambda a: a.astype(np.int64))
        self.bad(rounds=lambda a: a.tolist())
        self.bad(y_x=lambda a: a[:1])
        self.bad(y_x=lambda a: np.concatenate([a, a[:1]]))
        self.bad(y_tail=lambda a: a.reshape(1, 2))
        self.bad(q_r=None)
        run, r = self.run_, self.r
        self.assertRaises(VerificationError, run.verify, r, proof="not a proof")
        self.assertRaises(VerificationError, run.verify, r, outs=r["outs"][:1])
        self.assertRaises(VerificationError, run.verify, r, outs=r["outs"][:, :-1])
        self.assertRaises(VerificationError, run.verify, r, outs=r["outs"].astype(np.int64))
        self.assertRaises(VerificationError, run.verify, r, openings=r["openings"][:1])
        # a batch proof for Q = 2 is not a proof for one of its queries
        self.assertRaises((VerificationError, ValueError), dp.verify_deferred_batch, REL, run.ctxs[:1],
                          r["outs"][:1], r["proof"], Transcript(b"deferred-test"), params=PRM,
                          poly_ids=run.pids[:1])

    def test_garbage_never_escapes_as_another_exception(self):
        # fail closed: whatever sits in a field, the verifier answers VerificationError
        junk = [None, 0, 1.5, "x", b"\x00" * 32, [], [[1, 2]], np.zeros(0, dtype=U64), np.zeros(3, dtype=U64),
                np.zeros((2,), dtype=np.float64), np.array([1, 2], dtype=object), np.zeros((1 << 12, 2), dtype=U64),
                np.zeros((2, 4, 2), dtype=U64), {"a": 1}, (1, 2)]
        for f in dataclasses.fields(dp.DeferredProof):
            for v in junk:
                self.bad(**{f.name: v})
        for name in ("open_t", "open_q"):
            for field in ("s", "u_star", "u_prox", "columns", "salts", "paths"):
                for v in junk:
                    def apply(op, field=field, v=v):
                        setattr(op, field, v)
                        return op
                    self.bad(**{name: apply})
        # sub-classes and look-alikes are not accepted either
        class Sub(dp.DeferredProof):
            pass
        pr = self.r["proof"]
        sub = Sub(*(getattr(pr, f.name) for f in dataclasses.fields(dp.DeferredProof)))
        self.assertRaises(VerificationError, self.run_.verify, self.r, proof=sub)

    def test_misreporting_objects_are_refused(self):
        """Review finding: verifiers were bypassed with live Python objects that
        misreport themselves.  Every object below wraps the HONEST proof, so the
        only reason to reject is the object itself (zkprobe/canon.py)."""
        pr = self.r["proof"]
        # an int subclass in a commitment field (equal to everything, here even with the right value)
        for name in ("com_t", "com_q"):
            for field in ("queries", "blowup", "m", "m1", "m2"):
                self.bad(**{name: lambda com, f=field: dataclasses.replace(com, **{f: EvilInt(getattr(com, f))})})
        self.bad(com_t=lambda com: dataclasses.replace(com, queries=EvilInt(0)))
        self.bad(com_t=lambda com: dataclasses.replace(com, queries=np.int64(com.queries)))
        self.bad(com_t=lambda com: dataclasses.replace(com, root=bytearray(com.root) + b"x"))
        # a list whose iteration is shorter than its len()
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
        # the same for the openings handed to the dischargers and for the ciphertexts
        self.assertRaises(VerificationError, self.run_.verify, self.r, openings=ShortList(self.r["openings"]))

        class Arr(np.ndarray):
            pass
        self.bad(rounds=lambda a: a.view(Arr))
        self.bad(y_x=lambda a: a.view(Arr))
        self.assertRaises(VerificationError, self.run_.verify, self.r, outs=self.r["outs"].view(Arr))
        self.assertRaises(VerificationError, self.run_.verify, self.r, outs=self.r["outs"].tolist())

        # a look-alike whose attribute changes between two reads
        class Flip:
            def __init__(self, proof):
                self.__dict__.update({f.name: getattr(proof, f.name) for f in dataclasses.fields(proof)})
                self.reads = 0

            @property
            def y_tail(self):
                self.reads += 1
                return pr.y_tail if self.reads == 1 else bump(pr.y_tail, 0)
        self.assertRaises(VerificationError, self.run_.verify, self.r, proof=Flip(pr))
        # the verifier works on a copy: the caller's proof object is not modified and still verifies
        before = pr.rounds.copy()
        self.run_.verify(self.r)
        self.assertTrue(np.array_equal(before, pr.rounds))

    def test_non_canonical(self):
        big = U64(P)
        top = U64(2**64 - 1)

        def setv(idx, v):
            def f(a):
                a = np.array(a, copy=True)
                a[idx] = v
                return a
            return f
        for v in (big, top):
            self.bad(rounds=setv((0, 2, 1), v))
            self.bad(y_tail=setv(0, v))
            self.bad(y_x=setv((1, 1), v))
            self.bad(q_sum=setv(1, v))
            self.bad(q_r=setv(0, v))
        outs = self.r["outs"].copy()
        outs[0, 0] = big
        self.assertRaises(VerificationError, self.run_.verify, self.r, outs=outs)
        # p + value encodes the same residue but must not be accepted
        k = (0, 2, 0)
        v = int(self.r["proof"].rounds[k])
        if v < 2**64 - P:
            self.bad(rounds=setv(k, U64(v + P)))
        for name in ("open_t", "open_q"):
            def apply(op):
                op.u_prox = setv((0, 0), big)(op.u_prox)
                return op
            self.bad(**{name: apply})


class TestZeroKnowledge(unittest.TestCase):
    def test_fresh_randomness_changes_every_revealed_value(self):
        run = Run(REL, Q=2, seed=41)
        a, b = run.prove(), run.prove()
        run.verify(a)
        run.verify(b)
        self.assertTrue(np.array_equal(a["outs"], b["outs"]))
        pa, pb = a["proof"], b["proof"]
        self.assertNotEqual(pa.com_t.root, pb.com_t.root)
        self.assertNotEqual(pa.com_q.root, pb.com_q.root)
        for name in ("q_sum", "y_tail", "q_r"):
            self.assertFalse(np.array_equal(getattr(pa, name), getattr(pb, name)), name)
        for q in range(2):
            self.assertFalse(np.array_equal(pa.y_x[q], pb.y_x[q]))
        # round 0 is sent before any sumcheck challenge: all three free values differ
        for z in (0, 2, 3):
            self.assertFalse(np.array_equal(pa.rounds[0, z], pb.rounds[0, z]))
        for name in ("s", "u_star", "u_prox", "columns"):
            self.assertFalse(np.array_equal(getattr(pa.open_t, name), getattr(pb.open_t, name)), name)
            self.assertFalse(np.array_equal(getattr(pa.open_q, name), getattr(pb.open_q, name)), name)

    def test_no_revealed_value_is_an_unmasked_evaluation(self):
        run = Run(REL, Q=2, seed=42)
        sec = {}
        r = run.prove(_secrets_out=sec)
        run.verify(r)
        proof, lay, rs, key = r["proof"], sec["lay"], sec["rs"], run.key
        # tail: the evaluation of the witness alone (zero instead of the uniform padding)
        T0 = np.zeros_like(sec["T"])
        T0[:2, :key.L] = np.stack(run.tails)
        point_t = np.concatenate([rs[:lay.ell], rs[lay.klow:]])
        eq_t = g.eq_table(point_t)
        unmasked = g.edot_base(eq_t, T0.reshape(-1))
        self.assertFalse(np.array_equal(unmasked, proof.y_tail))
        self.assertTrue(np.array_equal(g.edot_base(eq_t, sec["T"].reshape(-1)), proof.y_tail))
        # ... nor the evaluation of one query's tail, nor a coordinate of them
        seen = set(int(v) for v in proof.y_tail) | set(int(v) for v in proof.y_x.reshape(-1)) \
            | set(int(v) for v in proof.q_r) | set(int(v) for v in proof.q_sum) \
            | set(int(v) for v in proof.rounds.reshape(-1))
        eq_low = g.eq_table(rs[:lay.ell])
        cand = [unmasked]
        for q in range(2):
            cand.append(g.edot_base(eq_low[:key.L], run.tails[q]))
            x = dp._as_field(run.xs[q])
            x_r = g.edot_base(g.eq_table(rs[:lay.md])[:key.d], x)
            cand.append(x_r)
            cand.append(g.emul(x_r, g.esub(g.e_one(), rs[lay.md])))       # (1 - r_e) x~(r_i)
            self.assertFalse(np.array_equal(x_r, proof.y_x[q]))
        for c in cand:
            for v in np.asarray(c).reshape(-1):
                self.assertNotIn(int(v), seen)
        # the padding of T is really random and the witness sits where it should
        self.assertTrue(np.array_equal(sec["T"][:2, :key.L], np.stack(run.tails)))
        pad = sec["T"][:, key.L:]
        self.assertGreater(len(set(pad.reshape(-1).tolist())), pad.size - 2)
        # rounds: none of the sent values equals the unmasked round polynomial
        tabs = dp._tables(key, lay, PRM, sec["ch"], sec["pub"], sec["x_tabs"], sec["T"])
        it = iter(rs)
        plain, _, a_fin, b_fin, _ = dp.sumcheck_rounds(*tabs, sec["ch"]["lam"], lay, None, None,
                                                       sec["pub"]["v"], lambda msg: next(it))
        for j in range(lay.k):
            for z in range(4):
                self.assertFalse(np.array_equal(plain[j, z], proof.rounds[j, z]), (j, z))
        # honest witness: the unmasked sum is v (zero-check part is 0) and round 0 of it is on bits
        self.assertEqual(dp._ea(dp._t(plain[0, 0]), dp._t(plain[0, 1])), sec["pub"]["v"])

    def test_simulator_matches_real_view_distribution(self):
        # two different witnesses with the SAME ciphertext: rows 0 and 1 of M_u are equal
        rel = ToyRelation(d=16, n=6, C=2, seed=8, dup_u_rows=True)
        rng = np.random.default_rng(43)
        for Q in (1, 3):
            ws = [witness(rel, rng) for _ in range(Q)]
            xs = [w[0] for w in ws]
            tails_a = [flat(rel, w[1]) for w in ws]
            tails_b = [t.copy() for t in tails_a]
            for t in tails_a:
                t[0], t[1] = 1, 0
            for t in tails_b:
                t[0], t[1] = 0, 1
            outs = np.stack([dp.apply_relation(rel, xs[q], tails_a[q]) for q in range(Q)])
            self.assertTrue(np.array_equal(
                outs, np.stack([dp.apply_relation(rel, xs[q], tails_b[q]) for q in range(Q)])))
            for _ in range(2):
                view = dp.simulate_view(rel, outs, PRM)            # made WITHOUT a witness
                self.assertTrue(dp.check_simulated_view(view))
                for tails in (tails_a, tails_b):
                    rounds, y_tail, y_x, q_r, G = dp.explain_simulated_view(view, rel, xs, tails, PRM)
                    self.assertTrue(np.array_equal(rounds, view["rounds"]))
                    self.assertTrue(np.array_equal(y_tail, view["y_tail"]))
                    self.assertTrue(np.array_equal(y_x, view["y_x"]))
                    self.assertTrue(np.array_equal(q_r, view["q_r"]))
                    self.assertEqual(G, view["G"])
            # a simulated view with one value changed no longer passes the checks
            view["y_tail"] = bump(view["y_tail"], 0)
            self.assertRaises(VerificationError, dp.check_simulated_view, view)

    def test_one_opening_per_commitment(self):
        # the hiding PCS refuses a second opening of the same commitment
        com, st = ligero_zk.commit(np.zeros(16, dtype=U64), PCSParams(queries=TQ))
        pt = np.zeros((4, 2), dtype=U64)
        ligero_zk.open(st, pt, Transcript(b"o"))
        self.assertRaises(RuntimeError, ligero_zk.open, st, pt, Transcript(b"o"))


class TestGpuBackend(unittest.TestCase):
    """backend="gpu" of the prover (CuPy).  Skipped without a CUDA device."""

    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            cp.zeros(1, dtype=cp.uint64) + 1
        except Exception as exc:
            raise unittest.SkipTest("no usable CuPy / CUDA device: %s" % type(exc).__name__)
        cp.get_default_memory_pool().set_limit(size=8 * 1024 ** 3)
        cls.cp = cp

    def test_gpu_encoding_matches_host(self):
        from zkprobe.cuda import pcs_gpu
        rng = np.random.default_rng(0)
        for (rows, cols, blow) in [(5, 64, 4), (3, 512, 4), (2, 1024, 2)]:
            M = rng.integers(0, P, size=(rows, cols), dtype=U64)
            got = self.cp.asnumpy(pcs_gpu.rs_encode_gpu(self.cp.asarray(M), blow))
            self.assertTrue(np.array_equal(ligero_zk._encode(M, cols * blow), got))

    def test_gpu_prover_host_verifier(self):
        rng = np.random.default_rng(1)
        for (d, n, C, Q) in [(64, 32, 8, 1), (64, 32, 8, 3), (1024, 8, 1, 2), (2048, 600, 16, 40)]:
            rel = ToyRelation(d=d, n=n, C=C, seed=3)
            key = dp.prepare(rel)
            ws = [witness(rel, rng) for _ in range(Q)]
            xs, tails = [w[0] for w in ws], [flat(rel, w[1]) for w in ws]
            masks = [dp.new_x_mask(key) for _ in range(Q)]
            ctxs = [b"gpu-test-%d" % q for q in range(Q)]
            proof, outs, claims = dp.prove_deferred_batch(key, ctxs, xs, tails, Transcript(b"g"),
                                                          x_masks=masks, params=PRM, backend="gpu")
            got = dp.verify_deferred_batch(key, ctxs, outs, proof, Transcript(b"g"), params=PRM)
            self.assertTrue(all(np.array_equal(a.value, b.value) for a, b in zip(claims, got)))
            # the ciphertexts computed on the device are the host's
            self.assertTrue(np.array_equal(outs, np.stack([dp.apply_relation(key, xs[q], tails[q])
                                                           for q in range(Q)])))
            bad = [t.copy() for t in tails]
            bad[Q - 1][5] = 2
            proof, outs, _ = dp.prove_deferred_batch(key, ctxs, xs, bad, Transcript(b"g"), x_masks=masks,
                                                     params=PRM, backend="gpu", _unsafe=True)
            self.assertRaises(VerificationError, dp.verify_deferred_batch, key, ctxs, outs, proof,
                              Transcript(b"g"), params=PRM)

    def test_gpu_sumcheck_equals_host(self):
        # same tables, same mask polynomial, same challenges: identical round messages
        rng = np.random.default_rng(2)
        rel = ToyRelation(d=64, n=32, C=8, seed=3)
        key = dp.prepare(rel)
        Q = 3
        ws = [witness(rel, rng) for _ in range(Q)]
        sec = {}
        proof, _, _ = dp.prove_deferred_batch(key, [b"c%d" % q for q in range(Q)], [w[0] for w in ws],
                                              [flat(rel, w[1]) for w in ws], Transcript(b"g"),
                                              x_masks=[dp.new_x_mask(key) for _ in range(Q)], params=PRM,
                                              _secrets_out=sec)
        lay, ch, pub = sec["lay"], sec["ch"], sec["pub"]
        claim = dp._ea(pub["v"], dp._em(ch["rho"], dp._t(proof.q_sum)))
        res = []
        for xp in (np, self.cp):
            tabs = dp._tables(key, lay, PRM, ch, pub, sec["x_tabs"], sec["T"], xp)
            it = iter(sec["rs"])
            res.append(dp.sumcheck_rounds(*tabs, ch["lam"], lay, sec["q"], ch["rho"], claim, lambda m: next(it)))
        self.assertTrue(np.array_equal(res[0][0], res[1][0]))
        self.assertEqual(res[0][2:], res[1][2:])
        self.assertTrue(np.array_equal(res[0][0], proof.rounds))


class TestRealRelation(unittest.TestCase):
    """The proof on the real Relation of zkprobe/deferred/relation.py (toy key
    size, C = 128 slots).  Skipped if that module is not importable."""

    @classmethod
    def setUpClass(cls):
        try:
            from zkprobe.deferred import keys as ky, relation as rl
        except Exception as exc:                     # pragma: no cover
            raise unittest.SkipTest("zkprobe/deferred/relation.py not importable: %s" % exc)
        cls.ky, cls.rl = ky, rl
        rng = np.random.default_rng(50)
        cls.d = 48
        cls.prm = ky.preset("toy")
        w = rng.integers(-127, 128, size=cls.d)
        cls.sk, cls.pk = ky.keygen(w, cls.prm, rng, seed=bytes(32))
        cls.rel = rl.build_relation(cls.pk)
        cls.key = dp.prepare(cls.rel)

    def wit(self, seed):
        rng = np.random.default_rng(seed)
        rel = self.rel
        x = rng.integers(-128, 128, size=rel.d)
        w = dict(u=rng.integers(0, 2, size=rel.m), R=rng.integers(0, 2, size=32),
                 Rlow=rng.integers(0, 2, size=32), mu=rng.integers(0, 2, size=(rel.C, 30)),
                 nu=rng.integers(0, 2, size=(rel.C, 32)))
        return x, w

    def test_interface(self):
        rel, key = self.rel, self.key
        cols, coeffs = rel.sparse_rows()
        self.assertEqual(key.S, 32 + 62 * rel.C)
        self.assertEqual(key.L, rel.tail_len)
        self.assertEqual((key.d, key.m, key.rb, key.K), (rel.d, rel.m, 32, rel.n + 1 + rel.C))
        x, w = self.wit(1)
        tail = rel.tail(**w)
        out = rel.apply(x, **w)
        self.assertTrue(np.array_equal(out, dp.apply_relation(key, x, tail)))
        self.assertTrue(np.array_equal(tail, dp.pack_tail(rel, w["u"], w["R"], rel.sparse_bits(
            w["Rlow"], w["mu"], w["nu"]))))
        # a second key gives another digest; the digest covers the bodies
        sk2, pk2 = self.ky.keygen(np.ones(self.d, dtype=np.int64), self.prm, np.random.default_rng(1),
                                  seed=bytes(32))
        self.assertNotEqual(dp.prepare(self.rl.build_relation(pk2)).digest, key.digest)

    def test_prove_verify_real_relation(self):
        rel, key = self.rel, self.key
        Q = 2
        ws = [self.wit(10 + q) for q in range(Q)]
        xs = [w[0] for w in ws]
        tails = [rel.tail(**w[1]) for w in ws]
        outs = np.stack([rel.apply(w[0], **w[1]) for w in ws])
        ctxs = [b"real-relation-context-%02d" % q + os.urandom(16) for q in range(Q)]
        masks = [dp.new_x_mask(key) for _ in range(Q)]
        pids = ["act/%d" % q for q in range(Q)]
        dis = [CommittedTensor(CommittedActivations.commit(dp.masked_activation_table(xs[q], masks[q]),
                                                           params=PCS_X, zk=True), pids[q]) for q in range(Q)]
        proof, outs2, openings, claims = dp.prove_deferred_run(
            key, ctxs, xs, tails, dis, Transcript(b"real"), outs=outs, x_masks=masks, params=PRM,
            poly_ids=pids)
        self.assertTrue(np.array_equal(outs, outs2))

        def check(outs_v=outs, proof_v=proof):
            vdis = [CommittedTensor.for_verifier(dis[q].commitment, 2, rel.d, pids[q], min_queries=TQ,
                                                 min_blowup=4) for q in range(Q)]
            return dp.verify_deferred_run(key, ctxs, outs_v, proof_v, vdis, openings, Transcript(b"real"),
                                          params=PRM, poly_ids=pids)
        check()
        self.assertTrue(rel.check_witness(outs[0], xs[0], **ws[0][1]))
        for k in (0, rel.n, rel.n + 1, rel.K - 1):
            bad = outs.copy()
            bad[1, k] = (int(bad[1, k]) + 1) % P
            self.assertRaises(VerificationError, check, bad)
        # a non-bit nu / mu / R entry with the matching ciphertext
        for pos in (key.m + 5, key.m + 64 + 3, key.m + 64 + 30 + 31, key.L - 1):
            t_bad = [t.copy() for t in tails]
            t_bad[0][pos] = 2
            o_bad = np.stack([dp.apply_relation(key, xs[q], t_bad[q]) for q in range(Q)])
            dis_b = [CommittedTensor(CommittedActivations.commit(dp.masked_activation_table(xs[q], masks[q]),
                                                                 params=PCS_X, zk=True), pids[q])
                     for q in range(Q)]
            pr, _, op, _ = dp.prove_deferred_run(key, ctxs, xs, t_bad, dis_b, Transcript(b"real"), outs=o_bad,
                                                 x_masks=masks, params=PRM, poly_ids=pids, _unsafe=True)
            vdis = [CommittedTensor.for_verifier(dis_b[q].commitment, 2, rel.d, pids[q], min_queries=TQ,
                                                 min_blowup=4) for q in range(Q)]
            self.assertRaises(VerificationError, dp.verify_deferred_run, key, ctxs, o_bad, pr, vdis, op,
                              Transcript(b"real"), params=PRM, poly_ids=pids)


class TestEndToEnd(unittest.TestCase):
    """Phase 1 of zkprobe/deferred/protocol.py with THIS proof in place of the
    stand-in Relation.check_witness, then Phase 2 (garbled comparison).
    Skipped if protocol.py is not importable."""

    @classmethod
    def setUpClass(cls):
        try:
            from zkprobe.deferred import keys as ky, relation as rl, protocol as pr
        except Exception as exc:                     # pragma: no cover
            raise unittest.SkipTest("zkprobe/deferred/protocol.py not importable: %s" % exc)
        cls.ky, cls.rl, cls.pr = ky, rl, pr
        cls.rng = rng = np.random.default_rng(60)
        cls.d, cls.T = 64, 5
        prm = ky.preset("toy")
        cls.w = rng.integers(-prm.w_bound, prm.w_bound + 1, size=cls.d)
        cls.sk, cls.pk = ky.keygen(cls.w, prm, rng, seed=bytes([7]) * 32)
        # Bob accepts a public key only with Alice's proof that it is well formed (keyproof.py)
        from zkprobe.deferred import keyproof as kpf
        cls.prm, cls.kpp = prm, kpf.KeyProofParams(queries=TQ)
        cls.key_proof = kpf.prove_key(cls.sk, cls.pk, cls.w, params=cls.kpp)
        cls.bob = pr.Bob(cls.pk, cls.key_proof, prm, key_proof_params=cls.kpp, rng=rng)
        cls.alice = pr.Alice(cls.sk, cls.pk, rng=rng)
        # both parties build the relation and its digest themselves, once per key
        cls.rel = rl.build_relation(cls.pk)
        cls.key_bob = dp.prepare(cls.rel)
        cls.key_alice = dp.prepare(rl.build_relation(cls.pk))
        cls.X = rng.integers(-128, 128, size=(cls.T, cls.d))
        cls.cts, cls.wit = cls.bob.phase1(cls.X)
        cls.scores = cls.X @ cls.w
        cls.thr = cls.scores.copy()
        cls.thr[::2] += 1                               # even: below the threshold; odd: fires
        nonce = os.urandom(16)                          # Alice's nonce for this batch
        cls.ctxs = [b"deferred/v1|" + cls.pk.digest() + b"|model=toy|layer=L12|" + nonce
                    + b"|query=%d" % i for i in range(cls.T)]
        cls.pids = ["act/%d" % i for i in range(cls.T)]

    def tails(self, wit=None):
        wit = self.wit if wit is None else wit
        return [self.rel.tail(*wit.one(i)[1:]) for i in range(self.T)]

    def outs(self, cts=None):
        cts = self.cts if cts is None else cts
        return np.concatenate([np.asarray(cts.a), np.asarray(cts.b)], axis=1)

    def prove(self, outs, tails, xs=None, unsafe=False):
        xs = list(self.X) if xs is None else xs
        masks = [dp.new_x_mask(self.key_bob) for _ in range(self.T)]
        dis = [CommittedTensor(CommittedActivations.commit(dp.masked_activation_table(self.X[i], masks[i]),
                                                           params=PCS_X, zk=True), self.pids[i])
               for i in range(self.T)]
        proof, outs, openings, _ = dp.prove_deferred_run(
            self.key_bob, self.ctxs, xs, tails, dis, Transcript(b"e2e"), outs=outs, x_masks=masks,
            params=PRM, poly_ids=self.pids, _unsafe=unsafe)
        return proof, outs, openings, [d_.commitment for d_ in dis]

    def verify(self, outs, proof, openings, coms):
        vdis = [CommittedTensor.for_verifier(coms[i], 2, self.d, self.pids[i], min_queries=TQ, min_blowup=4)
                for i in range(self.T)]
        return dp.verify_deferred_run(self.key_alice, self.ctxs, outs, proof, vdis, openings,
                                      Transcript(b"e2e"), params=PRM, poly_ids=self.pids)

    def test_phase1_with_proof_then_phase2(self):
        pr = self.pr
        outs = self.outs()
        proof, outs2, openings, coms = self.prove(outs, self.tails())
        claims = self.verify(outs, proof, openings, coms)          # Alice verifies what SHE received
        self.assertEqual(len(claims), self.T)
        # the proof was verified by hand just above; the session API that ties the two together
        # (AliceSession.accept / garble) is tested in tests/test_deferred_e2e.py
        dec, msg, reply, st = pr.run_unverified(self.alice, self.bob, self.cts, self.thr)
        self.assertTrue(np.array_equal(dec, pr.plain_decisions(self.scores, self.thr)))
        self.assertEqual(proof.size_bytes(), sum(proof.breakdown().values()))

    def test_forgery_shifted_score_is_rejected(self):
        # Bob adds DELTA * 2^31 to slot 0 (flips every decision when unproven, see tests/test_deferred.py)
        ky = self.ky
        cts = copy.deepcopy(self.cts)
        cts.b[:, 0] = (cts.b[:, 0].astype(object) + ky.DELTA * (1 << 31)) % P
        bad_outs = self.outs(cts).astype(U64)
        # (a) with the honest witness
        self.assertRaises(ValueError, self.prove, bad_outs, self.tails())          # honest prover refuses
        proof, _, openings, coms = self.prove(bad_outs, self.tails(), unsafe=True)
        self.assertRaises(VerificationError, self.verify, bad_outs, proof, openings, coms)
        # (b) with bit 31 of R flipped in the witness (slot 0 is then consistent, nothing else is)
        wit = copy.deepcopy(self.wit)
        wit.R[:, 31] ^= 1
        proof, _, openings, coms = self.prove(bad_outs, self.tails(wit), unsafe=True)
        self.assertRaises(VerificationError, self.verify, bad_outs, proof, openings, coms)
        # (c) the honest proof does not carry over to the forged ciphertexts
        proof, outs, openings, coms = self.prove(self.outs(), self.tails())
        self.verify(outs, proof, openings, coms)
        self.assertRaises(VerificationError, self.verify, bad_outs, proof, openings, coms)

    def test_forgery_other_mask_bits_is_rejected(self):
        # authentication slots built for R' while slot 0 is masked with r
        ky, rel = self.ky, self.key_bob
        n = self.pk.n
        outs = self.outs().copy()
        x, u, R, Rlow, mu, nu = self.wit.one(0)
        R2 = R.copy()
        R2[31] ^= 1
        t2 = self.tails()
        t2[0] = self.rel.tail(u, R2, Rlow, mu, nu)
        out = dp.apply_relation(rel, x, t2[0])
        r = sum(int(R[t]) << t for t in range(32))
        r2 = sum(int(R2[t]) << t for t in range(32))
        out[n] = U64((int(out[n]) + ky.DELTA * (r - r2)) % P)
        outs[0] = out
        for tails in (self.tails(), t2):                 # neither R nor R' is a witness
            proof, _, openings, coms = self.prove(outs, tails, unsafe=True)
            self.assertRaises(VerificationError, self.verify, outs, proof, openings, coms)

    def test_forgery_non_bit_pad_is_rejected(self):
        # nu[5][31] = 5: the linear relation holds, only the bit check can refuse it
        rel = self.key_bob
        x, u, R, Rlow, mu, nu = self.wit.one(1)
        nu2 = nu.astype(np.int64).copy()
        nu2[5, 31] = 5
        tails = self.tails()
        tails[1] = self.rel.tail(u, R, Rlow, mu, nu2)
        self.assertEqual(int(tails[1].max()), 5)
        outs = self.outs().copy()
        outs[1] = dp.apply_relation(rel, x, tails[1])
        self.assertRaises(ValueError, self.prove, outs, tails)                     # honest prover refuses
        proof, _, openings, coms = self.prove(outs, tails, unsafe=True)
        self.assertRaises(VerificationError, self.verify, outs, proof, openings, coms)

    def test_forgery_other_activations_is_rejected(self):
        # ciphertext of x' = -x (another score) while the inference proof bound x
        X2 = -self.X - 1
        bob2 = self.pr.Bob(self.pk, self.key_proof, self.prm, key_proof_params=self.kpp,
                           rng=np.random.default_rng(3))
        cts2, wit2 = bob2.phase1(X2)
        outs = self.outs(cts2)
        tails = self.tails(wit2)
        proof, _, openings, coms = self.prove(outs, tails, xs=list(X2))            # dischargers bind self.X
        self.assertRaises(VerificationError, self.verify, outs, proof, openings, coms)
        proof, _, openings, coms = self.prove(outs, tails, xs=list(self.X), unsafe=True)
        self.assertRaises(VerificationError, self.verify, outs, proof, openings, coms)


# ===================================================================== bench
class RandomRelation:
    """Random public matrices at the real sizes (see ToyRelation)."""

    def __init__(self, d, n, C, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.n, self.C, self.m, self.K = d, n, C, 2 * n, n + 1 + C
        self.M_x = rng.integers(0, P, size=(d, self.K), dtype=U64)
        self.M_u = rng.integers(0, P, size=(self.m, self.K), dtype=U64)
        self.M_R = rng.integers(0, P, size=(32, self.K), dtype=U64)
        cols = [n] * 32
        coeffs = [1 << t for t in range(32)]
        for k in range(C):
            cols += [n + 1 + k] * 62
            coeffs += [(4 << 30) << i for i in range(30)] + [1 << i for i in range(32)]
        self._cols, self._coeffs = np.array(cols, dtype=np.int64), np.array(coeffs, dtype=U64)

    def sparse_rows(self):
        return self._cols, self._coeffs


def _bench_relation(d, n):
    """The real key generation and Relation when zkprobe/deferred/{keys,relation}.py
    are importable, random matrices of the same shapes otherwise."""
    try:
        from zkprobe.deferred import keys as ky, relation as rl
        name = {1024: "demo", 2560: "standard"}[n]
        rng = np.random.default_rng(n)
        _, pk = ky.keygen(rng.integers(-127, 128, size=d), ky.preset(name), rng, seed=bytes([n % 251]) * 32)
        return rl.build_relation(pk), "keys.keygen(preset %r) + relation.build_relation" % name
    except Exception as exc:                                   # pragma: no cover
        return RandomRelation(d, n, 128), "random matrices (real key generation unavailable: %s)" % exc


NATIVE_THREADS = [0]


def _bench_one(key, Q, backend_p, verifier_backends, params, rng, reps=1):
    d = key.d
    xs = [rng.integers(-128, 128, size=d) for _ in range(Q)]
    tails = [rng.integers(0, 2, size=key.L).astype(U64) for _ in range(Q)]
    masks = [dp.new_x_mask(key) for _ in range(Q)]
    ctxs = [b"bench-context-%06d" % q for q in range(Q)]
    lay = dp.make_layout(key, Q, params)
    best_p = None
    for _ in range(reps):
        tp = {}
        t0 = time.perf_counter()
        proof, outs, _ = dp.prove_deferred_batch(key, ctxs, xs, tails, Transcript(b"bench"), x_masks=masks,
                                                 params=params, backend=backend_p, timings=tp)
        tp["total"] = time.perf_counter() - t0
        if best_p is None or tp["total"] < best_p["total"]:
            best_p = tp
    ver = {}
    for name, bv, threads in verifier_backends:
        if threads:
            native.set_threads(threads)
        best_v = None
        for _ in range(3):
            tv = {}
            t0 = time.perf_counter()
            dp.verify_deferred_batch(key, ctxs, outs, proof, Transcript(b"bench"), params=params,
                                     backend=bv, timings=tv)
            tv["total"] = time.perf_counter() - t0
            if best_v is None or tv["total"] < best_v["total"]:
                best_v = tv
        ver[name] = best_v
    if native.available():
        native.set_threads(NATIVE_THREADS[0])
    # a wrong ciphertext must be rejected at these sizes too
    bad = outs.copy()
    bad[Q - 1, key.K - 1] = (int(bad[Q - 1, key.K - 1]) + 1) % P
    try:
        dp.verify_deferred_batch(key, ctxs, bad, proof, Transcript(b"bench"), params=params)
        raise SystemExit("BENCH: a wrong ciphertext was accepted")
    except VerificationError:
        pass
    return dict(Q=Q, backend_prover=backend_p or "numpy", layout=dataclasses.asdict(lay),
                prover_s=best_p, verifier_s=ver, proof_bytes=proof.size_bytes(),
                proof_breakdown=proof.breakdown(), proof_bytes_per_query=proof.size_bytes() / Q,
                prover_s_per_query=best_p["total"] / Q,
                prover_proof_only_s_per_query=(best_p["total"] - best_p["ciphertext"]) / Q,
                verifier_s_per_query={k: v["total"] / Q for k, v in ver.items()}, prover_reps=reps)


def bench(argv):
    import platform
    use_gpu = "--gpu" in argv
    out = "bench/deferred_proof"
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    params = dp.DeferredParams()
    d = 4096
    Qs = [1, 16] if "--quick" in argv else [1, 16, 64, 256]
    if "--qs" in argv:                                          # e.g. --qs 1  or  --qs 1,16
        Qs = [int(v) for v in argv[argv.index("--qs") + 1].split(",")]
    reps_small = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 3
    have_native = native.available()
    if have_native:                                             # OpenMP threads of the C helpers
        NATIVE_THREADS[0] = int(argv[argv.index("--threads") + 1]) if "--threads" in argv \
            else native.max_threads()
        native.set_threads(NATIVE_THREADS[0])
    prover_backends = [None] + (["native"] if have_native else []) + (["gpu"] if use_gpu else [])
    if "--backends" in argv:                                    # e.g. --backends gpu  or  numpy,native
        want = argv[argv.index("--backends") + 1].split(",")
        prover_backends = [b for b in prover_backends if (b or "numpy") in want]
    verifier_backends = [("numpy", None, 0)]
    if have_native:                         # the verifier with the C row_combine: 1 thread, then 8
        verifier_backends += [("native_1_thread", "native", 1), ("native_8_threads", "native", 8)]
    res = dict(date=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), machine=platform.node(),
               cpu=_cpu_name(), threads=os.cpu_count(), numpy=np.__version__, python=platform.python_version(),
               params=dataclasses.asdict(params), d=d, prover_native_threads=NATIVE_THREADS[0] if have_native else 0,
               runs=[])
    if use_gpu:
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=8 * 1024 ** 3)
        res["gpu"] = "CUDA device 0, CuPy %s, memory pool capped at 8 GiB" % cp.__version__
    rng = np.random.default_rng(2026)
    for n in (1024, 2560):
        rel, how = _bench_relation(d, n)
        t0 = time.perf_counter()
        key = dp.prepare(rel)
        t_prep = time.perf_counter() - t0
        for bp in prover_backends:
            for Q in Qs:
                if bp == "gpu":
                    _bench_one(key, 1, bp, [("numpy", None, 0)], params, rng)   # warm-up (kernel compile, uploads)
                row = _bench_one(key, Q, bp, verifier_backends, params, rng, reps=reps_small if Q <= 16 else 1)
                row.update(n=n, m=key.m, K=key.K, L=key.L, sparse_rows=key.S, relation=how, prepare_key_s=t_prep)
                res["runs"].append(row)
                print("n=%d Q=%3d %-6s prover %.3fs (%.4fs/query; without the ciphertext %.4fs/query)  "
                      "verifier %s  proof %d B (%.0f B/query)"
                      % (n, Q, row["backend_prover"], row["prover_s"]["total"], row["prover_s_per_query"],
                         row["prover_proof_only_s_per_query"],
                         " ".join("%s %.4fs" % (k, v["total"]) for k, v in row["verifier_s"].items()),
                         row["proof_bytes"], row["proof_bytes_per_query"]), flush=True)
                with open(out + ".json", "w") as f:
                    json.dump(res, f, indent=1)
    print("wrote", out + ".json")


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench(sys.argv[1:])
    else:
        unittest.main(verbosity=1)
