"""Tests for zkprobe/zkproof.py.  Run:
    PYTHONPATH=. python3 tests/test_zkproof.py
"""
import copy
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, pooling                                   # noqa: E402
from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import P                                        # noqa: E402
from zkprobe.pcs.ligero import PCSParams                           # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext, ProbeContext                # noqa: E402
from zkprobe.transcript import Transcript                          # noqa: E402
from zkprobe import zkproof as zp                                  # noqa: E402

PCS = PCSParams(queries=24)
MODES = {"transparent": (False, False), "masked-eval": (True, False), "zk": (True, True)}


def setup(T_rows=5, T=3, d=12, n=8, seed=1):
    rng = np.random.default_rng(seed)
    params = lwe.LweParams(n=n, delta_bits=30)
    S = lwe.keygen(rng, params)
    w = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(w, S, b"seed-%d" % seed, params, rng)
    A = lwe.expand_matrix(pc.seed, d, n)
    X = rng.integers(-127, 128, size=(T_rows, d))
    return dict(params=params, S=S, w=w, pc=pc, A=A, X=X, T=T, T_rows=T_rows)


def prove(s, mode, X=None, ct=None, label=b"zk-test"):
    me, mr = MODES[mode]
    return zp.prove_zk_probe(s["pc"], s["A"], s["X"] if X is None else X, s["T"], Transcript(label),
                             ct_out=ct, mask_eval=me, mask_rounds=mr, pcs_params=PCS)


def verify(s, mode, ct, proof, label=b"zk-test", T=None):
    """Context-free (test-only entry point): these tests exercise the proof mechanics;
    TestContextRequired below covers the public entry point with a ProbeContext."""
    me, mr = MODES[mode]
    return zp._verify_zk_probe_nocontext(s["pc"], s["A"], s["T"] if T is None else T, s["T_rows"], ct,
                                         proof, Transcript(label), mask_eval=me, mask_rounds=mr,
                                         pcs_params=PCS)


def bump(arr, idx):
    arr = np.array(arr, copy=True)
    arr[idx] = (int(arr[idx]) + 1) % P
    return arr


class TestMilestoneA(unittest.TestCase):
    def test_transparent_matches_probe_and_pooling(self):
        for (T_rows, T, d) in [(5, 3, 12), (4, 4, 16), (1, 1, 7)]:
            s = setup(T_rows, T, d)
            proof, ct = prove(s, "transparent")
            self.assertTrue(verify(s, "transparent", ct, proof))
            # same ciphertext and same decrypted score as probe.py + pooling
            x = pooling.pool_sum(s["X"], T)
            ct_ref = lwe.eval_probe(s["A"], s["pc"].b, x)
            self.assertTrue(np.array_equal(ct[0], ct_ref[0]) and int(ct[1]) == int(ct_ref[1]))
            pp, _ = prove_probe(s["pc"], s["A"], x, ct, Transcript(b"ref"))
            _verify_probe_nocontext(s["pc"], s["A"], ct, pp, Transcript(b"ref"))
            score = lwe.decrypt_score(s["S"], ct, s["params"])
            self.assertEqual(score, int((x * s["w"]).sum()))
            self.assertEqual(score, lwe.decrypt_score(s["S"], ct_ref, s["params"]))

    def test_transparent_rejects(self):
        s = setup()
        proof, ct = prove(s, "transparent")
        bad = copy.deepcopy(proof)
        bad.rounds = bump(bad.rounds, (1, 2, 0))
        self.assertRaises(VerificationError, verify, s, "transparent", ct, bad)
        self.assertRaises(VerificationError, verify, s, "transparent", (bump(ct[0], 0), ct[1]), proof)
        # wrong number of tokens (padding rows would enter the sum)
        self.assertRaises(VerificationError, verify, s, "transparent", ct, proof, b"zk-test", 4)


class TestMilestoneB(unittest.TestCase):
    def test_masked_eval(self):
        s = setup()
        p1, ct1 = prove(s, "masked-eval")
        p2, ct2 = prove(s, "masked-eval")
        self.assertTrue(verify(s, "masked-eval", ct1, p1))
        self.assertTrue(verify(s, "masked-eval", ct2, p2))
        self.assertTrue(np.array_equal(ct1[0], ct2[0]))
        # same x, same challenges up to the last round (only com_x differs ->
        # challenges differ anyway); the handed-over evaluations must differ
        self.assertFalse(np.array_equal(p1.y, p2.y))
        # and y is not the transparent evaluation of X at the same point
        pt, ctt = prove(s, "transparent")
        self.assertFalse(np.array_equal(p1.y, pt.y))
        bad = copy.deepcopy(p1)
        bad.y = bump(bad.y, 0)
        self.assertRaises(VerificationError, verify, s, "masked-eval", ct1, bad)


class TestMilestoneC(unittest.TestCase):
    def test_complete(self):
        for (T_rows, T, d) in [(5, 3, 12), (8, 8, 16), (1, 1, 5)]:
            s = setup(T_rows, T, d, seed=3)
            proof, ct = prove(s, "zk")
            self.assertTrue(verify(s, "zk", ct, proof))
            x = pooling.pool_sum(s["X"], T)
            self.assertEqual(lwe.decrypt_score(s["S"], ct, s["params"]), int((x * s["w"]).sum()))

    def test_two_proofs_differ(self):
        s = setup()
        p1, ct1 = prove(s, "zk")
        p2, ct2 = prove(s, "zk")
        self.assertTrue(verify(s, "zk", ct1, p1) and verify(s, "zk", ct2, p2))
        self.assertFalse(np.array_equal(p1.y, p2.y))
        self.assertFalse(np.array_equal(p1.rounds[0], p2.rounds[0]))   # first round is before any r
        self.assertFalse(np.array_equal(p1.Q, p2.Q))

    def test_tamper(self):
        s = setup()
        proof, ct = prove(s, "zk")
        self.assertTrue(verify(s, "zk", ct, proof))

        def rejected(p=proof, c=ct, **kw):
            self.assertRaises(VerificationError, verify, s, "zk", c, p, **kw)

        for j in (0, 3, len(proof.rounds) - 1):                 # a round message
            for z in range(3):
                bad = copy.deepcopy(proof)
                bad.rounds = bump(bad.rounds, (j, z, 1))
                rejected(bad)
        for name in ("y", "qr", "Q"):                           # scalars
            bad = copy.deepcopy(proof)
            setattr(bad, name, bump(getattr(bad, name), 0))
            rejected(bad)
        for which in ("open_x", "open_q"):                      # the openings
            for field, idx in (("u_star", (0, 0)), ("u_prox", (1, 1)), ("columns", (0, 0)), ("s", 0)):
                bad = copy.deepcopy(proof)
                op = getattr(bad, which)
                setattr(op, field, bump(getattr(op, field), idx))
                rejected(bad)
            bad = copy.deepcopy(proof)
            getattr(bad, which).paths[0][0] = bytes(32)
            rejected(bad)
        rejected(c=(bump(ct[0], 2), ct[1]))                     # the ciphertext
        rejected(c=(ct[0], bump(np.asarray(ct[1]).reshape(1), 0).reshape(())))
        rejected(label=b"other")                                # other transcript
        rejected(T=s["T"] + 1)                                  # other token count
        # a different x for the same public ciphertext
        X2 = s["X"].copy()
        X2[0, 0] += 1
        p2, _ = prove(s, "zk", X=X2, ct=ct)
        rejected(p2)
        # a change in a padding row (t >= T) does not change the statement
        X3 = s["X"].copy()
        X3[s["T"], 0] += 5
        p3, ct3 = prove(s, "zk", X=X3)
        self.assertTrue(np.array_equal(ct3[0], ct[0]))
        self.assertTrue(verify(s, "zk", ct, p3))
        # swapped q commitment from another proof
        p4, _ = prove(s, "zk")
        bad = copy.deepcopy(proof)
        bad.com_q, bad.open_q = p4.com_q, p4.open_q
        rejected(bad)

    def test_wrong_commitment_params(self):
        s = setup()
        proof, ct = zp.prove_zk_probe(s["pc"], s["A"], s["X"], s["T"], Transcript(b"zk-test"),
                                      pcs_params=PCSParams(queries=2))
        self.assertRaises(VerificationError, verify, s, "zk", ct, proof)

    def test_simulator(self):
        """Honest-verifier simulator: a view produced without X passes the
        verifier's algebraic checks, and the real view passes the same code."""
        s = setup()
        _, ct = prove(s, "zk")
        for _ in range(5):
            view = zp.simulate_view(s["pc"], s["A"], s["T"], s["T_rows"], ct)
            self.assertTrue(zp.check_simulated_view(view))
        view = zp.simulate_view(s["pc"], s["A"], s["T"], s["T_rows"], ct)
        view["y"] = bump(view["y"], 0)
        self.assertRaises(VerificationError, zp.check_simulated_view, view)
        # the simulator does not need a true statement either (as expected of
        # a simulator); soundness comes from Fiat-Shamir + the commitments.
        view = zp.simulate_view(s["pc"], s["A"], s["T"], s["T_rows"], (bump(ct[0], 0), ct[1]))
        self.assertTrue(zp.check_simulated_view(view))

    def test_simulated_view_is_explained_by_real_witness(self):
        """For a TRUE statement, every simulated view (made without X) is the
        output of the honest prover code on the real X for exactly one choice
        of its randomness (q, Rmask~(r)): recompute and compare everything."""
        for (T_rows, T, d) in [(5, 3, 12), (2, 2, 4)]:
            s = setup(T_rows, T, d, seed=7)
            _, ct = prove(s, "zk")
            for _ in range(3):
                view = zp.simulate_view(s["pc"], s["A"], T, T_rows, ct)
                rounds, y, qr, Q = zp.explain_simulated_view(view, s["pc"], s["A"], s["X"], T, ct)
                self.assertTrue(np.array_equal(rounds, view["rounds"]))
                self.assertTrue(np.array_equal(y, view["y"]))
                self.assertTrue(np.array_equal(qr, view["qr"]))
                self.assertEqual(Q, view["Q"])
            # for a FALSE statement no prover randomness explains the view
            bad_ct = (bump(ct[0], 0), ct[1])
            view = zp.simulate_view(s["pc"], s["A"], T, T_rows, bad_ct)
            rounds, y, qr, Q = zp.explain_simulated_view(view, s["pc"], s["A"], s["X"], T, bad_ct)
            self.assertFalse(np.array_equal(rounds, view["rounds"]) and np.array_equal(qr, view["qr"]))

    def test_prover_secrets_reproduce_proof(self):
        """The Fiat-Shamir prover and the fixed-challenge prover code agree."""
        s = setup()
        sec = {}
        proof, ct = zp.prove_zk_probe(s["pc"], s["A"], s["X"], s["T"], Transcript(b"zk-test"),
                                      pcs_params=PCS, _secrets_out=sec)
        self.assertTrue(verify(s, "zk", ct, proof))
        Tp, Dp, md, mt, k = zp._shape(s["T_rows"], s["X"].shape[1], True)
        a_host, b_host = zp._check_ct(ct, s["A"].shape[1])
        c_pad, v = zp._batch(s["pc"], s["A"], a_host, b_host, sec["gamma"], 512)
        gt = zp.weight_table(c_pad, s["T"], Tp, Dp, True)
        it = iter(sec["rs"])
        rounds, _, f, qr = zp.sumcheck_rounds(sec["table"], gt, k, sec["q"], sec["rho"], lambda m: next(it))
        self.assertTrue(np.array_equal(rounds, proof.rounds))
        self.assertTrue(np.array_equal(zp._a(qr), proof.qr))
        # the unmasked last claim is y * g~(r): the mask is exactly rho * q
        it = iter(sec["rs"])
        plain, _, f2, _ = zp.sumcheck_rounds(sec["table"], gt, k, None, None, lambda m: next(it))
        self.assertFalse(np.array_equal(plain[:, 1:], proof.rounds[:, 1:]))
        for j in range(k):                       # every round carries mask
            self.assertFalse(np.array_equal(plain[j], proof.rounds[j]))

    def test_qr_differs_between_proofs(self):
        """Two real proofs of the same x reveal different q(r)."""
        s = setup()
        p1, _ = prove(s, "zk")
        p2, _ = prove(s, "zk")
        self.assertFalse(np.array_equal(p1.qr, p2.qr))
        self.assertEqual(p1.rounds.shape, p2.rounds.shape)


class TestContextRequired(unittest.TestCase):
    """Re-review of 15 December (evening), S3 / S8: the public verifier needs the run's
    ProbeContext, rebuilds the two commitments from their roots, and rejects objects
    that misreport themselves."""

    def setUp(self):
        self.s = s = setup(T_rows=4, T=3, d=8, n=16, seed=3)
        self.ctx = ProbeContext.build(s["pc"], s["params"], b"zk-test-nonce-00001", T=3, T_max=4,
                                      pooling="sum")
        self.proof, self.ct = zp.prove_zk_probe(s["pc"], s["A"], s["X"], s["T"], Transcript(b"c"),
                                                pcs_params=PCS, context=self.ctx)

    def _v(self, proof=None, ctx=None, A="own", **kw):
        s = self.s
        return zp.verify_zk_probe(s["pc"], s["A"] if isinstance(A, str) else A, s["T"], s["T_rows"],
                                  self.ct, self.proof if proof is None else proof, Transcript(b"c"),
                                  self.ctx if ctx is None else ctx, pcs_params=PCS, **kw)

    def test_context(self):
        s = self.s
        self.assertTrue(self._v())
        self.assertTrue(self._v(A=None))                      # A expanded from the seed
        with self.assertRaises(TypeError):                    # context is a required argument
            zp.verify_zk_probe(s["pc"], s["A"], s["T"], s["T_rows"], self.ct, self.proof,
                               Transcript(b"c"), pcs_params=PCS)
        with self.assertRaises(VerificationError):
            self._v(ctx="not a context")
        other = ProbeContext.build(s["pc"], s["params"], b"zk-test-nonce-00002", T=3, T_max=4,
                                   pooling="sum")
        with self.assertRaises(VerificationError):            # replay under another nonce
            self._v(ctx=other)
        with self.assertRaises(VerificationError):            # proof made without the context
            zp._verify_zk_probe_nocontext(s["pc"], s["A"], s["T"], s["T_rows"], self.ct, self.proof,
                                          Transcript(b"c"), pcs_params=PCS)

    def test_misreporting_commitment_fields(self):
        import dataclasses

        class Q(int):                                         # value 0, == anything, int() == shown
            def __new__(cls, shown):
                o = int.__new__(cls, 0)
                o.shown = shown
                return o

            def __int__(self):
                return self.shown

            def __eq__(self, other):
                return True

            __hash__ = int.__hash__

        class B(bytes):
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

            __hash__ = bytes.__hash__

        p = self.proof
        for which in ("com_x", "com_q"):
            com = getattr(p, which)
            for kw in ({"queries": Q(com.queries)}, {"m1": Q(com.m1)}, {"blowup": Q(com.blowup)},
                       {"root": B(com.root)}, {"root": com.root[:31]}, {"queries": com.queries + 1},
                       {"queries": "24"}, {"m": None}):
                bad = dataclasses.replace(p, **{which: dataclasses.replace(com, **kw)})
                with self.assertRaises(VerificationError, msg=(which, kw)):   # never a TypeError (Z2)
                    self._v(proof=bad)
        # only the root is the prover's: a commitment given as the bare root verifies
        self.assertTrue(self._v(proof=dataclasses.replace(p, com_x=p.com_x.root, com_q=p.com_q.root)))


class TestReviewFixes(unittest.TestCase):
    """External review, findings A1 (context and sumcheck describing different queries),
    B1 (the masked-eval mode discloses; one-cell masks) and the shape canonicalisation."""

    def _inst(self, d=2, n=4, seed=2):
        rng = np.random.default_rng(seed)
        params = lwe.LweParams(n=n, delta_bits=30)
        S = lwe.keygen(rng, params)
        w = np.array([1, 2] + [0] * (d - 2))[:d]
        pc = lwe.encrypt_probe(w, S, b"a" * 32, params, rng)
        return params, S, pc, lwe.expand_matrix(pc.seed, d, n)

    def test_a1_unpooled_context_refuses_two_rows(self):
        params, S, pc, A = self._inst()
        ctx = ProbeContext.build(pc, params, b"c" * 16)            # pooling "none", T = 1
        X = np.array([[1, 0], [0, 2]])
        with self.assertRaises(VerificationError):                 # the reviewer's forgery
            zp.prove_zk_probe(pc, A, X, 2, Transcript(b"a1"), pcs_params=PCS, context=ctx)
        good, ct = zp.prove_zk_probe(pc, A, X[:1], 1, Transcript(b"a1"), pcs_params=PCS, context=ctx)
        self.assertEqual(lwe.decrypt_score(S, ct, params), 1)
        self.assertTrue(zp.verify_zk_probe(pc, A, None, None, ct, good, Transcript(b"a1"), ctx,
                                           pcs_params=PCS))
        for nt, rows in ((2, 2), (1, 2), (2, 1)):
            with self.assertRaises(VerificationError, msg=(nt, rows)):
                zp.verify_zk_probe(pc, A, nt, rows, ct, good, Transcript(b"a1"), ctx, pcs_params=PCS)

    def test_a1_sum_context_derives_counts(self):
        s = setup(T_rows=3, T=3, d=8, n=16, seed=5)
        ctx = ProbeContext.build(s["pc"], s["params"], b"zk-a1-nonce-000001", T=3, T_max=4,
                                 pooling="sum")
        # prover passes its 3-row tensor, verifier the padded count 4 or nothing at all
        proof, ct = zp.prove_zk_probe(s["pc"], s["A"], s["X"], 3, Transcript(b"s"), pcs_params=PCS,
                                      context=ctx)
        for nt, rows in ((3, 4), (3, 3), (None, None)):
            self.assertTrue(zp.verify_zk_probe(s["pc"], s["A"], nt, rows, ct, proof, Transcript(b"s"),
                                               ctx, pcs_params=PCS))
        for nt, rows in ((2, 4), (4, 4), (3, 8), (3.0, 4), (True, 4), (3, 4.5)):
            with self.assertRaises(VerificationError, msg=(nt, rows)):
                zp.verify_zk_probe(s["pc"], s["A"], nt, rows, ct, proof, Transcript(b"s"), ctx,
                                   pcs_params=PCS)
        with self.assertRaises(VerificationError):                 # token count != context.T
            zp.prove_zk_probe(s["pc"], s["A"], s["X"], 2, Transcript(b"s"), pcs_params=PCS, context=ctx)
        with self.assertRaises(ValueError):                        # float activations are refused
            zp.prove_zk_probe(s["pc"], s["A"], s["X"] + 0.5, 3, Transcript(b"s"), pcs_params=PCS,
                              context=ctx)

    def test_b1_masked_eval_mode_discloses(self):
        """mask_eval without mask_rounds: two tables with the same pooled sum give the same
        ciphertext, and the token-round message at argument 0 is the first row's MLE times
        a public weight: exactly zero when the first row is zero."""
        params, S, pc, A = self._inst()
        X0, X1 = np.array([[0, 0], [1, 2]]), np.array([[1, 2], [0, 0]])
        p0, ct0 = zp.prove_zk_probe(pc, A, X0, 2, Transcript(b"b1"), mask_eval=True, mask_rounds=False,
                                    pcs_params=PCS)
        p1, ct1 = zp.prove_zk_probe(pc, A, X1, 2, Transcript(b"b1"), mask_eval=True, mask_rounds=False,
                                    pcs_params=PCS, ct_out=ct0)
        self.assertTrue(np.array_equal(p0.rounds[1, 0], [0, 0]))
        self.assertFalse(np.array_equal(p1.rounds[1, 0], [0, 0]))
        # the full ZK mode masks that message
        pz, _ = zp.prove_zk_probe(pc, A, X0, 2, Transcript(b"b1"), pcs_params=PCS, ct_out=ct0)
        self.assertFalse(np.array_equal(pz.rounds[1, 0], [0, 0]))

    def test_b1_one_cell_table_gets_a_two_cell_mask(self):
        """d = T = 1: the mask half is padded to two cells (rank 2 into E); round trip."""
        rng = np.random.default_rng(7)
        params = lwe.LweParams(n=4, delta_bits=30)
        S = lwe.keygen(rng, params)
        pc = lwe.encrypt_probe(np.array([3]), S, b"b" * 32, params, rng)
        A = lwe.expand_matrix(pc.seed, 1, 4)
        ctx = ProbeContext.build(pc, params, b"one-cell-nonce-01")
        proof, ct = zp.prove_zk_probe(pc, A, np.array([[5]]), 1, Transcript(b"1"), pcs_params=PCS,
                                      context=ctx)
        self.assertEqual(proof.com_x.m, 2)                         # [X | R]: 2 x 2 cells
        self.assertTrue(zp.verify_zk_probe(pc, A, 1, 1, ct, proof, Transcript(b"1"), ctx, pcs_params=PCS))
        self.assertEqual(lwe.decrypt_score(S, ct, params), 15)


class TestFollowupReview(unittest.TestCase):
    """Follow-up review: F06 (raw row count checked before padding), A10 (generalised openings
    pinned by the caller or by expect=)."""

    def test_f06_raw_rows_hold_the_tokens(self):
        rng = np.random.default_rng(11)
        params = lwe.LweParams(n=4, delta_bits=30)
        S = lwe.keygen(rng, params)
        pc = lwe.encrypt_probe(np.array([1, 2, 3, 4]), S, b"f" * 32, params, rng)
        A = lwe.expand_matrix(pc.seed, 4, 4)
        X = rng.integers(-3, 4, size=(4, 4))
        ctx = ProbeContext.build(pc, params, b"f06-nonce-0000001", T=4, T_max=4, pooling="sum")
        proof, ct = zp.prove_zk_probe(pc, A, X, 4, Transcript(b"f06"), pcs_params=PCS, context=ctx)
        self.assertTrue(zp.verify_zk_probe(pc, A, 4, 4, ct, proof, Transcript(b"f06"), ctx, pcs_params=PCS))
        for rows in (3, 0, -1):                                 # 3 rounds up to 4 but cannot hold 4 tokens
            with self.assertRaises(VerificationError, msg=rows):
                zp.verify_zk_probe(pc, A, 4, rows, ct, proof, Transcript(b"f06"), ctx, pcs_params=PCS)
        ctx1 = ProbeContext.build(pc, params, b"f06-nonce-0000002", T=1, T_max=1, pooling="sum")
        p1, ct1 = zp.prove_zk_probe(pc, A, X[:1], 1, Transcript(b"f06b"), pcs_params=PCS, context=ctx1)
        for rows in (0, -1):
            with self.assertRaises(VerificationError, msg=rows):
                zp.verify_zk_probe(pc, A, 1, rows, ct1, p1, Transcript(b"f06b"), ctx1, pcs_params=PCS)

    def test_f19_explain_pivots_on_independent_weights(self):
        """r = ((0,0), (0,1), (1,0)) at d = 4, one token: the first two equality weights are
        dependent ((1,-1) and 0) but weights 0 and 2 are independent; the helper must still
        explain the simulated view by the real witness."""
        s = setup(T_rows=1, T=1, d=4, seed=9)
        _, ct = prove(s, "zk")
        fixed = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.uint64)
        orig = zp._zk._rand_field
        try:
            zp._zk._rand_field = lambda shape: fixed.copy() if tuple(shape) == (3, 2) else orig(shape)
            view = zp.simulate_view(s["pc"], s["A"], 1, 1, ct)
        finally:
            zp._zk._rand_field = orig
        self.assertTrue(np.array_equal(view["rs"], fixed))
        rounds, y, qr, Q = zp.explain_simulated_view(view, s["pc"], s["A"], s["X"], 1, ct)
        self.assertTrue(np.array_equal(rounds, view["rounds"]))
        self.assertTrue(np.array_equal(y, view["y"]))
        self.assertTrue(np.array_equal(qr, view["qr"]))

    def test_a10_generalised_opening_pin(self):
        import dataclasses
        from zkprobe.pcs import _gl as g
        from zkprobe.pcs import ligero_zk as zk
        rng = np.random.default_rng(12)
        m = 6
        pp = zk.PCSParams()
        table = rng.integers(0, 1000, size=1 << m).astype(np.uint64)
        com, st = zk.commit(table, pp)
        r = np.stack([np.array([int(v), 0], dtype=np.uint64) for v in rng.integers(0, 1 << 20, size=m)])
        w_row, w_col = g.eq_table(r[com.m2:]), g.eq_table(r[:com.m2])
        val, op = zp.pcs_open(st, w_row, w_col, Transcript(b"a10"))
        self.assertTrue(zp.pcs_verify(com, w_row, w_col, val, op, Transcript(b"a10"), expect=(m, pp)))
        low = dataclasses.replace(com, queries=com.queries - 1)       # a prover-lowered query count
        self.assertFalse(zp.pcs_verify(low, w_row, w_col, val, op, Transcript(b"a10"), expect=(m, pp)))
        self.assertFalse(zp.pcs_verify(com, w_row, w_col, val, op, Transcript(b"a10"), expect=(m + 2, pp)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
