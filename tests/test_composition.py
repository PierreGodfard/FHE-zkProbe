"""Composition of the probe proof with a toy GKR-style proof of inference in
which the probed layer h1 = W1 h0 is VIRTUAL (zkprobe/toy_inference.py).

Run:  PYTHONPATH=. python3 tests/test_composition.py
"""
import copy
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe                                             # noqa: E402
from zkprobe.errors import VerificationError                        # noqa: E402
from zkprobe.field import P                                         # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext                 # noqa: E402
from zkprobe.transcript import Transcript                           # noqa: E402
from zkprobe import toy_inference as ti                             # noqa: E402


NONCE = b"nonce-0123456789"          # Alice's nonce (>= 16 bytes), carried by Bob's statement


class Setup:
    """Alice's probe + Bob's model/input at a given size."""

    def __init__(self, k0, k1, k2, n, seed=7, claimed_out=None):
        rng = np.random.default_rng(seed)
        self.h0 = rng.integers(-4, 5, size=k0).astype(np.int64)
        self.W1 = rng.integers(-1, 2, size=(k1, k0)).astype(np.int64)
        self.W2 = rng.integers(-3, 4, size=(k2, k1)).astype(np.int64)
        self.w = rng.integers(-127, 128, size=k1).astype(np.int64)
        db = lwe.choose_delta_bits(k1, w_bound=127, x_bound=4 * k0, n=n)
        self.prm = lwe.LweParams(n=n, delta_bits=db)
        self.S = lwe.keygen(rng, self.prm)
        self.A = lwe.expand_matrix(b"composition-test", k1, n)
        self.pc = lwe.encrypt_probe(self.w, self.S, b"composition-test", self.prm, rng, A=self.A)
        t0 = time.perf_counter()
        self.stmt, self.wit = ti.commit_model(self.h0, self.W1, self.W2, nonce=NONCE,
                                              claimed_out=claimed_out)
        self.t_commit = time.perf_counter() - t0
        self.ct = lwe.eval_probe(self.A, self.pc.b, self.wit.h1)

    def prove(self, order="probe_first", ct=None, **kw):
        return ti.prove_composition(self.stmt, self.wit, self.pc, self.A, ct or self.ct,
                                    Transcript(b"comp"), order, **kw)

    def verify(self, proof, order="probe_first", ct=None, stmt=None):
        return ti.verify_composition(stmt or self.stmt, self.pc, self.A, ct or self.ct, proof,
                                     Transcript(b"comp"), NONCE, order)


def _bump(arr, idx):
    """Replace one field element by (value + 1) mod p (stays canonical)."""
    arr[idx] = np.uint64((int(arr[idx]) + 1) % P)


class SmallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Setup(64, 64, 4, 32)
        cls.proof = cls.s.prove()

    def test_completeness_both_orders(self):
        s = self.s
        for order in ti.ORDERS:
            proof = s.prove(order)
            self.assertTrue(s.verify(proof, order))
            # a proof made in one order does not verify in the other
            other = [o for o in ti.ORDERS if o != order][0]
            with self.assertRaises(VerificationError):
                s.verify(proof, other)
        self.assertEqual(lwe.decrypt_score(s.S, s.ct, s.prm), int(s.w @ (s.W1 @ s.h0)))

    def test_rectangular_shapes(self):
        s = Setup(32, 64, 8, 16, seed=3)
        for order in ti.ORDERS:
            self.assertTrue(s.verify(s.prove(order), order))

    def test_reject_ciphertext_from_other_hidden_vector(self):
        """ct computed from h1' != W1 h0, proof made with the true witness:
        the probe sumcheck itself is inconsistent with the ciphertext."""
        s = self.s
        h1_bad = s.wit.h1.copy()
        h1_bad[5] += 1
        ct_bad = lwe.eval_probe(s.A, s.pc.b, h1_bad)
        proof = s.prove(ct=ct_bad)
        with self.assertRaises(VerificationError) as cm:
            s.verify(proof, ct=ct_bad)
        self.assertIn("[probe]", str(cm.exception))
        # and an honest proof does not verify against the other ciphertext
        with self.assertRaises(VerificationError):
            s.verify(self.proof, ct=ct_bad)

    def test_reject_consistent_probe_on_wrong_vector(self):
        """THE composition test.  Bob evaluates the probe on a vector that
        differs from W1 h0 in ONE coordinate and proves the probe on that
        vector.  Stand-alone, that probe proof is internally consistent
        (verify_probe accepts and returns a claim).  In the composition the
        claim is checked against the committed h0 and W1 and is rejected in
        the merge stage, for both orders."""
        s = self.s
        h1_bad = s.wit.h1.copy()
        h1_bad[17] += 1
        ct_bad = lwe.eval_probe(s.A, s.pc.b, h1_bad)
        # (a) stand-alone probe proof on h1_bad: accepted, claim returned
        pp, claim_p = prove_probe(s.pc, s.A, h1_bad, ct_bad, Transcript(b"alone"), "h1")
        claim_v = _verify_probe_nocontext(s.pc, s.A, ct_bad, pp, Transcript(b"alone"), "h1")
        self.assertTrue(np.array_equal(claim_p.value, claim_v.value))
        # Alice would decrypt a different score
        self.assertNotEqual(lwe.decrypt_score(s.S, ct_bad, s.prm), int(s.w @ s.wit.h1))
        # (b) inside the composition: rejected at the hidden-layer reduction
        for order in ti.ORDERS:
            proof = s.prove(order, ct=ct_bad, probe_vector=h1_bad)
            with self.assertRaises(VerificationError) as cm:
                s.verify(proof, order, ct=ct_bad)
            self.assertIn("[merge", str(cm.exception))
        # (c) a prover that does not stop there: it forges the merge sumcheck
        # with a fake input table so that every round and both final product
        # checks pass.  Only the opening of the COMMITTED h0 catches it.
        for order in ti.ORDERS:
            proof = s.prove(order, ct=ct_bad, probe_vector=h1_bad, adaptive_cheat=True)
            with self.assertRaises(VerificationError) as cm:
                s.verify(proof, order, ct=ct_bad)
            self.assertIn("PCS opening of h0 rejected", str(cm.exception))
        # control: same code paths with the right vector verify
        self.assertTrue(s.verify(s.prove(probe_vector=s.wit.h1.copy())))
        self.assertTrue(s.verify(s.prove(probe_vector=s.wit.h1.copy(), adaptive_cheat=True)))

    def test_reject_wrong_output(self):
        s = self.s
        # (a) verifier is given another output than the one proven
        bad = copy.copy(s.stmt)
        bad.out = s.stmt.out.copy()
        bad.out[1] += 1
        with self.assertRaises(VerificationError):
            s.verify(self.proof, stmt=bad)
        # (b) Bob publishes a wrong output and runs the honest prover on it
        wrong = s.stmt.out.copy()
        wrong[2] -= 1
        s2 = Setup(64, 64, 4, 32, claimed_out=wrong)
        proof = s2.prove()
        with self.assertRaises(VerificationError) as cm:
            s2.verify(proof)
        self.assertIn("[output layer]", str(cm.exception))

    def test_reject_wrong_commitment_or_nonce(self):
        s = self.s
        other = Setup(64, 64, 4, 32, seed=8)
        for name in ("com_h0", "com_W1", "com_W2"):
            bad = copy.copy(s.stmt)
            setattr(bad, name, getattr(other.stmt, name))
            with self.assertRaises(VerificationError):
                s.verify(self.proof, stmt=bad)
        bad = copy.copy(s.stmt)
        bad.nonce = b"another-nonce-xx"
        with self.assertRaises(VerificationError):
            s.verify(self.proof, stmt=bad)

    def test_reject_every_tampered_message(self):
        s = self.s
        targets = [
            ("probe.rounds", lambda p: _bump(p.probe.rounds, (0, 0, 0))),
            ("probe.rounds[last]", lambda p: _bump(p.probe.rounds, (-1, 2, 1))),
            ("probe.y", lambda p: _bump(p.probe.y, 0)),
            ("out_rounds", lambda p: _bump(p.out_rounds, (1, 1, 0))),
            ("out_rounds[last]", lambda p: _bump(p.out_rounds, (-1, 2, 0))),
            ("y_out", lambda p: _bump(p.y_out, 0)),
            ("w2_val", lambda p: _bump(p.w2_val, 1)),
            ("w2_open.u", lambda p: _bump(p.w2_open.u, (0, 0))),
            ("w2_open.columns", lambda p: _bump(p.w2_open.columns, (0, 0))),
            ("in_rounds", lambda p: _bump(p.in_rounds, (0, 2, 0))),
            ("in_rounds[last]", lambda p: _bump(p.in_rounds, (-1, 2, 0))),
            ("h0_val", lambda p: _bump(p.h0_val, 0)),
            ("g_val", lambda p: _bump(p.g_val, 0)),
            ("hid_rounds", lambda p: _bump(p.hid_rounds, (2, 0, 1))),
            ("hid_rounds[last]", lambda p: _bump(p.hid_rounds, (-1, 2, 0))),
            ("w1_val", lambda p: _bump(p.w1_val, 0)),
            ("w1_open.u", lambda p: _bump(p.w1_open.u, (3, 1))),
            ("w1_open.u_prox", lambda p: _bump(p.w1_open.u_prox, (0, 0))),
            ("w1_open.columns", lambda p: _bump(p.w1_open.columns, (5, 2))),
            ("h0_open.u", lambda p: _bump(p.h0_open.u, (0, 0))),
            ("h0_open.columns", lambda p: _bump(p.h0_open.columns, (1, 1))),
        ]
        for name, tamper in targets:
            bad = copy.deepcopy(self.proof)
            tamper(bad)
            with self.assertRaises(VerificationError, msg=name):
                s.verify(bad)
        # Merkle path byte
        bad = copy.deepcopy(self.proof)
        h = bad.w1_open.paths[0][0]
        bad.w1_open.paths[0][0] = bytes([h[0] ^ 1]) + h[1:]
        with self.assertRaises(VerificationError):
            s.verify(bad)
        # pairs that keep the product final = y * w2 unchanged are still caught
        # by the opening / the merge (swap the two values)
        bad = copy.deepcopy(self.proof)
        bad.y_out, bad.w2_val = bad.w2_val.copy(), bad.y_out.copy()
        with self.assertRaises(VerificationError):
            s.verify(bad)
        # the untouched proof still verifies (tampering was on copies)
        self.assertTrue(s.verify(self.proof))
        print("tampering: %d single-element modifications + Merkle path + swap, all rejected"
              % len(targets))


class PcsParamsTests(unittest.TestCase):
    """Regression: the PCS parameters are fixed by the verifier, not read from
    the commitments in the statement (review: forgery via queries = 0)."""

    def _run(self, commit_params, verify_params):
        from zkprobe import pcs
        rng = np.random.default_rng(3)
        k0, k1, k2, n = 16, 16, 4, 16
        h0 = rng.integers(-4, 5, size=k0).astype(np.int64)
        W1 = rng.integers(-1, 2, size=(k1, k0)).astype(np.int64)
        W2 = rng.integers(-3, 4, size=(k2, k1)).astype(np.int64)
        w = rng.integers(-127, 128, size=k1).astype(np.int64)
        prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(k1, w_bound=127, x_bound=4 * k0, n=n))
        S = lwe.keygen(rng, prm)
        A = lwe.expand_matrix(b"pcs-params-test", k1, n)
        pc = lwe.encrypt_probe(w, S, b"pcs-params-test", prm, rng, A=A)
        pp = None if commit_params is None else pcs.PCSParams(**commit_params)
        stmt, wit = ti.commit_model(h0, W1, W2, nonce=NONCE, pcs_params=pp)
        ct = lwe.eval_probe(A, pc.b, wit.h1)
        proof = ti.prove_composition(stmt, wit, pc, A, ct, Transcript(b"pp"))
        vp = None if verify_params is None else pcs.PCSParams(**verify_params)
        return ti.verify_composition(stmt, pc, A, ct, proof, Transcript(b"pp"), NONCE, pcs_params=vp)

    def test_weak_commitment_parameters_rejected(self):
        # everything honest except the parameters the commitments declare
        for weak in ({"queries": 240}, {"queries": 8}, {"blowup": 2}, {"blowup": 1},
                     {"queries": 1000}, {"blowup": 8}, {"m1": 1}):
            with self.assertRaises(VerificationError, msg=str(weak)) as cm:
                self._run(weak, None)
            self.assertIn("[statement]", str(cm.exception))
        # a forged statement declaring zero queries on an otherwise honest run
        s = SmallTests.s if hasattr(SmallTests, "s") else Setup(64, 64, 4, 32)
        proof = s.prove()
        for field, val in (("queries", 0), ("queries", 240), ("blowup", 1)):
            bad = copy.copy(s.stmt)
            for name in ("com_h0", "com_W1", "com_W2"):
                c = getattr(s.stmt, name)
                kw = dict(root=c.root, m=c.m, m1=c.m1, m2=c.m2, blowup=c.blowup, queries=c.queries)
                kw[field] = val
                setattr(bad, name, type(c)(**kw))
            with self.assertRaises(VerificationError):
                s.verify(proof, stmt=bad)
        self.assertTrue(s.verify(proof))

    def test_prover_commitment_object_is_never_trusted(self):
        """An int subclass that compares equal to the honest value but
        serialises / indexes differently must not get past the pinning."""
        class FakeInt(int):
            def to_bytes(self, *a, **k):
                return (0).to_bytes(*a, **k)

            def __index__(self):
                return 0

            def __int__(self):
                return 241
        s = Setup(16, 16, 4, 16)
        proof = s.prove()
        for field in ("queries", "blowup", "m", "m1", "m2"):
            for name in ("com_h0", "com_W1", "com_W2"):
                bad = copy.copy(s.stmt)
                c = copy.copy(getattr(s.stmt, name))
                object.__setattr__(c, field, FakeInt(getattr(c, field)))
                setattr(bad, name, c)
                with self.assertRaises(VerificationError, msg="%s.%s" % (name, field)) as cm:
                    s.verify(proof, stmt=bad)
                self.assertIn("[statement]", str(cm.exception))
        class FakeBytes(bytes):
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

            __hash__ = bytes.__hash__
        for root in (FakeBytes(s.stmt.com_h0.root), s.stmt.com_h0.root[:31], "x" * 32, None):
            bad = copy.copy(s.stmt)
            c = copy.copy(s.stmt.com_h0)
            object.__setattr__(c, "root", root)
            bad.com_h0 = c
            with self.assertRaises(VerificationError):
                s.verify(proof, stmt=bad)
        # an exact bytearray root is the same 32 bytes once canonicalised: same commitment
        same = copy.copy(s.stmt)
        c = copy.copy(s.stmt.com_h0)
        object.__setattr__(c, "root", bytearray(s.stmt.com_h0.root))
        same.com_h0 = c
        self.assertTrue(s.verify(proof, stmt=same))
        self.assertTrue(s.verify(proof))

    def test_verifier_nonce_and_output_bound(self):
        s = Setup(16, 16, 4, 16)
        proof = s.prove()

        def verify(stmt=None, nonce=NONCE, **kw):
            return ti.verify_composition(stmt or s.stmt, s.pc, s.A, s.ct, proof, Transcript(b"comp"),
                                         nonce, "probe_first", **kw)
        self.assertTrue(verify(nonce=b"nonce-0123456789"))
        with self.assertRaises(VerificationError) as cm:      # replay under Alice's new nonce
            verify(nonce=b"a-fresh-nonce-00")
        self.assertIn("nonce", str(cm.exception))
        # the nonce is a REQUIRED argument: no call without it, no short or non-bytes nonce,
        # and an old positional call (order in the nonce position) fails closed
        with self.assertRaises(TypeError):
            ti.verify_composition(s.stmt, s.pc, s.A, s.ct, proof, Transcript(b"comp"))
        for bad_nonce in (None, b"short", "nonce-0123456789", bytearray(NONCE), "probe_first"):
            with self.assertRaises(VerificationError):
                verify(nonce=bad_nonce)
        # the test-only entry point shows what is lost without it: Bob's statement nonce
        # is used, so the same (statement, ciphertext, proof) verifies again and again
        for _ in range(2):
            self.assertTrue(ti._verify_composition_nononce(s.stmt, s.pc, s.A, s.ct, proof,
                                                           Transcript(b"comp")))
        # public output: integers within a public bound, not residues modulo p
        bmax = int(np.abs(s.stmt.out).max())
        self.assertTrue(verify(out_bound=bmax))
        with self.assertRaises(VerificationError):
            verify(out_bound=bmax - 1)
        lo = np.array([-(1 << 63) + 5 + i for i in range(s.stmt.k2)], dtype=np.int64)
        hi = (lo.astype(object) + P).astype(np.int64)          # another integer vector, same mod p
        self.assertFalse(np.array_equal(lo, hi))
        for vec in (lo, hi, hi.astype(object), s.stmt.out.astype(np.uint64), list(s.stmt.out)):
            bad = copy.copy(s.stmt)
            bad.out = vec
            with self.assertRaises(VerificationError) as cm:
                verify(stmt=bad)
            # (an object-dtype array is already refused when the statement is canonicalised)
            self.assertTrue("public output" in str(cm.exception) or "[statement]" in str(cm.exception))

    def test_explicit_small_parameters_on_both_sides(self):
        small = {"queries": 40, "blowup": 2}
        self.assertTrue(self._run(small, small))
        self.assertTrue(self._run(None, None))
        with self.assertRaises(VerificationError):       # verifier asked for more
            self._run(small, {"queries": 41, "blowup": 2})
        with self.assertRaises(VerificationError):       # defaults vs explicit small
            self._run(None, small)


class FullSizeTest(unittest.TestCase):
    def test_full_size_timings(self):
        """k0 = k1 = 1024 (probe dimension d), k2 = 16, LWE n = 1024."""
        s = Setup(1024, 1024, 16, 1024, seed=11)
        print("\nfull size k0=%d k1=d=%d k2=%d n=%d: commit(h0,W1,W2) %.2fs"
              % (s.stmt.k0, s.stmt.k1, s.stmt.k2, s.pc.n, s.t_commit))
        for order in ti.ORDERS:
            t0 = time.perf_counter()
            proof = s.prove(order)
            tp = time.perf_counter() - t0
            t0 = time.perf_counter()
            self.assertTrue(s.verify(proof, order))
            tv = time.perf_counter() - t0
            print("  %-12s prover %.2fs  verifier %.2fs  proof %d bytes  %s"
                  % (order, tp, tv, proof.size_bytes, proof.size_breakdown()))
            print("    prover phases: " + ", ".join("%s %.2fs" % kv for kv in proof.timings.items()))
        self.assertEqual(lwe.decrypt_score(s.S, s.ct, s.prm), int(s.w @ (s.W1 @ s.h0)))
        # wrong-vector attack at full size
        h1_bad = s.wit.h1.copy()
        h1_bad[1000] -= 1
        ct_bad = lwe.eval_probe(s.A, s.pc.b, h1_bad)
        proof = s.prove(ct=ct_bad, probe_vector=h1_bad)
        with self.assertRaises(VerificationError) as cm:
            s.verify(proof, ct=ct_bad)
        self.assertIn("[merge", str(cm.exception))
        print("  one-coordinate-off probe vector at full size: rejected (%s)" % cm.exception)


if __name__ == "__main__":
    unittest.main(verbosity=2)
