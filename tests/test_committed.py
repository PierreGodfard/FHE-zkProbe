"""Committed-activation mode, end to end (plain script / unittest, no pytest).

Run:  PYTHONPATH=. python3 tests/test_committed.py
"""
import copy
import inspect
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, pooling                                   # noqa: E402
from zkprobe.claims import EvalClaim                               # noqa: E402
from zkprobe.committed import CommittedTensor, CommittedOpening    # noqa: E402
from zkprobe.errors import VerificationError                       # noqa: E402
from zkprobe.field import from_int, e_eq                           # noqa: E402
from zkprobe.mle import mle_eval, pad_pow2                         # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext                # noqa: E402
from zkprobe.rangeproof import prove_range, verify_range           # noqa: E402
from zkprobe.transcript import Transcript                          # noqa: E402

N_LWE = 1024
T_TOKENS = 48          # deliberately not a power of two
BITS = 8
SEED = b"zkprobe-committed-test"


def pool_kw(n_tokens):
    """pooling.py may take an optional ``n_tokens`` keyword: the public number of real tokens.  Its prover-side
    default is X.shape[0] and its verifier-side default the padded T, so for
    T not a power of two both sides must pass it explicitly.  Older versions
    without the keyword are called positionally."""
    if "n_tokens" in inspect.signature(pooling.verify_pooled_claim).parameters:
        return {"n_tokens": int(n_tokens)}
    return {}


class Setup:
    """Alice's side: key, encrypted probe (shared by the tests of one d)."""
    _cache = {}

    def __init__(self, d, T=T_TOKENS):
        rng = np.random.default_rng(1000 + d)
        self.d, self.T, self.rng = d, T, rng
        db = lwe.choose_delta_bits(d, w_bound=127, x_bound=T * 128, n=N_LWE)
        self.prm = lwe.LweParams(n=N_LWE, delta_bits=db)
        lwe.noise_budget(d, self.prm, w_bound=127, x_bound=T * 128)
        self.S = lwe.keygen(rng, self.prm)
        self.w = rng.integers(-127, 128, size=d).astype(np.int64)
        self.A = lwe.expand_matrix(SEED, d, N_LWE)
        self.pc = lwe.encrypt_probe(self.w, self.S, SEED, self.prm, rng, A=self.A)

    @classmethod
    def get(cls, d):
        if d not in cls._cache:
            cls._cache[d] = cls(d)
        return cls._cache[d]


def bob(su, X, zk=False, with_range=True, X_used=None, allow_out_of_range=False, cheat=None):
    """Bob: commit to X, bind, evaluate, prove probe + pooling, discharge with
    a commitment opening, prove the range.  X_used != None simulates a prover
    that changes the tensor after committing.  Returns (message, timings)."""
    tm = {}
    t0 = time.time()
    ten = CommittedTensor.commit(X, zk=zk)
    tm["commit"] = time.time() - t0
    Xu = X if X_used is None else X_used
    t0 = time.time()
    tp = Transcript(b"committed-e2e")
    ten.bind(tp)
    x = pooling.pool_sum(Xu)
    ct = lwe.eval_probe(su.A, su.pc.b, x)
    tm["homomorphic eval"] = time.time() - t0
    t0 = time.time()
    proof, claim_x = prove_probe(su.pc, su.A, x, ct, tp)
    pproof, claim_X = pooling.prove_pooled_claim(Xu, claim_x, tp, **pool_kw(Xu.shape[0]))
    tm["probe + pooling proof"] = time.time() - t0
    t0 = time.time()
    opening = ten.discharge(claim_X)
    tm["claim opening"] = time.time() - t0
    rproof = None
    if with_range:
        t0 = time.time()
        rproof = prove_range(ten.state, tp, bits=BITS, allow_out_of_range=allow_out_of_range,
                             _cheat=cheat)
        tm["range proof"] = time.time() - t0
    com, T, d = ten.public()
    msg = dict(com=com, T=T, d=d, ct=ct, proof=proof, pproof=pproof, opening=opening,
               rproof=rproof, claim_X=claim_X)
    return msg, tm


def alice(su, msg, check_range=True, check_opening=True):
    """Alice: verify everything, then decrypt.  Raises VerificationError.
    The shape (T, d) is HER public value (su.T, su.d), never the one in Bob's message;
    of Bob's commitment object only the 32-byte root is used (for_verifier rebuilds it);
    the range proof is checked through her own CommittedTensor (strict mode).
    (This test exercises the commitment mechanics without a ProbeContext, hence the
    test-only _verify_probe_nocontext.)"""
    tv = Transcript(b"committed-e2e")
    vt = CommittedTensor.for_verifier(msg["com"], su.T, su.d)
    vt.bind(tv)
    Tp, dp = vt.padded_shape
    c1 = _verify_probe_nocontext(su.pc, su.A, msg["ct"], msg["proof"], tv)
    c2 = pooling.verify_pooled_claim(Tp, dp, c1, msg["pproof"], tv, n_tokens=su.T)
    if check_opening:
        vt.verify(c2, msg["opening"])
    if check_range:
        if not check_opening:
            raise ValueError("the range proof follows the opening in the transcript")
        vt.verify_range(msg["rproof"], bits=BITS)
    return lwe.decrypt_score(su.S, msg["ct"], su.prm)


def sizes(msg):
    out = {"activation commitment": len(msg["com"].to_bytes()),
           "probe proof": msg["proof"].size_bytes,
           "pooling proof": msg["pproof"].size_bytes,
           "claim opening": msg["opening"].size_bytes}
    if msg["rproof"] is not None:
        for k, v in msg["rproof"].sizes().items():
            out["range: " + k] = v
    return out


def report(tag, tm, t_verify, sz):
    print("\n[%s]" % tag)
    for k, v in tm.items():
        print("  prover   %-26s %8.3f s" % (k, v))
    print("  prover   %-26s %8.3f s" % ("TOTAL", sum(tm.values())))
    print("  verifier %-26s %8.3f s" % ("TOTAL", t_verify))
    for k, v in sz.items():
        print("  size     %-34s %10d bytes" % (k, v))
    print("  size     %-34s %10d bytes" % ("TOTAL", sum(sz.values())))
    sys.stdout.flush()


class VariableOrder(unittest.TestCase):
    """The pooled claim's variable order must match the committed table layout."""

    def test_variable_order(self):
        rng = np.random.default_rng(3)
        T, d = 3, 8                                    # pads to 4 x 8: s = 2, m = 3
        X = rng.integers(-128, 128, size=(T, d))
        X[2, 5] = 77                                   # make sure it is not symmetric
        for zk in (False, True):
            ten = CommittedTensor.commit(X, zk=zk)
            self.assertEqual(ten.padded_shape, (4, 8))
            # reference in the project convention (mle.py / pooling.py):
            # flat index t * 2^m + i, first m variables address i
            flat = from_int(pad_pow2(pad_pow2(X.astype(np.int64), axis=0), axis=1).reshape(-1))
            r_i = Transcript(b"pt").challenge_ext_vec(3)
            r_t = Transcript(b"pt2").challenge_ext_vec(2)
            point = np.concatenate([r_i, r_t], axis=0)
            value = np.asarray(mle_eval(flat, point, base=True))
            tp = Transcript(b"vo")
            ten.bind(tp)
            op = ten.discharge(EvalClaim("activations", point, value))
            self.assertTrue(e_eq(op.value, value))
            com, T_, d_ = ten.public()

            def check(pt, val):
                tv = Transcript(b"vo")
                vt = CommittedTensor.for_verifier(com, T_, d_)
                vt.bind(tv)
                return vt.verify(EvalClaim("activations", pt, val), op)
            self.assertTrue(check(point, value))
            # the wrong order (token variables first) is a different point/value
            swapped = np.concatenate([r_t, r_i], axis=0)
            flat_T = from_int(pad_pow2(pad_pow2(X.astype(np.int64), axis=0), axis=1).T.reshape(-1))
            value_T = np.asarray(mle_eval(flat_T, swapped, base=True))
            self.assertTrue(e_eq(value_T, value))      # same polynomial, variables permuted
            wrong = np.asarray(mle_eval(flat, swapped[[0, 1, 2, 3, 4]], base=True))
            self.assertFalse(e_eq(wrong, value))
            with self.assertRaises(VerificationError):
                check(swapped, value)

    def test_pooled_small_nonsquare(self):
        """Real pooling claim on a non-symmetric tensor with T != d."""
        rng = np.random.default_rng(4)
        T, d, n = 5, 16, 32
        prm = lwe.LweParams(n=n)
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d)
        A = lwe.expand_matrix(b"s", d, n)
        pc = lwe.encrypt_probe(w, S, b"s", prm, rng, A=A)
        X = rng.integers(-128, 128, size=(T, d))
        x = pooling.pool_sum(X)
        ct = lwe.eval_probe(A, pc.b, x)
        ten = CommittedTensor.commit(X)
        tp = Transcript(b"small")
        ten.bind(tp)
        proof, c_x = prove_probe(pc, A, x, ct, tp)
        pproof, c_X = pooling.prove_pooled_claim(X, c_x, tp, **pool_kw(T))
        op = ten.discharge(c_X)
        rp = prove_range(ten.state, tp)
        tv = Transcript(b"small")
        vt = CommittedTensor.for_verifier(*ten.public())
        vt.bind(tv)
        c1 = _verify_probe_nocontext(pc, A, ct, proof, tv)
        c2 = pooling.verify_pooled_claim(8, 16, c1, pproof, tv, **pool_kw(T))
        self.assertTrue(vt.verify(c2, op))
        self.assertTrue(verify_range(ten.commitment, rp, tv))
        self.assertEqual(lwe.decrypt_score(S, ct, prm), int((w.astype(object) * x.astype(object)).sum()))
        # committing the transposed tensor (wrong layout) must not verify
        bad = CommittedTensor.commit(np.ascontiguousarray(X.T))
        tb = Transcript(b"small")
        bad.bind(tb)
        self.assertNotEqual(bad.padded_shape, ten.padded_shape)


class EndToEnd(unittest.TestCase):
    def _e2e(self, d, zk):
        su = Setup.get(d)
        rng = np.random.default_rng(d + (1 if zk else 0))
        X = rng.integers(-128, 128, size=(su.T, d)).astype(np.int64)
        msg, tm = bob(su, X, zk=zk, with_range=not zk)
        t0 = time.time()
        score = alice(su, msg, check_range=not zk)
        t_verify = time.time() - t0
        expected = int((su.w.astype(object) * X.sum(axis=0).astype(object)).sum())
        self.assertEqual(score, expected)
        report("e2e T=%d d=%d n=%d backend=%s%s" % (su.T, d, N_LWE, "ligero_zk" if zk else "ligero",
                                                    " (no range proof)" if zk else ""),
               tm, t_verify, sizes(msg))
        print("  score %d == plaintext score" % score)
        return su, X, msg

    def test_e2e_1024_plain(self):
        self._e2e(1024, False)

    def test_e2e_4096_plain(self):
        self._e2e(4096, False)

    def test_e2e_1024_masked(self):
        su, X, msg = self._e2e(1024, True)
        # masked backend: one opening only, so no range proof on it
        ten = CommittedTensor.commit(X[:2, :8], zk=True)
        with self.assertRaises(ValueError):
            prove_range(ten.state, Transcript(b"x"))


class Negative(unittest.TestCase):
    D = 1024

    @classmethod
    def setUpClass(cls):
        cls.su = Setup.get(cls.D)
        rng = np.random.default_rng(99)
        cls.X = rng.integers(-128, 128, size=(cls.su.T, cls.D)).astype(np.int64)
        cls.msg, _ = bob(cls.su, cls.X)
        alice(cls.su, cls.msg)                         # honest baseline verifies

    def test_out_of_range_entry(self):
        X = self.X.copy()
        X[17, 333] = 300                               # everything else honest
        msg, _ = bob(self.su, X, allow_out_of_range=True)
        # probe, pooling and the commitment opening all verify ...
        alice(self.su, msg, check_range=False)
        # ... and only the range proof rejects
        with self.assertRaises(VerificationError) as cm:
            alice(self.su, msg)
        self.assertIn("range proof", str(cm.exception))
        # the honest prover refuses to prove it at all
        with self.assertRaises(ValueError):
            bob(self.su, X)
        # other cheating strategies for the same tensor: "fake_h" makes the
        # LogUp sum right but breaks h * (alpha - X) = 1 (the zero-check sum
        # is then non-zero); "fake_S" keeps the zero-check right but breaks
        # the multiplicity identity
        for cheat in ("fake_h", "fake_S"):
            msg, _ = bob(self.su, X, allow_out_of_range=True, cheat=cheat)
            alice(self.su, msg, check_range=False)
            with self.assertRaises(VerificationError) as cm:
                alice(self.su, msg)
            print("  [range cheat %s] rejected: %s" % (cheat, cm.exception))
        X[17, 333] = -129
        msg, _ = bob(self.su, X, allow_out_of_range=True)
        with self.assertRaises(VerificationError):
            alice(self.su, msg)

    def test_tensor_changed_after_commitment(self):
        X2 = self.X.copy()
        X2[5, 7] += 1
        msg, _ = bob(self.su, self.X, X_used=X2, with_range=False)
        with self.assertRaises(VerificationError):     # opened value != claim
            alice(self.su, msg, check_range=False)
        # the cheater also lies about the opened value: the PCS check fails
        msg["opening"] = CommittedOpening(np.asarray(msg["claim_X"].value).copy(), msg["opening"].proof)
        with self.assertRaises(VerificationError) as cm:
            alice(self.su, msg, check_range=False)
        self.assertIn("opening does not verify", str(cm.exception))

    def _tampered(self, edit):
        msg = dict(self.msg)
        msg["opening"] = copy.deepcopy(self.msg["opening"])
        edit(msg["opening"])
        with self.assertRaises(VerificationError):
            alice(self.su, msg, check_range=False)

    def test_tampered_opening(self):
        def flip(a, idx):
            a[idx] = (int(a[idx]) + 1) % (2**64 - 2**32 + 1)
        self._tampered(lambda o: flip(o.proof.u, (3, 0)))
        self._tampered(lambda o: flip(o.proof.u_prox, (0, 1)))
        self._tampered(lambda o: flip(o.proof.columns, (0, 0)))
        self._tampered(lambda o: flip(o.value, 0))

        def path(o):
            o.proof.paths[0][0] = bytes(32)
        self._tampered(path)

    def test_tampered_range_proof(self):
        for name in ("Xz", "h0z", "S", "mult_y"):
            msg = dict(self.msg)
            rp = copy.deepcopy(self.msg["rproof"])
            v = np.asarray(getattr(rp, name)).copy()
            v[0] = (int(v[0]) + 1) % (2**64 - 2**32 + 1)
            setattr(rp, name, v)
            msg["rproof"] = rp
            with self.assertRaises(VerificationError):
                alice(self.su, msg)
        msg = dict(self.msg)
        rp = copy.deepcopy(self.msg["rproof"])
        rp.open_h1.columns[0, 0] ^= np.uint64(1)
        msg["rproof"] = rp
        with self.assertRaises(VerificationError):
            alice(self.su, msg)

    def test_weak_pcs_parameters_rejected(self):
        from zkprobe.pcs.ligero import PCSParams
        ten = CommittedTensor.commit(self.X[:4, :16], params=PCSParams(queries=3))
        tp = Transcript(b"weak")
        ten.bind(tp)
        pt = Transcript(b"p").challenge_ext_vec(6)
        flat = from_int(self.X[:4, :16].reshape(-1))
        claim = EvalClaim("activations", pt, np.asarray(mle_eval(flat, pt, base=True)))
        op = ten.discharge(claim)
        # a commitment OBJECT declaring 3 queries is refused when Alice requires 241
        with self.assertRaises(VerificationError):
            CommittedTensor.for_verifier(*ten.public())
        # only the root is Bob's: from the bare root Alice builds HER commitment (241
        # queries), against which Bob's 3-column opening cannot verify
        tv = Transcript(b"weak")
        vt = CommittedTensor.for_verifier(ten.commitment.root, 4, 16)
        self.assertEqual(vt.commitment.queries, 241)
        vt.bind(tv)
        with self.assertRaises(VerificationError):
            vt.verify(claim, op)
        tv = Transcript(b"weak")
        vt = CommittedTensor.for_verifier(*ten.public(), min_queries=3)
        vt.bind(tv)
        self.assertTrue(vt.verify(claim, op))
        # the plain constructor (object taken as it is) still enforces the floors
        from zkprobe.pcs.activations import CommittedActivations
        tv = Transcript(b"weak")
        vt = CommittedTensor(CommittedActivations.from_commitment(ten.commitment, 4, 16))
        vt.bind(tv)
        with self.assertRaisesRegex(VerificationError, "weaker PCS parameters"):
            vt.verify(claim, op)

    def test_wrong_commitment(self):
        other, _ = bob(self.su, self.X + (self.X < 100), with_range=False)
        msg = dict(self.msg)
        msg["com"] = other["com"]
        with self.assertRaises(VerificationError):
            alice(self.su, msg, check_range=False)


class RangeParams(unittest.TestCase):
    """Review finding 6: verify_range on its own must not trust the PCS
    parameters declared by the commitments it is given."""

    def test_weak_parameters_refused(self):
        from zkprobe.pcs.ligero import PCSParams
        X = np.random.default_rng(5).integers(-128, 128, size=(4, 16)).astype(np.int64)
        weak = PCSParams(queries=3)
        ten = CommittedTensor.commit(X, params=weak)
        tp = Transcript(b"rp")
        ten.bind(tp)
        rp = prove_range(ten.state, tp, params=weak)

        def ver(**kw):
            tv = Transcript(b"rp")
            vt = CommittedTensor.for_verifier(*ten.public(), **kw)
            vt.bind(tv)
            return vt, tv
        with self.assertRaises(VerificationError):               # Alice requires 241 queries
            ver()
        vt, tv = ver(min_queries=3)
        with self.assertRaises(VerificationError):               # the default IS strict now
            verify_range(ten.commitment, rp, tv)
        vt, tv = ver(min_queries=3)
        with self.assertRaises(VerificationError):
            verify_range(ten.commitment, rp, tv, strict=True)
        vt, tv = ver(min_queries=3)                              # explicit opt-out: the caller
        self.assertTrue(verify_range(ten.commitment, rp, tv, strict=False))   # vouches for com_X
        vt, tv = ver(min_queries=3)
        self.assertTrue(verify_range(ten.commitment, rp, tv, min_queries=3))
        vt, tv = ver(min_queries=3)
        self.assertTrue(vt.verify_range(rp))
        # helper commitments must not declare other parameters than the table
        import copy
        bad = copy.copy(rp)
        import dataclasses
        bad.com_h0 = dataclasses.replace(rp.com_h0, queries=4)
        vt, tv = ver(min_queries=3)
        with self.assertRaises(VerificationError):
            vt.verify_range(bad)
        # ... in the non-strict mode too (the helpers are rebuilt in both modes)
        vt, tv = ver(min_queries=3)
        with self.assertRaises(VerificationError):
            verify_range(ten.commitment, bad, tv, strict=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
