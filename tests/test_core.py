"""Core tests.  Run from the repository root:  PYTHONPATH=. python3 tests/test_core.py"""
import copy
import random
import time
import unittest

import numpy as np

from zkprobe import field as F
from zkprobe.field import P
from zkprobe.errors import VerificationError
from zkprobe.transcript import Transcript
from zkprobe.mle import eq_table, mle_eval, pad_pow2
from zkprobe.sumcheck import prove_product_sumcheck, verify_product_sumcheck
from zkprobe import lwe
from zkprobe.claims import EvalClaim
from zkprobe.probe import prove_probe, verify_probe, _verify_probe_nocontext
from zkprobe.inference_stub import TransparentActivations
from zkprobe import pooling

EDGE = [0, 1, 2, P - 1, P - 2, 2**32, 2**32 - 1, 2**32 + 1, 2**63, 2**63 - 1,
        P - 2**32, P - 2**32 + 1, 2**64 - 2**33, (P - 1) // 2, (P + 1) // 2]


def u64(vals):
    return np.array([v % P for v in vals], dtype=np.uint64)


def emul_int(a, b):
    return ((a[0] * b[0] + 7 * a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)


class FieldTests(unittest.TestCase):
    def setUp(self):
        rnd = random.Random(1)
        vals = EDGE + [rnd.randrange(P) for _ in range(300)]
        self.a = [x for x in vals for _ in vals][:20000]
        self.b = [y for _ in vals for y in vals][:20000]
        self.A, self.B = u64(self.a), u64(self.b)

    def test_add_sub_mul_neg(self):
        self.assertEqual(F.add(self.A, self.B).tolist(), [(x + y) % P for x, y in zip(self.a, self.b)])
        self.assertEqual(F.sub(self.A, self.B).tolist(), [(x - y) % P for x, y in zip(self.a, self.b)])
        self.assertEqual(F.mul(self.A, self.B).tolist(), [(x * y) % P for x, y in zip(self.a, self.b)])
        self.assertEqual(F.neg(self.A).tolist(), [(-x) % P for x in self.a])
        self.assertEqual(F.sqr(self.A).tolist(), [(x * x) % P for x in self.a])

    def test_edge_pairs(self):
        a = [x for x in EDGE for _ in EDGE]
        b = [y for _ in EDGE for y in EDGE]
        self.assertEqual(F.mul(u64(a), u64(b)).tolist(), [(x * y) % P for x, y in zip(a, b)])
        self.assertEqual(F.add(u64(a), u64(b)).tolist(), [(x + y) % P for x, y in zip(a, b)])
        self.assertEqual(F.sub(u64(a), u64(b)).tolist(), [(x - y) % P for x, y in zip(a, b)])

    def test_pow_inv(self):
        a = self.a[:400]
        A = u64(a)
        self.assertEqual(F.pow_scalar(A, 12345678901234567).tolist(), [pow(x, 12345678901234567, P) for x in a])
        self.assertEqual(F.inv(A).tolist(), [pow(x, P - 2, P) for x in a])
        self.assertEqual(F.pow_scalar(A, 0).tolist(), [1] * len(a))

    def test_fsum_dot(self):
        M = self.A[:19200].reshape(64, 300)
        m = [self.a[i * 300:(i + 1) * 300] for i in range(64)]
        self.assertEqual(F.fsum(M, axis=1).tolist(), [sum(r) % P for r in m])
        self.assertEqual(F.fsum(M, axis=0).tolist(), [sum(m[i][j] for i in range(64)) % P for j in range(300)])
        big = np.full(100000, P - 1, dtype=np.uint64)
        self.assertEqual(int(F.fsum(big)), (100000 * (P - 1)) % P)
        self.assertEqual(int(F.dot(self.A, self.B)), sum(x * y for x, y in zip(self.a, self.b)) % P)

    def test_from_int_centered(self):
        vals = [0, 1, -1, 127, -128, 2**62, -2**62, -2**63, 2**63 - 1]
        arr = np.array(vals, dtype=np.int64)
        self.assertEqual(F.from_int(arr).tolist(), [v % P for v in vals])
        self.assertEqual(F.from_int(np.array([-128, 127, -1], dtype=np.int8)).tolist(), [P - 128, 127, P - 1])
        self.assertEqual(int(F.from_int(-5)), P - 5)
        self.assertEqual(F.from_int([P + 3, -1]).tolist(), [3, P - 1])
        self.assertEqual(F.to_centered(F.from_int(arr[:7])).tolist(), vals[:7])
        self.assertEqual(int(F.to_centered(u64([(P - 1) // 2]))[0]), (P - 1) // 2)
        self.assertEqual(int(F.to_centered(u64([(P + 1) // 2]))[0]), (P + 1) // 2 - P)

    def test_extension(self):
        rnd = random.Random(2)
        ea = [(rnd.choice(EDGE + [rnd.randrange(P)]), rnd.randrange(P)) for _ in range(500)]
        eb = [(rnd.randrange(P), rnd.choice(EDGE + [rnd.randrange(P)])) for _ in range(500)]
        EA = np.array(ea, dtype=np.uint64)
        EB = np.array(eb, dtype=np.uint64)
        self.assertEqual([tuple(v) for v in F.e_mul(EA, EB).tolist()], [emul_int(x, y) for x, y in zip(ea, eb)])
        self.assertEqual([tuple(v) for v in F.e_add(EA, EB).tolist()],
                         [((x[0] + y[0]) % P, (x[1] + y[1]) % P) for x, y in zip(ea, eb)])
        prod = F.e_mul(EA, F.e_inv(EA))
        self.assertTrue((prod[:, 0] == 1).all() and (prod[:, 1] == 0).all())
        # e_pow against repeated multiplication
        x = EA[3]
        acc = (1, 0)
        for _ in range(37):
            acc = emul_int(acc, ea[3])
        self.assertEqual(F.e_to_ints(F.e_pow(x, 37)), acc)
        pw = F.e_powers(x, 38)
        self.assertEqual(F.e_to_ints(pw[37]), acc)
        self.assertEqual(F.e_to_ints(pw[0]), (1, 0))
        self.assertEqual(F.e_to_ints(F.e_sum(EA, 0)), (sum(v[0] for v in ea) % P, sum(v[1] for v in ea) % P))
        bs = u64([rnd.randrange(P) for _ in range(500)])
        self.assertEqual(F.e_mul_base(EA, bs).tolist(), F.e_mul(EA, F.e_from_base(bs)).tolist())
        self.assertEqual(F.e_to_ints(F.e_from_ints(-1, P + 2)), (P - 1, 2))


class TranscriptTests(unittest.TestCase):
    def test_determinism_and_sensitivity(self):
        def run(data, label="x"):
            t = Transcript(b"t")
            t.absorb(label, data)
            return t.challenge_ext().tolist(), t.challenge_ext_vec(3).tolist()
        a = np.arange(10, dtype=np.uint64)
        self.assertEqual(run(a), run(a.copy()))
        b = a.copy(); b[4] += 1
        self.assertNotEqual(run(a), run(b))
        self.assertNotEqual(run(a), run(a, "y"))
        self.assertEqual(run(b"abc"), run(b"abc"))
        c1, cv = run(a)
        self.assertNotEqual(c1, cv[0])
        for v in [c1] + cv:
            self.assertTrue(all(0 <= z < P for z in v))


def rand_ext(rnd, shape):
    return rnd.integers(0, P, size=tuple(shape) + (2,), dtype=np.uint64)


class MleSumcheckTests(unittest.TestCase):
    def test_eq_and_eval(self):
        rng = np.random.default_rng(3)
        k = 5
        r = rand_ext(rng, (k,))
        eq = eq_table(r)
        # boolean point: eq table of bits of index 19 is the indicator of 19
        bits = F.e_from_base(np.array([(19 >> j) & 1 for j in range(k)], dtype=np.uint64))
        ind = eq_table(bits)
        self.assertEqual(ind[:, 0].tolist(), [1 if i == 19 else 0 for i in range(32)])
        v = rng.integers(0, P, size=32, dtype=np.uint64)
        direct = F.e_sum(F.e_mul_base(eq, v), 0)
        self.assertEqual(mle_eval(v, r).tolist(), direct.tolist())
        self.assertEqual(mle_eval(v, bits).tolist(), [int(v[19]), 0])  # variable 0 = LSB
        ve = rand_ext(rng, (32,))
        self.assertEqual(mle_eval(ve, r).tolist(), F.e_sum(F.e_mul(eq, ve), 0).tolist())
        self.assertEqual(pad_pow2(np.ones(5, dtype=np.uint64)).tolist(), [1] * 5 + [0] * 3)

    def _run(self, f, g, tamper=None):
        claim = F.e_sum(F.e_mul_base(g, f) if f.ndim == 1 else F.e_mul(g, f), 0)
        tp = Transcript(b"sc")
        msgs, r, fr, gr = prove_product_sumcheck(f, g, claim, tp)
        if tamper:
            msgs = msgs.copy(); tamper(msgs)
        tv = Transcript(b"sc")
        k = f.shape[0].bit_length() - 1
        r2, final = verify_product_sumcheck(msgs, claim, k, tv)
        self.assertEqual(fr.tolist(), mle_eval(f, r).tolist())
        self.assertEqual(gr.tolist(), mle_eval(g, r, base=False).tolist())
        if not tamper:
            self.assertEqual(r.tolist(), r2.tolist())
        # the caller's final check, at the verifier's own point r2
        return final.tolist() == F.e_mul(mle_eval(f, r2), mle_eval(g, r2, base=False)).tolist()

    def test_sumcheck(self):
        rng = np.random.default_rng(4)
        for k in (1, 2, 6):
            g = rand_ext(rng, (1 << k,))
            fb = rng.integers(0, P, size=1 << k, dtype=np.uint64)
            fe = rand_ext(rng, (1 << k,))
            self.assertTrue(self._run(fb, g))
            self.assertTrue(self._run(fe, g))

    def test_sumcheck_tamper(self):
        rng = np.random.default_rng(5)
        g = rand_ext(rng, (64,))
        f = rng.integers(0, P, size=64, dtype=np.uint64)

        def t_last(m):
            m[5, 2, 0] ^= np.uint64(1)
        self.assertFalse(self._run(f, g, t_last))   # last round h(2): caught by the final check

        def t_mid(m):
            m[2, 0, 1] ^= np.uint64(1)
        with self.assertRaises(VerificationError):
            self._run(f, g, t_mid)


class LweTests(unittest.TestCase):
    def test_roundtrip_small(self):
        rng = np.random.default_rng(6)
        prm = lwe.LweParams(n=64)
        d = 100
        lwe.noise_budget(d, prm)
        S = lwe.keygen(rng, prm)
        w = rng.integers(-128, 128, size=d).astype(np.int8)
        x = rng.integers(-128, 128, size=d).astype(np.int8)
        pc = lwe.encrypt_probe(w, S, b"seed", prm, rng)
        A = lwe.expand_matrix(pc.seed, d, prm.n)
        self.assertTrue((A < np.uint64(P)).all())
        a_out, b_out = lwe.eval_probe(A, pc.b, x)
        # eval against python big ints
        xi = [int(v) for v in x]
        exp = [sum(xi[i] * int(A[i, k]) for i in range(d)) % P for k in range(prm.n)]
        self.assertEqual(a_out.tolist(), exp)
        self.assertEqual(int(b_out), sum(xi[i] * int(pc.b[i]) for i in range(d)) % P)
        self.assertEqual(lwe.decrypt_score(S, (a_out, b_out), prm), int(np.dot(w.astype(np.int64), x.astype(np.int64))))

    def test_budget(self):
        with self.assertRaises(ValueError):
            lwe.noise_budget(16384, lwe.LweParams(), w_bound=127, x_bound=32767)
        nb = lwe.noise_budget(16384, lwe.LweParams())
        self.assertTrue(nb["noise_ok"] and nb["range_ok"])
        db = lwe.choose_delta_bits(4096, w_bound=127, x_bound=64 * 128)
        lwe.noise_budget(4096, lwe.LweParams(delta_bits=db), w_bound=127, x_bound=64 * 128)


class EndToEnd(unittest.TestCase):
    D, N, T = 4096, 1024, 64

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.rng = rng
        cls.prm = lwe.LweParams(n=cls.N)
        lwe.noise_budget(cls.D, cls.prm)
        cls.S = lwe.keygen(rng, cls.prm)
        cls.w = rng.integers(-128, 128, size=cls.D).astype(np.int8)
        cls.x = rng.integers(-128, 128, size=cls.D).astype(np.int8)
        cls.A = lwe.expand_matrix(b"zkprobe-test-seed", cls.D, cls.N)
        cls.pc = lwe.encrypt_probe(cls.w, cls.S, b"zkprobe-test-seed", cls.prm, rng, A=cls.A)
        cls.ct = lwe.eval_probe(cls.A, cls.pc.b, cls.x)
        cls.stub = TransparentActivations(cls.x)
        t0 = time.time()
        tp = Transcript(b"e2e")
        cls.commitment = cls.stub.bind(tp)
        cls.proof, cls.claim = prove_probe(cls.pc, cls.A, cls.x, cls.ct, tp)
        cls.t_prove = time.time() - t0
        cls.opening = cls.stub.discharge(cls.claim)

    def _verify(self, ct=None, proof=None, opening=None, commitment=None):
        tv = Transcript(b"e2e")
        vstub = TransparentActivations._for_verifier_nocontext(commitment or self.commitment)
        vstub.bind(tv)
        claim = _verify_probe_nocontext(self.pc, self.A, ct or self.ct, proof or self.proof, tv)
        vstub.verify(claim, self.opening if opening is None else opening)
        return claim

    def test_honest(self):
        t0 = time.time()
        claim = self._verify()
        t_verify = time.time() - t0
        self.assertEqual(claim.to_bytes(), self.claim.to_bytes())
        score = lwe.decrypt_score(self.S, self.ct, self.prm)
        self.assertEqual(score, int(np.dot(self.w.astype(np.int64), self.x.astype(np.int64))))
        noise = lwe.decrypt_noise(self.S, self.ct, self.prm)
        self.assertLess(abs(noise), self.prm.delta // 2)
        print("\n[e2e d=%d n=%d] prover %.3fs  verifier(+stub) %.3fs  proof %d bytes  score %d  noise %d"
              % (self.D, self.N, self.t_prove, t_verify, self.proof.size_bytes, score, noise))

    def test_flip_a_out(self):
        a = self.ct[0].copy(); a[17] ^= np.uint64(1)
        with self.assertRaises(VerificationError):
            self._verify(ct=(a, self.ct[1]))

    def test_flip_b_out(self):
        b = F.add(self.ct[1], np.uint64(1))
        with self.assertRaises(VerificationError):
            self._verify(ct=(self.ct[0], b))

    def test_flip_round_message(self):
        for (j, e, c) in [(0, 0, 0), (3, 1, 1), (11, 2, 0)]:
            pr = copy.deepcopy(self.proof)
            pr.rounds[j, e, c] ^= np.uint64(1)
            with self.assertRaises(VerificationError):
                self._verify(proof=pr)

    def test_flip_y(self):
        pr = copy.deepcopy(self.proof)
        pr.y[0] ^= np.uint64(1)
        with self.assertRaises(VerificationError):
            self._verify(proof=pr)

    def test_malformed(self):
        pr = copy.deepcopy(self.proof)
        pr.rounds = pr.rounds[:-1]
        with self.assertRaises(VerificationError):
            self._verify(proof=pr)

    def test_change_x_after_binding(self):
        # Bob binds x, then evaluates and proves with x2 != x.
        x2 = self.x.copy(); x2[5] = np.int8(int(x2[5]) ^ 1)
        ct2 = lwe.eval_probe(self.A, self.pc.b, x2)
        tp = Transcript(b"e2e")
        self.stub.bind(tp)
        proof2, claim2 = prove_probe(self.pc, self.A, x2, ct2, tp)
        # the probe proof alone verifies (it is only sound with the discharge) ...
        tv = Transcript(b"e2e")
        vstub = TransparentActivations._for_verifier_nocontext(self.commitment)
        vstub.bind(tv)
        claim = _verify_probe_nocontext(self.pc, self.A, ct2, proof2, tv)
        # ... but neither the bound x nor the substituted x2 discharges the claim
        with self.assertRaises(VerificationError):
            vstub.verify(claim, self.x.astype(np.int64))
        with self.assertRaises(VerificationError):
            vstub.verify(claim, x2.astype(np.int64))

    def test_wrong_commitment(self):
        with self.assertRaises(VerificationError):
            self._verify(commitment=b"\x00" * 32)

    def test_pooled(self):
        rng = np.random.default_rng(8)
        T, D = self.T, self.D
        X = rng.integers(-128, 128, size=(T, D)).astype(np.int8)
        x = pooling.pool_sum(X)
        # T=64 int8 tokens at d=4096 sit at the edge of a single 64-bit modulus:
        # the worst-case budget only closes with |w| <= 127 (not 128).
        w = np.clip(self.w, -127, 127)
        db = lwe.choose_delta_bits(D, w_bound=127, x_bound=T * 128, n=self.N)
        prm = lwe.LweParams(n=self.N, delta_bits=db)
        lwe.noise_budget(D, prm, w_bound=127, x_bound=T * 128)
        pc = lwe.encrypt_probe(w, self.S, b"zkprobe-test-seed", prm, rng, A=self.A)
        ct = lwe.eval_probe(self.A, pc.b, x)
        stub = TransparentActivations(X)
        t0 = time.time()
        tp = Transcript(b"pooled")
        com = stub.bind(tp)
        proof, claim_x = prove_probe(pc, self.A, x, ct, tp, poly_id="pooled")
        pproof, claim_X = pooling.prove_pooled_claim(X, claim_x, tp)
        t_prove = time.time() - t0
        opening = stub.discharge(claim_X)

        def verify(proof=proof, pproof=pproof, opening=opening, ct=ct):
            tv = Transcript(b"pooled")
            vs = TransparentActivations._for_verifier_nocontext(com)
            vs.bind(tv)
            c1 = _verify_probe_nocontext(pc, self.A, ct, proof, tv, poly_id="pooled")
            c2 = pooling.verify_pooled_claim(T, D, c1, pproof, tv, n_tokens=T)
            vs.verify(c2, opening)
            return c2
        t0 = time.time()
        c2 = verify()
        t_verify = time.time() - t0
        self.assertEqual(c2.point.shape, (12 + 6, 2))
        score = lwe.decrypt_score(self.S, ct, prm)
        self.assertEqual(score, int(np.dot(w.astype(np.int64), x)))
        print("\n[pooled T=%d d=%d delta_bits=%d] prover %.3fs  verifier(+stub) %.3fs  proof %d bytes  score %d"
              % (T, D, db, t_prove, t_verify, proof.size_bytes + pproof.size_bytes, score))
        bad = copy.deepcopy(pproof); bad.rounds[2, 1, 0] ^= np.uint64(1)
        with self.assertRaises(VerificationError):
            verify(pproof=bad)
        bad = copy.deepcopy(pproof); bad.y[1] ^= np.uint64(1)
        with self.assertRaises(VerificationError):
            verify(pproof=bad)
        X2 = X.astype(np.int64).copy(); X2[3, 9] += 1
        with self.assertRaises(VerificationError):
            verify(opening=X2)
        # ciphertext computed from a different pooled vector
        x_bad = x.copy(); x_bad[0] += 1
        with self.assertRaises(VerificationError):
            verify(ct=lwe.eval_probe(self.A, pc.b, x_bad))


class NonPow2AndLarge(unittest.TestCase):
    def _roundtrip(self, d, n, x_bits=8):
        rng = np.random.default_rng(d)
        prm = lwe.LweParams(n=n)
        lwe.noise_budget(d, prm)
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d).astype(np.int8)
        x = rng.integers(-127, 128, size=d).astype(np.int16)
        A = lwe.expand_matrix(b"s2", d, n)
        pc = lwe.encrypt_probe(w, S, b"s2", prm, rng, A=A)
        ct = lwe.eval_probe(A, pc.b, x)
        stub = TransparentActivations(x)
        tp = Transcript(b"np2")
        com = stub.bind(tp)
        t0 = time.time()
        proof, claim = prove_probe(pc, A, x, ct, tp)
        tprove = time.time() - t0
        tv = Transcript(b"np2")
        vs = TransparentActivations._for_verifier_nocontext(com)
        vs.bind(tv)
        t0 = time.time()
        c = _verify_probe_nocontext(pc, A, ct, proof, tv)
        tver = time.time() - t0
        vs.verify(c, stub.discharge(c))
        self.assertEqual(lwe.decrypt_score(S, ct, prm), int(np.dot(w.astype(np.int64), x.astype(np.int64))))
        bad = (ct[0].copy(), ct[1]); bad[0][n - 1] = F.add(bad[0][n - 1], np.uint64(5))
        tv = Transcript(b"np2")
        vs.bind(tv)
        with self.assertRaises(VerificationError):
            _verify_probe_nocontext(pc, A, bad, proof, tv)
        return tprove, tver, proof.size_bytes

    def test_non_power_of_two_d(self):
        self._roundtrip(3000, 128)

    def test_d16384(self):
        tp, tv, size = self._roundtrip(16384, 1024)
        print("\n[e2e d=16384 n=1024] prover %.3fs  verifier %.3fs  proof %d bytes" % (tp, tv, size))


# ---------------------------------------------------------------------------
# Hardening tests (red-team findings 1-5)
# ---------------------------------------------------------------------------
from zkprobe.probe import ProbeContext, check_probe_bounds   # noqa: E402
from zkprobe import inference_stub as stub_mod               # noqa: E402

NONCE = bytes(range(32))


def _small_instance(d=200, n=64, seed=b"hard-seed", rs=11, w_hi=128):
    rng = np.random.default_rng(rs)
    prm = lwe.LweParams(n=n)
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, w_hi, size=d).astype(np.int8)
    A = lwe.expand_matrix(seed, d, n)
    pc = lwe.encrypt_probe(w, S, seed, prm, rng, A=A)
    return rng, prm, S, w, A, pc


class ContextBinding(unittest.TestCase):
    """Finding 1: statement binding and replay."""

    @classmethod
    def setUpClass(cls):
        cls.rng, cls.prm, cls.S, cls.w, cls.A, cls.pc = _small_instance()
        cls.x = cls.rng.integers(-128, 128, size=200).astype(np.int64)
        cls.ct = lwe.eval_probe(cls.A, cls.pc.b, cls.x)
        cls.kw = dict(model_id="sha256:model-weights-0", layer_id="blocks.12.hook_resid_post",
                      quant_bits=8, quant_clip=6.0, quant_scale=0.047, pooling="sum",
                      T=1, T_max=4, prover_id="bob", verifier_id="alice")
        cls.ctx = ProbeContext.build(cls.pc, cls.prm, NONCE, **cls.kw)
        cls.stub = TransparentActivations(cls.x, bits=8, shape=(200,))
        tp = Transcript(b"ctx")
        cls.ctx.absorb(tp)                       # very first absorb
        cls.com = cls.stub.bind(tp)
        cls.proof, cls.claim = prove_probe(cls.pc, cls.A, cls.x, cls.ct, tp, context=cls.ctx)

    def _verify(self, ctx, pc=None):
        tv = Transcript(b"ctx")
        ctx.absorb(tv)
        vs = TransparentActivations._for_verifier_nocontext(self.com, bits=8, shape=(200,))
        vs.bind(tv)
        c = verify_probe(pc or self.pc, self.A, self.ct, self.proof, tv, context=ctx)
        vs.verify(c, self.stub.discharge(c))
        return c

    def _ctx(self, nonce=NONCE, **over):
        kw = dict(self.kw); kw.update(over)
        return ProbeContext.build(self.pc, self.prm, nonce, **kw)

    def test_honest(self):
        c = self._verify(self._ctx())            # an equal, independently built context
        self.assertEqual(c.to_bytes(), self.claim.to_bytes())
        self.assertEqual(lwe.decrypt_score(self.S, self.ct, self.prm),
                         int(np.dot(self.w.astype(np.int64), self.x)))

    def test_other_context_rejected(self):
        others = {
            "nonce": self._ctx(nonce=bytes(range(1, 33))),
            "layer": self._ctx(layer_id="blocks.13.hook_resid_post"),
            "T": self._ctx(T=2),
            "model": self._ctx(model_id="sha256:model-weights-1"),
            "quant_scale": self._ctx(quant_scale=0.048),
            "quant_bits": self._ctx(quant_bits=7),
            "pooling": self._ctx(pooling="none", T=1, T_max=1),
            "verifier_id": self._ctx(verifier_id="carol"),
            "T_max": self._ctx(T_max=3),
        }
        for name, ctx in others.items():
            self.assertNotEqual(ctx.to_bytes(), self.ctx.to_bytes(), name)
            with self.assertRaises(VerificationError, msg=name):
                self._verify(ctx)

    def test_no_context_rejected(self):
        # a proof made WITH a context does not verify in legacy (context-free) mode
        tv = Transcript(b"ctx")
        TransparentActivations._for_verifier_nocontext(self.com).bind(tv)
        with self.assertRaises(VerificationError):
            _verify_probe_nocontext(self.pc, self.A, self.ct, self.proof, tv)

    def test_context_must_match_ciphertext(self):
        b2 = self.pc.b.copy(); b2[0] = F.add(b2[0], np.uint64(1))
        pc2 = lwe.ProbeCiphertext(self.pc.seed, b2, self.pc.d, self.pc.n, self.pc.delta_bits)
        with self.assertRaisesRegex(VerificationError, "does not match"):
            self._verify(self.ctx, pc=pc2)
        with self.assertRaisesRegex(VerificationError, "nonce"):
            self._verify(self._ctx(nonce=b"short"))

    def test_encoding_is_injective_on_strings(self):
        a = self._ctx(model_id="ab", layer_id="c")
        b = self._ctx(model_id="a", layer_id="bc")
        self.assertNotEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.to_bytes(), self._ctx(model_id="ab", layer_id="c").to_bytes())


class MaskedPooling(unittest.TestCase):
    """Finding 2: padding rows must not enter the score."""

    def test_prefix_mask_mle(self):
        rng = np.random.default_rng(21)
        for s in (0, 1, 3, 5):
            r = rand_ext(rng, (s,))
            for T in range(0, (1 << s) + 1):
                tab = np.zeros(1 << s, dtype=np.uint64); tab[:T] = 1
                self.assertEqual(pooling.prefix_mask_eval(T, r).tolist(),
                                 np.asarray(mle_eval(tab, r, base=True)).tolist(), (s, T))

    def test_padding_rows_are_masked(self):
        d, n, T, Tpad = 200, 64, 5, 8
        rng, prm, S, w, A, pc = _small_instance(d=d, n=n, rs=12)
        X = rng.integers(-128, 128, size=(Tpad, d)).astype(np.int8)   # rows 5..7: garbage padding
        self.assertTrue(bool(np.any(X[T:] != 0)))
        ctx = ProbeContext.build(pc, prm, NONCE, T=T, T_max=8, pooling="sum", layer_id="L")
        x = pooling.pool_sum(X, T)
        self.assertEqual(x.tolist(), X[:T].astype(np.int64).sum(axis=0).tolist())
        ct = lwe.eval_probe(A, pc.b, x)
        stub = TransparentActivations(X, bits=8, shape=(Tpad, d))
        com = stub.commitment

        def prove(x_used, ct_used, n_tokens):
            tp = Transcript(b"mask")
            ctx.absorb(tp); stub.bind(tp)
            pr, c1 = prove_probe(pc, A, x_used, ct_used, tp, poly_id="pooled", context=ctx)
            pp, c2 = pooling.prove_pooled_claim(X, c1, tp, n_tokens=n_tokens)
            return pr, pp

        def verify(ct_used, pr, pp):
            tv = Transcript(b"mask")
            ctx.absorb(tv)
            vs = TransparentActivations._for_verifier_nocontext(com, bits=8, shape=(Tpad, d))
            vs.bind(tv)
            c1 = verify_probe(pc, A, ct_used, pr, tv, poly_id="pooled", context=ctx)
            c2 = pooling.verify_pooled_claim(Tpad, 256, c1, pp, tv, n_tokens=ctx.T)
            vs.verify(c2, stub.discharge(c2))
            return c2

        pr, pp = prove(x, ct, T)
        verify(ct, pr, pp)
        score = lwe.decrypt_score(S, ct, prm)
        self.assertEqual(score, int(np.dot(w.astype(np.int64), X[:T].astype(np.int64).sum(axis=0))))
        self.assertNotEqual(score, int(np.dot(w.astype(np.int64), X.astype(np.int64).sum(axis=0))))

        # attack: Bob pools ALL rows (padding included)
        x_all = pooling.pool_sum(X)
        ct_all = lwe.eval_probe(A, pc.b, x_all)
        pr_a, pp_a = prove(x_all, ct_all, None)          # unmasked pooling proof
        with self.assertRaises(VerificationError):
            verify(ct_all, pr_a, pp_a)
        pr_b, pp_b = prove(x_all, ct_all, T)             # lies about the mask
        with self.assertRaises(VerificationError):
            verify(ct_all, pr_b, pp_b)
        # the honest proof does not verify for another public T
        tv = Transcript(b"mask")
        ctx.absorb(tv); TransparentActivations._for_verifier_nocontext(com).bind(tv)
        c1 = verify_probe(pc, A, ct, pr, tv, poly_id="pooled", context=ctx)
        with self.assertRaises(VerificationError):
            pooling.verify_pooled_claim(Tpad, 256, c1, pp, tv, n_tokens=6)


class ImplicitChecks(unittest.TestCase):
    """Finding 3."""

    def test_challenge_coordinates(self):
        t = Transcript(b"c"); t.absorb("x", b"1")
        cs = t.challenge_ext_vec(200)
        self.assertTrue(bool((cs < np.uint64(P)).all()))
        self.assertTrue(bool((cs[:, 0] != cs[:, 1]).all()))
        self.assertEqual(len({int(v) for v in cs.reshape(-1)}), 400)
        t2 = Transcript(b"c"); t2.absorb("x", b"2")
        self.assertNotEqual(t2.challenge_ext().tolist(), cs[0].tolist())

    def test_noncanonical_alias_rejected(self):
        # small values so that v + p still fits in 64 bits: same field element,
        # different encoding -> must be rejected, not silently reduced.
        f = np.array([1, 2], dtype=np.uint64)
        g = np.array([[3, 0], [4, 0]], dtype=np.uint64)
        claim = np.array([11, 0], dtype=np.uint64)
        msgs, r, fr, gr = prove_product_sumcheck(f, g, claim, Transcript(b"nc"))
        verify_product_sumcheck(msgs, claim, 1, Transcript(b"nc"))
        self.assertLess(int(msgs[0, 0, 0]), 2**32 - 1)
        alias = msgs.copy(); alias[0, 0, 0] += np.uint64(P)
        with self.assertRaisesRegex(VerificationError, "non-canonical"):
            verify_product_sumcheck(alias, claim, 1, Transcript(b"nc"))

    def test_noncanonical_y_and_b(self):
        rng, prm, S, w, A, pc = _small_instance(d=64, n=32, rs=13)
        x = rng.integers(-128, 128, size=64).astype(np.int64)
        ct = lwe.eval_probe(A, pc.b, x)
        proof, _ = prove_probe(pc, A, x, ct, Transcript(b"nc2"))
        _verify_probe_nocontext(pc, A, ct, proof, Transcript(b"nc2"))
        for val in (P, 2**64 - 1):
            bad = copy.deepcopy(proof); bad.y[1] = np.uint64(val)
            with self.assertRaisesRegex(VerificationError, "malformed y"):
                _verify_probe_nocontext(pc, A, ct, bad, Transcript(b"nc2"))
        b2 = pc.b.copy(); b2[3] = np.uint64(P)
        pc2 = lwe.ProbeCiphertext(pc.seed, b2, pc.d, pc.n, pc.delta_bits)
        with self.assertRaisesRegex(VerificationError, "non-canonical"):
            _verify_probe_nocontext(pc2, A, ct, proof, Transcript(b"nc2"))
        a2 = ct[0].copy(); a2[0] = np.uint64(P)
        with self.assertRaisesRegex(VerificationError, "non-canonical"):
            _verify_probe_nocontext(pc, A, (a2, ct[1]), proof, Transcript(b"nc2"))

    def test_y_is_absorbed(self):
        # the transcript state after the probe proof depends on y
        rng, prm, S, w, A, pc = _small_instance(d=64, n=32, rs=14)
        x = rng.integers(-128, 128, size=64).astype(np.int64)
        ct = lwe.eval_probe(A, pc.b, x)
        tp = Transcript(b"abs")
        proof, _ = prove_probe(pc, A, x, ct, tp)
        tv = Transcript(b"abs")
        _verify_probe_nocontext(pc, A, ct, proof, tv)
        self.assertEqual(tp.challenge_ext().tolist(), tv.challenge_ext().tolist())
        t3 = Transcript(b"abs")
        prove_probe(pc, A, x, ct, t3)
        t3.absorb("extra", b"")
        self.assertNotEqual(t3.challenge_ext().tolist(), Transcript(b"abs").challenge_ext().tolist())

    def test_stub_header_dtype_shape_range(self):
        X = np.arange(-8, 8, dtype=np.int64).reshape(2, 8)
        self.assertNotEqual(stub_mod._tensor_hash(X), stub_mod._tensor_hash(X.reshape(4, 4)))
        self.assertNotEqual(stub_mod._tensor_hash(X), stub_mod._tensor_hash(X.reshape(16)))
        self.assertEqual(stub_mod._tensor_hash(X), stub_mod._tensor_hash(X.astype(">i8")))
        st = TransparentActivations(X)
        point = rand_ext(np.random.default_rng(3), (4,))
        val = np.asarray(mle_eval(F.from_int(X.reshape(-1)), point, base=True))
        claim = EvalClaim("activations", point, val)
        TransparentActivations._for_verifier_nocontext(st.commitment, shape=(2, 8), bits=5).verify(claim, X)
        with self.assertRaisesRegex(VerificationError, "dtype"):
            TransparentActivations._for_verifier_nocontext(st.commitment, shape=(2, 8), bits=5).verify(claim, X.astype(np.int32))
        with self.assertRaisesRegex(VerificationError, "dtype"):
            TransparentActivations._for_verifier_nocontext(st.commitment).verify(claim, X.astype(np.float64))
        with self.assertRaisesRegex(VerificationError, "dtype"):
            TransparentActivations._for_verifier_nocontext(st.commitment).verify(claim, X.astype(np.uint64))
        with self.assertRaisesRegex(VerificationError, "shape"):
            TransparentActivations._for_verifier_nocontext(st.commitment, shape=(4, 4), bits=5).verify(claim, X)
        with self.assertRaisesRegex(VerificationError, "range"):
            TransparentActivations._for_verifier_nocontext(st.commitment, shape=(2, 8), bits=3).verify(claim, X)
        with self.assertRaises(ValueError):
            TransparentActivations(X, bits=3)


class IntegerBounds(unittest.TestCase):
    """Finding 4."""

    def test_bound_function(self):
        prm = lwe.preset("demo")
        nb = lwe.integer_bounds(4096, prm, act_bits=8, T=1, T_max=1, w_bound=127)
        self.assertTrue(nb["ok"])
        self.assertEqual(nb["score_max"], 4096 * 127 * 128)
        self.assertEqual(nb["noise_max"], 4096 * 128 * prm.error_bound)
        self.assertLess(nb["noise_max"], prm.delta // 2)
        self.assertLess(nb["score_max"] * prm.delta, P // 2)
        self.assertFalse(lwe.integer_bounds(4096, prm, act_bits=8, T=64, T_max=64)["ok"])
        self.assertFalse(lwe.integer_bounds(4096, prm, act_bits=16)["noise_ok"])
        self.assertFalse(lwe.integer_bounds(4096, lwe.LweParams(delta_bits=44), act_bits=8)["range_ok"])
        self.assertFalse(lwe.integer_bounds(4096, prm, act_bits=8, T=5, T_max=4)["tokens_ok"])
        with self.assertRaises(ValueError):
            lwe.integer_bounds(4096, prm, act_bits=16, check=True)

    def test_verifier_refuses_unsafe_parameters(self):
        rng, prm, S, w, A, pc = _small_instance(d=200, n=64, rs=15)
        x = rng.integers(-128, 128, size=200).astype(np.int64)
        ct = lwe.eval_probe(A, pc.b, x)
        good = ProbeContext.build(pc, prm, NONCE)
        self.assertEqual(check_probe_bounds(good, pc)["score_max"], 200 * 127 * 128)
        self.assertEqual(good.score_max, 200 * 127 * 128)
        unsafe = {
            "noise": ProbeContext.build(pc, prm, NONCE, quant_bits=8, T=1, T_max=1 << 20, pooling="sum"),
            "range": ProbeContext.build(pc, prm, NONCE, w_bound=1 << 40),
            "T>T_max": ProbeContext.build(pc, prm, NONCE, T=9, T_max=8, pooling="sum"),
            "T with no pooling": ProbeContext.build(pc, prm, NONCE, T=2, T_max=2, pooling="none"),
        }
        for name, ctx in unsafe.items():
            with self.assertRaisesRegex(VerificationError, "bounds", msg=name):
                check_probe_bounds(ctx, pc)
            # an otherwise valid proof made under that context is refused too
            tp = Transcript(b"ib")
            with self.assertRaisesRegex(VerificationError, "bounds", msg=name):
                prove_probe(pc, A, x, ct, tp, context=ctx)
            proof, _ = prove_probe(pc, A, x, ct, Transcript(b"ib"), context=good)
            with self.assertRaisesRegex(VerificationError, "bounds", msg=name):
                verify_probe(pc, A, ct, proof, Transcript(b"ib"), context=ctx)


class Presets(unittest.TestCase):
    """Finding 5."""

    def test_presets_and_budget_helper(self):
        import io
        self.assertEqual((lwe.preset("demo").n, lwe.preset("demo").delta_bits), (1024, 30))
        st = lwe.preset("standard")
        self.assertEqual((st.n, st.sigma, st.delta_bits), (2560, 3.2, 30))
        wn = lwe.preset("wide-noise")
        self.assertEqual((wn.n, wn.sigma, wn.delta_bits), (2048, 8192.0, 33))
        for name in ("demo", "standard", "wide-noise"):
            self.assertIn("secur", lwe.PRESETS[name].__doc__.lower())
        with self.assertRaises(ValueError):
            lwe.preset("nope")
        buf = io.StringIO()
        nb = lwe.describe_budget("standard", d=4096, act_bits=8, file=buf)
        self.assertTrue(nb["ok"])
        self.assertIn("worst-case |noise|", buf.getvalue())
        self.assertIn("worst-case |score|", buf.getvalue())
        print()
        for name in ("demo", "standard", "wide-noise"):
            lwe.describe_budget(name, d=4096, act_bits=8)
        # wide-noise: worst case does not close at d=4096 with 8-bit activations
        self.assertFalse(lwe.describe_budget("wide-noise", d=4096, act_bits=8, file=io.StringIO())["noise_ok"])
        self.assertTrue(lwe.describe_budget("wide-noise", d=4096, act_bits=4, file=io.StringIO())["ok"])

    def test_standard_preset_e2e_d4096(self):
        d = 4096
        rng = np.random.default_rng(31)
        prm = lwe.preset("standard")
        S = lwe.keygen(rng, prm)
        w = rng.integers(-127, 128, size=d).astype(np.int8)
        x = rng.integers(-128, 128, size=d).astype(np.int64)
        seed = b"standard-seed"
        A = lwe.expand_matrix(seed, d, prm.n)
        pc = lwe.encrypt_probe(w, S, seed, prm, rng, A=A)
        ctx = ProbeContext.build(pc, prm, NONCE, model_id="m", layer_id="l", quant_bits=8)
        ct = lwe.eval_probe(A, pc.b, x)
        stub = TransparentActivations(x, bits=8, shape=(d,))
        t0 = time.time()
        tp = Transcript(b"std")
        ctx.absorb(tp); com = stub.bind(tp)
        proof, claim = prove_probe(pc, A, x, ct, tp, context=ctx)
        t_prove = time.time() - t0
        t0 = time.time()
        tv = Transcript(b"std")
        ctx.absorb(tv)
        vs = TransparentActivations._for_verifier_nocontext(com, bits=8, shape=(d,))
        vs.bind(tv)
        c = verify_probe(pc, A, ct, proof, tv, context=ctx)
        vs.verify(c, stub.discharge(c))
        t_verify = time.time() - t0
        score = lwe.decrypt_score(S, ct, prm)
        self.assertEqual(score, int(np.dot(w.astype(np.int64), x)))
        self.assertLessEqual(abs(score), ctx.score_max)
        self.assertLess(abs(lwe.decrypt_noise(S, ct, prm)), ctx.bounds()["noise_max"] + 1)
        print("\n[standard preset d=%d n=%d] prover %.3fs  verifier(+stub) %.3fs  proof %d bytes  score %d"
              % (d, prm.n, t_prove, t_verify, proof.size_bytes, score))
        bad = (ct[0].copy(), ct[1]); bad[0][7] ^= np.uint64(1)
        tv = Transcript(b"std"); ctx.absorb(tv); vs.bind(tv)
        with self.assertRaises(VerificationError):
            verify_probe(pc, A, bad, proof, tv, context=ctx)


class FailOpenRegression(unittest.TestCase):
    """Adversarial-review findings: the unsafe defaults accepted these attacks;
    the context-bound path (verify_run / context=) must refuse them."""

    def _none_run(self, x, rs=41):
        rng, prm, S, w, A, pc = _small_instance(rs=rs)
        ctx = ProbeContext.build(pc, prm, NONCE, quant_bits=8, layer_id="L")
        ct = lwe.eval_probe(A, pc.b, x)
        return prm, S, w, A, pc, ctx, ct

    def test_activation_range_is_tied_to_context(self):          # finding 1
        import warnings
        from zkprobe.probe import prove_run, verify_run
        x = np.random.default_rng(1).integers(-128, 128, size=200).astype(np.int64)
        x[3] = 1 << 16                                           # not an 8-bit activation
        prm, S, w, A, pc, ctx, ct = self._none_run(x)
        stub = TransparentActivations(x)
        tp = Transcript(b"r1")
        proof, pool, opening, _ = prove_run(ctx, pc, x, ct, stub, tp, A=A)
        # there is no silent default any more: for_verifier REQUIRES the context ...
        with self.assertRaises(TypeError):
            TransparentActivations.for_verifier(stub.commitment)
        with self.assertRaises(VerificationError):
            TransparentActivations.for_verifier(stub.commitment, "not a context")
        # ... and a verifier-side object with neither a context nor bits refuses every opening
        vs = TransparentActivations(commitment=stub.commitment)
        tv = Transcript(b"r1"); ctx.absorb(tv); vs.bind(tv)
        c = verify_probe(pc, A, ct, proof, tv, context=ctx)
        with self.assertRaisesRegex(VerificationError, "no activation range"):
            vs.verify(c, opening)
        # what the old default did, now only reachable through the test-only entry point
        vs = TransparentActivations._for_verifier_nocontext(stub.commitment)
        tv = Transcript(b"r1"); ctx.absorb(tv); vs.bind(tv)
        c = verify_probe(pc, A, ct, proof, tv, context=ctx)
        self.assertTrue(vs.verify(c, opening))
        # safe path: refused
        vs = TransparentActivations.for_verifier(stub.commitment, context=ctx)
        tv = Transcript(b"r1"); ctx.absorb(tv); vs.bind(tv)
        c = verify_probe(pc, A, ct, proof, tv, context=ctx)
        with self.assertRaises(VerificationError):
            vs.verify(c, opening)
        vs = TransparentActivations(commitment=stub.commitment)
        with self.assertRaises(VerificationError):
            verify_run(ctx, pc, ct, proof, pool, vs, opening, Transcript(b"r1"))
        # wrong shape under a context
        vs = TransparentActivations.for_verifier(stub.commitment, context=ctx)
        with self.assertRaises(VerificationError):
            vs._check_context(np.zeros((2, 200), dtype=np.int64))

    def test_run_honest_and_token_count(self):                   # findings 2 and 3
        import warnings
        from zkprobe.probe import prove_run, verify_run
        d, T, Tpad = 200, 5, 8
        rng, prm, S, w, A, pc = _small_instance(rs=42)
        X = rng.integers(-128, 128, size=(Tpad, d)).astype(np.int64)
        ctx = ProbeContext.build(pc, prm, NONCE, T=T, T_max=8, pooling="sum", layer_id="L")
        # honest run through the safe entry points (A expanded from the seed)
        ct = lwe.eval_probe(A, pc.b, pooling.pool_sum(X, T))
        stub = TransparentActivations(X)
        proof, pool, opening, _ = prove_run(ctx, pc, X, ct, stub, Transcript(b"r2"))
        vs = TransparentActivations.for_verifier(stub.commitment, context=ctx)
        verify_run(ctx, pc, ct, proof, pool, vs, opening, Transcript(b"r2"))
        self.assertEqual(lwe.decrypt_score(S, ct, prm),
                         int(np.dot(w.astype(np.int64), X[:T].sum(axis=0))))
        with self.assertRaises(VerificationError):               # pooling proof dropped
            verify_run(ctx, pc, ct, proof, None, vs, opening, Transcript(b"r2"))
        # attack: score over all 8 padded rows although the context says T = 5
        ct8 = lwe.eval_probe(A, pc.b, pooling.pool_sum(X))
        tp = Transcript(b"r2"); ctx.absorb(tp); stub.bind(tp)
        pr, c1 = prove_probe(pc, A, pooling.pool_sum(X), ct8, tp, context=ctx)
        pp, c2 = pooling.prove_pooled_claim(X, c1, tp)

        def alice(**kw):
            tv = Transcript(b"r2"); ctx.absorb(tv)
            v = TransparentActivations._for_verifier_nocontext(stub.commitment, bits=8)
            v.bind(tv)
            c = verify_probe(pc, A, ct8, pr, tv, context=ctx)
            return v.verify(pooling.verify_pooled_claim(Tpad, 256, c, pp, tv, **kw), X)
        with self.assertRaisesRegex(VerificationError, "token count"):
            alice()                                              # no silent default any more
        self.assertTrue(alice(n_tokens=None))                    # only if the caller SAYS "all rows"
        self.assertTrue(alice(n_tokens=Tpad))
        with self.assertRaises(VerificationError):
            alice(context=ctx)
        with self.assertRaises(VerificationError):
            alice(context=ctx, n_tokens=8)
        with self.assertRaises(VerificationError):
            verify_run(ctx, pc, ct8, pr, pp, vs, X, Transcript(b"r2"))
        ctx_none = ProbeContext.build(pc, prm, NONCE, layer_id="L")
        with self.assertRaises(VerificationError):               # no pooling in the context
            alice(context=ctx_none)

    def test_matrix_is_derived_from_the_seed(self):              # finding 4
        x = np.random.default_rng(2).integers(-128, 128, size=200).astype(np.int64)
        prm, S, w, A, pc, ctx, ct = self._none_run(x, rs=43)
        A2 = A.copy(); A2[5, 7] ^= np.uint64(1)
        ct2 = lwe.eval_probe(A2, pc.b, x)

        def run(Av, ctv, A_ver, **kw):
            stub = TransparentActivations(x, bits=8)
            tp = Transcript(b"r4"); ctx.absorb(tp); stub.bind(tp)
            pr, _ = prove_probe(pc, Av, x, ctv, tp, context=ctx)
            tv = Transcript(b"r4"); ctx.absorb(tv); stub.bind(tv)
            return verify_probe(pc, A_ver, ctv, pr, tv, context=ctx, **kw)
        dig = lwe.matrix_digest(lwe.expand_matrix(pc.seed, pc.d, pc.n))
        run(A2, ct2, A2)                                         # unchecked cache: accepted
        with self.assertRaises(VerificationError):
            run(A2, ct2, None)
        with self.assertRaises(VerificationError):
            run(A2, ct2, A2, expected_matrix_digest=dig)
        run(A, ct, None)
        run(A, ct, A, expected_matrix_digest=dig)
        A3 = A.copy(); A3[0, 0] = np.uint64(P)
        with self.assertRaises(VerificationError):
            run(A, ct, A3, expected_matrix_digest=lwe.matrix_digest(A3))

    def test_bounds_are_exact_integers(self):                    # finding 5
        e = 384307168202282326                                   # ceil(2^60 / 3); float() rounds it down
        self.assertLess(3 * int(float(e)), 1 << 60)
        self.assertGreaterEqual(3 * e, 1 << 60)                  # true worst-case noise >= Delta/2
        kw = dict(n=4, d=3, delta_bits=61, seed=b"s", b_hash=b"h" * 32, nonce=NONCE,
                  quant_bits=1, w_bound=1)
        with self.assertRaises(VerificationError):
            ProbeContext(error_bound=e, **kw).check()
        ProbeContext(error_bound=e - 1, **kw).check()
        for bad in (dict(error_bound=20.0), dict(T=1.0, error_bound=1), dict(T_max=True, error_bound=1),
                    dict(error_bound=-1), dict(w_bound=-1, error_bound=1), dict(quant_bits=0, error_bound=1),
                    dict(quant_bits="8", error_bound=1)):
            k2 = dict(kw); k2.update(bad)
            with self.assertRaises(VerificationError):
                ProbeContext(**k2).check()
        prm = lwe.LweParams(n=4, delta_bits=61)
        nb = lwe.integer_bounds(3, prm, act_bits=1, T=1, w_bound=1, pooling="none", error_bound=e)
        self.assertFalse(nb["noise_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
