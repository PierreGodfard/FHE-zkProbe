"""Tests for zkprobe.chain_c (the complete proof of the encrypted one-bit decision).
Run from the repository root:

    PYTHONPATH=$PWD python3 tests/test_chain_c.py           # numpy, toy sizes, a few minutes
    PYTHONPATH=$PWD python3 tests/test_chain_c.py --gpu     # + GPU checks (CuPy and a CUDA device)

Toy parameters throughout (d = 64, n = 64, n_s = 16, N = 64): nothing here is secure.  Most
classes use a 40-bit PCS setting to stay fast; TestComplete also runs the pinned default.
"""
import copy
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zkprobe import lwe                                                     # noqa: E402
from zkprobe import chain_c as cc                                           # noqa: E402
from zkprobe.chain_c import chain as C, witness as W                        # noqa: E402
from zkprobe.chain_c.layout import H0, M32                                  # noqa: E402
from zkprobe.errors import VerificationError                                # noqa: E402
from zkprobe.field import P, e_add, e_from_base                             # noqa: E402
from zkprobe.mle import mle_eval                                            # noqa: E402
from zkprobe.threshold import tfhe, _gl as tgl                              # noqa: E402
from zkprobe.threshold.params import SignParams                             # noqa: E402
from zkprobe.pbsproof_c import blindrot as br                               # noqa: E402

U64 = np.uint64
GPU = "--gpu" in sys.argv
SCORE_MAX = 1 << 21                 # 64 * 128 * 127 = 1040384, plus the wrap guard (review C1)
NONCE = b"alice-nonce-0123456789"
BINDING = b"digest-of-the-inference-commitments"
PP = C.PCS.Params.for_security(bits=40, log_blowup=3)      # test setting; the default is 100 bits


_D = object()                       # "use the fixture's value"


def bump(a, idx=0, by=1):
    flat = a.reshape(-1)
    flat[idx] = U64((int(flat[idx]) + by) % P)


def same_ct(a, b):
    return bool(np.array_equal(a.a, b.a)) and int(a.b) == int(b.b)


class Inst:
    """One toy key epoch (Alice) shared by the test classes."""
    _cache = {}

    def __init__(self, d=64, n=64, n_s=16, N=64, ks=(4, 16), seed=5):
        rng = np.random.default_rng(seed)
        self.d = d
        self.prm = lwe.LweParams(n=n)
        self.params = SignParams(n=n, n_s=n_s, N=N, ks_base_log2=ks[0], ks_levels=ks[1])
        self.S = lwe.keygen(rng, self.prm)
        self.w = rng.integers(-127, 128, size=d)
        self.pc = lwe.encrypt_probe(self.w, self.S, b"seed-chain-c", self.prm, rng)
        self.A = lwe.expand_matrix(self.pc.seed, d, n)
        self.key, self.evk = tfhe.keygen(self.S, self.params, rng)
        self.x_pos = (np.sign(self.w) * 100).astype(np.int64)        # score = 100 * sum |w| > 0
        self.x_neg = -self.x_pos
        self.rng = rng

    @classmethod
    def get(cls, **kw):
        key = tuple(sorted(kw.items()))
        if key not in cls._cache:
            cls._cache[key] = cls(**kw)
        return cls._cache[key]

    def pub(self, score_max=SCORE_MAX, pcs_params=PP, **kw):
        return cc.ChainPublic(self.pc, self.evk, score_max, pcs_params=pcs_params, **kw)

    def reference(self, x, score_max=SCORE_MAX):
        """Bob's computation in plain numpy, built from zkprobe/threshold/tfhe.py."""
        return W.eval_sign_canonical(lwe.eval_probe(self.A, self.pc.b, x), self.evk, self.params, score_max)


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.I = Inst.get()
        cls.pub = cls.I.pub()
        cls.ctx = cc.ChainContext(nonce=NONCE, batch=1, model_id="toy-model", layer_id="layer-3",
                                  query_ids=(b"q0",))
        cls.xs = cls.I.x_pos[None, :]
        cls.info = {}
        cls.cts, cls.proof = cc.prove_chain(cls.pub, cls.ctx, cls.xs, info=cls.info)

    def prove(self, xs=None, ctx=None, pub=None, **kw):
        return cc.prove_chain(pub or self.pub, ctx or self.ctx, self.xs if xs is None else xs, **kw)

    def verify(self, cts=_D, proof=_D, ctx=_D, pub=_D, **kw):
        return cc.verify_chain(self.pub if pub is _D or pub is None else pub,
                               self.ctx if ctx is _D or ctx is None else ctx,
                               self.cts if cts is _D else cts, self.proof if proof is _D else proof, **kw)

    def rejects(self, cts=_D, proof=_D, stage=None, **kw):
        with self.assertRaises(VerificationError) as cm:
            self.verify(cts, proof, **kw)
        msg = str(cm.exception)
        self.assertNotIn("malformed proof (", msg, "the verifier crashed instead of rejecting: " + msg)
        if stage is not None:
            self.assertIn("'%s'" % stage, msg)
        return msg

    def cheat_rejected(self, cheat, stage=None, xs=None, ctx=None, pub=None, bit=None):
        """A prover running the honest algorithm with `cheat`: its proof must be rejected."""
        cts, proof = self.prove(xs=xs, ctx=ctx, pub=pub, cheat=cheat)
        if bit is not None:
            self.assertEqual(tfhe.decrypt_bit(self.I.key, cts[0]), bit)
        self.rejects(cts, proof, stage=stage, ctx=ctx, pub=pub)
        return cts, proof


# ============================================================================ completeness
class TestComplete(Case):
    def test_batches(self):
        """B = 1, 2, 3 (padded), 4, committed and virtual activations, against the homomorphic
        computation done with zkprobe/threshold/tfhe.py; the bits are the signs of the scores."""
        I = self.I
        for acts in cc.chain.ACT_MODES:
            pub = I.pub(acts=acts)
            for B in (1, 2, 3, 4):
                xs = np.stack([I.x_pos if m % 2 == 0 else I.x_neg for m in range(B)])
                xs[:, 0] += np.arange(B)                               # all queries differ
                ctx = cc.ChainContext(nonce=NONCE, batch=B, binding=b"inference-digest")
                tm, tv, info = {}, {}, {}
                cts, proof = cc.prove_chain(pub, ctx, xs, timings=tm, info=info)
                res = cc.verify_chain(pub, ctx, cts, proof, timings=tv)
                L = info["layout"]
                self.assertEqual(len(cts), B)
                for m in range(B):
                    want, a_t, b_t = I.reference(xs[m])
                    self.assertTrue(same_ct(want, cts[m]), (acts, B, m))
                    score = int(np.dot(I.w, xs[m]))
                    self.assertEqual(tfhe.decrypt_bit(I.key, cts[m]), 1 if score >= 0 else 0)
                    self.assertTrue(np.array_equal(a_t, info["witness"].a_t[m]))
                # the claim is on the stacked activation table [Bt, d_p], padded by repeating the last query
                X = np.zeros((L.Bt, L.dp), dtype=U64)
                X[:B, :I.d] = tgl.from_signed(xs)
                X[B:] = X[B - 1]
                self.assertTrue(np.array_equal(mle_eval(X.reshape(-1), res.claim.point), res.claim.value))
                self.assertEqual(res.discharged, acts == "committed")
                self.assertEqual(res.claim.poly_id, "activations")
                self.assertEqual((res.mono.k, res.mono.batch, res.mono.rows, res.mono.N),
                                 (L.k1, L.Bt, 2 * L.geo.n_p, L.N))
                self.assertEqual(res.commitment.root, proof["com"])
                self.assertTrue(br.check_mono(I.params, info["mono"], info["witness"].a_t[:B],
                                              info["witness"].b_t[:B], info["state"].table))
                size = cc.proof_size_breakdown(proof)
                self.assertEqual(size["total"], sum(np.asarray(v).size * 8 if isinstance(v, np.ndarray) else len(v)
                                                    for v in proof.values()))
                print("%s B=%d table 2^%d: prove %.2fs (homomorphic computation %.3fs) verify %.2fs proof %d bytes "
                      "(opening %d)" % (acts, B, L.k1, tm["total"], tm["fhe"], tv["total"], size["total"],
                                        size["opening"]))

    def test_default_pcs_parameters_and_engines(self):
        """The pinned default (100-bit query term); numpy and C-helper verifiers agree."""
        I = self.I
        pub = I.pub(pcs_params=None)
        self.assertEqual(pub.pp, br.default_pcs_params())
        cts, proof = self.prove(pub=pub)
        self.verify(cts, proof, pub=pub)
        self.rejects(cts, proof)                                   # another verifier parameter set
        from zkprobe import native
        if native.available():
            r1 = self.verify(cts, proof, pub=pub, engine="native")
            r2 = self.verify(cts, proof, pub=pub, engine="numpy")
            self.assertTrue(np.array_equal(r1.claim.point, r2.claim.point))
            bad = copy.deepcopy(proof)
            bump(bad["v4"])
            self.rejects(cts, bad, pub=pub, engine="native")
        s = cc.soundness(pub, 1)
        self.assertGreater(s["pcs"]["total"], 100)                 # small table: the field terms do not bite
        with self.assertRaises(VerificationError):
            self.verify(cts, proof, pub=pub, engine="no-such-engine")

    def test_other_geometry(self):
        """n_s and d not powers of two, key-switch base 2^8 x 8, N = 32, batch 2 (padded steps)."""
        I = Inst.get(d=50, n=32, n_s=6, N=32, ks=(8, 8), seed=9)
        for acts in cc.chain.ACT_MODES:
            pub = I.pub(score_max=1 << 21, acts=acts)
            xs = np.stack([I.x_pos, I.x_neg])
            ctx = cc.ChainContext(nonce=NONCE, batch=2, binding=BINDING)
            cts, proof = cc.prove_chain(pub, ctx, xs)
            cc.verify_chain(pub, ctx, cts, proof)
            self.assertEqual([tfhe.decrypt_bit(I.key, c) for c in cts], [1, 0])
            self.assertTrue(same_ct(I.reference(xs[1], 1 << 21)[0], cts[1]))
            bad = [cts[1], cts[0]]
            with self.assertRaises(VerificationError):
                cc.verify_chain(pub, ctx, bad, proof)
        # MONO geometry (2 n_p = 16 slices, initial monomial in slice n_p = 8): the initial
        # monomial moved to slice n_s = 6, a zeroed padding step, a zeroed unused slice
        pub = I.pub(score_max=1 << 21)
        ctx = cc.ChainContext(nonce=NONCE, batch=1)

        def swap(D, ACC, MONO):
            tmp = MONO[0, 6].copy()
            MONO[0, 6] = MONO[0, 8]
            MONO[0, 8] = tmp

        def zero_step(D, ACC, MONO):
            MONO[0, 7] = 0

        def zero_unused(D, ACC, MONO):
            MONO[0, 12] = 0
        for fn in (swap, zero_step, zero_unused):
            cts, proof = cc.prove_chain(pub, ctx, I.x_pos[None, :], cheat={"tables": fn})
            with self.assertRaises(VerificationError):
                cc.verify_chain(pub, ctx, cts, proof)

    def test_canonical_digits(self):
        """The key-switch decomposition the chain proves: exact, in the half-open range, equal
        to tfhe.signed_decompose except near +p/2; when they agree on a whole ciphertext the
        proven output IS tfhe.eval_sign's."""
        I = self.I
        rng = np.random.default_rng(1)
        for lb, Lk in ((4, 16), (8, 8), (5, 13), (16, 4)):
            x = tgl.uniform(rng, (4000,))
            x[:5] = [0, 1, P - 1, P // 2, P // 2 + 1]
            d = W.canonical_digits(x, lb, Lk)
            for i in range(300):
                self.assertEqual(sum(int(d[i, j]) << (lb * j) for j in range(Lk)) % P, int(x[i]))
            self.assertTrue(bool(((d[:, :-1] >= -(1 << (lb - 1))) & (d[:, :-1] < (1 << (lb - 1)))).all()))
            t = tfhe.signed_decompose(x, lb, Lk)
            self.assertGreater(float((d == t).all(axis=1).mean()), 0.9)
        with self.assertRaises(ValueError):
            W.canonical_digits(np.zeros(1, dtype=U64), 8, 9)       # more levels than 64 bits need
        kappa = I.params.kappa(SCORE_MAX)
        for trial in range(200):                                   # a query on which the two rules agree
            x = (np.sign(I.w) * 100 + rng.integers(-5, 6, size=I.d)).astype(np.int64)
            a = tgl.mul(lwe.eval_probe(I.A, I.pc.b, x)[0], U64(kappa))
            if np.array_equal(W.canonical_digits(a, 4, 16), tfhe.signed_decompose(a, 4, 16)):
                break
        else:
            self.skipTest("no agreeing query found")
        cts, proof = self.prove(xs=x[None, :])
        self.verify(cts, proof)
        want = tfhe.eval_sign(lwe.eval_probe(I.A, I.pc.b, x), I.evk, I.params, SCORE_MAX)
        self.assertTrue(same_ct(want, cts[0]))

    def test_weight_table_matches_structure(self):
        """The prover's weight table W equals the verifier's structured evaluation at a random
        point, and <W, committed table> is the merged claim."""
        L, st = self.info["layout"], self.info["state"]
        terms_b, terms_g = self.info["weights_terms"]
        Wt = br.build_weights(L.geo, terms_b, L.k1, np, block_of=L.blocks)
        C._add_terms(Wt, L, terms_g, np)
        rng = np.random.default_rng(3)
        r = rng.integers(0, P, size=(L.k1, 2), dtype=np.uint64)
        self.assertTrue(np.array_equal(mle_eval(Wt, r, base=False),
                                       br.weights_eval(L.geo, terms_b + terms_g, L.k1, r, block_of=L.blocks)))
        self.assertTrue(np.array_equal(C.PCS.inner_product(st.table, Wt), self.info["claim_value"]))
        # no weight outside the blocks, and the layout is the public one
        mask = np.zeros(1 << L.k1, dtype=bool)
        for name in ("D", "ACC", "MONO", "MULT", "BITS", "CT"):
            off, s = L.blocks[name]
            self.assertFalse(mask[off:off + (1 << s)].any())       # blocks are disjoint
            mask[off:off + (1 << s)] = True
        self.assertFalse(Wt[~mask].any())
        for name in ("BD", "BC", "BX"):
            off, s = L.blocks[name]
            b0, bs = L.blocks["BITS"]
            self.assertTrue(b0 <= off and off + (1 << s) <= b0 + (1 << bs) and off % (1 << s) == 0)

    def test_honest_witness_satisfies_every_relation(self):
        res = W.residuals(self.pub, self.info["layout"], self.info["witness"])
        for fam, r in res.items():
            self.assertFalse(any(int(v) for v in r.reshape(-1)), fam)
        gw, L = self.info["witness"], self.info["layout"]
        bits = np.concatenate([gw.bd.reshape(-1), gw.bc.reshape(-1), gw.bx.reshape(-1)])
        self.assertTrue(bool((bits <= 1).all()))


# ============================================================================ statement, context
class TestStatement(Case):
    def test_replay_under_another_context(self):
        for kw in (dict(nonce=b"another-nonce-0123456789"), dict(model_id="other-model"),
                   dict(layer_id="layer-4"), dict(query_ids=(b"q1",)), dict(query_ids=()),
                   dict(binding=b"x")):
            self.rejects(ctx=dataclass_replace(self.ctx, **kw), stage="main")
        self.rejects(ctx=dataclass_replace(self.ctx, batch=2, query_ids=()), stage="shape")
        for bad in (dict(nonce=b"short"), dict(nonce="a-string-nonce-0123456789"), dict(batch=0),
                    dict(batch=True), dict(model_id=b"bytes"), dict(query_ids=(b"a", b"b")),
                    dict(query_ids=["q0"]), dict(binding=None)):
            with self.assertRaises(VerificationError):
                self.verify(ctx=dataclass_replace(self.ctx, **bad))
        with self.assertRaises(VerificationError):
            cc.verify_chain(self.pub, None, self.cts, self.proof)
        with self.assertRaises(VerificationError):
            cc.verify_chain(self.pub, self.ctx.to_bytes(), self.cts, self.proof)
        with self.assertRaises(VerificationError):
            cc.verify_chain(None, self.ctx, self.cts, self.proof)
        with self.assertRaises(VerificationError):                # a prover's short nonce is refused too
            self.prove(ctx=dataclass_replace(self.ctx, nonce=b"short"))

    def test_virtual_mode_needs_binding_and_discharge(self):
        """Review finding A7: a virtual-mode proof without an external binding is refused by both
        sides, and verify_and_decrypt decrypts only after the discharge callback said True."""
        I = self.I
        virt = I.pub(acts="virtual")
        with self.assertRaises(VerificationError):                 # prover: no binding
            self.prove(pub=virt)
        vctx = dataclass_replace(self.ctx, binding=BINDING)
        cts, proof = self.prove(pub=virt, ctx=vctx)
        for short in (b"", b"x" * 15):
            self.rejects(cts, proof, pub=virt, ctx=dataclass_replace(self.ctx, binding=short))
        seen = []

        def good(res):
            seen.append(res)
            return True
        for bad in (None, lambda r: False, lambda r: 1, lambda r: [True], lambda r: 1 / 0):
            with self.assertRaises(VerificationError):
                cc.verify_and_decrypt(virt, vctx, cts, proof, I.key, discharge=bad)
        self.assertEqual(cc.verify_and_decrypt(virt, vctx, cts, proof, I.key, discharge=good), [1])
        self.assertFalse(seen[0].discharged)
        # follow-up review A7/F05: the verified snapshot is what gets decrypted, whatever the
        # callback does to the caller's objects (outer list and the arrays inside)
        mcts = list(cts)
        orig = [np.array(x, copy=True) for x in (mcts[0][0],)]

        def mutate(res):
            mcts.append(mcts[0])
            arr = mcts[0][0]
            if isinstance(arr, np.ndarray) and arr.flags.writeable:
                arr[:] = 0
            return True
        self.assertEqual(cc.verify_and_decrypt(virt, vctx, mcts, proof, I.key, discharge=mutate), [1])
        self.assertEqual(len(mcts), len(cts) + 1)                  # the mutation did happen
        mcts.pop()
        mcts[0][0][:] = orig[0]                                    # restore the shared array
        # committed mode: no callback needed, and one is refused
        self.assertEqual(cc.verify_and_decrypt(self.pub, self.ctx, self.cts, self.proof, I.key), [1])
        with self.assertRaises(VerificationError):
            cc.verify_and_decrypt(self.pub, self.ctx, self.cts, self.proof, I.key, discharge=good)
        with self.assertRaises(VerificationError):                 # another proof is never decrypted
            cc.verify_and_decrypt(self.pub, self.ctx, self.cts, proof, I.key)

    def test_score_max_below_public_bounds(self):
        I = self.I
        need = cc.worst_case_score(I.d)                            # 64 * 128 * 127
        self.assertLessEqual(need, SCORE_MAX)
        for pub in (I.pub(w_bound=255), I.pub(score_max=need - 1), I.pub(act_bits=9)):
            with self.assertRaises(VerificationError) as cm:
                self.verify(pub=pub)
            self.assertIn("score_max", str(cm.exception))
        self.rejects(pub=I.pub(act_bits=7))                        # verifier wants 7-bit activations
        self.rejects(pub=I.pub(score_max=SCORE_MAX * 2))           # another public bound
        # review finding C1: score_max = the worst-case score is refused (no guard margin at the
        # wrap-around); the guarded value is accepted
        with self.assertRaises(VerificationError) as cm:
            self.verify(pub=I.pub(score_max=need))
        self.assertIn("guard margin", str(cm.exception))
        g = I.pub().guarded()
        self.assertGreater(g, need)
        with self.assertRaises(VerificationError):
            self.verify(pub=I.pub(score_max=g, guard_bits=200))     # a stricter verifier policy
        cts, proof = self.prove(pub=I.pub(score_max=g))
        self.verify(cts, proof, pub=I.pub(score_max=g))

    def test_prover_chosen_parameters(self):
        """Honest proof under weaker PCS parameters / another activation mode than the verifier's."""
        I = self.I
        weak = I.pub(pcs_params=C.PCS.Params.for_security(bits=8, log_blowup=1))
        cts, proof = self.prove(pub=weak)
        self.verify(cts, proof, pub=weak)
        self.rejects(cts, proof)
        self.rejects(cts, proof, pub=I.pub(pcs_params=None))
        virt = I.pub(acts="virtual")
        vctx = dataclass_replace(self.ctx, binding=BINDING)
        cts, proof = self.prove(pub=virt, ctx=vctx)
        self.verify(cts, proof, pub=virt, ctx=vctx)
        self.rejects(cts, proof, ctx=vctx)
        self.rejects(pub=virt, ctx=vctx)
        with self.assertRaises(ValueError):
            I.pub(acts="anything")

    def test_other_public_material(self):
        I = self.I
        for which in ("ksk", "bsk", "b", "seed"):
            evk, pc = I.evk, I.pc
            if which == "ksk":
                lo = I.evk.ksk_lo.copy()
                lo[3, 2] ^= 1
                evk = tfhe.EvalKeys(lo, I.evk.ksk_hi, I.evk.bsk, I.params)
            elif which == "bsk":
                bsk = I.evk.bsk.copy()
                bump(bsk, 12345)
                evk = tfhe.EvalKeys(I.evk.ksk_lo, I.evk.ksk_hi, bsk, I.params)
            elif which == "b":
                b = np.asarray(I.pc.b).copy()
                bump(b, 7)
                pc = lwe.ProbeCiphertext(I.pc.seed, b, I.pc.d, I.pc.n, I.pc.delta_bits)
            else:
                pc = lwe.ProbeCiphertext(b"other-seed", I.pc.b, I.pc.d, I.pc.n, I.pc.delta_bits)
            self.rejects(pub=cc.ChainPublic(pc, evk, SCORE_MAX, pcs_params=PP), stage="main")
        with self.assertRaises(ValueError):                       # non-canonical public material is refused
            b = np.asarray(I.pc.b).copy()
            b[0] = U64(P)
            cc.ChainPublic(lwe.ProbeCiphertext(I.pc.seed, b, I.pc.d, I.pc.n, I.pc.delta_bits), I.evk, SCORE_MAX)


def dataclass_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


# ============================================================================ cheating on the outputs
class TestOutputs(Case):
    def test_opposite_bit_and_wrong_ciphertexts(self):
        I = self.I
        neg = tfhe.LweCt((U64(P) - self.cts[0].a) % U64(P), U64((P - int(self.cts[0].b)) % P))
        self.assertEqual(tfhe.decrypt_bit(I.key, self.cts[0]), 1)
        self.assertEqual(tfhe.decrypt_bit(I.key, neg), 0)          # Alice would read the wrong bit
        self.rejects([neg])
        a2 = self.cts[0].a.copy()
        bump(a2, 5)
        self.rejects([tfhe.LweCt(a2, self.cts[0].b)])
        self.rejects([tfhe.LweCt(self.cts[0].a, U64((int(self.cts[0].b) + 1) % P))])
        other, _ = self.prove(xs=I.x_neg[None, :])                 # the honest output of other activations
        self.assertEqual(tfhe.decrypt_bit(I.key, other[0]), 0)
        self.rejects(other)
        for bad in ([], self.cts + self.cts, [self.cts[0].a], [(self.cts[0].a,)], None, [None],
                    [(self.cts[0].a[:-1], self.cts[0].b)], [(self.cts[0].a.astype(np.int64), int(self.cts[0].b))],
                    [(self.cts[0].a, P)], [(self.cts[0].a, -1)], [(self.cts[0].a, 1.0)]):
            self.rejects(bad, stage="shape")
        self.verify([(self.cts[0].a, int(self.cts[0].b))])         # a plain tuple is fine

    def test_batch_elements_cannot_be_mixed(self):
        """Batch of 2 with opposite bits: published in the other order; blind rotations run on
        the exponents of the other query; one query's bootstrap used twice."""
        I = self.I
        xs = np.stack([I.x_pos, I.x_neg])
        ctx = cc.ChainContext(nonce=NONCE, batch=2, query_ids=(b"q0", b"q1"))
        info = {}
        cts, proof = self.prove(xs=xs, ctx=ctx, info=info)
        self.verify(cts, proof, ctx=ctx)
        self.assertEqual([tfhe.decrypt_bit(I.key, c) for c in cts], [1, 0])
        self.rejects([cts[1], cts[0]], proof, ctx=ctx)
        self.rejects([cts[0], cts[0]], proof, ctx=ctx)
        gw = info["witness"]
        swapped = (gw.a_t[[1, 0]], [gw.b_t[1], gw.b_t[0]])
        c2, p2 = self.prove(xs=xs, ctx=ctx, cheat={"blind_exponents": swapped})
        self.assertEqual([tfhe.decrypt_bit(I.key, c) for c in c2], [0, 1])       # both bits are wrong
        self.rejects(c2, p2, ctx=ctx, stage="open")
        c2, p2 = self.prove(xs=xs, ctx=ctx, cheat={"blind_exponents": swapped, "commit_glue_mono": True})
        self.rejects(c2, p2, ctx=ctx, stage="open")
        twice = (gw.a_t[[0, 0]], [gw.b_t[0], gw.b_t[0]])
        c2, p2 = self.prove(xs=xs, ctx=ctx, cheat={"blind_exponents": twice})
        self.assertEqual([tfhe.decrypt_bit(I.key, c) for c in c2], [1, 1])
        self.rejects(c2, p2, ctx=ctx, stage="open")
        # the query labels are bound: the same proof under swapped labels is another statement
        self.rejects(cts, proof, ctx=dataclass_replace(ctx, query_ids=(b"q1", b"q0")), stage="main")

    def test_spliced_proofs(self):
        """Parts of ANOTHER accepted proof (other activations; same statement under another nonce)."""
        I = self.I
        cts2, proof2 = self.prove(xs=I.x_neg[None, :])
        ctx3 = dataclass_replace(self.ctx, nonce=b"a-third-nonce-0123456789")
        cts3, proof3 = self.prove(ctx=ctx3)
        self.verify(cts3, proof3, ctx=ctx3)
        self.assertTrue(same_ct(cts3[0], self.cts[0]))             # same computation, same output
        self.assertEqual(proof3["com"], self.proof["com"])         # and the same committed table
        blind = ("main_msgs", "v_cur", "v_next", "v_mono", "v_D", "gkr_root", "gkr_msgs", "gkr_vals")
        for other, cts in ((proof2, cts2), (proof3, self.cts)):
            self.rejects(cts, dict(self.proof, **{k: other[k] for k in blind}))
            self.rejects(self.cts, dict(self.proof, open=other["open"]))
            self.rejects(self.cts, dict(other, open=self.proof["open"]))
            for k in C.PROOF_KEYS:
                if not np.array_equal(np.asarray(other[k]), np.asarray(self.proof[k])):
                    self.rejects(self.cts, dict(self.proof, **{k: other[k]}))


# ============================================================================ cheating witnesses
class TestCheatingProver(Case):
    """A prover running the honest algorithm on a corrupted witness."""

    def trace(self, x=None):
        _, a_t, b_t = self.I.reference(self.I.x_pos if x is None else x)
        return a_t, b_t

    def test_exponent_shifted_by_N(self):
        """Everything honest up to the modulus switch, blind rotation honestly run on b~ + N:
        the output decrypts to the opposite bit."""
        N = self.I.params.N
        a_t, b_t = self.trace()
        shifted = (a_t[None, :], [(int(b_t) + N) % (2 * N)])
        self.cheat_rejected({"blind_exponents": shifted}, stage="open", bit=0)
        # strongest variant: he COMMITS the monomials of the glue's exponents and runs the CMux
        # chain on the others, so that only the claims of the blind rotation on MONO can see it
        self.cheat_rejected({"blind_exponents": shifted, "commit_glue_mono": True}, stage="open", bit=0)

    def test_blind_rotation_on_other_exponents(self):
        N = self.I.params.N
        a_t, b_t = self.trace()
        a2 = a_t.copy()
        a2[3] = (int(a2[3]) + 1) % (2 * N)
        for extra in ({}, {"commit_glue_mono": True}):
            self.cheat_rejected(dict({"blind_exponents": (a2[None, :], [b_t])}, **extra), stage="open")

    def test_ciphertext_of_other_activations(self):
        I = self.I
        # (a) ciphertext and linear sumcheck on x_neg, the committed activations are x_pos
        self.cheat_rejected({"x_linear": I.x_neg[None, :]}, stage="open", bit=0)
        # (b) the ciphertext of x_neg is committed and bootstrapped, the linear sumcheck runs on x_pos
        self.cheat_rejected({"ct": [lwe.eval_probe(I.A, I.pc.b, I.x_neg)]}, stage="open", bit=0)
        # (c) one coordinate of the committed ciphertext differs (the rest of the chain follows it)
        a, b = lwe.eval_probe(I.A, I.pc.b, I.x_pos)
        a = a.copy()
        bump(a, 5)
        self.cheat_rejected({"ct": [(a, b)]}, stage="open")
        self.cheat_rejected({"ct": [(lwe.eval_probe(I.A, I.pc.b, I.x_pos)[0], (int(b) + 1) % P)]}, stage="open")
        # (d) non-zero padding of the committed ciphertext table

        def pad(gw, L):
            gw.ct[0, L.n + 1] = 1
        self.cheat_rejected({"glue": pad}, stage="open")
        # virtual activations: the returned claim is on the activations of the linear step
        virt = I.pub(acts="virtual")
        vctx = dataclass_replace(self.ctx, binding=BINDING)
        cts, proof = self.prove(pub=virt, ctx=vctx, cheat={"x_linear": I.x_neg[None, :]})
        res = self.verify(cts, proof, pub=virt, ctx=vctx)         # accepted: nothing binds x here ...
        X = np.zeros(64, dtype=U64)
        X[:] = tgl.from_signed(I.x_neg)
        self.assertFalse(res.discharged)                          # ... and the claim is on x_neg
        self.assertTrue(np.array_equal(mle_eval(X, res.claim.point), res.claim.value))

    def test_out_of_range_activations(self):
        """Out-of-range activations wrap the score and flip the bit."""
        I = self.I
        k = int(1.5 * SCORE_MAX / int(np.abs(I.w).sum()))          # 390 > 127
        x = (np.sign(I.w) * k).astype(np.int64)
        self.assertGreater(int(np.dot(I.w, x)), SCORE_MAX)
        with self.assertRaises(ValueError):                        # the honest prover refuses
            self.prove(xs=x[None, :])
        self.cheat_rejected({"out_of_range": True}, xs=x[None, :], stage="bits", bit=0)   # opposite of the sign
        for v in (128, -129, 255, 256, -1000):
            x = I.x_pos.copy()
            x[0] = v
            self.cheat_rejected({"out_of_range": True}, xs=x[None, :], stage="bits")
        for v in (127, -128):                                      # the ends of the range are accepted
            x = I.x_pos.copy()
            x[0] = v
            cts, proof = self.prove(xs=x[None, :])
            self.verify(cts, proof)

        done = []

        def not_a_bit(gw, L):                                      # 2 in a slot of weight 2^k instead of 1 in the next slot
            for i in range(L.d):
                for k in range(L.ab - 1):
                    if gw.bx[0, i, k] == 0 and gw.bx[0, i, k + 1] == 1:
                        gw.bx[0, i, k], gw.bx[0, i, k + 1] = 2, 0
                        done.append((i, k))
                        return
        cts, proof = self.prove(cheat={"glue": not_a_bit})
        self.assertEqual(len(done), 1)
        self.assertTrue(same_ct(cts[0], self.cts[0]))              # same value, same computation
        self.rejects(cts, proof, stage="bits")

        def unused_slot(gw, L):                                    # a non-bit in the padding of the BITS block
            gw.bc[0, L.Tp - 1, 255] = 5
        self.cheat_rejected({"glue": unused_slot}, stage="bits")

    def test_key_switch_digits(self):
        I = self.I

        def flip(gw, L):                                           # one digit bit, nothing else
            gw.bd[0, 0, 0, 0] ^= U64(1)
        self.cheat_rejected({"glue": flip}, stage="open")

        def other_digit(gw, L):                                    # digit (5, 3) + 1, the REST of the chain follows it
            gw.digits[0, 5, 3] += 1 if gw.digits[0, 5, 3] < 7 else -1
            gw.bd = W.digit_bits(L, gw.digits)
            gw.coords = W.switch_from_digits(self.pub, gw.digits, gw.b_sc)
            gw.bc, gw.a_t, gw.b_t = W.coord_bits(L, gw.coords)
        cts, proof = self.prove(cheat={"glue": other_digit}, info=(info := {}))
        res = W.residuals(self.pub, info["layout"], info["witness"])
        self.assertTrue(any(int(v) for v in res["K1"].reshape(-1)))
        for fam in ("K2", "lo", "hi", "r0", "r1"):
            self.assertFalse(any(int(v) for v in res[fam].reshape(-1)), fam)
        self.rejects(cts, proof, stage="open")

        done = []

        def not_a_bit(gw, L):                                      # same digit value, written 2 + 0*2 instead of 0 + 1*2
            for i in range(L.n):
                if gw.bd[0, i, 0, 0] == 0 and gw.bd[0, i, 0, 1] == 1:
                    gw.bd[0, i, 0, 0], gw.bd[0, i, 0, 1] = 2, 0
                    done.append(i)
                    return
        cts, proof = self.prove(cheat={"glue": not_a_bit}, info=(info := {}))
        self.assertEqual(len(done), 1)
        res = W.residuals(self.pub, info["layout"], info["witness"])
        self.assertFalse(any(int(v) for r in res.values() for v in r.reshape(-1)))    # every linear relation holds
        self.rejects(cts, proof, stage="bits")

    def test_non_canonical_digits_are_refused(self):
        """Digits in the CLOSED interval [-B/2, B/2] that still recompose mod p: replace a
        digit -B/2 by +B/2 and lower the next one by 1.  Same value, another
        key-switched ciphertext, other rounded exponents; consistent everywhere else."""
        I = self.I
        seen = {}

        def alt(gw, L):
            d = gw.digits
            i, j = [(i, j) for i in range(L.n) for j in range(L.Lk - 1)
                    if d[0, i, j] == -8 and d[0, i, j + 1] > -8][0]
            seen["before"] = (gw.a_t.copy(), list(gw.b_t))
            d[0, i, j], d[0, i, j + 1] = 8, d[0, i, j + 1] - 1
            gw.coords = W.switch_from_digits(self.pub, d, gw.b_sc)
            gw.bc, gw.a_t, gw.b_t = W.coord_bits(L, gw.coords)
            seen["after"] = (gw.a_t.copy(), list(gw.b_t))
            u = d[0, i] + 8                                        # unsigned digits; u[j] = 16 does not fit 4 bits:
            gw.bd[0, i, j, :4] = [0, 0, 0, 2]                      # 16 = 2 * 8, a non-bit in the top slot
            gw.bd[0, i, j + 1, :4] = [(int(u[j + 1]) >> k) & 1 for k in range(4)]
        cts, proof = self.prove(cheat={"glue": alt}, info=(info := {}))
        res = W.residuals(self.pub, info["layout"], info["witness"])
        self.assertFalse(any(int(v) for r in res.values() for v in r.reshape(-1)))    # recomposition etc. all hold
        self.assertFalse(np.array_equal(seen["before"][0], seen["after"][0]))         # other exponents
        self.rejects(cts, proof, stage="bits")
        self.assertFalse(same_ct(cts[0], self.cts[0]))

    def test_second_representative_w_plus_p_is_refused(self):
        """Review finding A2.  K1 alone only fixes W = kappa a_i + G (mod p) with 0 <= W < 2^64:
        when W < 2^32 - 1, W + p also fits 64 bits and gives OTHER digits (and another
        key-switched ciphertext) with the same K1 residual.  The canonicity relations W0, W1
        (W <= p - 1) refuse it.  A coefficient is steered to W = 5 through a chosen probe matrix."""
        lb, Lk = 4, 16
        G = sum(8 << (4 * j) for j in range(16))
        self.assertEqual(G, 0x8888888888888888)

        def digits_of(Wint):
            return [((Wint >> (lb * j)) & 15) - 8 for j in range(Lk)]
        d0, d1 = digits_of(0), digits_of(P)                       # the review's numerical check
        self.assertEqual(d0, [-8] * 16)
        self.assertEqual(d1, [-7] + [-8] * 7 + [7] * 8)
        rec = [sum(d << (lb * j) for j, d in enumerate(dv)) % P for dv in (d0, d1)]
        self.assertEqual(rec, [8608480563436156793] * 2)

        I = self.I
        x = I.x_pos
        kappa = I.params.kappa(SCORE_MAX)
        A = np.array(I.A, dtype=U64)
        i0 = int(np.nonzero(x)[0][0])
        target = (5 - G) * pow(kappa, P - 2, P) % P              # kappa a_0 + G = 5 (mod p)
        rest = sum(int(x[i]) * int(A[i, 0]) for i in range(I.d) if i != i0) % P
        A[i0, 0] = (target - rest) * pow(int(x[i0]) % P, P - 2, P) % P
        pub = cc.ChainPublic(I.pc, I.evk, SCORE_MAX, pcs_params=PP, A=A)
        cts, proof = self.prove(pub=pub, info=(info := {}))
        self.verify(cts, proof, pub=pub)                           # honest: accepted
        honest = info["witness"]
        self.assertEqual(list(honest.digits[0, 0]), digits_of(5))
        seen = {}

        def attack(gw, L):
            gw.digits[0, 0] = digits_of(5 + P)
            gw.bd = W.digit_bits(L, gw.digits)
            gw.bs, gw.be = W.canon_bits(L, gw.digits)              # s = p - 1 - W wraps: no valid s exists
            gw.coords = W.switch_from_digits(pub, gw.digits, gw.b_sc)
            gw.bc, gw.a_t, gw.b_t = W.coord_bits(L, gw.coords)
            seen["coords"] = gw.coords.copy()
        cts2, proof2 = self.prove(pub=pub, cheat={"glue": attack}, info=(info := {}))
        self.assertFalse(np.array_equal(seen["coords"][0], honest.coords[0]))    # another switched ciphertext
        res = W.residuals(pub, info["layout"], info["witness"])
        for fam in ("K1", "K2", "lo", "hi", "r0", "r1"):           # every relation of the old statement holds
            self.assertFalse(any(int(v) for v in res[fam].reshape(-1)), fam)
        self.assertTrue(any(int(v) for v in res["W0"].reshape(-1)) or any(int(v) for v in res["W1"].reshape(-1)))
        self.rejects(cts2, proof2, pub=pub, stage="open")

    def test_switched_coordinate(self):
        def flip(gw, L):
            gw.bc[0, 3, L.X + 40] ^= U64(1)
        self.cheat_rejected({"glue": flip}, stage="open")

        def other_x(gw, L):                                        # x_3 changed, quotient, remainder, exponent follow
            gw.coords[0, 3] ^= U64(1 << 40)
            gw.bc, gw.a_t, gw.b_t = W.coord_bits(L, gw.coords)
        cts, proof = self.prove(cheat={"glue": other_x}, info=(info := {}))
        res = W.residuals(self.pub, info["layout"], info["witness"])
        self.assertTrue(int(res["K2"][0, 3]) != 0)
        self.assertEqual(sum(1 for r in res.values() for v in r.reshape(-1) if int(v)), 1)
        self.rejects(cts, proof, stage="open")

        def body(gw, L):                                           # the body coordinate
            gw.coords[0, L.n_s] = U64((int(gw.coords[0, L.n_s]) + (P // 3)) % P)
            gw.bc, gw.a_t, gw.b_t = W.coord_bits(L, gw.coords)
        self.cheat_rejected({"glue": body}, stage="open")

    def test_wrong_rounding(self):
        """a~_2 + 1: quotient bits, monomial and blind rotation all consistent with it."""
        def up(gw, L):
            q = sum(int(gw.bc[0, 2, L.Q + k]) << k for k in range(L.lq)) + 1
            gw.bc[0, 2, L.Q:L.Q + L.lq] = [(q >> k) & 1 for k in range(L.lq)]
            gw.a_t[0, 2] = q % (2 * L.N)
        cts, proof = self.prove(cheat={"glue": up}, info=(info := {}))
        res = W.residuals(self.pub, info["layout"], info["witness"])
        self.assertTrue(int(res["lo"][0, 2]) != 0 and int(res["hi"][0, 2]) != 0)
        self.rejects(cts, proof, stage="open")

        def up_carry(gw, L):                                       # ... and a remainder shifted by -p mod 2^64 "to compensate"
            up(gw, L)
            rem = sum(int(gw.bc[0, 2, L.R + k]) << k for k in range(64))
            gw.bc[0, 2, L.R:L.R + 64] = [(((rem - P) % (1 << 64)) >> k) & 1 for k in range(64)]
        self.cheat_rejected({"glue": up_carry}, stage="open")

    def test_remainder_plus_p(self):
        """The corner the two-sided remainder check exists for: a coordinate whose true remainder
        is tiny, so that rem + p still fits 64 bits; then q - 1 with rem + p satisfies the two
        limb equations of the division, and only  rem <= p - 1  refuses it.  The body
        coordinate is steered there through ONE entry of Alice's public vector b."""
        I = self.I
        params, N2 = I.params, 2 * I.params.N
        x = I.x_pos
        q0 = 37
        rem0 = (P // 2 - q0 * P) % N2
        x_t = (q0 * P + rem0 - P // 2) // N2
        self.assertEqual(x_t * N2 + P // 2, q0 * P + rem0)
        kappa, shift = params.kappa(SCORE_MAX), params.shift(SCORE_MAX)
        a_out, _ = lwe.eval_probe(I.A, I.pc.b, x)
        dv = W.canonical_digits(tgl.mul(a_out, U64(kappa)), 4, 16).reshape(-1)
        acc = int(tgl.signed_combo(dv @ I.evk.ksk_lo, dv @ I.evk.ksk_hi)[-1])
        b_out = (x_t + acc - shift) * pow(kappa, P - 2, P) % P
        b = np.asarray(I.pc.b).copy()
        i0 = int(np.nonzero(x)[0][0])
        rest = sum(int(x[i]) * int(b[i]) for i in range(I.d) if i != i0) % P
        b[i0] = (b_out - rest) * pow(int(x[i0]) % P, P - 2, P) % P
        pub = cc.ChainPublic(lwe.ProbeCiphertext(I.pc.seed, b, I.pc.d, I.pc.n, I.pc.delta_bits), I.evk,
                             SCORE_MAX, pcs_params=PP)
        cts, proof = self.prove(pub=pub, info=(info := {}))
        self.verify(cts, proof, pub=pub)                           # the honest witness is accepted
        self.assertEqual(info["witness"].b_t[0], q0)

        def attack(gw, L):
            t = L.n_s
            rem1, q1 = rem0 + P, q0 - 1
            self.assertLess(rem1, 1 << 64)
            c = (N2 * (x_t & M32) + H0 - q1 - (rem1 & M32)) >> 32
            gw.bc[0, t, L.R:L.R + 64] = [(rem1 >> k) & 1 for k in range(64)]
            gw.bc[0, t, L.Q:L.Q + L.lq] = [(q1 >> k) & 1 for k in range(L.lq)]
            gw.bc[0, t, L.C:L.C + L.lc] = [((c + 2) >> k) & 1 for k in range(L.lc)]
            gw.b_t[0] = q1                                         # monomial and blind rotation follow
        cts, proof = self.prove(pub=pub, cheat={"glue": attack}, info=(info := {}))
        res = W.residuals(pub, info["layout"], info["witness"])
        for fam in ("K1", "K2", "lo", "hi"):                       # the division itself "holds"
            self.assertFalse(any(int(v) for v in res[fam].reshape(-1)), fam)
        self.assertTrue(any(int(v) for v in res["r0"].reshape(-1)) or any(int(v) for v in res["r1"].reshape(-1)))
        self.assertFalse(same_ct(cts[0], self.cts[0]))
        self.rejects(cts, proof, pub=pub, stage="open")

    def test_monomials(self):
        I = self.I
        N, n_p = I.params.N, 16
        a_t, b_t = self.trace()

        def row(e):
            r = np.zeros(N, dtype=U64)
            e %= 2 * N
            r[e % N] = 1 if e < N else P - 1
            return r
        # a monomial changed AFTER the blind rotation: a rotation slice breaks the CMux relation
        # (main sumcheck), the initial slice breaks the initial accumulator (a linear claim)
        for s, e, stage in ((5, int(a_t[5]) + 1, "main"), (n_p, -int(b_t) + N, "open"), (n_p, int(b_t), "open"),
                            (7, int(a_t[7]) + N, "main")):
            if s == n_p and (e + int(b_t)) % (2 * N) == 0:
                continue

            def tamper(D, ACC, MONO, s=s, e=e):
                MONO[0, s] = row(e)
            self.cheat_rejected({"tables": tamper}, stage=stage)
        # three entries: the exponent relation sum_c c m^2 + N (1 - sum m) / 2 = a~ still holds
        i = [i for i in range(16) if int(a_t[i]) % N >= 3][0]
        a = int(a_t[i])
        sgn, e = (1, a) if a < N else (-1, a - N)
        bad = np.zeros(N, dtype=np.int64)
        bad[0], bad[1], bad[e - 1] = sgn, sgn, -sgn
        self.assertEqual(int((np.arange(N) * bad * bad).sum()) + N * (1 - int(bad.sum())) // 2, a)

        def three(D, ACC, MONO):
            MONO[0, i] = tgl.from_signed(bad)
        self.cheat_rejected({"tables": three}, stage="main")         # the CMux relation sees it first

        def two_in_padding(D, ACC, MONO):                          # entry outside {-1, 0, 1} in an unused slice
            MONO[0, 2 * n_p - 1] = 0
            MONO[0, 2 * n_p - 1, 0] = 2
        self.cheat_rejected({"tables": two_in_padding}, stage="mono")

        def zero_padding(D, ACC, MONO):
            MONO[0, n_p + 3] = 0
        self.cheat_rejected({"tables": zero_padding}, stage="mono")

        def init_bit(gw, L):                                       # the bit Z of  e_init + b~ = 2N Z
            gw.bc[0, L.n_s, L.Z] ^= U64(1)
        self.cheat_rejected({"glue": init_bit}, stage="open")

    def test_blind_rotation_witness(self):
        """The checks inherited from pbsproof_c still bite inside the chain."""
        def digit(D, ACC, MONO):
            bump(D[0, 2, 1, 3], 7)
        self.cheat_rejected({"tables": digit}, stage="main")

        def acc(D, ACC, MONO):
            bump(ACC[0, 4, 0], 9)
        self.cheat_rejected({"tables": acc}, stage="main")

        def out_of_range(D, ACC, MONO):                            # digit + B at one level, - 1 at the next:
            D[0, 1, 0, 0, 5] = U64((int(D[0, 1, 0, 0, 5]) + 256) % P)   # same recomposition, but the key rows
            D[0, 1, 0, 1, 5] = U64((int(D[0, 1, 0, 1, 5]) - 1) % P)     # differ (the range argument alone is
        self.cheat_rejected({"tables": out_of_range}, stage="main")     # tested in tests/test_pbsproof_c.py)

        # an out-of-range digit in a blind rotation that is otherwise CONSISTENT with it (the
        # decomposition of one step is altered before the step is computed): only the range
        # argument of the digits can refuse it
        N = self.I.params.N
        orig, calls = tfhe.signed_decompose, []

        def patched(x, base_log2, levels):
            d = orig(x, base_log2, levels)
            if x.shape == (2, N):
                calls.append(1)
                if len(calls) == 3:
                    d[0, 5, 0] += 256
                    d[0, 5, 1] -= 1
            return d
        tfhe.signed_decompose = patched
        try:
            cts, proof = self.prove()
        finally:
            tfhe.signed_decompose = orig
        self.assertGreaterEqual(len(calls), 3)
        self.assertEqual(tfhe.decrypt_bit(self.I.key, cts[0]), 1)  # still a valid encryption of the bit
        self.assertFalse(same_ct(cts[0], self.cts[0]))
        self.rejects(cts, proof, stage="open")                     # LogUp: the table side does not match

        def final_body(D, ACC, MONO):                              # sample extraction
            bump(ACC[0, 16, 1], 0)
        cts, proof = self.prove(cheat={"tables": final_body})
        self.rejects(self.cts, proof)
        self.rejects(cts, proof)


# ============================================================================ tampered proofs, objects
class TestTamper(Case):
    def test_every_part(self):
        for k in C.PROOF_KEYS:
            bad = copy.deepcopy(self.proof)
            if isinstance(bad[k], np.ndarray):
                for idx in (0, bad[k].size - 1):
                    b2 = copy.deepcopy(self.proof)
                    bump(b2[k], idx)
                    self.rejects(proof=b2)
                bad[k] = bad[k][..., :1].copy() if bad[k].ndim else bad[k]
                self.rejects(proof=bad, stage="shape")
            else:
                for pos in (0, len(bad[k]) // 2, len(bad[k]) - 1):
                    raw = bytearray(self.proof[k])
                    raw[pos] ^= 1
                    self.rejects(proof=dict(self.proof, **{k: bytes(raw)}))
                self.rejects(proof=dict(self.proof, **{k: self.proof[k][:-1]}))
            missing = {a: v for a, v in self.proof.items() if a != k}
            self.rejects(proof=missing, stage="shape")
        self.rejects(proof=dict(self.proof, extra=self.proof["v4"]), stage="shape")
        bad = copy.deepcopy(self.proof)
        bad["v_bits"][0] = U64(P)                                  # non-canonical field element
        self.rejects(proof=bad, stage="shape")

    def test_dishonest_python_objects(self):
        """Only exact builtin types and plain uint64 arrays are read (zkprobe.canon)."""
        proof, cts = self.proof, self.cts

        class LyingInt(int):
            def __eq__(self, other):
                return True
            __hash__ = int.__hash__

        class ShortList(list):
            def __iter__(self):
                return iter(list.__getitem__(self, slice(0, 1)))

        class Bytes2(bytes):
            pass

        class Dict2(dict):
            pass

        class Arr2(np.ndarray):
            pass

        class Shifty:                                               # another value at every read
            def __init__(self, a):
                self.a, self.n = a, 0

            def __array__(self, *args, **kw):
                self.n += 1
                return self.a if self.n == 1 else self.a + 1

        def canon_rejected(**kw):
            with self.assertRaises(VerificationError) as cm:
                self.verify(**kw)
            self.assertIn("malformed chain proof or ciphertexts", str(cm.exception))

        canon_rejected(proof=Dict2(proof))
        canon_rejected(proof=dict(proof, com=Bytes2(proof["com"])))
        canon_rejected(proof=dict(proof, open=Bytes2(proof["open"])))
        canon_rejected(proof=dict(proof, v_m=proof["v_m"].view(Arr2)))
        canon_rejected(proof=dict(proof, v_m=proof["v_m"].astype(object)))
        canon_rejected(proof=dict(proof, v4=LyingInt(5)))
        canon_rejected(proof=dict(proof, mono_msgs=ShortList([proof["mono_msgs"], 0])))
        canon_rejected(proof=dict(proof, v_D=(lambda: 0)))
        canon_rejected(proof=dict(proof, v_bits=Shifty(proof["v_bits"])))
        canon_rejected(cts=ShortList(cts))
        canon_rejected(cts=[(cts[0].a, LyingInt(int(cts[0].b)))])
        canon_rejected(cts=[(cts[0].a.view(Arr2), cts[0].b)])
        for key, val in (("v_cur", 5), ("v_D", [proof["v_D"]]), ("com", proof["v_m"]), ("open", proof["v_m"]),
                         ("main_msgs", proof["main_msgs"].astype(np.int64)), ("v_m", proof["v_m"].tolist()),
                         ("open", bytearray(proof["open"])[:10]), ("com", proof["com"] + b"\x00")):
            self.rejects(proof=dict(proof, **{key: val}))
        # live PCS objects are not accepted in place of bytes
        L = self.info["layout"]
        live = C.PCS.from_bytes(proof["open"], L.k1, self.pub.pp)
        self.rejects(proof=dict(proof, open=live))
        self.rejects(proof=dict(proof, com=self.info["state"].commitment))
        self.rejects(proof=[proof], stage="shape")
        self.rejects(proof=None, stage="shape")
        self.rejects(cts=None, stage="shape")

    def test_handle_for_later_proofs(self):
        """The MONO block of the chain commitment can serve a later proof (pbsproof_c hand-over)."""
        from zkprobe.transcript import Transcript
        res = self.verify()
        hp = self.info["mono"]
        rng = np.random.default_rng(4)
        w = rng.integers(0, P, size=(1 << hp.k_block, 2), dtype=np.uint64)
        mono = self.info["state"].table[hp.offset:hp.offset + (1 << hp.k_block)]
        val = C.PCS.inner_product(mono, w)
        tr = Transcript(b"later")
        op = br.open_mono(hp, w, val, tr, weights_id=b"test/later-weights")
        ok = br.verify_mono(res.mono, val, op, Transcript(b"later"), lambda r: mle_eval(w, r, base=False),
                            pcs_params=self.pub.pp, weights_id=b"test/later-weights")
        self.assertTrue(ok)
        self.assertFalse(br.verify_mono(res.mono, e_add(val, e_from_base(U64(1))), op, Transcript(b"later"),
                                        lambda r: mle_eval(w, r, base=False), pcs_params=self.pub.pp,
                                        weights_id=b"test/later-weights"))


# ============================================================================ GPU
class TestBenchHarness(unittest.TestCase):
    """Review findings E1, E5: the benchmark row of chain_c/bench.py."""

    def test_acceptance_needs_a_verification_and_threads_are_recorded(self):
        from zkprobe.chain_c import bench as cb
        from zkprobe import native
        I = Inst.get()
        pub = I.pub()
        row = cb.run_one(pub, I.key, I.w, 1, "cpu", reps=1, numpy_verify=False, native_threads=())
        self.assertFalse(row["accepted"])                            # no engine ran: no acceptance
        self.assertTrue(row["verify_errors"])
        self.assertTrue(row["wrong_output_rejected"])                # a VerificationError, specifically
        self.assertIsNone(row["reject_error"])
        row = cb.run_one(pub, I.key, I.w, 1, "cpu", reps=1, numpy_verify=True,
                         native_threads=(1, 0) if native.available() else ())
        self.assertTrue(row["accepted"])
        self.assertEqual(row["verify_errors"], [])
        self.assertGreaterEqual(row["honest_verifications"].get("numpy", 0), 1)
        # follow-up review F12: zero verification repetitions cannot report acceptance
        for kw in (dict(verify_reps=0), dict(reps=0), dict(verify_reps=True)):
            with self.assertRaises(ValueError):
                cb.run_one(pub, I.key, I.w, 1, "cpu", **dict(dict(reps=1, numpy_verify=False,
                                                                   native_threads=(1,)), **kw))
        if native.available():
            all_t = cb.initial_native_threads()
            for _ in range(2):                                       # "all" stays all after a 1-thread run
                row = cb.run_one(pub, I.key, I.w, 1, "cpu", reps=1, numpy_verify=False, native_threads=(1, 0))
                self.assertEqual(row["native_threads_used"], {"native_1t": 1, "native_all": all_t})
            self.assertEqual(native.max_threads(), all_t)            # restored


@unittest.skipUnless(GPU, "GPU tests need --gpu")
class TestGpu(unittest.TestCase):
    def test_identical_proofs(self):
        """numpy, generic CuPy and the fused kernels give byte-identical proofs."""
        import cupy as cp
        from zkprobe.pbsproof_c import gpu
        from zkprobe.pbsproof_c.bench import proof_digest
        for kw, B in ((dict(), 1), (dict(), 3), (dict(d=256, n=64, n_s=8, N=1024), 2)):
            I = Inst.get(**kw)
            # the guarded score_max (review C1: the bare worst-case score is now refused)
            pub = I.pub(score_max=I.pub(pcs_params=None).guarded(), pcs_params=None)
            xs = np.stack([I.x_pos if m % 2 == 0 else I.x_neg for m in range(B)])
            ctx = cc.ChainContext(nonce=NONCE, batch=B)
            cts0, p0 = cc.prove_chain(pub, ctx, xs)
            digests = [proof_digest(p0)]
            cts1, p1 = cc.prove_chain(pub, ctx, xs, xp=cp)
            digests.append(proof_digest(p1))
            with gpu.fused():
                cts2, p2 = cc.prove_chain(pub, ctx, xs, xp=cp)
            digests.append(proof_digest(p2))
            self.assertEqual(len(set(digests)), 1, (kw, B))
            self.assertTrue(all(same_ct(a, b) and same_ct(a, c) for a, b, c in zip(cts0, cts1, cts2)))
            cc.verify_chain(pub, ctx, cts2, p2)
            print("identical proofs: %s B=%d %s" % (kw or "toy", B, digests[0][:16]))


if __name__ == "__main__":
    t0 = time.time()
    argv = [a for a in sys.argv if a != "--gpu"]
    prog = unittest.main(argv=argv, verbosity=2, exit=False)
    print("total %.1fs" % (time.time() - t0))
    sys.exit(0 if prog.result.wasSuccessful() else 1)
