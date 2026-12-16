"""Tests for zkprobe.pbsproof_c (batched blind-rotation proof).  Run from the repository root:

    PYTHONPATH=$PWD python3 tests/test_pbsproof_c.py              # basefold PCS (the default)
    PYTHONPATH=$PWD python3 tests/test_pbsproof_c.py --standin    # same tests on the test-only stand-in PCS
    PYTHONPATH=$PWD python3 tests/test_pbsproof_c.py --gpu        # + GPU checks (needs CuPy and a CUDA device)

Everything else runs with numpy only, in a few minutes.
"""
import copy
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zkprobe.field import P, e_add, e_sub, e_mul, e_mul_base, e_from_base, e_sum, e_inv   # noqa: E402
from zkprobe.mle import mle_eval                                                         # noqa: E402
from zkprobe.transcript import Transcript                                                # noqa: E402
from zkprobe.threshold import tfhe, _gl as tgl                                           # noqa: E402
from zkprobe.threshold.params import SignParams                                          # noqa: E402
from zkprobe.pbsproof_c import blindrot as br, hooks                                     # noqa: E402
from zkprobe.pbsproof_c.sc import E, chal, sc_prove, sc_verify, eq_eval                  # noqa: E402

U64 = np.uint64
STANDIN = "--standin" in sys.argv
GPU = "--gpu" in sys.argv
CTX = b"test-run-context-nonce-0001"         # the standalone API's run context (review A8)
WID = b"test/mono-weights/tau-x-position"    # description of the later MONO weights


def rand_base(rng, shape):
    return rng.integers(0, P, size=shape, dtype=np.uint64)


def rand_ext(rng, n):
    return rand_base(rng, (n, 2))


_INSTANCES = {}


def make_batch(N, n_s, base_log2, levels, count, seed=0):
    """Keys, `count` random modulus-switched inputs and the outputs of tfhe.blind_rotate."""
    key = (N, n_s, base_log2, levels, count, seed)
    if key in _INSTANCES:
        return _INSTANCES[key]
    params = SignParams(n=8, n_s=n_s, N=N, bsk_base_log2=base_log2, bsk_levels=levels)
    rng = np.random.default_rng(seed)
    S_big = rng.integers(-1, 2, size=params.n).astype(np.int8)
    skey, evk = tfhe.keygen(S_big, params, rng)
    a_t = rng.integers(0, 2 * N, size=(count, n_s), dtype=np.int64)
    b_t = [int(v) for v in rng.integers(0, 2 * N, size=count)]
    cts = []
    for m in range(count):
        cts.append(tfhe.sample_extract(tfhe.blind_rotate(a_t[m], b_t[m], evk, tfhe.SignTrace())))
    _INSTANCES[key] = (params, evk, a_t, b_t, cts, skey)
    return _INSTANCES[key]


def bump(arr, idx, by=1):
    arr[idx] = (int(arr[idx]) + by) % P


# ============================================================================ hooks
class TestHooks(unittest.TestCase):
    def test_reference_against_itself_and_wrong_impl(self):
        for name in hooks.HOOKS:
            self.assertGreater(hooks.check_hook(name, hooks.reference(name)), 0, name)

        def wrong_round(tables, eq, terms, deg):
            out = hooks.reference("round_eq_terms")(tables, eq, terms, deg).copy()
            out[deg, 0] ^= U64(1)
            return out
        with self.assertRaises(AssertionError):
            hooks.check_hook("round_eq_terms", wrong_round)

        def wrong_inv(alpha, D):
            out = hooks.reference("inv_h")(alpha, D).copy()
            out[-1, 1] ^= U64(1)
            return out
        with self.assertRaises(AssertionError):
            hooks.check_hook("inv_h", wrong_inv)

    def test_round_matches_definition(self):
        """round_eq_terms / fold_tables / logup_round against python-int arithmetic."""
        rng = np.random.default_rng(5)
        n = 8
        a, b, eq = rand_base(rng, n), rand_ext(rng, n), rand_ext(rng, n)
        c = rand_base(rng, 2)

        def emul(x, y):
            return ((x[0] * y[0] + 7 * x[1] * y[1]) % P, (x[0] * y[1] + x[1] * y[0]) % P)

        def at(t, j, e):                     # T_e[j] as a python E pair
            lo, hi = t[2 * j], t[2 * j + 1]
            if np.ndim(lo) == 0:
                lo, hi = (int(lo), 0), (int(hi), 0)
            return tuple((int(lo[i]) + e * (int(hi[i]) - int(lo[i]))) % P for i in range(2))

        got = hooks.round_eq_terms([a, b], eq, [(None, (0, 1)), (c, (1, 1, 0))], 4)
        cc = (int(c[0]), int(c[1]))
        for e in range(5):
            s = [0, 0]
            for j in range(n // 2):
                A, Bv, Q = at(a, j, e), at(b, j, e), at(eq, j, e)
                inner = emul(A, Bv)
                t2 = emul(cc, emul(emul(Bv, Bv), A))
                tot = emul(Q, ((inner[0] + t2[0]) % P, (inner[1] + t2[1]) % P))
                s = [(s[0] + tot[0]) % P, (s[1] + tot[1]) % P]
            self.assertEqual([int(v) for v in got[e]], s)
        r = rand_base(rng, 2)
        fa, fb = hooks.fold_tables([a, b], r)
        rr = (int(r[0]), int(r[1]))
        for j in range(n // 2):
            d = emul(rr, ((int(a[2 * j + 1]) - int(a[2 * j])) % P, 0))
            self.assertEqual([int(v) for v in fa[j]], [(int(a[2 * j]) + d[0]) % P, d[1]])
            d = emul(rr, tuple((int(b[2 * j + 1][i]) - int(b[2 * j][i])) % P for i in range(2)))
            self.assertEqual([int(v) for v in fb[j]], [(int(b[2 * j][i]) + d[i]) % P for i in range(2)])
        # logup_round == the same expression through round_eq_terms
        H, D = rand_ext(rng, n), rand_base(rng, n)
        al, be = rand_base(rng, 2), rand_base(rng, 2)
        ones = e_from_base(np.ones(n, dtype=U64))
        want = e_add(hooks.round_eq_terms([H, D], eq, [(al, (0,)), (E(P - 1), (0, 1))], 3),
                     hooks.round_eq_terms([H], ones, [(be, (0,))], 3))
        self.assertTrue(np.array_equal(hooks.logup_round(eq, H, D, al, be), want))
        self.assertTrue(np.array_equal(hooks.logup_round(eq, H, e_from_base(D), al, be), want))

    def test_inv_h(self):
        rng = np.random.default_rng(6)
        al = rand_base(rng, 2)
        D = tgl.from_signed(rng.integers(-8, 9, size=64))
        H = hooks.inv_h(al, D)
        prod = e_mul(H, e_sub(al[None, :], e_from_base(D)))
        self.assertTrue(np.array_equal(prod, e_from_base(np.ones(64, dtype=U64))))
        cnt = hooks.digit_counts(D, 4)
        self.assertEqual(int(cnt.sum()), 64)
        self.assertEqual(int(cnt[0]), int((tgl.to_signed(D) == -8).sum()))


class TestSumcheck(unittest.TestCase):
    def test_groups(self):
        rng = np.random.default_rng(1)
        k = 6
        a, b = rand_base(rng, 1 << k), rand_base(rng, 1 << k)
        c = tgl.mul(a, b)
        w = rand_ext(rng, 1 << k)
        beta = rand_base(rng, 2)
        for bad in (False, True):
            cc = c.copy()
            if bad:
                bump(cc, 5)
            tr = Transcript(b"t")
            rho = tr.challenge_ext_vec(k)
            tabs = [hooks.eq_table(rho), a, e_from_base(b), cc, w]
            groups = [(0, [(None, (1, 2)), (E(P - 1), (3,))]), (4, [(beta, (1, 1))])]
            claim = e_mul(beta, e_sum(e_mul_base(w, tgl.mul(a, a)), 0))
            msgs, pt, fin = sc_prove(tabs, groups, 3, tr, "zc")
            tv = Transcript(b"t")
            rho_v = tv.challenge_ext_vec(k)
            res = sc_verify(msgs, claim, k, 3, tv, "zc")
            if bad:
                self.assertIsNone(res)
                continue
            pt_v, final = res
            self.assertTrue(np.array_equal(pt, pt_v))
            self.assertTrue(np.array_equal(fin[1], mle_eval(a, pt)))
            self.assertTrue(np.array_equal(fin[4], mle_eval(w, pt, base=False)))
            expect = e_add(e_mul(eq_eval(rho_v, pt_v), e_sub(e_mul(fin[1], fin[2]), fin[3])),
                           e_mul(beta, e_mul(fin[4], e_mul(fin[1], fin[1]))))
            self.assertTrue(np.array_equal(expect, final))
            m2 = msgs.copy()
            m2[2, 1, 0] ^= U64(1)
            tv = Transcript(b"t")
            tv.challenge_ext_vec(k)
            self.assertIsNone(sc_verify(m2, claim, k, 3, tv, "zc"))
            self.assertIsNone(sc_verify(msgs[:-1], claim, k, 3, Transcript(b"t"), "zc"))


# ============================================================================ geometry / weights
class TestGeometry(unittest.TestCase):
    def test_ntt_maps(self):
        rng = np.random.default_rng(2)
        for N in (8, 64):
            geo = br.Geometry(SignParams(n=8, n_s=5, N=N, bsk_base_log2=8, bsk_levels=8), 1)
            Fm = np.ascontiguousarray(geo.ntt.fwd(np.eye(N, dtype=U64)).T)        # F[t, c] = w_t^c
            v = rand_ext(rng, N)
            dense_K = np.stack([tgl.sum_mod(tgl.mul(Fm, v[:, c][:, None]), axis=0) for c in range(2)], axis=1)
            self.assertTrue(np.array_equal(geo.K(v), dense_K))
            dense_F = np.stack([tgl.sum_mod(tgl.mul(Fm, v[:, c][None, :]), axis=1) for c in range(2)], axis=1)
            self.assertTrue(np.array_equal(geo.F(v), dense_F))
            self.assertTrue(np.array_equal(geo.Finv0, geo.ntt.inv(np.eye(N, dtype=U64))[:, 0]))
            a = rand_base(rng, N)
            ct = tfhe.sample_extract(np.stack([a, a]))
            self.assertTrue(np.array_equal(geo.a_poly(ct.a), a))

    def test_layout(self):
        for (N, n, lb, L, count) in ((64, 6, 16, 4, 1), (64, 6, 8, 8, 3), (1024, 512, 8, 8, 16), (2048, 1024, 16, 4, 2),
                                     (16, 2, 2, 32, 1)):
            geo = br.Geometry(SignParams(n=8, n_s=n, N=N, bsk_base_log2=lb, bsk_levels=L), count)
            spans = sorted((off, off + (1 << s), s) for off, s in geo.blocks.values())
            for off, end, s in spans:
                self.assertEqual(off % (1 << s), 0)
                self.assertLessEqual(end, 1 << geo.k1)
            for (a0, a1, _), (b0, b1, _) in zip(spans, spans[1:]):
                self.assertLessEqual(a1, b0)
            self.assertGreater(sum(e - o for o, e, _ in spans), 1 << (geo.k1 - 1))   # table at least half full
        geo = br.Geometry(SignParams(n=8, n_s=512, N=1024, bsk_base_log2=8, bsk_levels=8), 1)
        self.assertEqual((geo.k1, geo.kH, geo.k_main), (24, 24, 20))

    def test_weights_eval_matches_table(self):
        """The verifier's W~(r) (from factors) equals the MLE of the prover's W table."""
        rng = np.random.default_rng(3)
        for (N, n, lb, L, count) in ((16, 3, 4, 16, 2), (8, 2, 2, 32, 1), (16, 4, 4, 16, 4)):
            params = SignParams(n=8, n_s=n, N=N, bsk_base_log2=lb, bsk_levels=L)
            geo = br.Geometry(params, count)
            pt, pt_m, z = rand_ext(rng, geo.k_main), rand_ext(rng, geo.kM), rand_ext(rng, geo.kD)
            alpha, c = rand_base(rng, 2), rand_ext(rng, br.N_FIXED_COEFS + 2 * L)
            terms, K = br._t1_terms(geo, pt, pt_m, z, alpha, c)
            W = br.build_weights(geo, terms, geo.k1, np)
            for _ in range(2):
                r = rand_ext(rng, geo.k1)
                self.assertTrue(np.array_equal(br.weights_eval(geo, terms, geo.k1, r), mle_eval(W, r, base=False)))
            hb = {"H": (0, geo.kH)}
            WH = br.build_weights(geo, br._h_terms(z), geo.kH, np, block_of=hb)
            r = rand_ext(rng, geo.kH)
            self.assertTrue(np.array_equal(br.weights_eval(geo, br._h_terms(z), geo.kH, r, block_of=hb),
                                           mle_eval(WH, r, base=False)))
            # <WH, [H0 | H1]> is H~(z) for an E table H
            H = rand_ext(rng, 1 << geo.kD)
            lhs = e_sum(e_mul_base(WH, np.concatenate([H[:, 0], H[:, 1]])), 0)
            self.assertTrue(np.array_equal(lhs, mle_eval(H, z, base=False)))

    def test_weights_meaning(self):
        """<W, table> of an HONEST witness equals the claimed right-hand side, claim by claim
        (each coefficient switched on alone), for arbitrary points."""
        rng = np.random.default_rng(4)
        params, evk, a_t, b_t, cts, _ = make_batch(16, 3, 4, 16, 2, seed=7)
        geo = br.Geometry(params, 2)
        D, ACC, MONO = hooks.witness_tables(params, evk.bsk, a_t, b_t)
        tab = np.zeros(1 << geo.k1, dtype=U64)
        for name, arr in (("D", D), ("ACC", ACC), ("MONO", MONO), ("MULT", hooks.digit_counts(D, geo.Bg))):
            off, s = geo.blocks[name]
            tab[off:off + (1 << s)] = arr.reshape(-1)
        ct_a, ct_b = br._norm_cts(geo, cts)
        pt, pt_m, z = rand_ext(rng, geo.k_main), rand_ext(rng, geo.kM), rand_ext(rng, geo.kD)
        alpha = rand_base(rng, 2)
        t_pt, i_pt, k_pt, b_pt = geo.split_main(pt)
        eq = hooks.eq_table
        # true values of the multilinear extensions the claims talk about
        Mhat = geo.ntt.fwd(MONO[:, :geo.n_p])
        Dhat = geo.ntt.fwd(D[:, :, :, :geo.L])
        w_tib = e_mul(eq(b_pt)[:, None, None, :], e_mul(eq(i_pt)[None, :, None, :], eq(t_pt)[None, None, :, :]))
        eqk = np.stack([e_sub(E(1), k_pt), k_pt])
        accs = [e_add(e_mul(eqk[0], e_sum(e_mul_base(w_tib, ACC[:, s:s + geo.n_p, 0]).reshape(-1, 2), 0)),
                      e_mul(eqk[1], e_sum(e_mul_base(w_tib, ACC[:, s:s + geo.n_p, 1]).reshape(-1, 2), 0)))
                for s in (0, 1)]
        Hx = hooks.inv_h(alpha, D.reshape(-1))
        vals = {"v_cur": accs[0], "v_next": accs[1],
                "v_mono": e_sum(e_mul_base(w_tib, Mhat).reshape(-1, 2), 0),
                "v_D": np.stack([e_sum(e_mul_base(w_tib, Dhat[:, :, r // geo.L, r % geo.L]).reshape(-1, 2), 0)
                                 for r in range(2 * geo.L)]),
                "v_m": mle_eval(MONO.reshape(-1), pt_m), "v_D2": mle_eval(D.reshape(-1), z), "S": e_sum(Hx, 0)}
        ncoef = br.N_FIXED_COEFS + 2 * geo.L
        for which in list(range(ncoef)) + [None]:
            c = rand_ext(rng, ncoef)
            if which is not None:
                keep = c[which].copy()
                c[:] = 0
                c[which] = keep
            terms, K = br._t1_terms(geo, pt, pt_m, z, alpha, c)
            W = br.build_weights(geo, terms, geo.k1, np)
            lhs = e_sum(e_mul_base(W, tab), 0)
            rhs = br._t1_claim(geo, pt, c, vals, ct_a, ct_b, K)
            self.assertTrue(np.array_equal(lhs, rhs), "claim %s" % (which,))
        # a wrong output ciphertext breaks exactly the B1 claims
        bad_b = ct_b.copy()
        bump(bad_b, 1)
        c = rand_ext(rng, ncoef)
        terms, K = br._t1_terms(geo, pt, pt_m, z, alpha, c)
        lhs = e_sum(e_mul_base(br.build_weights(geo, terms, geo.k1, np), tab), 0)
        self.assertFalse(np.array_equal(lhs, br._t1_claim(geo, pt, c, vals, ct_a, bad_b, K)))


def naive_main(geo, D, ACC, MONO, bsk, tr):
    """The main sumcheck as its definition: full tables on x = (t, i, k, b), generic prover."""
    N, n, L, n_p, Bt = geo.N, geo.n, geo.L, geo.n_p, geo.Bt
    rho = tr.challenge_ext_vec(geo.k_main)
    a1, a2 = chal(tr), chal(tr)
    tr.absorb("pbs/main/claim", E(0))
    shape = (Bt, 2, n_p, N)                                        # flat index ((b*2 + k)*n_p + i)*N + t
    full = lambda x: e_from_base(np.ascontiguousarray(np.broadcast_to(x, shape)).reshape(-1))
    acc = np.moveaxis(ACC, 2, 1)                                   # (Bt, 2, 2 n_p, N)
    Mhat = geo.ntt.fwd(MONO[:, :n_p])
    Dhat = geo.ntt.fwd(D[:, :, :, :L])                             # (Bt, n_p, 2, L, N)
    bskp = np.zeros((n_p, 2 * L, 2, N), dtype=U64)
    bskp[:n] = bsk
    tabs = [hooks.eq_table(rho), full(acc[:, :, :n_p]), full(acc[:, :, 1:n_p + 1]), full(Mhat[:, None])]
    terms = [(e_sub(E(0), a1), (3, 1)), (e_sub(a1, a2), (1,)), (a2, (2,))]
    for r in range(2 * L):
        kp, j = divmod(r, L)
        tabs.append(full(Dhat[:, None, :, kp, j]))
        sel = np.zeros(shape, dtype=U64)
        sel[:, kp] = geo.gad[j]
        bt = np.ascontiguousarray(np.broadcast_to(np.moveaxis(bskp[:, r], 1, 0)[None], shape)).reshape(-1)
        tabs.append(e_sub(e_mul_base(a1[None, :], sel.reshape(-1)), e_mul_base(a2[None, :], bt)))
        terms.append((None, (4 + 2 * r, 5 + 2 * r)))
    msgs, pt, fin = sc_prove(tabs, [(0, terms)], 3, tr, "pbs/main")
    vals = {"v_cur": fin[1], "v_next": fin[2], "v_mono": fin[3],
            "v_D": np.stack([fin[4 + 2 * r] for r in range(2 * L)])}
    return msgs, pt, vals


class TestMainSumcheck(unittest.TestCase):
    def test_collapsed_equals_definition(self):
        """The batch-/component-collapsed prover sends exactly the messages of the plain
        sumcheck over the full domain, for honest AND for inconsistent witnesses."""
        for (N, n, lb, L, count) in ((16, 3, 4, 16, 1), (16, 3, 4, 16, 2), (32, 4, 8, 8, 4), (16, 5, 16, 4, 2)):
            params, evk, a_t, b_t, cts, _ = make_batch(N, n, lb, L, count, seed=11)
            geo = br.Geometry(params, count)
            for corrupt in (False, True):
                D, ACC, MONO = hooks.witness_tables(params, evk.bsk, a_t, b_t)
                if corrupt:
                    bump(D, (0, 1, 1, 2, 3))
                    bump(ACC, (count - 1, 2, 0, 5))
                    MONO[0, 1] = np.roll(MONO[0, 1], 1)
                t1, t2 = Transcript(b"m"), Transcript(b"m")
                want = naive_main(geo, D, ACC, MONO, evk.bsk, t1)
                got = br._main_sumcheck(geo, np, D, ACC, MONO, evk.bsk, t2, {})
                self.assertTrue(np.array_equal(want[0], got[0]), (N, n, count, corrupt))
                self.assertTrue(np.array_equal(want[1], got[1]))
                for key in want[2]:
                    self.assertTrue(np.array_equal(want[2][key], got[2][key]), key)
                self.assertTrue(np.array_equal(t1.challenge_ext(), t2.challenge_ext()))
                s0 = e_add(got[0][0, 0], got[0][0, 1])
                self.assertEqual(bool(np.array_equal(s0, E(0))), not corrupt)


# ============================================================================ the proof
class ProofCase(unittest.TestCase):
    SHAPE = (64, 6, 8, 8)       # N, n, base_log2, levels: n_p = 8 > n (padded steps)
    COUNT = 2
    LOGUP = None                # None = the default mode (GKR); subclasses rerun with "commit"

    @classmethod
    def setUpClass(cls):
        cls.inst = make_batch(*cls.SHAPE, cls.COUNT)

    def prove(self, **kw):
        params, evk, a_t, b_t, cts, _ = self.inst
        kw.setdefault("logup", self.LOGUP)
        kw.setdefault("context", CTX)
        return br.prove_blind_rotation_batch(params, evk.bsk, kw.pop("cts", cts), kw.pop("a_t", a_t),
                                             kw.pop("b_t", b_t), **kw)

    def verify(self, proof, cts=None, **kw):
        params, evk, a_t, b_t, cts0, _ = self.inst
        kw.setdefault("logup", self.LOGUP)
        kw.setdefault("context", CTX)
        cts = cts0 if cts is None else cts
        kw.setdefault("batch", len(cts))
        return br.verify_blind_rotation_batch(kw.pop("params", params), kw.pop("bsk", evk.bsk), cts, proof, **kw)

    def rejected(self, stages=None, **kw):
        proof, _ = self.prove(**kw)
        ok, handle = self.verify(proof, cts=kw.get("cts"))
        self.assertFalse(ok)
        self.assertIsNone(handle)
        self.assertFalse(str(br.LAST_FAIL).startswith("exception"), br.LAST_FAIL)
        if stages is not None:
            self.assertIn(br.LAST_FAIL, stages)
        return br.LAST_FAIL


class TestGkr(unittest.TestCase):
    """The GKR fraction-sum argument on its own."""

    def test_fraction_sum(self):
        rng = np.random.default_rng(31)
        params = SignParams(n=8, n_s=3, N=16, bsk_base_log2=4, bsk_levels=16)
        for count in (1, 2):
            geo = br.Geometry(params, count)
            D = tgl.from_signed(rng.integers(-8, 9, size=1 << geo.kD))
            alpha = rand_base(rng, 2)
            tp = Transcript(b"g")
            root, msgs, vals, z, S, v_D2 = br._gkr_prove(geo, np, D, alpha, tp, {})
            self.assertEqual(msgs.shape, (geo.kD * (geo.kD - 1) // 2, 4, 2))
            want = e_sum(e_inv(e_sub(alpha[None, :], e_from_base(D))), 0)
            self.assertTrue(np.array_equal(S, want))
            self.assertTrue(np.array_equal(v_D2, mle_eval(D, z)))
            res = br._gkr_verify(geo, alpha, root, msgs, vals, Transcript(b"g"))
            self.assertIsNotNone(res)
            for a, b in zip(res, (z, S, v_D2)):
                self.assertTrue(np.array_equal(a, b))
            # every message / value / root coordinate matters
            for arr_i, arr in enumerate((root, msgs, vals)):
                flat_n = arr.size
                for pos in sorted(set([0, 1, flat_n - 1] + list(range(0, flat_n, max(1, flat_n // 37))))):
                    bad = [root.copy(), msgs.copy(), vals.copy()]
                    bump(bad[arr_i].reshape(-1), pos)
                    out = br._gkr_verify(geo, alpha, bad[0], bad[1], bad[2], Transcript(b"g"))
                    # a changed value must be caught, or (root only) change the proven S
                    self.assertTrue(out is None, (count, arr_i, pos))
            # zero denominator at the root is refused
            bad = root.copy()
            bad[1] = 0
            self.assertIsNone(br._gkr_verify(geo, alpha, bad, msgs, vals, Transcript(b"g")))
            # numerators at the leaves must be the constant 1
            bad = vals.copy()
            bad[-1, 0] = E(2)
            self.assertIsNone(br._gkr_verify(geo, alpha, root, msgs, bad, Transcript(b"g")))
            # a prover who claims another sum for the same D cannot finish: scale the root
            lie = root.copy()
            lie[0] = e_add(lie[0], E(1))
            self.assertIsNone(br._gkr_verify(geo, alpha, lie, msgs, vals, Transcript(b"g")))


class TestComplete(unittest.TestCase):
    def test_batches(self):
        """Completeness against the real tfhe.blind_rotate trace, batch 1, 2, 3 (padded), 4;
        two parameter shapes (padded steps; padded levels are covered in test_padded_levels)."""
        for shape, mode in (((64, 6, 16, 4), "gkr"), ((128, 4, 8, 8), "gkr"), ((128, 4, 8, 8), "commit")):
            for count in (1, 2, 3, 4):
                params, evk, a_t, b_t, cts, skey = make_batch(*shape, count)
                tm, tv = {}, {}
                proof, handle = br.prove_blind_rotation_batch(params, evk.bsk, cts, a_t, b_t, timings=tm, logup=mode,
                                                              context=CTX)
                ok, h2 = br.verify_blind_rotation_batch(params, evk.bsk, cts, proof, timings=tv, logup=mode,
                                                        batch=len(cts), context=CTX)
                self.assertTrue(ok, (shape, count, br.LAST_FAIL))
                other = "commit" if mode == "gkr" else "gkr"
                self.assertFalse(br.verify_blind_rotation_batch(params, evk.bsk, cts, proof, logup=other,
                                                                batch=len(cts), context=CTX)[0])
                self.assertEqual(br.LAST_FAIL, "shape")
                self.assertEqual(h2.commitment.root, proof["com"])
                self.assertEqual(h2.commitment.k, br.Geometry(params, count).k1)
                self.assertEqual((h2.batch, h2.rows, h2.N), (br._np2(count), 2 * br._np2(params.n_s), params.N))
                self.assertTrue(br.check_mono(params, handle, a_t, b_t, handle.state.table))
                size = br.proof_size_breakdown(proof)
                print("N=%d n=%d B=2^%d L=%d batch=%d %s: prove %.2fs verify %.2fs proof %.1f kB (sumcheck msgs %.1f kB)"
                      % (shape + (count, mode, tm["total"], tv["total"], size["total"] / 1e3, size["sumcheck_msgs"] / 1e3)))
                # the proven public outputs ARE tfhe's ciphertexts and decrypt to a bit
                for m in range(count):
                    acc = tfhe.blind_rotate(a_t[m], b_t[m], evk)
                    want = tfhe.sample_extract(acc)
                    self.assertTrue(np.array_equal(want.a, cts[m].a) and int(want.b) == int(cts[m].b))
                    self.assertIn(tfhe.decrypt_bit(skey, cts[m]), (0, 1))

    def test_eval_sign_pipeline(self):
        """Inputs produced by the real pipeline (scale, key switch, modulus switch)."""
        params = SignParams(n=16, n_s=8, N=128, bsk_base_log2=8, bsk_levels=8)
        rng = np.random.default_rng(21)
        S_big = rng.integers(-1, 2, size=params.n).astype(np.int8)
        skey, evk = tfhe.keygen(S_big, params, rng)
        cts_in, outs, a_t, b_t = [], [], [], []
        for s in (9000, -7000):
            a = tgl.uniform(rng, (params.n,))
            b = (int(tfhe._dot_small(a, S_big)) + params.delta * s) % P
            out, trace = tfhe.eval_sign(tfhe.LweCt(a, U64(b)), evk, params, 1 << 14, return_trace=True)
            outs.append(out)
            a_t.append(trace.a_tilde)
            b_t.append(trace.b_tilde)
        proof, _ = br.prove_blind_rotation_batch(params, evk.bsk, outs, np.stack(a_t), b_t, context=CTX)
        ok, _ = br.verify_blind_rotation_batch(params, evk.bsk, outs, proof, batch=len(outs), context=CTX)
        self.assertTrue(ok, br.LAST_FAIL)
        self.assertEqual([tfhe.decrypt_bit(skey, o) for o in outs], [1, 0])

    def test_padded_levels(self):
        """L = 6 levels of base 2^11 (L_p = 8: two padded levels, range-checked but unused)."""
        params, evk, a_t, b_t, cts, _ = make_batch(32, 3, 11, 6, 2)
        proof, _ = br.prove_blind_rotation_batch(params, evk.bsk, cts, a_t, b_t, context=CTX)
        self.assertTrue(br.verify_blind_rotation_batch(params, evk.bsk, cts, proof, batch=len(cts), context=CTX)[0],
                        br.LAST_FAIL)


class TestPublicInputs(ProofCase):
    def test_outputs_and_statement(self):
        params, evk, a_t, b_t, cts, _ = self.inst
        proof, _ = self.prove()
        self.assertTrue(self.verify(proof)[0], br.LAST_FAIL)
        for m in range(self.COUNT):
            a2 = cts[m].a.copy()
            bump(a2, 7)
            bad = list(cts)
            bad[m] = tfhe.LweCt(a2, cts[m].b)
            self.assertFalse(self.verify(proof, bad)[0])
            bad[m] = tfhe.LweCt(cts[m].a, U64((int(cts[m].b) + 1) % P))
            self.assertFalse(self.verify(proof, bad)[0])
            # the ciphertext of the opposite bit (-a, -b)
            bad[m] = tfhe.LweCt(tgl.neg(cts[m].a), U64((P - int(cts[m].b)) % P))
            self.assertFalse(self.verify(proof, bad)[0])
        # cross-batch mix-up: the two outputs swapped
        self.assertFalse(self.verify(proof, [cts[1], cts[0]])[0])
        self.assertFalse(str(br.LAST_FAIL).startswith("exception"))
        # wrong batch size
        self.assertFalse(self.verify(proof, cts[:1])[0])
        self.assertEqual(br.LAST_FAIL, "shape")
        self.assertFalse(self.verify(proof, cts + cts)[0])
        self.assertEqual(br.LAST_FAIL, "shape")
        self.assertFalse(self.verify(proof, cts + cts[:1])[0])
        self.assertFalse(self.verify(proof, [])[0])
        # wrong key
        bsk2 = evk.bsk.copy()
        bump(bsk2, (1, 2, 1, 5))
        self.assertFalse(self.verify(proof, bsk=bsk2)[0])
        self.assertFalse(self.verify(proof, bsk=evk.bsk[:-1])[0])
        # parameter mismatches: the verifier's params decide
        N, n, lb, L = self.SHAPE
        for other in (SignParams(n=8, n_s=n, N=N, bsk_base_log2=lb, bsk_levels=L, out_scale_div=4),
                      SignParams(n=8, n_s=n, N=N, bsk_base_log2=lb, bsk_levels=L + 1),
                      SignParams(n=8, n_s=n - 1, N=N, bsk_base_log2=lb, bsk_levels=L),
                      SignParams(n=8, n_s=n, N=2 * N, bsk_base_log2=lb, bsk_levels=L)):
            self.assertFalse(self.verify(proof, params=other)[0])
        pp = br.default_pcs_params()
        if not STANDIN:
            weaker = br.PCS.Params.for_security(bits=40, log_blowup=pp.log_blowup)
            self.assertFalse(self.verify(proof, pcs_params=weaker)[0])
            self.assertFalse(self.verify(proof, pcs_params=br.PCS.Params.for_security(bits=100, log_blowup=2))[0])
            # ... and a proof made under weaker PCS parameters is rejected by the default verifier
            weak_proof, _ = self.prove(pcs_params=weaker)
            self.assertTrue(self.verify(weak_proof, pcs_params=weaker)[0])
            self.assertFalse(self.verify(weak_proof)[0])

    def test_padding_is_bound(self):
        """3 bootstraps padded to 4: not a proof for 4 outputs (the last one repeated)."""
        params, evk, a_t, b_t, cts, _ = make_batch(*self.SHAPE, 3)
        proof, _ = br.prove_blind_rotation_batch(params, evk.bsk, cts, a_t, b_t, context=CTX)
        V = lambda c, **kw: br.verify_blind_rotation_batch(params, evk.bsk, c, proof, **{"batch": len(c), "context": CTX, **kw})
        self.assertTrue(V(cts)[0])
        self.assertFalse(V(cts + cts[-1:])[0])
        self.assertFalse(V(cts[:2])[0])
        # review A8: the verifier's own batch size and context; a failure is falsy
        self.assertFalse(V(cts, batch=len(cts) + 1))
        self.assertFalse(V(cts[:2], batch=len(cts)))
        self.assertFalse(V(cts, context=b"another-run-context-0001"))
        self.assertFalse(V(cts, context=b"short"))
        res = V(cts, context=b"another-run-context-0001")
        self.assertIs(bool(res), False)
        self.assertEqual(tuple(res), (False, None))
        self.assertIs(bool(V(cts)), True)
        # review A11: a LogUp challenge equal to a public table value is refused by both sides
        geo = br.Geometry(params, len(cts))
        half = 1 << (geo.Bg - 1)
        for v, pole in ((0, True), (half, True), (P - half, True), (half + 1, False), (P - half - 1, False)):
            self.assertIs(geo.alpha_is_pole(np.array([v, 0], dtype=U64)), pole, v)
        self.assertFalse(geo.alpha_is_pole(np.array([3, 1], dtype=U64)))
        real_chal, calls = br.chal, []

        def pole_first(tr):
            calls.append(1)
            return np.array([3, 0], dtype=U64) if len(calls) == 1 else real_chal(tr)
        br.chal = pole_first
        try:
            self.assertFalse(V(cts))
            self.assertEqual(br.LAST_FAIL, "range")
            calls.clear()
            with self.assertRaises(ValueError):
                br.prove_blind_rotation_batch(params, evk.bsk, cts, a_t, b_t, context=CTX)
        finally:
            br.chal = real_chal
        with self.assertRaises(TypeError):                         # batch and context are required
            br.verify_blind_rotation_batch(params, evk.bsk, cts, proof)
        with self.assertRaises(ValueError):
            br.prove_blind_rotation_batch(params, evk.bsk, cts, a_t, b_t, context=b"")

    def test_tampered_proof(self):
        proof, _ = self.prove()
        arrays = sorted(k for k, v in proof.items() if isinstance(v, np.ndarray))
        blobs = sorted(k for k, v in proof.items() if isinstance(v, bytes) and len(v) != 32)
        roots = sorted(k for k, v in proof.items() if isinstance(v, bytes) and len(v) == 32)
        self.assertEqual(len(arrays) + len(blobs) + len(roots), len(proof))
        self.assertGreaterEqual(len(arrays), 8)
        for key in arrays:
            n = proof[key].size
            for pos in sorted(set([0, n - 1, n // 2] + list(range(0, n, max(1, n // 6))))):
                bad = dict(proof)
                bad[key] = proof[key].copy()
                bump(bad[key].reshape(-1), pos)
                self.assertFalse(self.verify(bad)[0], (key, pos))
                self.assertFalse(str(br.LAST_FAIL).startswith("exception"), br.LAST_FAIL)
            bad = dict(proof)
            bad[key] = proof[key].copy()
            bad[key].reshape(-1)[0] = U64(P)                    # non-canonical
            self.assertFalse(self.verify(bad)[0], key)
            self.assertEqual(br.LAST_FAIL, "shape")
            bad[key] = proof[key][..., :1]                      # wrong shape
            self.assertFalse(self.verify(bad)[0], key)
            self.assertEqual(br.LAST_FAIL, "shape")
            bad[key] = np.concatenate([proof[key], proof[key]])
            self.assertFalse(self.verify(bad)[0], key)
        # missing / extra entries, swapped roots and openings
        bad = dict(proof)
        del bad["v_m"]
        self.assertFalse(self.verify(bad)[0])
        bad = dict(proof, extra=1)
        self.assertFalse(self.verify(bad)[0])
        if "comH" in proof:
            bad = dict(proof, com=proof["comH"], comH=proof["com"])
            self.assertFalse(self.verify(bad)[0])
            bad = dict(proof, open1=proof["openH"], openH=proof["open1"])
            self.assertFalse(self.verify(bad)[0])
        # tampered openings: byte flips all over both serialised opening proofs
        for key in blobs:
            data = proof[key]
            self.assertIs(type(data), bytes)
            for pos in sorted(set([0, 1, 7, 8, len(data) - 1, len(data) - 9] + list(range(0, len(data), max(1, len(data) // 29))))):
                bad = dict(proof)
                bad[key] = data[:pos] + bytes([data[pos] ^ 1]) + data[pos + 1:]
                self.assertFalse(self.verify(bad)[0], (key, pos))
                self.assertEqual(br.LAST_FAIL, key, (key, pos))
            for cut in (data[:-1], data + b"\x00", data[:len(data) // 2], b""):
                self.assertFalse(self.verify(dict(proof, **{key: cut}))[0])
                self.assertEqual(br.LAST_FAIL, key)
        for key in roots:
            root = proof[key]
            self.assertFalse(self.verify(dict(proof, **{key: bytes([root[0] ^ 1]) + root[1:]}))[0])
            self.assertFalse(self.verify(dict(proof, **{key: root[:31]}))[0])
            self.assertFalse(self.verify(dict(proof, **{key: root + b"\x00"}))[0])

    def test_dishonest_python_objects(self):
        """The verifier only accepts exact builtin types and plain uint64 arrays (zkprobe.canon):
        subclasses that misreport themselves, live prover objects and foreign types are rejected."""
        params, evk, a_t, b_t, cts, _ = self.inst
        proof, hp = self.prove()
        self.assertTrue(self.verify(proof)[0])

        class LyingInt(int):                         # compares equal to anything
            def __eq__(self, other):
                return True
            __hash__ = int.__hash__

        class ShortList(list):                       # len() says 2, iteration yields 1 element
            def __iter__(self):
                return iter(list.__getitem__(self, slice(0, 1)))

        class Bytes2(bytes):
            pass

        class Dict2(dict):
            pass

        class Arr2(np.ndarray):
            pass

        def canon_rejected(ok):
            self.assertFalse(ok)
            self.assertIn("CanonError", str(br.LAST_FAIL))

        canon_rejected(self.verify(Dict2(proof))[0])
        canon_rejected(self.verify(dict(proof, com=Bytes2(proof["com"])))[0])
        canon_rejected(self.verify(dict(proof, open1=Bytes2(proof["open1"])))[0])
        canon_rejected(self.verify(dict(proof, v_m=proof["v_m"].view(Arr2)))[0])
        canon_rejected(self.verify(dict(proof, v_m=proof["v_m"].astype(object)))[0])
        canon_rejected(self.verify(dict(proof, v_cur=LyingInt(5)))[0])
        canon_rejected(self.verify(dict(proof, mono_msgs=ShortList([proof["mono_msgs"], 0])))[0])
        canon_rejected(self.verify(dict(proof, v_D=(lambda: 0)))[0])
        # well-typed but wrong kinds of values are plain shape rejections
        for key, val in (("v_cur", 5), ("v_D", [proof["v_D"]]), ("com", proof["v_m"]), ("open1", proof["v_m"]),
                         ("main_msgs", proof["main_msgs"].astype(np.int64)), ("v_m", proof["v_m"].tolist())):
            self.assertFalse(self.verify(dict(proof, **{key: val}))[0], key)
            self.assertFalse(str(br.LAST_FAIL).startswith("exception: CanonError"), key)
        # live PCS objects (the pre-canon proof format) are not accepted as openings / commitments
        live = br.PCS.from_bytes(proof["open1"], br.Geometry(params, self.COUNT).k1, br.default_pcs_params())
        self.assertFalse(self.verify(dict(proof, open1=live))[0])
        self.assertFalse(self.verify(dict(proof, com=hp.commitment))[0])
        # prover-supplied public outputs go through the same filter
        canon_rejected(self.verify(proof, cts=ShortList(cts))[0])
        canon_rejected(self.verify(proof, cts=[cts[0], (cts[1].a, LyingInt(int(cts[1].b)))])[0])
        canon_rejected(self.verify(proof, cts=[cts[0], (cts[1].a.view(Arr2), cts[1].b)])[0])
        self.assertTrue(self.verify(proof, cts=[(c.a, int(c.b)) for c in cts])[0])     # plain tuples are fine
        self.assertTrue(self.verify(proof, cts=tuple(cts))[0])


class TestCheatingWitness(ProofCase):
    """A prover running the honest algorithm on a corrupted witness (corruption in batch
    element 1 unless stated): the first argument that sees it must fail."""

    def test_digit(self):
        def f(D, ACC, MONO):
            bump(D, (1, 3, 1, 2, 17))
        print("digit ->", self.rejected(("main",), tamper=f))

    def test_acc(self):
        def f(D, ACC, MONO):
            bump(ACC, (1, 2, 0, 9))
        print("acc ->", self.rejected(("main",), tamper=f))

    def test_acc_initial_mask(self):
        def f(D, ACC, MONO):          # B0: nonzero mask in the initial accumulator
            ACC[1, 0, 0, 0] = 1
        print("acc initial ->", self.rejected(("main", "open1"), tamper=f))

    def test_acc_final_body(self):
        def f(D, ACC, MONO):          # B1: body of the final accumulator
            bump(ACC, (1, self.inst[0].n_s, 1, 3))
        print("acc final body ->", self.rejected(("main", "open1"), tamper=f))

    def test_mono(self):
        def f(D, ACC, MONO):          # move the monomial of step 1
            MONO[1, 1] = np.roll(MONO[1, 1], 1)
        print("mono ->", self.rejected(("main",), tamper=f))

    def test_mono_b(self):
        def f(D, ACC, MONO):          # initial monomial X^{-b}: only B0 links it to ACC
            n_p = MONO.shape[1] // 2
            MONO[1, n_p] = np.roll(MONO[1, n_p], 1)
        print("mono_b ->", self.rejected(("open1",), tamper=f))

    def test_mono_not_monomial(self):
        def f(D, ACC, MONO):          # padded slice (unused by Z1/Z2/B0) with value 2: only (M) sees it
            MONO[1, -1, 0] = 2
        self.rejected(("mono",), tamper=f)

        def f2(D, ACC, MONO):         # two nonzero entries in a padded slice
            MONO[0, -1, 1] = 1
        self.rejected(("mono",), tamper=f2)

        def f3(D, ACC, MONO):         # an all-zero slice
            MONO[1, -2, 0] = 0
        self.rejected(("mono",), tamper=f3)

        def f4(D, ACC, MONO):         # -1 instead of 1 in a padded slice is a valid signed monomial
            MONO[1, -1, 0] = P - 1
        proof, _ = self.prove(tamper=f4)
        self.assertTrue(self.verify(proof)[0], br.LAST_FAIL)

    def test_range(self):
        params = self.inst[0]
        B = 1 << params.bsk_base_log2
        n_p = 8
        self.assertGreater(n_p, params.n_s)

        def f(D, ACC, MONO):          # padded step: digits (B, -1) recompose to 0, so Z1/Z2 still hold
            D[1, n_p - 1, 0, 0, 5] = B
            D[1, n_p - 1, 0, 1, 5] = P - 1
        print("range ->", self.rejected(("open1",), tamper=f))

        def f1(D, ACC, MONO):         # same on the negative side, other batch element: (-B, +1)
            D[0, n_p - 1, 1, 0, 3] = P - B
            D[0, n_p - 1, 1, 1, 3] = 1
        self.rejected(("open1",), tamper=f1)

        def f1b(D, ACC, MONO):        # one unit outside the range, in a real step (Z1 breaks too)
            D[0, 1, 1, 0, 0] = B // 2 + 1
        self.rejected(("main",), tamper=f1b)

        def f2(D, ACC, MONO):         # in range but breaks Z1 (nonzero recomposition in a padded step)
            D[1, n_p - 1, 0, 0, 5] = P - B // 2
            D[1, n_p - 1, 0, 0, 6] = B // 2
        self.rejected(("main",), tamper=f2)

    def test_wrong_multiplicities(self):
        saved = hooks.digit_counts

        def bad_counts(D, lb):
            out = saved(D, lb).copy()
            out[3] = (int(out[3]) + 1) % P
            out[4] = (int(out[4]) - 1) % P
            return out
        hooks.digit_counts = bad_counts
        try:
            self.rejected(("open1",))
        finally:
            hooks.digit_counts = saved

    def test_wrong_logup_helper(self):
        """A wrong helper (committed H, or a wrong layer of the GKR fraction tree)."""
        name = "inv_h" if self.LOGUP == "commit" else "gkr_layer"
        saved = getattr(hooks, name)
        calls = [0]

        def bad(*args):
            out = saved(*args)
            calls[0] += 1
            if name == "inv_h":
                out = out.copy()
                bump(out, (5, 0))
                return out
            if calls[0] == 3:                        # third layer from the leaves: wrong numerators
                p2 = out[0].copy()
                bump(p2, (1, 0))
                return p2, out[1]
            return out
        setattr(hooks, name, bad)
        try:
            self.rejected(("range",))
        finally:
            setattr(hooks, name, saved)
        self.assertGreater(calls[0], 0)

    def test_swapped_witness(self):
        """Cross-batch mix-up on the prover side: witness of bootstrap 0 and 1 exchanged."""
        params, evk, a_t, b_t, cts, _ = self.inst
        self.rejected(("open1",), a_t=a_t[::-1].copy(), b_t=b_t[::-1])
        # consistent swap of inputs AND outputs is a valid (different) statement
        proof, _ = self.prove(a_t=a_t[::-1].copy(), b_t=b_t[::-1], cts=cts[::-1])
        self.assertTrue(self.verify(proof, cts=cts[::-1])[0])
        self.assertFalse(self.verify(proof)[0])


class TestAfterTheFact(ProofCase):
    """The sumchecks are run on a consistent witness but a DIFFERENT table is committed: the
    openings (or the arguments that run on the committed table) must reject."""

    def test_after_the_fact(self):
        def nothing(D, ACC, MONO):
            pass

        def digit(D, ACC, MONO):
            D[0, 3, 1, 2, 17] = (int(D[0, 3, 1, 2, 17]) + 1) % P if int(D[0, 3, 1, 2, 17]) < 5 else 0

        def acc(D, ACC, MONO):
            bump(ACC, (1, 2, 0, 9))

        def acc_next_only(D, ACC, MONO):      # slice n_p: only seen through the shifted weights
            ACC[1, MONO.shape[1] // 2, 1, 4] = 5

        def acc_unused(D, ACC, MONO):         # slices > n_p are committed but no claim reads them
            ACC[1, -1, 1, 4] = 5

        def mono(D, ACC, MONO):
            MONO[1, 1] = np.roll(MONO[1, 1], 1)

        def mono_b(D, ACC, MONO):
            n_p = MONO.shape[1] // 2
            MONO[0, n_p] = np.roll(MONO[0, n_p], 1)

        proof, _ = self.prove(commit_tamper=nothing)
        self.assertTrue(self.verify(proof)[0], br.LAST_FAIL)
        proof, _ = self.prove(commit_tamper=acc_unused)
        self.assertTrue(self.verify(proof)[0], br.LAST_FAIL)   # documented: unused slices are unconstrained
        for fn in (digit, acc, acc_next_only, mono, mono_b):
            stage = self.rejected(("open1",), commit_tamper=fn)
            print("after the fact %s -> %s" % (fn.__name__, stage))

    def test_b1_isolated(self):
        """Honest chain, but the prover claims (and binds the transcript to) a wrong ct_bit."""
        params, evk, a_t, b_t, cts, _ = self.inst
        a2 = cts[1].a.copy()
        bump(a2, 7)
        for ct2 in (tfhe.LweCt(a2, cts[1].b), tfhe.LweCt(cts[1].a, U64((int(cts[1].b) + 1) % P))):
            self.rejected(("open1",), cts=[cts[0], ct2])

    def test_b0_isolated(self):
        """Fully consistent chain (Z1, Z2, B1 hold) started from X^{-b'} TV with b' != b, while
        MONO's extra slice says X^{-b}: only B0 can reject."""
        params, evk, a_t, b_t, cts, _ = self.inst
        b2 = list(b_t)
        b2[1] = (b_t[1] + 3) % (2 * params.N)
        ct2 = list(cts)
        ct2[1] = tfhe.sample_extract(tfhe.blind_rotate(a_t[1], b2[1], evk, tfhe.SignTrace()))
        D, ACC, MONO = hooks.witness_tables(params, evk.bsk, a_t, b2)
        MONO_claimed = hooks.mono_table(params.N, params.n_s, a_t, b_t)
        proof, _ = self.prove(cts=ct2, witness=(D, ACC, MONO_claimed))
        self.assertFalse(self.verify(proof, cts=ct2)[0])
        self.assertEqual(br.LAST_FAIL, "open1")
        proof, _ = self.prove(cts=ct2, witness=(D, ACC, MONO))
        self.assertTrue(self.verify(proof, cts=ct2)[0])


class TestPublicInputsCommit(TestPublicInputs):
    LOGUP = "commit"


class TestCheatingWitnessCommit(TestCheatingWitness):
    LOGUP = "commit"


class TestAfterTheFactCommit(TestAfterTheFact):
    LOGUP = "commit"


class TestHandOver(ProofCase):
    def test_linear_claims_on_mono(self):
        """A later proof makes its own linear claim on the MONO block of the commitment."""
        params, evk, a_t, b_t, cts, _ = self.inst
        proof, hp = self.prove()
        ok, hv = self.verify(proof)
        self.assertTrue(ok)
        self.assertIsNone(hv.state)
        rng = np.random.default_rng(9)
        geo = br.Geometry(params, self.COUNT)
        N, rows = hv.N, hv.rows
        # weights: tau^(b, s) x (position c), the shape of the glue proof's K4 functional
        tau = rand_ext(rng, hv.batch * rows)
        pos = e_from_base(np.arange(N, dtype=U64))
        w = e_mul(tau[:, None, :], pos[None, :, :]).reshape(-1, 2)
        mono = hooks.mono_table(N, params.n_s, a_t, b_t).reshape(-1)
        claim = e_sum(e_mul_base(w, mono), 0)
        lv = hv.k_block - geo.lN

        def w_eval(r):
            return e_mul(mle_eval(pos, r[:geo.lN], base=False), mle_eval(tau, r[geo.lN:], base=False))
        self.assertEqual(lv, br._log2(hv.batch * rows))
        tp = Transcript(b"later")
        tp.absorb("com", hp.commitment.to_bytes())
        opening = br.open_mono(hp, w, claim, tp, weights_id=WID)
        mk = lambda: (lambda t: (t.absorb("com", hv.commitment.to_bytes()), t)[1])(Transcript(b"later"))
        self.assertIs(type(opening), bytes)
        self.assertTrue(br.verify_mono(hv, claim, opening, mk(), w_eval, weights_id=WID))
        self.assertFalse(br.verify_mono(hv, e_add(claim, E(1)), opening, mk(), w_eval, weights_id=WID))
        self.assertFalse(br.verify_mono(hv, claim, opening[:-8], mk(), w_eval, weights_id=WID))
        self.assertFalse(br.verify_mono(hv, claim, opening[:40] + bytes([opening[40] ^ 1]) + opening[41:], mk(), w_eval, weights_id=WID))
        self.assertFalse(br.verify_mono(hv, claim.tolist(), opening, mk(), w_eval, weights_id=WID))
        self.assertFalse(br.verify_mono(hv, claim, opening, Transcript(b"later"), w_eval, weights_id=WID))   # transcript not bound
        self.assertFalse(br.verify_mono(hv, claim, opening, mk(), lambda r: e_add(w_eval(r), E(1)), weights_id=WID))
        self.assertFalse(br.verify_mono(hv, claim, opening, mk(), w_eval, weights_id=b"other-weights"))   # review A8
        self.assertFalse(br.verify_mono(hv, claim, opening, mk(), w_eval, weights_id=b""))
        other = copy.copy(hv)
        other.offset = geo.blocks["ACC"][0]              # same size class? only if it fits
        if other.offset % (1 << hv.k_block) == 0:
            self.assertFalse(br.verify_mono(other, claim, opening, mk(), w_eval, weights_id=WID))
        self.assertTrue(br.check_mono(params, hp, a_t, b_t, hp.state.table))
        a_bad = a_t.copy()
        a_bad[1, 2] = (a_bad[1, 2] + 1) % (2 * params.N)
        self.assertFalse(br.check_mono(params, hp, a_bad, b_t, hp.state.table))


# ============================================================================ GPU (pod only)
@unittest.skipUnless(GPU, "pass --gpu on a machine with CuPy and a CUDA device")
class TestGpu(unittest.TestCase):
    def test_hooks(self):
        import cupy as cp
        from zkprobe.pbsproof_c import gpu
        for name, fn in gpu.GPU_HOOKS.items():
            kw = {"witness_cases": ((1024, 3, 8, 8, 2), (2048, 2, 16, 4, 1), (64, 5, 16, 4, 2))} \
                if name == "witness_tables" else {}
            n = hooks.check_hook(name, fn, to_xp=cp.asarray, sizes=(2, 8, 64, 1024, 1 << 15), **kw)
            print("gpu hook %-16s ok (%d cases)" % (name, n))
        # the reference implementations themselves on CuPy arrays (generic path)
        for name in hooks.HOOKS:
            if name != "witness_tables":
                hooks.check_hook(name, hooks.reference(name), to_xp=cp.asarray)

    def test_identical_proofs(self):
        """numpy reference == reference hooks on CuPy == gpu.py hooks == fused kernels, byte for byte."""
        import cupy as cp
        from zkprobe.pbsproof_c import gpu
        from zkprobe.pbsproof_c.bench import proof_digest
        cases = (((64, 6, 16, 4), 2, "gkr"), ((1024, 4, 8, 8), 2, "gkr"), ((1024, 4, 8, 8), 2, "commit"),
                 ((1024, 3, 8, 8), 1, "gkr"), ((2048, 2, 16, 4), 3, "gkr"), ((1024, 5, 6, 11), 4, "gkr"),
                 ((2048, 2, 16, 4), 1, "commit"))
        for shape, count, mode in cases:
            params, evk, a_t, b_t, cts, _ = make_batch(*shape, count)
            args = (params, evk.bsk, cts, a_t, b_t)
            p_cpu, _ = br.prove_blind_rotation_batch(*args, logup=mode, context=CTX)
            p_gen, _ = br.prove_blind_rotation_batch(*args, xp=cp, logup=mode, context=CTX)
            with gpu.installed():
                p_gpu, _ = br.prove_blind_rotation_batch(*args, xp=cp, logup=mode, context=CTX)
            with gpu.fused():
                p_fus, _ = br.prove_blind_rotation_batch(*args, xp=cp, logup=mode, context=CTX)
            d = [proof_digest(p) for p in (p_cpu, p_gen, p_gpu, p_fus)]
            print("N=%d n=%d B=2^%d L=%d batch=%d %s: cpu %s  cupy-generic %s  cupy+kernels %s  fused %s"
                  % (shape + (count, mode, d[0][:12], d[1][:12], d[2][:12], d[3][:12])))
            self.assertEqual(d[0], d[1])
            self.assertEqual(d[0], d[2])
            self.assertEqual(d[0], d[3])
            self.assertTrue(br.verify_blind_rotation_batch(params, evk.bsk, cts, p_fus, logup=mode, batch=len(cts), context=CTX)[0])

    def test_fused_hooks(self):
        """The fused kernels of zkprobe/cuda/sc_kernels.py against the reference, hook by hook."""
        import cupy as cp
        from zkprobe.pbsproof_c import gpu
        with gpu.fused():
            for name, fn in hooks.installed().items():
                kw = {"witness_cases": ((1024, 3, 8, 8, 2), (2048, 2, 16, 4, 1), (1024, 2, 6, 11, 2))} \
                    if name == "witness_tables" else {}
                n = hooks.check_hook(name, fn, to_xp=cp.asarray, sizes=(2, 8, 64, 1024, 1 << 15), **kw)
                print("fused hook %-16s ok (%d cases)" % (name, n))


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    for flag in ("--standin", "--gpu"):
        if flag in sys.argv:
            sys.argv.remove(flag)
    br.set_pcs("standin" if STANDIN else "basefold")
    print("PCS:", br.PCS.__name__)
    t0 = time.time()
    prog = unittest.main(exit=False, verbosity=1)
    res = prog.result
    print("%s: %d tests, %d failures, %d errors, %d skipped, %.1fs" % (
        "OK" if res.wasSuccessful() else "FAILED", res.testsRun, len(res.failures), len(res.errors),
        len(res.skipped), time.time() - t0))
    sys.exit(0 if res.wasSuccessful() else 1)
