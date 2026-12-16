"""Prover and verifier of the chain (protocol: package docstring, zkprobe/chain_c/__init__.py)."""
import copy
import dataclasses
import hashlib
import time
from dataclasses import dataclass

import numpy as np

from .. import lwe
from ..claims import EvalClaim
from ..errors import VerificationError, vcanon, vcanon_all
from ..field import (P, to_np, mul, sub, neg, sqr, fsum, e_add, e_sub, e_mul, e_mul_base, e_from_base, e_sum,
                     e_inv)
from ..mle import mle_eval
from ..transcript import Transcript
from ..threshold import _gl as tgl
from ..pbsproof_c import blindrot as br, hooks
from ..pbsproof_c.sc import E, chal, sc_prove, sc_verify, eq_eval
from . import witness as W
from .layout import Layout

U64 = np.uint64
DOMAIN = b"zkprobe/chain_c/v1"
MIN_NONCE_BYTES = 16
MIN_BINDING_BYTES = 16
N_GLUE = 12          # c_bits, c_k1, c_k2, c_lo, c_hi, c_r0, c_r1, c_k4, c_hl, c_act, c_w0, c_w1
ACT_MODES = ("committed", "virtual")
PROOF_KEYS = ("com", "main_msgs", "v_cur", "v_next", "v_mono", "v_D", "hl_v", "act_msgs", "act_y", "v4",
              "mono_msgs", "v_m", "bits_msgs", "v_bits", "gkr_root", "gkr_msgs", "gkr_vals", "open")
PCS = br.PCS


def worst_case_score(d, act_bits=8, w_bound=127):
    """Largest |<w, x>| for d entries in [-2^(act_bits-1), 2^(act_bits-1)) and |w| <= w_bound."""
    return int(d) * (1 << (int(act_bits) - 1)) * int(w_bound)


def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.digest()


def _arr_digest(a):
    a = np.ascontiguousarray(to_np(a), dtype="<u8")
    h = hashlib.sha256(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.digest()


# ----------------------------------------------------------------------------- public objects
@dataclass(frozen=True)
class ChainContext:
    """What Alice fixes for ONE batch of queries; absorbed FIRST into the transcript.
    nonce: fresh, at least 16 bytes.  batch: the number of queries she expects.  query_ids: one
    label per query (or empty).  binding: with virtual activations, the bytes that bind the
    activation polynomial (e.g. the digest of the commitments of the proof of inference), at
    least MIN_BINDING_BYTES long: both prover and verifier refuse a virtual-mode context without
    it, since an unbound activation claim does not constrain anything; with committed
    activations it is free-form."""
    nonce: bytes
    batch: int = 1
    model_id: str = ""
    layer_id: str = ""
    query_ids: tuple = ()
    binding: bytes = b""

    def check(self, virtual=False):
        if type(self.nonce) is not bytes or len(self.nonce) < MIN_NONCE_BYTES:
            raise VerificationError("chain: context nonce missing or shorter than %d bytes" % MIN_NONCE_BYTES)
        if type(self.batch) is not int or not 1 <= self.batch <= 1 << 16:
            raise VerificationError("chain: context batch size must be a positive integer")
        if type(self.model_id) is not str or type(self.layer_id) is not str or type(self.binding) is not bytes:
            raise VerificationError("chain: malformed context identifiers")
        if type(self.query_ids) is not tuple or any(type(q) is not bytes for q in self.query_ids) \
                or len(self.query_ids) not in (0, self.batch):
            raise VerificationError("chain: query_ids must be empty or one bytes label per query")
        if virtual and len(self.binding) < MIN_BINDING_BYTES:
            raise VerificationError("chain: virtual activations need ctx.binding (at least %d bytes, e.g. the "
                                    "digest of the proof-of-inference commitments)" % MIN_BINDING_BYTES)

    def to_bytes(self):
        parts = [b"zkprobe/ChainContext/v1", self.nonce, int(self.batch).to_bytes(8, "little"),
                 self.model_id.encode(), self.layer_id.encode(), self.binding,
                 len(self.query_ids).to_bytes(8, "little")] + list(self.query_ids)
        return b"".join(len(p).to_bytes(8, "little") + p for p in parts)


class ChainPublic:
    """The public material of a key epoch and the verifier's parameters.  Each party builds its
    OWN instance (the verifier never takes one from the prover): Alice's probe ciphertext
    (seed, b), her evaluation keys (KSK, BSK), score_max, the activation width act_bits, the
    bound w_bound on HER probe weights, the activation mode and the PCS parameters.

    A = None (safe): the probe matrix is expanded from pc.seed.  A given A is a TRUSTED cache of
    that expansion.  The SHA-256 digests of b, KSK and BSK are computed here, once."""

    def __init__(self, pc, evk, score_max, act_bits=8, w_bound=127, acts="committed", pcs_params=None, A=None,
                 input_error_bound=None, guard_bits=40):
        params = evk.params
        if acts not in ACT_MODES:
            raise ValueError("acts must be 'committed' or 'virtual'")
        if type(act_bits) is not int or type(w_bound) is not int or not 1 <= act_bits <= 16 or w_bound < 1:
            raise ValueError("bad act_bits / w_bound")
        if int(pc.n) != params.n or int(pc.delta_bits) != params.delta_log2:
            raise ValueError("probe and bootstrap parameters differ")
        self.params, self.evk = params, evk
        self.d, self.n = int(pc.d), int(pc.n)
        self.score_max, self.act_bits, self.w_bound, self.acts = int(score_max), act_bits, w_bound, acts
        self.committed = acts == "committed"
        # verifier policy for the wrap guard (not part of the statement, not absorbed): the bound
        # on the probe-encryption errors (lwe.LweParams().error_bound = ceil(6 * 3.2) = 20 by
        # default, the clipping of lwe.encrypt_probe) and the tail target in bits
        if input_error_bound is not None and (type(input_error_bound) is not int or input_error_bound < 0):
            raise ValueError("input_error_bound must be a nonnegative int (the key policy's error clipping)")
        if type(guard_bits) is not int or not 1 <= guard_bits <= 256:
            raise ValueError("guard_bits must be an int in [1, 256]")
        self.input_error_bound = lwe.LweParams().error_bound if input_error_bound is None else input_error_bound
        self.guard_bits = guard_bits
        self.kappa, self.shift = params.kappa(self.score_max), params.shift(self.score_max)
        self.seed = bytes(pc.seed)
        self.b_vec = np.ascontiguousarray(to_np(pc.b), dtype=U64)
        self.A = lwe.expand_matrix(self.seed, self.d, self.n) if A is None else np.ascontiguousarray(to_np(A))
        self.ksk = np.ascontiguousarray(evk.ksk, dtype=U64)
        self.bsk = np.ascontiguousarray(to_np(evk.bsk), dtype=U64)
        nrows = params.n * params.ks_levels
        if self.A.shape != (self.d, self.n) or self.A.dtype != U64 or self.b_vec.shape != (self.d,) \
                or self.ksk.shape != (nrows, params.n_s + 1) \
                or self.bsk.shape != (params.n_s, 2 * params.bsk_levels, 2, params.N):
            raise ValueError("public material has the wrong shape")
        for a in (self.A, self.b_vec, self.ksk, self.bsk):
            if bool((a >= U64(P)).any()):
                raise ValueError("non-canonical public material")
        self.Ab = np.ascontiguousarray(np.concatenate([self.A, self.b_vec[:, None]], axis=1))
        self.pp = br.default_pcs_params() if pcs_params is None else pcs_params
        self.b_hash, self.ksk_hash, self.bsk_hash = _arr_digest(self.b_vec), _arr_digest(self.ksk), br.bsk_digest(self.bsk)
        self.digest = _sha(DOMAIN, repr(dataclasses.astuple(params)).encode(),
                           repr((self.d, self.n, int(pc.delta_bits), self.score_max, self.kappa, self.shift,
                                 self.act_bits, self.w_bound, self.acts)).encode(),
                           self.seed, self.b_hash, self.ksk_hash, self.bsk_hash, repr(self.pp).encode())

    def input_noise_max(self):
        """Worst-case |<e, x>| of the linear ciphertext: d 2^(act_bits-1) input_error_bound."""
        return self.d * (1 << (self.act_bits - 1)) * self.input_error_bound

    def check_bounds(self):
        """Verifier: refuse a score_max below the worst-case score of the public bounds (a
        score outside [-score_max, score_max] can be misclassified silently), and refuse
        one without a guard margin at the wrap-around: every admissible score, after the
        worst input noise, must sit at least sqrt(2 guard_bits ln 2) sigma from the wrap
        (threshold.params.wrap_guard; sigma the conservative decision_sigma_bound).  A score_max
        equal to the worst-case score puts +score_max a fraction of a unit from the wrap;
        threshold.params.guarded_score_max gives one that passes.  The distance is computed
        from the kappa and shift the bootstrap actually applies (params.shift, including
        center_rounding=False), rounded down.

        This guards the wrap only.  Nothing forces individual scores away from the threshold:
        scores near 0 (0 and -1 are about half a score step from it) keep an error band, so the
        bit is the sign only up to the per-score figure of threshold.params.decision_error_bound
        (a model bound under the independent-rounding heuristic, not a proof)."""
        from ..threshold import params as tparams
        need = worst_case_score(self.d, self.act_bits, self.w_bound)
        if self.score_max < need:
            raise VerificationError("chain: score_max %d is below the worst-case score %d of the public "
                                    "bounds (a score outside the proven interval can be misclassified)" % (self.score_max, need))
        ok, det = tparams.wrap_guard(self.params, self.score_max, need, self.input_noise_max(), self.guard_bits)
        if not ok:
            raise VerificationError("chain: score_max %d leaves no guard margin at the wrap-around (%.3f units "
                                    "from the wrap, %.3f needed for 2^-%s); use threshold.params.guarded_score_max"
                                    % (self.score_max, det["to_wrap_units"], det["required_units"], self.guard_bits))

    def guarded(self):
        """The score_max the verifier would accept for these public bounds (smallest step found)."""
        from ..threshold import params as tparams
        return tparams.guarded_score_max(self.params, worst_case_score(self.d, self.act_bits, self.w_bound),
                                         self.input_noise_max(), self.guard_bits)

    def layout(self, count):
        return Layout(self.params, self.d, count, self.act_bits, self.committed)


class ProverKeys:
    """The public matrices on the prover's device (uploaded once per key epoch)."""

    def __init__(self, pub, xp=np):
        self.xp = xp
        self.Ab = xp.asarray(pub.Ab)
        self.ksk = xp.asarray(pub.ksk)
        self.bsk = xp.asarray(pub.bsk)


@dataclass
class ChainResult:
    """What an accepting verify_chain returns."""
    claim: EvalClaim          # X~(point) = value on the activation table [Bt, d_p] (b = high variables)
    discharged: bool          # True: checked against the chain's own commitment (committed activations);
    #                           False (virtual): STILL TO BE DISCHARGED by the proof of inference
    mono: object              # pbsproof_c.MonoHandle on the chain commitment (for later linear claims)
    commitment: object        # the verifier's commitment object of the one table


# ----------------------------------------------------------------------------- engines
def _rowcomb(engine):
    """(M (R, n) base, w (n, 2) E) -> (R, 2): the verifier's large public evaluations.
    engine: "numpy" (reference, one thread) or "native" (zkprobe/native C helper)."""
    if engine == "numpy":
        return hooks.reference("row_combine")
    if engine == "native":
        from .. import native
        return lambda M, w: native.row_combine(M, np.ascontiguousarray(w, dtype=U64))
    raise ValueError("unknown engine %r" % (engine,))


# ----------------------------------------------------------------------------- shared helpers
def _ev(ints):
    """List of python ints -> host E vector."""
    return e_from_base(np.array([int(v) % P for v in ints], dtype=U64))


def _eqt(r):
    return hooks.reference("eq_table")(np.asarray(r, dtype=U64), np)


def _scal(e, k):
    """E scalar times a python integer."""
    return e_mul_base(np.asarray(e, dtype=U64), U64(int(k) % P))


def _trunc(v, keep, size=None):
    """Host E vector with the entries from `keep` on set to zero (optionally resized)."""
    out = np.zeros((v.shape[0] if size is None else size, 2), dtype=U64)
    out[:keep] = v[:keep]
    return out


def _batch_inv(x):
    """Inverses of nonzero canonical base-field elements (host array) with ONE field inversion
    (product tree: about 3 multiplications per element)."""
    n = x.shape[0]
    m = 1 << max(0, (n - 1).bit_length())
    a = np.ones(m, dtype=U64)
    a[:n] = x
    levels = [a]
    while levels[-1].shape[0] > 1:
        v = levels[-1]
        levels.append(mul(v[0::2], v[1::2]))
    inv = np.array([pow(int(levels[-1][0]), P - 2, P)], dtype=U64)
    for v in reversed(levels[:-1]):
        nxt = np.empty_like(v)
        nxt[0::2] = mul(inv, v[1::2])
        nxt[1::2] = mul(inv, v[0::2])
        inv = nxt
    return inv[:n]


def _e_inv_batch(a):
    """field.e_inv for a host E vector (n, 2), by batch inversion of the norms."""
    a0, a1 = a[:, 0], a[:, 1]
    norm = sub(sqr(a0), mul(U64(7), sqr(a1)))
    if not bool(norm.all()):
        return e_inv(a)
    ni = _batch_inv(norm)
    return np.stack([mul(a0, ni), mul(neg(a1), ni)], axis=-1)


def _blind_terms(geo, pt, pt_m, z, alpha, c):
    """pbsproof_c's claims on its blocks (blindrot._t1_terms), with the 2 B_g inversions of the
    LogUp table side done by one batch inversion (0.4 s -> 10 ms for base 2^16).  The result is
    the same list; if the structure of _t1_terms ever changes, its own output is used."""
    g2 = copy.copy(geo)
    g2.digit_table = geo.digit_table[:2]
    terms, K = br._t1_terms(g2, pt, pt_m, z, alpha, c)
    name, coef, facs = terms[-1]
    tinv = _e_inv_batch(e_sub(np.asarray(alpha, dtype=U64)[None, :], e_from_base(geo.digit_table)))
    if name != "MULT" or len(facs) != 1 or facs[0][0] != "v" or not np.array_equal(facs[0][1], tinv[:2]):
        return br._t1_terms(geo, pt, pt_m, z, alpha, c)
    terms[-1] = (name, coef, [("v", tinv)])
    return terms, K


def _statement(tr, pub, ctx, L, ct_a, ct_b):
    tr.absorb("chain/context", ctx.to_bytes())                    # nonce, batch, ids, binding: first
    tr.absorb("chain/public", pub.digest)
    tr.absorb("chain/layout", L.fingerprint())
    br._statement(tr, L.geo, pub.bsk_hash, ct_a, ct_b, pub.pp, "gkr")


def _tau_rows(L, ut):
    """Row weights of the exponent link on the MONO slices of one query: slice i < n_s <- ut[i],
    slice n_p (initial monomial) <- ut[n_s], zero elsewhere."""
    out = np.zeros((L.mono_rows, 2), dtype=U64)
    out[:L.n_s] = ut[:L.n_s]
    out[L.init_row] = ut[L.n_s]
    return out


def glue_terms(L, pub, ch, kvec, cg, vals):
    """The linear claims of the glue on the committed table, merged with the coefficients cg.
    ch: challenges (rho_g, rho_bh, rho_i, rho_t, rho_bg, r_act, z_bits); kvec: host E
    (n * Lk, 2) = KSK . ut (the key-switching key contracted with the row weights); vals: the
    prover's values hl_v, act_y, v4, v_bits.  Returns (terms in the format of
    pbsproof_c.blindrot.build_weights, right-hand side E scalar).  Host numpy only; used
    identically by the prover and the verifier."""
    c_bits, c_k1, c_k2, c_lo, c_hi, c_r0, c_r1, c_k4, c_hl, c_act, c_w0, c_w1 = cg
    n, n_s, N = L.n, L.n_s, L.N
    pat = {k: _ev(v) for k, v in L.patterns().items()}
    wjk, gad, off = L.digit_tables()
    wjk = np.array(wjk, dtype=U64)                                  # (Lk_p, DW_p), entries < 2^16
    gad = _ev(gad)
    offv = np.array(off + [0] * (L.Lkp - L.Lk), dtype=U64)
    wi = _trunc(_eqt(ch["rho_i"]), n)                               # K1 row weights, (n_b, 2)
    ut = _trunc(_eqt(ch["rho_t"]), n_s + 1)                         # coordinate row weights, (T_p, 2)
    ut_lo = _trunc(ut, n_s)
    ut_e = np.zeros_like(ut)
    ut_e[n_s] = ut[n_s]
    sum_wi, sum_ut, ut_ns = e_sum(wi, 0), e_sum(ut, 0), ut[n_s]
    kv = np.zeros((L.nb, L.Lkp, 2), dtype=U64)
    kv[:n, :L.Lk] = np.asarray(kvec, dtype=U64).reshape(n, L.Lk, 2)
    off_kv = e_sum(e_mul_base(kv, offv[None, :]).reshape(-1, 2), 0)        # sum_ij kv[i, j] off[j]
    # BD: ((i, j, k), b); the weight of bit k of digit (i, j) is (c_k1 wi[i] B^j + c_k2 kv[i, j]) wjk[j, k]
    kv_all = e_add(e_mul(e_mul(wi[:, None, :], gad[None, :, :]), c_k1), e_mul(kv, c_k2))
    bd_w = e_mul_base(kv_all[:, :, None, :], wjk[None, :, :]).reshape(-1, 2)
    # canonicity W < p (W0, W1): bit k of digit (i, j) also carries wi[i] (c_w0 lo_w + c_w1 hi_w)[j, k]
    lo_w, hi_w = L.canon_tables()
    wpat = e_add(e_mul(_ev([v for row in lo_w for v in row]), c_w0),
                 e_mul(_ev([v for row in hi_w for v in row]), c_w1))                # (Lk_p DW_p, 2)
    bd_w = e_add(bd_w, e_mul(wi[:, None, :], wpat[None, :, :]).reshape(-1, 2))
    spat = e_add(e_mul(_ev([1 << k for k in range(32)] + [0] * 32), c_w0),
                 e_mul(_ev([0] * 32 + [1 << k for k in range(32)]), c_w1))          # (64, 2)
    be_w = e_mul(wi, e_add(_scal(c_w0, -(1 << 32)), c_w1))                           # (n_b, 2)
    # CT: K1 reads a_i, K2 reads b_out
    ctw = np.zeros((L.n1, 2), dtype=U64)
    ctw[:n] = e_mul(wi[:n], _scal(c_k1, -pub.kappa))
    ctw[n] = e_mul(ut_ns, _scal(c_k2, -pub.kappa))
    # BC: (slot, t, b)
    pat_all = e_mul(pat["X"], c_k2)
    for name, c in (("lo", c_lo), ("hi", c_hi), ("r0", c_r0), ("r1", c_r1)):
        pat_all = e_add(pat_all, e_mul(pat[name], c))
    pat_b = e_sub(e_mul_base(pat["Z"], U64(2 * N)), pat["Q"])
    one = E(1)
    eb = ("e", ch["rho_bg"])
    terms = [
        ("BITS", c_bits, [("e", ch["z_bits"])]),
        ("BD", one, [("v", bd_w), eb]),
        ("CT", one, [("v", ctw), eb]),
        ("CT", c_hl, [("e", ch["rho_g"]), ("e", ch["rho_bh"])]),
        ("BC", one, [("v", pat_all), ("v", ut), eb]),
        ("BC", c_k4, [("v", pat["Q"]), ("v", ut_lo), eb]),
        ("BC", c_k4, [("v", pat_b), ("v", ut_e), eb]),
        ("BS", one, [("v", spat), ("v", wi), eb]),
        ("BE", one, [("v", be_w), eb]),
    ]
    rhs = e_mul(c_bits, vals["v_bits"])
    rhs = e_add(rhs, e_mul(c_k1, _scal(sum_wi, L.digit_offset())))
    rhs = e_add(rhs, e_mul(c_k2, e_add(off_kv, _scal(ut_ns, pub.shift))))
    rhs = e_add(rhs, e_mul(c_lo, _scal(sum_ut, -L.K_LO)))
    rhs = e_add(rhs, e_mul(c_hi, _scal(sum_ut, -L.K_HI)))
    rhs = e_add(rhs, e_mul(c_r0, _scal(sum_ut, -L.K_R0)))
    rhs = e_add(rhs, e_mul(c_r1, _scal(sum_ut, -L.K_R1)))
    rhs = e_add(rhs, e_mul(c_k4, e_add(vals["v4"], _scal(sum_ut, N // 2))))
    rhs = e_add(rhs, e_mul(c_hl, vals["hl_v"]))
    rhs = e_add(rhs, e_mul(c_w1, _scal(sum_wi, (1 << 32) - 1)))
    if L.committed:
        r_i, r_b = ch["r_act"][:L.ld], ch["r_act"][L.ld:]
        eqd = _trunc(_eqt(r_i), L.d)
        pw = _ev([1 << k for k in range(L.ab)] + [0] * (L.abp - L.ab))
        terms.append(("BX", c_act, [("v", pw), ("v", eqd), ("e", r_b)]))
        rhs = e_add(rhs, e_mul(c_act, e_add(vals["act_y"], _scal(e_sum(eqd, 0), 1 << (L.ab - 1)))))
    return terms, rhs


def _add_terms(Wt, L, terms, xp):
    """Add tensor terms into the weight table (terms may overlap: BITS contains BD, BC, BX)."""
    for name, coef, facs in terms:
        off, s = L.blocks[name]
        assert sum(br._fac_vars(f) for f in facs) == s, (name, s)
        kind, data = facs[0]
        lo = hooks.eq_table(data, xp) if kind == "e" else xp.asarray(np.asarray(data, dtype=U64))
        hi = br._kron_host([br._fac_vec(f) for f in facs[1:]]) if len(facs) > 1 else E(1)[None, :]
        hi = e_mul(hi, np.asarray(coef, dtype=U64)[None, :])
        part = hooks.tensor_ext(xp.asarray(hi), lo)
        Wt[off:off + (1 << s)] = e_add(Wt[off:off + (1 << s)], part)
        del part


def _mono_final(L, ch, v_m, pt_m):
    """Value the (M) + exponent-link sumcheck must end on, from v_m = MONO~(pt_m)."""
    geo = L.geo
    lN, ln1 = geo.lN, geo.ln + 1
    v2 = e_mul(v_m, v_m)
    out = e_mul(eq_eval(ch["rho_m"], pt_m), e_sub(e_mul(v2, v_m), v_m))
    out = e_add(out, e_mul(ch["beta"], e_mul(eq_eval(ch["sig"], pt_m[lN:]), v2)))
    tau = e_mul(mle_eval(_tau_rows(L, _trunc(_eqt(ch["rho_t"]), L.n_s + 1)), pt_m[lN:lN + ln1], base=False),
                eq_eval(ch["rho_bg"], pt_m[lN + ln1:]))
    cc = E(0)
    for k in range(lN):                                   # MLE of the vector (0, 1, .., N - 1)
        cc = e_add(cc, _scal(pt_m[k], 1 << k))
    link = e_sub(e_mul(cc, v2), _scal(v_m, L.N // 2))
    return e_add(out, e_mul(ch["zeta"], e_mul(tau, link)))


# ----------------------------------------------------------------------------- prover
def _witness_tables(params, pub, pk, a_t, b_t, xp):
    """The blind rotations with capture (pbsproof_c hook).  With a GPU implementation installed
    the key already on the device is passed (no upload per proof); the numpy reference, which
    generic CuPy mode and unsupported ring sizes fall back to, needs the host copy."""
    if xp is not np and "witness_tables" in hooks.installed():
        try:
            return hooks.witness_tables(params, pk.bsk, a_t, b_t, xp)
        except TypeError:
            pass
    return hooks.witness_tables(params, pub.bsk, a_t, b_t, xp)


def prove_chain(pub, ctx, xs, xp=np, keys=None, timings=None, cheat=None, info=None):
    """Bob.  xs: the activations of the batch, signed integers (count, d) with count = ctx.batch.
    Runs the homomorphic computation (linear step, scale, key switch, modulus switch, blind
    rotation, extraction) with capture, then proves it.  Returns (ct_bits, proof): ct_bits is
    the list of the bit ciphertexts (tfhe.LweCt), proof a dict of uint64 arrays and bytes.

    xp: numpy (reference) or cupy (same proof bytes; install pbsproof_c.gpu.install_fused()
    first for the fused kernels).  keys: a ProverKeys(pub, xp) to reuse the uploaded matrices.
    info: optional dict that receives the activation claim, the prover's MonoHandle, the
    glue witness and the layout.
    cheat (tests only): dict with any of
      "out_of_range": True      commit out-of-range activations (non-bit top slot);
      "x_linear": xs'           activations used for the linear step and its sumcheck (the
                                committed bits stay those of xs);
      "ct": [(a, b), ..]        linear ciphertexts committed and bootstrapped instead of x^T [A | b];
      "glue": f(gw, L)          edit the glue witness (bits, a_t, b_t) before the blind rotation;
      "blind_exponents": (a, b) exponents the blind rotation runs on (the glue keeps its own);
      "commit_glue_mono": True  with blind_exponents: COMMIT the monomials of the glue's exponents;
      "tables": f(D, ACC, MONO) edit the blind-rotation witness before everything."""
    tm = {} if timings is None else timings
    cheat = cheat or {}
    ctx.check(virtual=not pub.committed)
    params = pub.params
    xs = np.asarray(xs)
    if xs.ndim != 2 or xs.shape != (ctx.batch, pub.d) or xs.dtype.kind not in "iu":
        raise ValueError("activations must be an integer array of shape (batch, d)")
    count = ctx.batch
    L = pub.layout(count)
    geo = L.geo
    N, n_s, Bt, lB = L.N, L.n_s, L.Bt, L.lB
    pp = pub.pp
    T0 = br._now(xp)
    pk = ProverKeys(pub, xp) if keys is None else keys

    def padb(a):                                           # pad the batch by repeating the last query
        a = np.asarray(a)
        return a if a.shape[0] == Bt else np.concatenate([a, np.repeat(a[-1:], Bt - a.shape[0], axis=0)])

    # ---- Bob's computation, steps 1-3 (with capture)
    x_lin = padb(cheat["x_linear"]).astype(np.int64) if "x_linear" in cheat else None
    gw = W.build_glue(pub, L, padb(xs.astype(np.int64)), pk, xp, x_lin=x_lin, ct=cheat.get("ct"),
                      allow_out_of_range=bool(cheat.get("out_of_range")))
    if "glue" in cheat:
        cheat["glue"](gw, L)
    T1 = br._now(xp)
    tm.update({"fhe_" + k: v for k, v in gw.tm.items()})
    # ---- blind rotations and extraction (with capture)
    a_t, b_t = gw.a_t, list(gw.b_t)
    if "blind_exponents" in cheat:
        a_t = padb(np.asarray(cheat["blind_exponents"][0], dtype=np.int64).reshape(-1, n_s))
        b_t = [int(v) for v in padb(np.asarray([int(v) for v in cheat["blind_exponents"][1]], dtype=np.int64))]
    D, ACC, MONO = _witness_tables(params, pub, pk, a_t, b_t, xp)
    if "tables" in cheat:
        cheat["tables"](D, ACC, MONO)
    MONOc = MONO
    if cheat.get("commit_glue_mono"):
        MONOc = xp.asarray(hooks.mono_table(N, n_s, gw.a_t, gw.b_t))
    T2 = br._now(xp)
    tm["fhe_blind_rotation"] = T2 - T1
    ct_all = W.extract(params, ACC)
    ct_bits = ct_all[:count]
    ct_a, ct_b = br._norm_cts(geo, ct_bits)
    T3 = br._now(xp)
    tm["fhe_extract"] = T3 - T2

    # ---- statement, the ONE table, its commitment
    tr = Transcript(DOMAIN)
    _statement(tr, pub, ctx, L, ct_a, ct_b)
    tab = xp.zeros(1 << L.k1, dtype=xp.uint64)
    parts = [("D", D), ("ACC", ACC), ("MONO", MONOc), ("MULT", hooks.digit_counts(D, geo.Bg)),
             ("BD", gw.bd), ("BC", gw.bc), ("BS", gw.bs), ("BE", gw.be), ("CT", gw.ct)] + ([("BX", gw.bx)] if L.committed else [])
    for name, arr in parts:
        off, s = L.blocks[name]
        tab[off:off + (1 << s)] = xp.asarray(arr).reshape(-1)
    T4 = br._now(xp)
    tm["table"] = T4 - T3
    com, st = PCS.commit(tab, pp, xp=xp)
    del tab
    tr.absorb("chain/com", com.to_bytes())
    T5 = br._now(xp, trim=True)
    tm["commit"] = T5 - T4
    proof = {"com": bytes(com.root)}

    # ---- blind rotation: main sumcheck (Z1, Z2)
    alpha = chal(tr)
    if geo.alpha_is_pole(alpha):
        raise ValueError("LogUp challenge equals a table value (probability (2^Bg + 1)/|E|): use another nonce")
    msgs, pt, vals = br._main_sumcheck(geo, xp, D, ACC, MONO, pk.bsk, tr, tm)
    proof["main_msgs"] = msgs
    proof.update(vals)
    tr.absorb("pbs/main/finals", np.concatenate([vals["v_cur"], vals["v_next"], vals["v_mono"],
                                                 vals["v_D"].reshape(-1)]))
    del ACC, MONO
    T6 = br._now(xp, trim=True)
    tm["br_main_sumcheck"] = T6 - T5

    # ---- linear step: sum_{b,i} eq(rho_bh, b) X[b, i] c[i] = v = <CT, eq(rho_g) x eq(rho_bh)>
    ch = {"rho_g": tr.challenge_ext_vec(L.ln1), "rho_bh": tr.challenge_ext_vec(lB)}
    g = _eqt(ch["rho_g"])[:L.n + 1]
    c = xp.zeros((L.dp, 2), dtype=xp.uint64)
    c[:L.d] = hooks.row_combine(pk.Ab, xp.asarray(g))
    CE = hooks.tensor_ext(xp.asarray(_eqt(ch["rho_bh"])), c)                 # index b * d_p + i
    xt = np.zeros((Bt, L.dp), dtype=U64)
    xt[:, :L.d] = tgl.from_signed(gw.x_lin)
    Xtab = xp.asarray(xt.reshape(-1))
    hl_v = np.asarray(to_np(PCS.inner_product(Xtab, CE)), dtype=U64)
    tr.absorb("chain/hl/v", hl_v)
    msgs_a, r_act, fin_a = sc_prove([CE, Xtab], [(0, [(None, (1,))])], 2, tr, "chain/act")
    act_y = fin_a[1]
    tr.absorb("chain/act/y", act_y)
    ch["r_act"] = r_act
    proof.update(hl_v=hl_v, act_msgs=msgs_a, act_y=act_y)
    del CE, Xtab, c
    T7 = br._now(xp, trim=True)
    tm["linear_proof"] = T7 - T6

    # ---- glue: row weights; exponent link + monomial well-formedness in one sumcheck on MONO
    ch.update(rho_i=tr.challenge_ext_vec(L.lnb), rho_t=tr.challenge_ext_vec(L.lT),
              rho_bg=tr.challenge_ext_vec(lB))
    ut = _trunc(_eqt(ch["rho_t"]), n_s + 1)
    kvec = np.asarray(to_np(hooks.row_combine(pk.ksk, xp.asarray(np.ascontiguousarray(ut[:n_s + 1])))), dtype=U64)
    tau_b = br._kron_host([_tau_rows(L, ut), _eqt(ch["rho_bg"])])            # index b * rows + s
    Mflat = MONOc.reshape(-1)
    Cc = xp.tile(xp.arange(N, dtype=xp.uint64), Bt * L.mono_rows)
    M2 = MONOc.reshape(-1, N)
    cs = xp.arange(N, dtype=xp.uint64)[None, :]
    rowval = fsum(sub(mul(cs, mul(M2, M2)), mul(M2, U64(N // 2))), axis=1)   # sum_c c m^2 - (N/2) m
    v4 = np.asarray(to_np(e_sum(e_mul_base(xp.asarray(tau_b), rowval), 0)), dtype=U64)
    del rowval, M2
    tr.absorb("chain/k4/v4", v4)
    ch.update(rho_m=tr.challenge_ext_vec(geo.kM), sig=tr.challenge_ext_vec(geo.kM - geo.lN),
              beta=chal(tr), zeta=chal(tr))
    tr.absorb("chain/mono/claim", e_add(ch["beta"], e_mul(ch["zeta"], v4)))
    eqs = xp.repeat(hooks.eq_table(ch["sig"], xp), N, axis=0)
    TAU = xp.repeat(xp.asarray(tau_b), N, axis=0)
    zl = e_mul(ch["zeta"], E(-(N // 2)))
    msgs_m, pt_m, fin_m = sc_prove(
        [hooks.eq_table(ch["rho_m"], xp), Mflat, eqs, TAU, Cc],
        [(0, [(None, (1, 1, 1)), (E(P - 1), (1,))]), (2, [(ch["beta"], (1, 1))]),
         (3, [(ch["zeta"], (4, 1, 1)), (zl, (1,))])], 4, tr, "chain/mono")
    del eqs, TAU, Cc, Mflat, MONOc
    v_m = fin_m[1]
    tr.absorb("chain/mono/final", v_m)
    proof.update(v4=v4, mono_msgs=msgs_m, v_m=v_m)
    T8 = br._now(xp, trim=True)
    tm["glue_mono_link"] = T8 - T7

    # ---- bit-ness of the whole BITS super-block
    rho_z = tr.challenge_ext_vec(L.kBITS)
    off, s = L.blocks["BITS"]
    tr.absorb("chain/bits/claim", E(0))
    msgs_b, z_bits, fin_b = sc_prove([hooks.eq_table(rho_z, xp), st.table[off:off + (1 << s)]],
                                     [(0, [(None, (1, 1)), (E(P - 1), (1,))])], 3, tr, "chain/bits")
    v_bits = fin_b[1]
    tr.absorb("chain/bits/final", v_bits)
    ch["z_bits"] = z_bits
    proof.update(bits_msgs=msgs_b, v_bits=v_bits)
    T9 = br._now(xp, trim=True)
    tm["glue_bits"] = T9 - T8

    # ---- blind rotation: range of every digit (LogUp as a GKR fraction sum)
    root, g_msgs, g_vals, z, S, v_D2 = br._gkr_prove(geo, xp, D.reshape(-1), alpha, tr, tm)
    proof.update(gkr_root=root, gkr_msgs=g_msgs, gkr_vals=g_vals)
    del D
    T10 = br._now(xp, trim=True)
    tm["br_range"] = T10 - T9

    # ---- ONE linear claim on the ONE commitment
    c_pbs = tr.challenge_ext_vec(br.N_FIXED_COEFS + 2 * geo.L)
    cg = tr.challenge_ext_vec(N_GLUE)
    bvals = {k: proof[k] for k in ("v_cur", "v_next", "v_mono", "v_D", "v_m")}
    bvals.update(v_D2=v_D2, S=S)
    terms_b, K = _blind_terms(geo, pt, pt_m, z, alpha, c_pbs)
    claim = br._t1_claim(geo, pt, c_pbs, bvals, ct_a, ct_b, K)
    terms_g, rhs_g = glue_terms(L, pub, ch, kvec, cg, proof)
    claim = e_add(claim, rhs_g)
    Wt = br.build_weights(geo, terms_b, L.k1, xp, block_of=L.blocks)
    _add_terms(Wt, L, terms_g, xp)
    T11 = br._now(xp)
    tm["weights"] = T11 - T10
    proof["open"] = br._open(st, Wt, claim, tr)
    del Wt
    T12 = br._now(xp, trim=True)
    tm["open"] = T12 - T11
    tm["fhe"] = T3 - T0
    tm["prove"] = T12 - T3
    tm["total"] = T12 - T0
    if info is not None:
        info.update(claim=EvalClaim("activations", r_act, act_y), layout=L, witness=gw, state=st,
                    mono=br.MonoHandle(com, L.k1, L.blocks["MONO"][0], L.blocks["MONO"][1], Bt,
                                       L.mono_rows, N, st), weights_terms=(terms_b, terms_g), claim_value=claim)
    return ct_bits, proof


# ----------------------------------------------------------------------------- verifier
class _Reject(Exception):
    pass


def _need(cond, stage):
    if not cond:
        raise _Reject(stage)


def verify_chain(pub, ctx, ct_bits, proof, engine="numpy", timings=None):
    """Alice.  pub: HER ChainPublic; ctx: HER ChainContext; ct_bits, proof: from Bob.
    Returns a ChainResult; raises VerificationError otherwise (the message names the stage).

    On success: for every query m < ctx.batch, ct_bits[m] is the sign bootstrap (for SOME
    in-range digit decompositions, exact modulus switch) of the homomorphic probe evaluation
    on activations X[m]; with committed activations every X[m, i] is in the act_bits range and
    X is the table bound by the chain commitment; with virtual activations X is whatever table
    satisfies the returned claim, which the proof of inference must discharge AND bound.
    engine: "numpy" or "native" for the three large public evaluations (probe matrix,
    key-switching key, bootstrapping key); the result does not depend on it."""
    try:
        return _verify(pub, ctx, ct_bits, proof, engine, {} if timings is None else timings)
    except VerificationError:
        raise
    except _Reject as exc:
        raise VerificationError("chain: rejected at stage '%s'" % (exc.args[0],)) from None
    except Exception as exc:                      # malformed objects must reject, not crash
        raise VerificationError("chain: malformed proof (%r)" % (exc,)) from None


def _verify(pub, ctx, ct_bits, proof, engine, tm):
    T0 = time.perf_counter()
    if type(pub) is not ChainPublic or type(ctx) is not ChainContext:
        raise VerificationError("chain: the verifier needs its own ChainPublic and ChainContext")
    ctx = vcanon(ctx, "context")
    ctx.check(virtual=not pub.committed)
    pub.check_bounds()
    rowcomb = _rowcomb(engine)
    # everything Bob sent is rebuilt from exact types before any use (zkprobe.canon)
    proof, ct_bits = vcanon_all(proof, ct_bits, what="chain proof or ciphertexts")
    _need(type(proof) is dict and len(proof) == len(PROOF_KEYS) and all(k in proof for k in PROOF_KEYS), "shape")
    _need(type(ct_bits) in (list, tuple) and len(ct_bits) == ctx.batch, "shape")
    L = pub.layout(ctx.batch)
    geo, pp = L.geo, pub.pp
    N, n_s, lB, Lv = L.N, L.n_s, L.lB, geo.L
    try:
        ct_a, ct_b = br._norm_cts(geo, ct_bits)
        com = br._make_com(proof["com"], L.k1, pp)
        cn = br._canon
        v_cur, v_next, v_mono, v_m, hl_v, act_y, v4, v_bits = (
            cn(proof[k], (2,)) for k in ("v_cur", "v_next", "v_mono", "v_m", "hl_v", "act_y", "v4", "v_bits"))
        v_D = cn(proof["v_D"], (2 * Lv, 2))
        main_msgs = cn(proof["main_msgs"], (geo.k_main, 4, 2))
        act_msgs = cn(proof["act_msgs"], (L.kX, 3, 2))
        mono_msgs = cn(proof["mono_msgs"], (geo.kM, 5, 2))
        bits_msgs = cn(proof["bits_msgs"], (L.kBITS, 4, 2))
        gkr_root = cn(proof["gkr_root"], (2, 2))
        gkr_msgs = cn(proof["gkr_msgs"], (geo.kD * (geo.kD - 1) // 2, 4, 2))
        gkr_vals = cn(proof["gkr_vals"], (geo.kD, 4, 2))
        if type(proof["open"]) is not bytes:
            raise ValueError("the opening must be a byte string")
    except ValueError:
        raise _Reject("shape") from None
    tr = Transcript(DOMAIN)
    _statement(tr, pub, ctx, L, ct_a, ct_b)
    tr.absorb("chain/com", com.to_bytes())
    T1 = time.perf_counter()
    tm["statement"] = T1 - T0

    # ---- blind rotation: main sumcheck
    alpha = chal(tr)
    _need(not geo.alpha_is_pole(alpha), "range")
    rho = tr.challenge_ext_vec(geo.k_main)
    a1, a2 = chal(tr), chal(tr)
    tr.absorb("pbs/main/claim", E(0))
    res = sc_verify(main_msgs, E(0), geo.k_main, 3, tr, "pbs/main")
    _need(res is not None, "main")
    pt, final = res
    t_pt, i_pt, k_pt, b_pt = geo.split_main(pt)
    T2 = time.perf_counter()
    bsk_v = br._bsk_at(geo, pub.bsk, _eqt(t_pt), _eqt(i_pt), combine=rowcomb)     # the key at (t*, i*)
    tm["eval_bsk"] = time.perf_counter() - T2
    inner = e_add(e_sub(e_mul(e_sub(a1, a2), v_cur), e_mul(a1, e_mul(v_mono, v_cur))), e_mul(a2, v_next))
    for r in range(2 * Lv):
        q = e_add(e_mul(e_sub(E(1), k_pt), br._q_at(geo, a1, a2, bsk_v, r, 0)),
                  e_mul(k_pt, br._q_at(geo, a1, a2, bsk_v, r, 1)))
        inner = e_add(inner, e_mul(v_D[r], q))
    _need(br._eqE(e_mul(eq_eval(rho, pt), inner), final), "main")
    tr.absorb("pbs/main/finals", np.concatenate([v_cur, v_next, v_mono, v_D.reshape(-1)]))

    # ---- linear step
    ch = {"rho_g": tr.challenge_ext_vec(L.ln1), "rho_bh": tr.challenge_ext_vec(lB)}
    T2 = time.perf_counter()
    c = np.zeros((L.dp, 2), dtype=U64)
    c[:L.d] = rowcomb(pub.Ab, np.ascontiguousarray(_eqt(ch["rho_g"])[:L.n + 1]))    # c = [A | b] . g
    tm["eval_probe_matrix"] = time.perf_counter() - T2
    tr.absorb("chain/hl/v", hl_v)
    res = sc_verify(act_msgs, hl_v, L.kX, 2, tr, "chain/act")
    _need(res is not None, "linear")
    r_act, final = res
    c_r = e_mul(mle_eval(c, r_act[:L.ld], base=False), eq_eval(ch["rho_bh"], r_act[L.ld:]))
    _need(br._eqE(e_mul(act_y, c_r), final), "linear")
    tr.absorb("chain/act/y", act_y)
    ch["r_act"] = r_act

    # ---- glue: exponent link and monomial well-formedness
    ch.update(rho_i=tr.challenge_ext_vec(L.lnb), rho_t=tr.challenge_ext_vec(L.lT),
              rho_bg=tr.challenge_ext_vec(lB))
    T2 = time.perf_counter()
    ut = _trunc(_eqt(ch["rho_t"]), n_s + 1)
    kvec = np.asarray(rowcomb(pub.ksk, np.ascontiguousarray(ut[:n_s + 1])), dtype=U64)   # KSK . ut
    tm["eval_ksk"] = time.perf_counter() - T2
    tr.absorb("chain/k4/v4", v4)
    ch.update(rho_m=tr.challenge_ext_vec(geo.kM), sig=tr.challenge_ext_vec(geo.kM - geo.lN),
              beta=chal(tr), zeta=chal(tr))
    claim_m = e_add(ch["beta"], e_mul(ch["zeta"], v4))
    tr.absorb("chain/mono/claim", claim_m)
    res = sc_verify(mono_msgs, claim_m, geo.kM, 4, tr, "chain/mono")
    _need(res is not None, "mono")
    pt_m, final = res
    _need(br._eqE(_mono_final(L, ch, v_m, pt_m), final), "mono")
    tr.absorb("chain/mono/final", v_m)

    # ---- bit-ness
    rho_z = tr.challenge_ext_vec(L.kBITS)
    tr.absorb("chain/bits/claim", E(0))
    res = sc_verify(bits_msgs, E(0), L.kBITS, 3, tr, "chain/bits")
    _need(res is not None, "bits")
    z_bits, final = res
    _need(br._eqE(e_mul(eq_eval(rho_z, z_bits), e_mul(v_bits, e_sub(v_bits, E(1)))), final), "bits")
    tr.absorb("chain/bits/final", v_bits)
    ch["z_bits"] = z_bits

    # ---- blind rotation: range of the digits
    res = br._gkr_verify(geo, alpha, gkr_root, gkr_msgs, gkr_vals, tr)
    _need(res is not None, "range")
    z, S, v_D2 = res

    # ---- the one opening
    c_pbs = tr.challenge_ext_vec(br.N_FIXED_COEFS + 2 * Lv)
    cg = tr.challenge_ext_vec(N_GLUE)
    bvals = {"v_cur": v_cur, "v_next": v_next, "v_mono": v_mono, "v_D": v_D, "v_m": v_m, "v_D2": v_D2, "S": S}
    terms_b, K = _blind_terms(geo, pt, pt_m, z, alpha, c_pbs)
    claim = br._t1_claim(geo, pt, c_pbs, bvals, ct_a, ct_b, K)
    terms_g, rhs_g = glue_terms(L, pub, ch, kvec, cg, {"hl_v": hl_v, "act_y": act_y, "v4": v4, "v_bits": v_bits})
    claim = e_add(claim, rhs_g)
    terms = terms_b + terms_g
    T3 = time.perf_counter()
    ok = br._check_opening(com, claim, proof["open"], tr,
                           lambda r: br.weights_eval(geo, terms, L.k1, np.asarray(r, dtype=U64), block_of=L.blocks), pp)
    _need(ok is True, "open")
    T4 = time.perf_counter()
    tm["open"] = T4 - T3
    tm["total"] = T4 - T0
    tm["public_evals"] = tm["eval_bsk"] + tm["eval_probe_matrix"] + tm["eval_ksk"]
    tm["rest"] = tm["total"] - tm["public_evals"] - tm["open"] - tm["statement"]
    off, s = L.blocks["MONO"]
    return ChainResult(EvalClaim("activations", r_act, act_y), L.committed,
                       br.MonoHandle(com, L.k1, off, s, L.Bt, L.mono_rows, N), com)


def verify_and_decrypt(pub, ctx, ct_bits, proof, key, discharge=None, engine="numpy"):
    """Alice's complete decision step: verify the chain, then (virtual activations) require the
    activation claim to be discharged, and only then decrypt.  Returns the list of bits.

    Committed activations: `discharge` must be None (the range holds by construction; nothing
    shows that the committed activations are the model's: that is outside this proof).
    Virtual activations: `discharge(result)` is mandatory and must return exactly True only if
    the proof of inference (bound by ctx.binding) has proven  X~(result.claim.point) =
    result.claim.value  for its activation table AND that every activation of the batch lies in
    [-2^(act_bits-1), 2^(act_bits-1)) (the bound pub.check_bounds relies on).  Anything else
    (False, an exception, a truthy non-True value) is a rejection, before any decryption.

    The ciphertexts and the proof are snapshotted first (a private canonical deep copy, arrays
    made read-only): the SAME snapshot is verified and then decrypted, so a caller or a
    discharge callback that mutates the objects it passed in (the outer list or the arrays)
    cannot change what is decrypted after verification (follow-up review A7/F05)."""
    from ..threshold import tfhe
    ctx = vcanon(ctx, "context")
    ct_snap, proof_snap = vcanon_all(ct_bits, proof, what="chain proof or ciphertexts")
    if type(ct_snap) not in (list, tuple):
        raise VerificationError("chain: ct_bits must be a list or tuple of ciphertexts")
    ct_snap = tuple(ct_snap)
    _freeze(ct_snap)
    res = verify_chain(pub, ctx, ct_snap, proof_snap, engine=engine)
    if res.discharged:
        if discharge is not None:
            raise VerificationError("chain: committed activations take no discharge callback")
    else:
        if discharge is None:
            raise VerificationError("chain: virtual activations: the claim must be discharged before decryption")
        try:
            ok = discharge(res)
        except Exception as exc:
            raise VerificationError("chain: discharge of the activation claim failed (%r)" % (exc,)) from None
        if ok is not True:
            raise VerificationError("chain: the activation claim (or its range) was not discharged")
    if len(ct_snap) != ctx.batch:                 # verify_chain checked it; keep the invariant local
        raise VerificationError("chain: ciphertext count differs from the verified batch")
    return [tfhe.decrypt_bit(key, c) for c in ct_snap]


def _freeze(obj):
    """Mark every NumPy array reachable through tuples / lists / named tuples read-only."""
    if isinstance(obj, np.ndarray):
        obj.flags.writeable = False
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _freeze(v)


# ----------------------------------------------------------------------------- sizes, soundness
_LINK = {"blind_rotation": ("main_msgs", "v_cur", "v_next", "v_mono", "v_D", "gkr_root", "gkr_msgs", "gkr_vals"),
         "linear": ("hl_v", "act_msgs", "act_y"),
         "glue": ("v4", "mono_msgs", "v_m", "bits_msgs", "v_bits")}


def proof_size_breakdown(proof):
    """Bytes per link (sumcheck messages and values), the commitment root and the one opening.
    The (M) sumcheck on the monomials serves both the blind rotation and the exponent link; it
    is counted under "glue"."""
    out = {link: int(sum(np.asarray(proof[k]).size for k in keys) * 8) for link, keys in _LINK.items()}
    out["commitment"] = len(proof["com"])
    out["opening"] = len(proof["open"])
    out["total"] = sum(out.values())
    return out


def proof_size_bytes(proof):
    return proof_size_breakdown(proof)["total"]


def soundness(pub, count):
    """Proven soundness of the PCS opening for this table size (bits, interactive) and the
    field-size terms of the sumchecks (see the package docstring)."""
    L = pub.layout(count)
    geo = L.geo
    out = {"k1": L.k1, "table_entries_used": L.used, "pcs": PCS.soundness_bits(L.k1, pub.pp)}
    rounds = {"main (deg 3)": 3 * geo.k_main, "linear (deg 2)": 2 * L.kX, "mono+link (deg 4)": 4 * geo.kM,
              "bits (deg 3)": 3 * L.kBITS, "gkr (deg 3)": 3 * geo.kD * (geo.kD - 1) // 2}
    import math
    # LogUp (review A11): after clearing denominators the identity is a polynomial in alpha of
    # degree < #D + #distinct(table) (2^kD committed digits, 2^Bg + 1 distinct table values),
    # plus the event that alpha hits a table value (refused by both sides, alpha_is_pole);
    # the GKR layers add one 1/|E| batching term (lambda) per layer and the final mixing
    # coefficients (10 + 2L + N_GLUE of them) one term each (random linear combination of
    # independent claims).  These are separate union-bound COMPONENTS and their sum is PARTIAL
    # (follow-up review F11): the GKR compression of child pairs by tau after lambda, the
    # random equality tests, a possible linear-interpolation failure per GKR layer, the PCS
    # opening and the Fiat-Shamir transformation are not included.  Bits are rounded DOWN.
    n_dist = (1 << geo.Bg) + 1
    terms = {"sumcheck_degree_rounds": sum(rounds.values()),
             "logup_identity": (1 << geo.kD) + n_dist - 1,
             "logup_pole": n_dist,
             "gkr_batching": geo.kD,
             "final_mixing": br.N_FIXED_COEFS + 2 * geo.L + N_GLUE}
    E_BITS = 2 * math.log2(P)
    out["sumcheck_degree_rounds"] = rounds
    out["field_terms_bits"] = {k: math.floor(10 * (E_BITS - math.log2(v))) / 10 for k, v in terms.items()}
    out["sumcheck_and_logup_bits"] = math.floor(10 * (E_BITS - math.log2(sum(terms.values())))) / 10
    out["sumcheck_and_logup_scope"] = ("partial: listed field terms only; GKR tau compression, random "
                                       "equality tests, per-layer interpolation failures, PCS and "
                                       "Fiat-Shamir not included")
    return out
