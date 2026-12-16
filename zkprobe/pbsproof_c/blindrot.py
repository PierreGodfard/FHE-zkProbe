"""Batched blind-rotation proof, prover and verifier.  The protocol is specified in the
package docstring (zkprobe/pbsproof_c/__init__.py); this file follows it section by section.
"""
import hashlib
import time
from dataclasses import dataclass

import numpy as np

from ..field import (P, xp_of, to_np, sub, e_add, e_sub, e_mul, e_mul_base, e_from_base,
                     e_inv, e_sum)
from ..mle import mle_eval
from ..transcript import Transcript
from ..canon import canon
from ..threshold import _gl as tgl
from . import hooks
from . import sc as _sc
from .sc import E, chal, sc_prove, sc_verify, run_rounds, finals, to_host_if_small, eq_eval, eq_bits, interp

U64 = np.uint64
DOMAIN = b"pbsproof_c/v1"
N_FIXED_COEFS = 10          # c_cur, c_next, c_mono, c_b0m, c_b0b, c_b1m, c_b1b, c_m, c_d2, c_mu
SELF_CHECK = True           # prover: check the internal consistency of its own round messages
LOGUP_MODES = ("gkr", "commit")
MIN_CONTEXT_BYTES = 16      # standalone API: the caller's run context (a fresh nonce at least)


def _check_context(context):
    if type(context) is not bytes or len(context) < MIN_CONTEXT_BYTES:
        raise ValueError("context must be bytes of at least %d (a fresh nonce and the run labels)" % MIN_CONTEXT_BYTES)


class RotationResult:
    """What verify_blind_rotation_batch returns: truthy ONLY when accepted (a plain tuple
    (False, None) would be truthy).  Unpacks as (accepted, handle) and indexes as [0], [1]."""
    __slots__ = ("accepted", "handle")

    def __init__(self, accepted, handle):
        self.accepted, self.handle = accepted is True, handle

    def __bool__(self):
        return self.accepted

    def __iter__(self):
        return iter((self.accepted, self.handle))

    def __getitem__(self, i):
        return (self.accepted, self.handle)[i]

    def __repr__(self):
        return "RotationResult(accepted=%r)" % (self.accepted,)
DEFAULT_LOGUP = "gkr"       # how the range check (R) is argued; the VERIFIER chooses (see package docstring)


# ----------------------------------------------------------------------------- PCS selection
def _load_pcs(name):
    if name == "basefold":
        from ..pcs import basefold
        return basefold
    if name == "standin":
        from . import _standin_pcs
        return _standin_pcs
    raise ValueError("unknown PCS %r" % (name,))


PCS = _load_pcs("basefold")          # no import fallback: an import error is an error (review A8)


def set_pcs(name):
    """Select the polynomial commitment: "basefold" (default) or "standin" (tests only: it
    sends the whole table, it is neither succinct nor a real commitment opening).  Only this
    explicit call selects the stand-in."""
    global PCS
    PCS = _load_pcs(name)
    return PCS


def default_pcs_params():
    """The parameters the VERIFIER pins: 100-bit provable soundness, rate 1/8."""
    return PCS.Params.for_security(bits=100, log_blowup=3, regime="unique")


def _com_bytes(com):
    return com.to_bytes()


def _make_com(root, k, pp):
    """The VERIFIER's commitment object: the prover only supplies the 32-byte root; the size
    and the PCS parameters are the verifier's own."""
    if type(root) is not bytes or len(root) != 32:
        raise ValueError("commitment root must be 32 bytes")
    return PCS.Commitment(root, int(k), pp)


def _open(state, W, claim, tr):
    """One linear opening, serialised (the proof only ever contains bytes and uint64 arrays)."""
    return PCS.to_bytes(PCS.open_linear(state, W, claim, tr))


def _check_opening(com, claim, data, tr, w_eval, pp):
    """Parse a serialised opening under the verifier's (k, params) and verify it."""
    if type(data) is not bytes:
        return False
    try:
        opening = PCS.from_bytes(data, com.k, pp)
    except Exception:
        return False
    return PCS.verify_linear(com, claim, opening, tr, w_eval, pp, k=com.k) is True


# ----------------------------------------------------------------------------- geometry
def _log2(n):
    assert n > 0 and n & (n - 1) == 0
    return n.bit_length() - 1


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


class Geometry:
    """All sizes, the block layout of the committed table and the public vectors.
    Built from (params, number of bootstraps) only: the verifier never takes a size from
    the proof."""

    def __init__(self, params, count):
        if count < 1:
            raise ValueError("empty batch")
        self.params = params
        self.N, self.n, self.L, self.Bg = params.N, params.n_s, params.bsk_levels, params.bsk_base_log2
        self.n_p, self.L_p = max(2, _np2(self.n)), _np2(self.L)
        self.lN, self.ln, self.lL = _log2(self.N), _log2(self.n_p), _log2(self.L_p)
        self.count, self.Bt = int(count), _np2(count)
        self.lB = _log2(self.Bt)
        self.kD = self.lN + self.lL + 1 + self.ln + self.lB      # (c, j, k, i, b)
        self.kA = self.lN + 1 + self.ln + 1 + self.lB            # (t, k, s, b)
        self.kM = self.lN + self.ln + 1 + self.lB                # (c, s, b)
        self.kU = self.Bg + 1                                    # (y)
        order = sorted((("D", self.kD), ("ACC", self.kA), ("MONO", self.kM), ("MULT", self.kU)),
                       key=lambda t: -t[1])                      # stable: ties keep this order
        self.blocks, off = {}, 0
        for name, s in order:
            self.blocks[name] = (off, s)                         # off is a multiple of 2^s
            off += 1 << s
        self.k1 = max(1, (off - 1).bit_length())
        self.kH = self.kD + 1
        self.k_main = self.lN + self.ln + 1 + self.lB            # (t, i, k, b)
        self.ntt = tgl.NegacyclicNTT(self.N)
        x = np.zeros(self.N, dtype=U64)
        x[1] = 1
        roots = self.ntt.fwd(x)                                  # w_t (slot t evaluates at w_t)
        where = {int(w): t for t, w in enumerate(roots)}
        self.inv_perm = np.array([where[pow(int(w), P - 2, P)] for w in roots], dtype=np.int64)
        self.Finv0 = np.full(self.N, pow(self.N, P - 2, P), dtype=U64)   # coefficient 0 of ntt.inv
        self.gad = [pow(2, self.Bg * j, P) for j in range(self.L)]
        self.tv_hat = self.ntt.fwd(np.full(self.N, params.out_value, dtype=U64))
        B = 1 << self.Bg
        T = np.zeros(2 * B, dtype=np.int64)
        T[:B + 1] = np.arange(B + 1) - B // 2
        self.digit_table = tgl.from_signed(T)

    def alpha_is_pole(self, alpha):
        """True iff the LogUp challenge alpha equals a value of the PUBLIC digit table, i.e. a
        pole of the table side sum_y m_y / (alpha - T[y]) (field.e_inv maps 0 to 0, so it
        would be silently wrong).  Both sides refuse such an alpha (review A11); probability
        (B + 1) / |E| per challenge, B = 2^Bg (about 2^-112 for Bg = 16: (65536 + 1) / p^2)."""
        a = np.asarray(alpha, dtype=U64).reshape(-1)
        if int(a[1]) != 0:
            return False
        c = int(a[0])
        c = c - P if c > P // 2 else c
        half = 1 << (self.Bg - 1)
        return -half <= c <= half

    # -- public linear maps of the negacyclic NTT  F[t, c] = w_t^c
    def K(self, v):
        """F^T v for a host E vector v (N, 2):  K[c] = sum_t v[t] w_t^c  (O(N log N))."""
        v = np.asarray(v, dtype=U64)[self.inv_perm]
        nN = U64(self.N)
        return np.stack([tgl.mul(self.ntt.inv(v[:, 0]), nN), tgl.mul(self.ntt.inv(v[:, 1]), nN)], axis=1)

    def F(self, v):
        """F v for a host E vector v (N, 2)."""
        v = np.asarray(v, dtype=U64)
        return np.stack([self.ntt.fwd(v[:, 0]), self.ntt.fwd(v[:, 1])], axis=1)

    def sel(self, name, r):
        """Selector of a block at r in E^k1: eq(high variables, block index)."""
        off, s = self.blocks[name]
        return eq_bits(r[s:], off >> s)

    def a_poly(self, ct_a):
        """Mask polynomial A of the GLWE sample whose extraction is ct.a."""
        a = np.asarray(ct_a, dtype=U64)
        A = np.empty_like(a)
        A[0] = a[0]
        A[1:] = tgl.neg(a[:0:-1])
        return A

    def split_main(self, pt):
        lN, ln = self.lN, self.ln
        return pt[:lN], pt[lN:lN + ln], pt[lN + ln], pt[lN + ln + 1:]


def _canon(x, shape):
    """Canonical uint64 array of exactly this shape, else ValueError."""
    if not isinstance(x, np.ndarray) or x.dtype != U64 or x.shape != tuple(shape) \
            or bool((x >= U64(P)).any()):
        raise ValueError("malformed or non-canonical field element(s)")
    return x


def _norm_cts(geo, ct_bits):
    """Public outputs: sequence of (a uint64[N], b) -> padded arrays A (Bt, N), b (Bt,).
    Strict: a must be a canonical uint64 array of shape (N,), b an int or numpy.uint64 < p."""
    if len(ct_bits) != geo.count:
        raise ValueError("wrong number of ciphertexts")
    a = np.zeros((geo.Bt, geo.N), dtype=U64)
    b = np.zeros(geo.Bt, dtype=U64)
    for m in range(geo.count):
        ct = ct_bits[m]
        if not isinstance(ct, tuple) or len(ct) != 2:
            raise ValueError("ciphertext must be a pair (a, b)")
        a[m] = _canon(ct[0], (geo.N,))
        bv = ct[1]
        if type(bv) not in (int, np.uint64) or not 0 <= int(bv) < P:
            raise ValueError("non-canonical ciphertext body")
        b[m] = int(bv)
    a[geo.count:] = a[geo.count - 1]                 # padding repeats the last bootstrap
    b[geo.count:] = b[geo.count - 1]
    return a, b


def bsk_digest(bsk):
    return hashlib.sha256(np.ascontiguousarray(to_np(bsk), dtype="<u8").tobytes()).digest()


def _statement(tr, geo, bsk_hash, ct_a, ct_b, pcs_params, mode):
    p = geo.params
    tr.absorb("pbs/params", [p.N, p.n_s, p.bsk_levels, p.bsk_base_log2, p.out_value])
    tr.absorb("pbs/batch", [geo.count, geo.Bt])
    tr.absorb("pbs/logup", mode)
    tr.absorb("pbs/pcs", repr(pcs_params))
    tr.absorb("pbs/bsk", bsk_hash)
    tr.absorb("pbs/ct_a", ct_a)
    tr.absorb("pbs/ct_b", ct_b)


TRIM_POOL = True            # GPU prover: return cached blocks to the device between phases


def _now(xp=np, trim=False):
    """Wall clock; on the GPU the stream is synchronised first so that phases do not leak.
    trim: also release the CuPy pool's cached (unused) blocks, which keeps the peak device
    memory close to what is really live (a few ms)."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
        if trim and TRIM_POOL:
            xp.get_default_memory_pool().free_all_blocks()
    return time.perf_counter()


# ----------------------------------------------------------------------------- linear-claim weights
def _fac_vec(f):
    kind, data = f
    return hooks.reference("eq_table")(data, np) if kind == "e" else np.asarray(data, dtype=U64)


def _fac_eval(f, r):
    kind, data = f
    if kind == "e":
        return eq_eval(data, r)
    return mle_eval(np.asarray(data, dtype=U64), r, base=False)


def _fac_vars(f):
    kind, data = f
    return len(data) if kind == "e" else _log2(len(data))


def _kron_host(vecs):
    """vecs low to high: out[... + i1 * len(v0) + i0] = prod v_g[i_g]."""
    cur = vecs[0]
    for v in vecs[1:]:
        cur = e_mul(v[:, None, :], cur[None, :, :]).reshape(-1, 2)
    return cur


def build_weights(geo, terms, k, xp, block_of=None):
    """Weight table W (2^k, 2) of the merged linear claim: sum over terms of
    coef * (tensor product of the factors) embedded in the term's block.
    terms: list of (block name, coef E, [factors, low variables first])."""
    W = xp.zeros((1 << k, 2), dtype=xp.uint64)
    blocks = geo.blocks if block_of is None else block_of
    written = set()
    for name, coef, facs in terms:
        off, s = blocks[name]
        assert sum(_fac_vars(f) for f in facs) == s, (name, s)
        kind, data = facs[0]                        # the low factor is built on the device
        lo = hooks.eq_table(data, xp) if kind == "e" else xp.asarray(np.asarray(data, dtype=U64))
        hi = _kron_host([_fac_vec(f) for f in facs[1:]]) if len(facs) > 1 else E(1)[None, :]
        hi = e_mul(hi, np.asarray(coef, dtype=U64)[None, :])
        part = hooks.tensor_ext(xp.asarray(hi), lo)
        if name in written:
            W[off:off + (1 << s)] = e_add(W[off:off + (1 << s)], part)
        else:                                        # first term of this block: W is still zero there
            W[off:off + (1 << s)] = part
            written.add(name)
        del part
    return W


def weights_eval(geo, terms, k, r, block_of=None):
    """W~(r) for the table of build_weights, from the factors only (no table)."""
    blocks = geo.blocks if block_of is None else block_of
    out = E(0)
    for name, coef, facs in terms:
        off, s = blocks[name]
        v = e_mul(eq_bits(r[s:k], off >> s), np.asarray(coef, dtype=U64))
        pos = 0
        for f in facs:
            a = _fac_vars(f)
            v = e_mul(v, _fac_eval(f, r[pos:pos + a]))
            pos += a
        if pos != s:
            raise ValueError("factor sizes do not match the block")
        out = e_add(out, v)
    return out


def _t1_terms(geo, pt, pt_m, z, alpha, c):
    """The merged claim on the first commitment: weight terms (see the package docstring,
    claims C1..C11).  c: E[N_FIXED_COEFS + 2L] random coefficients."""
    N, n, L, n_p, L_p = geo.N, geo.n, geo.L, geo.n_p, geo.L_p
    c_cur, c_next, c_mono, c_b0m, c_b0b, c_b1m, c_b1b, c_m, c_d2, c_mu = c[:N_FIXED_COEFS]
    c_D = c[N_FIXED_COEFS:]
    t_pt, i_pt, k_pt, b_pt = geo.split_main(pt)
    eq_t = hooks.reference("eq_table")(t_pt, np)
    eq_i = hooks.reference("eq_table")(i_pt, np)
    eq_k = np.stack([e_sub(E(1), k_pt), k_pt])
    K = geo.K(eq_t)
    K2 = geo.K(e_mul_base(eq_t, geo.tv_hat))
    one, zero = E(1), E(0)
    # ACC block (t, k, s, b): middle factor over (k, s), index s * 2 + k
    mid = np.zeros((2 * n_p, 2, 2), dtype=U64)
    blk = e_mul(eq_i[:, None, :], eq_k[None, :, :])                       # (n_p, 2, 2)
    mid[:n_p] = e_mul(blk, c_cur)
    mid[1:n_p + 1] = e_add(mid[1:n_p + 1], e_mul(blk, c_next))
    mid[0, 0] = e_add(mid[0, 0], c_b0m)
    mid[0, 1] = e_add(mid[0, 1], c_b0b)
    mid[n, 0] = e_add(mid[n, 0], c_b1m)
    b1b = np.zeros((2 * n_p, 2, 2), dtype=U64)
    b1b[n, 1] = c_b1b
    # MONO block (c, s, b)
    m1 = np.zeros((2 * n_p, 2), dtype=U64)
    m1[:n_p] = eq_i
    m2 = np.zeros((2 * n_p, 2), dtype=U64)
    m2[n_p] = e_sub(zero, c_b0b)
    # D block (c, j, k, i, b): gamma over (j, k), index k * L_p + j
    gam = np.zeros((2, L_p, 2), dtype=U64)
    gam[:, :L] = np.asarray(c_D, dtype=U64).reshape(2, L, 2)
    tinv = e_inv(e_sub(alpha[None, :], e_from_base(geo.digit_table)))
    lN = geo.lN
    return [
        ("ACC", one, [("e", t_pt), ("v", mid.reshape(-1, 2)), ("e", b_pt)]),
        ("ACC", one, [("v", e_from_base(geo.Finv0)), ("v", b1b.reshape(-1, 2)), ("e", b_pt)]),
        ("MONO", c_mono, [("v", K), ("v", m1), ("e", b_pt)]),
        ("MONO", one, [("v", K2), ("v", m2), ("e", b_pt)]),
        ("MONO", c_m, [("e", pt_m[:lN]), ("e", pt_m[lN:])]),
        ("D", one, [("v", K), ("v", gam.reshape(-1, 2)), ("e", i_pt), ("e", b_pt)]),
        ("D", c_d2, [("e", z[:lN]), ("e", z[lN:])]),
        ("MULT", c_mu, [("v", tinv)]),
    ], K


def _t1_claim(geo, pt, c, vals, ct_a, ct_b, K):
    """Right-hand side of the merged claim, from proof values and public inputs only."""
    c_cur, c_next, c_mono, c_b0m, c_b0b, c_b1m, c_b1b, c_m, c_d2, c_mu = c[:N_FIXED_COEFS]
    c_D = c[N_FIXED_COEFS:]
    b_pt = geo.split_main(pt)[3]
    eq_b = hooks.reference("eq_table")(b_pt, np)
    A = np.stack([geo.a_poly(a) for a in ct_a])                           # (Bt, N)
    a_bar = e_sum(e_mul(eq_b, hooks.reference("row_combine")(A, K)), 0)   # sum_b eq_b <K, A_b>
    b_bar = e_sum(e_mul_base(eq_b, ct_b), 0)
    out = e_add(e_mul(c_cur, vals["v_cur"]), e_mul(c_next, vals["v_next"]))
    out = e_add(out, e_mul(c_mono, vals["v_mono"]))
    out = e_add(out, e_add(e_mul(c_b1m, a_bar), e_mul(c_b1b, b_bar)))     # B0 claims have value 0
    out = e_add(out, e_add(e_mul(c_m, vals["v_m"]), e_mul(c_d2, vals["v_D2"])))
    out = e_add(out, e_mul(c_mu, vals["S"]))
    return e_add(out, e_sum(e_mul(c_D, vals["v_D"]), 0))


def _h_terms(z):
    """H~(z) = <W, [H0 | H1]> with W = (eq(z), X eq(z)): top variable = E-coordinate."""
    top = np.array([[1, 0], [0, 1]], dtype=U64)
    return [("H", E(1), [("e", z), ("v", top)])]


# ----------------------------------------------------------------------------- BSK at a point
def _bsk_at(geo, bsk_x, eq_t, eq_i, combine=None):
    """Host E array (2L, 2, 2):  out[r, k] = sum_{i < n, t} eq_i[i] eq_t[t] BSK[i, r, k, t].
    combine: the row_combine to use (the prover passes the hook; the verifier the reference)."""
    xp = xp_of(bsk_x)
    rows = (combine or hooks.reference("row_combine"))(bsk_x.reshape(-1, geo.N), xp.asarray(eq_t))
    rows = np.asarray(to_np(rows)).reshape(geo.n, 2 * geo.L, 2, 2)
    return e_sum(e_mul(eq_i[:geo.n, None, None, :], rows), 0)


def _q_at(geo, a1, a2, bsk_v, r, k):
    """q_r at k (a selector table entry): a1 [k = k'] g_j - a2 BSK_r(k), r = k' L + j."""
    kp, j = divmod(r, geo.L)
    g = e_mul_base(a1, U64(geo.gad[j])) if kp == k else E(0)
    return e_sub(g, e_mul(a2, bsk_v[r, k]))


# ----------------------------------------------------------------------------- prover
def _main_sumcheck(geo, xp, D, ACC, MONO, bsk_x, tr, tm):
    """Main sumcheck (Z1, Z2) over x = (t, i, k, b); see "Prover organisation" in the
    package docstring for the batch-/component-collapsed form used in the (t, i) rounds."""
    N, n, L, n_p, Bt, lN, ln = geo.N, geo.n, geo.L, geo.n_p, geo.Bt, geo.lN, geo.ln
    rho = tr.challenge_ext_vec(geo.k_main)
    a1, a2 = chal(tr), chal(tr)
    tr.absorb("pbs/main/claim", E(0))
    tr.absorb("pbs/main/k", np.array([geo.k_main, 3], dtype=U64))
    rho_t, rho_i, rho_k, rho_b = geo.split_main(rho)
    eq_k = np.stack([e_sub(E(1), rho_k), rho_k])
    eq_b = hooks.reference("eq_table")(rho_b, np)
    eq_i = hooks.reference("eq_table")(rho_i, np)
    eq_bx, rk = xp.asarray(eq_b), xp.asarray(rho_k)
    t0 = _now(xp)
    # --- part A: tables on (t, i), collapsed over k (weights eq_k) and b (weights eq_b)
    Ab = hooks.col_combine(eq_bx, ACC[:, :n_p + 1].reshape(Bt, -1)).reshape(n_p + 1, 2, N, 2)
    Abk = e_add(Ab[:, 0], e_mul(e_sub(Ab[:, 1], Ab[:, 0]), rk))           # (n_p + 1, N, 2)
    Dc = hooks.col_combine(eq_bx, D.reshape(Bt, -1)).reshape(n_p, 2, geo.L_p, N, 2)[:, :, :L]
    Dbar = xp.stack([hooks.ntt_fwd(xp.ascontiguousarray(Dc[..., 0]), N),
                     hooks.ntt_fwd(xp.ascontiguousarray(Dc[..., 1]), N)], axis=-1)   # (n_p, 2, L, N, 2)
    del Dc
    b0, b1 = bsk_x[:, :, 0, :], bsk_x[:, :, 1, :]
    bk = e_mul(e_add(e_from_base(b0), e_mul_base(rk, sub(b1, b0))), xp.asarray(a2))  # (n, 2L, N, 2)
    const = np.stack([e_mul_base(e_mul(a1, eq_k[r // L]), U64(geo.gad[r % L])) for r in range(2 * L)])
    qbar = xp.zeros((n_p, 2 * L, N, 2), dtype=xp.uint64)
    qbar[:] = xp.asarray(const)[None, :, None, :]
    qbar[:n] = e_sub(qbar[:n], bk)
    del bk
    TA = [hooks.tensor_ext(xp.asarray(eq_i), hooks.eq_table(rho_t, xp)),
          xp.ascontiguousarray(Abk[:n_p]).reshape(-1, 2), xp.ascontiguousarray(Abk[1:]).reshape(-1, 2)]
    termsA = [(e_sub(a1, a2), (1,)), (a2, (2,))]
    for r in range(2 * L):
        TA.append(xp.ascontiguousarray(Dbar[:, r // L, r % L]).reshape(-1, 2))
        TA.append(xp.ascontiguousarray(qbar[:, r]).reshape(-1, 2))
        termsA.append((None, (3 + 2 * r, 4 + 2 * r)))
    del Dbar, qbar, Ab, Abk
    # --- part B: the only batch-dependent product, -a1 * Mhat * ACC, on (t, i, b), collapsed over k
    A0, A1 = ACC[:, :n_p, 0, :], ACC[:, :n_p, 1, :]
    acck = e_add(e_from_base(A0), e_mul_base(rk, sub(A1, A0))).reshape(-1, 2)
    mhat = hooks.ntt_fwd(xp.ascontiguousarray(MONO[:, :n_p]), N).reshape(-1)
    eq_bi = _kron_host([eq_i, eq_b])
    TB = [hooks.tensor_ext(xp.asarray(eq_bi), hooks.eq_table(rho_t, xp)), mhat, acck]
    termsB = [(e_sub(E(0), a1), (1, 2))]
    tm["main_tables"] = tm.get("main_tables", 0.0) + _now(xp) - t0
    t0 = _now(xp)
    msgs = np.zeros((geo.k_main, 4, 2), dtype=U64)
    rs = np.zeros((geo.k_main, 2), dtype=U64)
    for j in range(lN + ln):
        TA, TB = to_host_if_small(TA), to_host_if_small(TB)
        same_dev = xp_of(TA[0]) is xp_of(TB[0])          # part A reaches the host cutoff first
        if same_dev:
            msgs[j] = hooks.round_groups([(TA, TA[0], termsA), (TB, TB[0], termsB)], 3)
        else:
            msgs[j] = e_add(hooks.round_eq_terms(TA, TA[0], termsA, 3),
                            hooks.round_eq_terms(TB, TB[0], termsB, 3))
        tr.absorb("pbs/main/round", msgs[j])
        r = chal(tr)
        rs[j] = r
        if same_dev:
            folded = hooks.fold_tables(TA + TB, r)
            TA, TB = folded[:len(TA)], folded[len(TA):]
        else:
            TA, TB = hooks.fold_tables(TA, r), hooks.fold_tables(TB, r)
    tm["main_rounds_ti"] = tm.get("main_rounds_ti", 0.0) + _now(xp) - t0
    t0 = _now(xp)
    # --- tail: (k, b) rounds on the tables evaluated at (t*, i*)
    t_pt, i_pt = rs[:lN], rs[lN:lN + ln]
    eq_ts = hooks.reference("eq_table")(t_pt, np)
    eq_is = hooks.reference("eq_table")(i_pt, np)
    K = geo.K(eq_ts)
    acc_t = np.asarray(to_np(hooks.row_combine(ACC.reshape(-1, N), xp.asarray(eq_ts))))
    acc_t = acc_t.reshape(Bt, 2 * n_p, 2, 2)                                # ACC[b, s, k, .]~(t*)
    w_i = eq_is[None, :, None, :]
    cur = e_sum(e_mul(w_i, acc_t[:, :n_p]), 1)                              # (Bt, 2, 2)
    nxt = e_sum(e_mul(w_i, acc_t[:, 1:n_p + 1]), 1)
    d_t = np.asarray(to_np(hooks.row_combine(D.reshape(-1, N), xp.asarray(K))))
    d_t = d_t.reshape(Bt, n_p, 2, geo.L_p, 2)[:, :, :, :L].reshape(Bt, n_p, 2 * L, 2)
    d_s = e_sum(e_mul(eq_is[None, :, None, :], d_t), 1)                     # (Bt, 2L, 2)
    m_s = np.asarray(to_np(TB[1])).reshape(Bt, 2)                           # Mhat~(t*, i*, b)
    bsk_v = _bsk_at(geo, bsk_x, eq_ts, eq_is, hooks.row_combine)
    eq_s = np.asarray(to_np(TA[0])).reshape(2)                              # eq(rho_t, t*) eq(rho_i, i*)
    eq_kb = e_mul(_kron_host([eq_k, eq_b]), eq_s[None, :])                  # index b * 2 + k
    bc_k = lambda v: np.repeat(v, 2, axis=0)                                # (Bt, 2) -> (2 Bt, 2)
    TT = [eq_kb, cur.reshape(-1, 2), nxt.reshape(-1, 2), bc_k(m_s)]
    groups = [(0, [(e_sub(E(0), a1), (3, 1)), (e_sub(a1, a2), (1,)), (a2, (2,))])]
    for r in range(2 * L):
        TT.append(bc_k(d_s[:, r]))
        TT.append(np.tile(np.stack([_q_at(geo, a1, a2, bsk_v, r, k) for k in range(2)]), (Bt, 1)))
        groups[0][1].append((None, (4 + 2 * r, 5 + 2 * r)))
    TT = run_rounds(TT, groups, 3, tr, "pbs/main", 1 + geo.lB, msgs, rs, start=lN + ln)
    fin = finals(TT)
    if SELF_CHECK:                                   # h_j(0) + h_j(1) == h_{j-1}(r_{j-1})
        for j in range(1, geo.k_main):
            assert np.array_equal(e_add(msgs[j, 0], msgs[j, 1]), interp(msgs[j - 1], rs[j - 1])), \
                "internal error: main sumcheck round %d inconsistent" % j
    tm["main_tail"] = tm.get("main_tail", 0.0) + _now(xp) - t0
    vals = {"v_cur": fin[1], "v_next": fin[2], "v_mono": fin[3],
            "v_D": np.stack([fin[4 + 2 * r] for r in range(2 * L)])}
    return msgs, rs, vals


# ----------------------------------------------------------------------------- (R) as a GKR fraction sum
def _gkr_prove(geo, xp, Dflat, alpha, tr, tm):
    """LogUp without a committed helper: the fraction sum  sum_x 1 / (alpha - D[x]) = P0 / Q0
    is computed by a binary tree of fraction additions and proven layer by layer (GKR).
    Returns (root (2, 2), msgs (kD (kD - 1) / 2, 4, 2), vals (kD, 4, 2), z, S, v_D2)."""
    kD = geo.kD
    t0 = _now(xp)
    q = e_sub(xp.asarray(alpha)[None, :], e_from_base(Dflat))            # leaves: alpha - D[x]
    layers = [None] * (kD + 1)
    layers[kD] = (None, q)
    for l in range(kD - 1, -1, -1):
        p_n, q_n = layers[l + 1]
        if xp is not np and q_n.shape[0] <= _sc.HOST_BELOW and xp_of(q_n) is not np:
            p_n = None if p_n is None else np.ascontiguousarray(to_np(p_n))
            q_n = np.ascontiguousarray(to_np(q_n))
            layers[l + 1] = (p_n, q_n)
        layers[l] = hooks.gkr_layer(p_n, q_n)
    cp = np.asarray(to_np(layers[0][0][0]), dtype=U64)
    cq = np.asarray(to_np(layers[0][1][0]), dtype=U64)
    root = np.stack([cp, cq])
    tr.absorb("pbs/gkr/root", root)
    tm["gkr_layers"] = _now(xp) - t0
    t0 = _now(xp)
    r = np.zeros((0, 2), dtype=U64)
    msgs, vals = [], np.zeros((kD, 4, 2), dtype=U64)
    for l in range(kD):
        lam = chal(tr)
        tr.absorb("pbs/gkr/claim", e_add(e_mul(lam, cp), cq))
        p_n, q_n = layers[l + 1]
        layers[l + 1] = None
        eq = hooks.eq_table(r, xp_of(q_n))
        if p_n is None:                                                   # leaf layer: numerators are 1
            tabs = [eq, q_n[0::2], q_n[1::2]]
            groups = [(0, [(lam, (1,)), (lam, (2,)), (None, (1, 2))])]
        else:
            tabs = [eq, p_n[0::2], p_n[1::2], q_n[0::2], q_n[1::2]]
            groups = [(0, [(lam, (1, 4)), (lam, (2, 3)), (None, (3, 4))])]
        del p_n, q_n
        m, rho, fin = sc_prove(tabs, groups, 3, tr, "pbs/gkr")
        del tabs
        vals[l] = np.stack([E(1), E(1), fin[1], fin[2]]) if len(fin) == 3 else fin[1:5]
        msgs.append(m)
        tr.absorb("pbs/gkr/vals", vals[l])
        tau = chal(tr)
        r = np.concatenate([tau[None, :], rho])
        cp = e_add(vals[l, 0], e_mul(tau, e_sub(vals[l, 1], vals[l, 0])))
        cq = e_add(vals[l, 2], e_mul(tau, e_sub(vals[l, 3], vals[l, 2])))
    tm["gkr_sumchecks"] = _now(xp) - t0
    S = e_mul(root[0], e_inv(root[1]))
    return root, np.concatenate(msgs), vals, r, S, e_sub(alpha, cq)


def _gkr_verify(geo, alpha, root, msgs, vals, tr):
    """Returns (z, S, v_D2) or None.  S = P0 / Q0 is the proven value of sum_x 1/(alpha - D[x])
    PROVIDED D~(z) = v_D2 (checked by the opening of the first commitment)."""
    kD = geo.kD
    cp, cq = root[0], root[1]
    if not bool(cq.any()):
        return None
    tr.absorb("pbs/gkr/root", root)
    one = E(1)
    r = np.zeros((0, 2), dtype=U64)
    pos = 0
    for l in range(kD):
        lam = chal(tr)
        claim = e_add(e_mul(lam, cp), cq)
        tr.absorb("pbs/gkr/claim", claim)
        res = sc_verify(msgs[pos:pos + l], claim, l, 3, tr, "pbs/gkr")
        pos += l
        if res is None:
            return None
        rho, final = res
        p0, p1, q0, q1 = vals[l, 0], vals[l, 1], vals[l, 2], vals[l, 3]
        if l == kD - 1 and not (_eqE(p0, one) and _eqE(p1, one)):         # the leaf numerators are the constant 1
            return None
        inner = e_add(e_mul(lam, e_add(e_mul(p0, q1), e_mul(p1, q0))), e_mul(q0, q1))
        if not _eqE(e_mul(eq_eval(r, rho), inner), final):
            return None
        tr.absorb("pbs/gkr/vals", vals[l])
        tau = chal(tr)
        r = np.concatenate([tau[None, :], rho])
        cp = e_add(p0, e_mul(tau, e_sub(p1, p0)))
        cq = e_add(q0, e_mul(tau, e_sub(q1, q0)))
    if pos != msgs.shape[0]:
        return None
    return r, e_mul(root[0], e_inv(root[1])), e_sub(alpha, cq)


@dataclass
class MonoHandle:
    """Hand-over to a later proof (e.g. the modulus-switch glue): the MONO tables of the
    whole batch are the block [offset, offset + 2^k_block) of the table committed by
    ``commitment`` (2^k entries); block layout (b, s, c) -> ((b * 2 n_p) + s) * N + c with
    b < batch (padded), s < 2 n_p, c < N.  See open_mono / verify_mono."""
    commitment: object
    k: int
    offset: int
    k_block: int
    batch: int
    rows: int
    N: int
    state: object = None       # prover side only


def _mono_handle(geo, com, state=None):
    off, s = geo.blocks["MONO"]
    return MonoHandle(com, geo.k1, off, s, geo.Bt, 2 * geo.n_p, geo.N, state)


def prove_blind_rotation_batch(params, bsk, ct_bits, a_tilde, b_tilde, xp=np, pcs_params=None,
                               tamper=None, commit_tamper=None, timings=None, witness=None,
                               bsk_hash=None, logup=None, *, context):
    """Prove that ct_bits[m] = sample_extract(blind_rotate(a_tilde[m], b_tilde[m], bsk)) for
    every m, in one proof.  Returns (proof dict, MonoHandle with the prover state).

    xp: numpy (reference) or cupy (same proof bytes).  witness: optional precomputed
    (D, ACC, MONO) as hooks.witness_tables returns them (a LIST is emptied by the call, so
    that the prover can free each table after its last use).  logup: "gkr" (default) or
    "commit", see the package docstring.
    Test hooks (cheating provers): tamper(D, ACC, MONO) corrupts the witness before
    everything; commit_tamper(D, ACC, MONO) corrupts only what is COMMITTED (and what the
    (M)/(R) arguments run on), while the main sumcheck and the values sent for it use the
    uncorrupted tables, i.e. a table changed "after the fact"."""
    tm = {} if timings is None else timings
    _check_context(context)
    T0 = _now(xp)
    pp = default_pcs_params() if pcs_params is None else pcs_params
    mode = DEFAULT_LOGUP if logup is None else logup
    if mode not in LOGUP_MODES:
        raise ValueError("unknown LogUp mode %r" % (mode,))
    count = len(ct_bits)
    geo = Geometry(params, count)
    N, n, L, n_p, Bt = geo.N, geo.n, geo.L, geo.n_p, geo.Bt
    ct_a, ct_b = _norm_cts(geo, ct_bits)
    a_t = np.asarray(a_tilde, dtype=np.int64).reshape(count, n)
    b_t = [int(v) for v in b_tilde]
    if Bt > count:                                   # pad by repeating the last bootstrap
        a_t = np.concatenate([a_t, np.repeat(a_t[-1:], Bt - count, axis=0)])
        b_t = b_t + [b_t[-1]] * (Bt - count)
    bsk_x = xp.asarray(bsk)
    if witness is None:
        D, ACC, MONO = hooks.witness_tables(params, bsk, a_t, b_t, xp)
    else:
        D, ACC, MONO = (xp.asarray(w) for w in witness)
        if isinstance(witness, list):                # a list is consumed, so the tables can be freed early
            witness.clear()
    assert D.shape == (Bt, n_p, 2, geo.L_p, N) and ACC.shape == (Bt, 2 * n_p, 2, N) \
        and MONO.shape == (Bt, 2 * n_p, N)
    if tamper is not None:
        tamper(D, ACC, MONO)
    Dc, ACCc, MONOc = D, ACC, MONO
    if commit_tamper is not None:
        Dc, ACCc, MONOc = D.copy(), ACC.copy(), MONO.copy()
        commit_tamper(Dc, ACCc, MONOc)
    T1 = _now(xp)
    tm["witness"] = T1 - T0

    tr = Transcript(DOMAIN)
    _statement(tr, geo, bsk_digest(bsk) if bsk_hash is None else bsk_hash, ct_a, ct_b, pp, mode)
    tr.absorb("pbs/context", context)
    # ---- first commitment: D | ACC | MONO | MULT in one table
    tab = xp.zeros(1 << geo.k1, dtype=xp.uint64)
    for name, arr in (("D", Dc), ("ACC", ACCc), ("MONO", MONOc), ("MULT", hooks.digit_counts(Dc, geo.Bg))):
        off, s = geo.blocks[name]
        tab[off:off + (1 << s)] = arr.reshape(-1)
    T2 = _now(xp)
    tm["table"] = T2 - T1
    com1, st1 = PCS.commit(tab, pp, xp=xp)
    del tab
    tr.absorb("pbs/com", _com_bytes(com1))
    T3 = _now(xp, trim=True)
    tm["commit1"] = T3 - T2
    # ---- alpha; mode "commit": the LogUp helper H = 1 / (alpha - D), committed as [H0 | H1]
    alpha = chal(tr)
    if geo.alpha_is_pole(alpha):
        raise ValueError("LogUp challenge equals a table value (probability (2^Bg + 1)/|E|): use another context")
    Dflat = Dc.reshape(-1)
    proof = {"com": bytes(com1.root)}
    T4 = T5 = T3
    if mode == "commit":
        Hx = hooks.inv_h(alpha, Dflat)
        T4 = _now(xp)
        tm["inv_h"] = T4 - T3
        comH, stH = PCS.commit(xp.concatenate([Hx[:, 0], Hx[:, 1]]), pp, xp=xp)
        tr.absorb("pbs/comH", _com_bytes(comH))
        T5 = _now(xp, trim=True)
        tm["commitH"] = T5 - T4
        proof["comH"] = bytes(comH.root)

    # ---- main sumcheck (Z1, Z2)
    msgs, pt, vals = _main_sumcheck(geo, xp, D, ACC, MONO, bsk_x, tr, tm)
    proof["main_msgs"] = msgs
    proof.update(vals)
    tr.absorb("pbs/main/finals", np.concatenate([vals["v_cur"], vals["v_next"], vals["v_mono"],
                                                 vals["v_D"].reshape(-1)]))
    del D, ACC, MONO, ACCc, bsk_x
    T6 = _now(xp, trim=True)
    tm["main_sumcheck"] = T6 - T5

    # ---- (M) monomial well-formedness on the committed MONO block
    rho_m = tr.challenge_ext_vec(geo.kM)
    sig = tr.challenge_ext_vec(geo.kM - geo.lN)
    beta = chal(tr)
    tr.absorb("pbs/mono/claim", beta)
    eqs = xp.repeat(hooks.eq_table(sig, xp), N, axis=0)
    msgs_m, pt_m, fin_m = sc_prove([hooks.eq_table(rho_m, xp), MONOc.reshape(-1), eqs],
                                   [(0, [(None, (1, 1, 1)), (E(P - 1), (1,))]), (2, [(beta, (1, 1))])],
                                   4, tr, "pbs/mono")
    del eqs
    proof.update(mono_msgs=msgs_m, v_m=fin_m[1])
    tr.absorb("pbs/mono/final", fin_m[1])
    del MONOc
    T7 = _now(xp, trim=True)
    tm["mono"] = T7 - T6

    # ---- (R) LogUp range check of every digit
    if mode == "commit":
        rho_r = tr.challenge_ext_vec(geo.kD)
        beta_r = chal(tr)
        S = np.asarray(to_np(e_sum(Hx, 0)), dtype=U64)
        tr.absorb("pbs/logup/S", S)
        tr.absorb("pbs/logup/k", np.array([geo.kD, 3], dtype=U64))
        msgs_r = np.zeros((geo.kD, 4, 2), dtype=U64)
        z = np.zeros((geo.kD, 2), dtype=U64)
        TR = [hooks.eq_table(rho_r, xp), Hx, Dflat]
        del Hx
        for j in range(geo.kD):
            TR = to_host_if_small(TR)
            msgs_r[j] = hooks.logup_round(TR[0], TR[1], TR[2], alpha, beta_r)
            tr.absorb("pbs/logup/round", msgs_r[j])
            r = chal(tr)
            z[j] = r
            TR = hooks.fold_tables(TR, r)
        fin_r = finals(TR)
        del TR
        proof.update(logup_msgs=msgs_r, S=S, v_H=fin_r[1], v_D2=fin_r[2])
        tr.absorb("pbs/logup/finals", np.concatenate([fin_r[1], fin_r[2]]))
        v_D2 = fin_r[2]
    else:
        root, g_msgs, g_vals, z, S, v_D2 = _gkr_prove(geo, xp, Dflat, alpha, tr, tm)
        proof.update(gkr_root=root, gkr_msgs=g_msgs, gkr_vals=g_vals)
    del Dc, Dflat
    T8 = _now(xp, trim=True)
    tm["logup"] = T8 - T7

    # ---- ONE linear opening per commitment
    c = tr.challenge_ext_vec(N_FIXED_COEFS + 2 * L)
    vals = {k: proof[k] for k in ("v_cur", "v_next", "v_mono", "v_D", "v_m")}
    vals.update(v_D2=v_D2, S=S)
    terms, K = _t1_terms(geo, pt, pt_m, z, alpha, c)
    claim1 = _t1_claim(geo, pt, c, vals, ct_a, ct_b, K)
    W1 = build_weights(geo, terms, geo.k1, xp)
    T9 = _now(xp)
    tm["weights1"] = T9 - T8
    proof["open1"] = _open(st1, W1, claim1, tr)
    del W1
    T10 = _now(xp, trim=True)
    tm["open1"] = T10 - T9
    T12 = T10
    if mode == "commit":
        WH = build_weights(geo, _h_terms(z), geo.kH, xp, block_of={"H": (0, geo.kH)})
        T11 = _now(xp)
        tm["weightsH"] = T11 - T10
        proof["openH"] = _open(stH, WH, proof["v_H"], tr)
        del WH
        T12 = _now(xp)
        tm["openH"] = T12 - T11
    tm["total"] = T12 - T0
    return proof, _mono_handle(geo, com1, st1)


# ----------------------------------------------------------------------------- verifier
LAST_FAIL = None   # stage of the last rejection (shape/main/mono/range/open1/openH), for tests
_COMMON_KEYS = ("com", "main_msgs", "v_cur", "v_next", "v_mono", "v_D", "mono_msgs", "v_m", "open1")
PROOF_KEYS = {"commit": _COMMON_KEYS + ("comH", "logup_msgs", "S", "v_H", "v_D2", "openH"),
              "gkr": _COMMON_KEYS + ("gkr_root", "gkr_msgs", "gkr_vals")}


def _fail(stage):
    global LAST_FAIL
    LAST_FAIL = stage
    return False


def _eqE(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape == (2,) and bool(np.array_equal(a, b))


def verify_blind_rotation_batch(params, bsk, ct_bits, proof, pcs_params=None, timings=None,
                                bsk_hash=None, logup=None, *, batch, context):
    """Returns a RotationResult: truthy iff accepted; unpacks as (accepted, MonoHandle or None).

    batch: the number of ciphertexts the VERIFIER expects (a different len(ct_bits) is a
    rejection); context: the verifier's run context (bytes, at least MIN_CONTEXT_BYTES: a fresh
    nonce and whatever labels the run), absorbed after the statement, so a proof made for
    another context is rejected.  Both are required keywords (review A8).

    The proof and the public outputs are first rebuilt by zkprobe.canon.canon (exact builtin
    types and plain uint64 arrays only; anything else is a rejection).  Every size and
    parameter is derived from (params, len(ct_bits), pcs_params or the pinned default): the
    proof carries no size, no parameter and no object, only 32-byte roots, uint64 arrays and
    serialised openings, and the two commitments are rebuilt by the verifier from the roots
    and its own parameters.  Any malformed element or exception is a rejection.
    bsk_hash: the verifier's OWN precomputed bsk_digest(bsk) (optional, to avoid rehashing
    the key for every proof)."""
    global LAST_FAIL
    LAST_FAIL = None
    handle = None
    try:
        proof, ct_bits = canon(proof), canon(ct_bits)
        if type(ct_bits) not in (list, tuple):
            raise ValueError("ct_bits must be a list")
        _check_context(context)
        if type(batch) is not int or batch < 1 or len(ct_bits) != batch:
            raise ValueError("batch size differs from the verifier's")
        geo = Geometry(params, batch)
        pp = default_pcs_params() if pcs_params is None else pcs_params
        mode = DEFAULT_LOGUP if logup is None else logup
        if mode not in LOGUP_MODES:
            raise ValueError("unknown LogUp mode")
        ok = _verify(geo, bsk, ct_bits, proof, pp, {} if timings is None else timings, bsk_hash, mode, context)
        if ok is True:
            handle = _mono_handle(geo, _make_com(proof["com"], geo.k1, pp))
    except Exception as exc:
        LAST_FAIL = "exception: %r" % (exc,)
        ok = False
    return RotationResult(True, handle) if ok is True and handle is not None else RotationResult(False, None)


def _verify(geo, bsk, ct_bits, proof, pp, tm, bsk_hash, mode, context):
    T0 = time.perf_counter()
    N, n, L, n_p = geo.N, geo.n, geo.L, geo.n_p
    keys = PROOF_KEYS[mode]
    if type(proof) is not dict or len(proof) != len(keys) or any(k not in proof for k in keys):
        return _fail("shape")
    bsk = np.asarray(bsk)
    if bsk.shape != (n, 2 * L, 2, N) or bsk.dtype != U64 or bool((bsk >= U64(P)).any()):
        return _fail("shape")
    ct_a, ct_b = _norm_cts(geo, ct_bits)
    try:
        com1 = _make_com(proof["com"], geo.k1, pp)
        v_cur, v_next, v_mono, v_m = (_canon(proof[k], (2,)) for k in ("v_cur", "v_next", "v_mono", "v_m"))
        v_D = _canon(proof["v_D"], (2 * L, 2))
        main_msgs = _canon(proof["main_msgs"], (geo.k_main, 4, 2))
        mono_msgs = _canon(proof["mono_msgs"], (geo.kM, 5, 2))
        if type(proof["open1"]) is not bytes:
            raise ValueError("openings must be byte strings")
        if mode == "commit":
            comH = _make_com(proof["comH"], geo.kH, pp)
            S, v_H, v_D2 = (_canon(proof[k], (2,)) for k in ("S", "v_H", "v_D2"))
            logup_msgs = _canon(proof["logup_msgs"], (geo.kD, 4, 2))
            if type(proof["openH"]) is not bytes:
                raise ValueError("openings must be byte strings")
        else:
            gkr_root = _canon(proof["gkr_root"], (2, 2))
            gkr_msgs = _canon(proof["gkr_msgs"], (geo.kD * (geo.kD - 1) // 2, 4, 2))
            gkr_vals = _canon(proof["gkr_vals"], (geo.kD, 4, 2))
    except ValueError:
        return _fail("shape")
    tr = Transcript(DOMAIN)
    _statement(tr, geo, bsk_digest(bsk) if bsk_hash is None else bsk_hash, ct_a, ct_b, pp, mode)
    tr.absorb("pbs/context", context)
    tr.absorb("pbs/com", _com_bytes(com1))
    alpha = chal(tr)
    if geo.alpha_is_pole(alpha):
        return _fail("range")
    if mode == "commit":
        tr.absorb("pbs/comH", _com_bytes(comH))
    T1 = time.perf_counter()
    tm["statement"] = T1 - T0
    # ---- main sumcheck
    rho = tr.challenge_ext_vec(geo.k_main)
    a1, a2 = chal(tr), chal(tr)
    tr.absorb("pbs/main/claim", E(0))
    res = sc_verify(main_msgs, E(0), geo.k_main, 3, tr, "pbs/main")
    if res is None:
        return _fail("main")
    pt, final = res
    t_pt, i_pt, k_pt, b_pt = geo.split_main(pt)
    eq_t = hooks.reference("eq_table")(t_pt, np)
    eq_i = hooks.reference("eq_table")(i_pt, np)
    T2 = time.perf_counter()
    bsk_v = _bsk_at(geo, bsk, eq_t, eq_i)                                  # (2L, 2, 2): the key at (t*, i*)
    tm["bsk_eval"] = time.perf_counter() - T2
    inner = e_add(e_sub(e_mul(e_sub(a1, a2), v_cur), e_mul(a1, e_mul(v_mono, v_cur))), e_mul(a2, v_next))
    for r in range(2 * L):
        q = e_add(e_mul(e_sub(E(1), k_pt), _q_at(geo, a1, a2, bsk_v, r, 0)),
                  e_mul(k_pt, _q_at(geo, a1, a2, bsk_v, r, 1)))
        inner = e_add(inner, e_mul(v_D[r], q))
    if not _eqE(e_mul(eq_eval(rho, pt), inner), final):
        return _fail("main")
    tr.absorb("pbs/main/finals", np.concatenate([v_cur, v_next, v_mono, v_D.reshape(-1)]))
    # ---- (M)
    rho_m = tr.challenge_ext_vec(geo.kM)
    sig = tr.challenge_ext_vec(geo.kM - geo.lN)
    beta = chal(tr)
    tr.absorb("pbs/mono/claim", beta)
    res = sc_verify(mono_msgs, beta, geo.kM, 4, tr, "pbs/mono")
    if res is None:
        return _fail("mono")
    pt_m, final = res
    v2 = e_mul(v_m, v_m)
    expect = e_add(e_mul(eq_eval(rho_m, pt_m), e_sub(e_mul(v2, v_m), v_m)),
                   e_mul(beta, e_mul(eq_eval(sig, pt_m[geo.lN:]), v2)))
    if not _eqE(expect, final):
        return _fail("mono")
    tr.absorb("pbs/mono/final", v_m)
    # ---- (R)
    if mode == "commit":
        rho_r = tr.challenge_ext_vec(geo.kD)
        beta_r = chal(tr)
        tr.absorb("pbs/logup/S", S)
        res = sc_verify(logup_msgs, e_add(E(1), e_mul(beta_r, S)), geo.kD, 3, tr, "pbs/logup")
        if res is None:
            return _fail("range")
        z, final = res
        expect = e_add(e_mul(eq_eval(rho_r, z), e_mul(v_H, e_sub(alpha, v_D2))), e_mul(beta_r, v_H))
        if not _eqE(expect, final):
            return _fail("range")
        tr.absorb("pbs/logup/finals", np.concatenate([v_H, v_D2]))
    else:
        res = _gkr_verify(geo, alpha, gkr_root, gkr_msgs, gkr_vals, tr)
        if res is None:
            return _fail("range")
        z, S, v_D2 = res
    # ---- the two openings
    c = tr.challenge_ext_vec(N_FIXED_COEFS + 2 * L)
    vals = {"v_cur": v_cur, "v_next": v_next, "v_mono": v_mono, "v_D": v_D, "v_m": v_m, "v_D2": v_D2, "S": S}
    terms, K = _t1_terms(geo, pt, pt_m, z, alpha, c)
    claim1 = _t1_claim(geo, pt, c, vals, ct_a, ct_b, K)
    T3 = time.perf_counter()
    tm["sumchecks_and_claims"] = T3 - T1 - tm["bsk_eval"]
    if not _check_opening(com1, claim1, proof["open1"], tr,
                          lambda r: weights_eval(geo, terms, geo.k1, np.asarray(r, dtype=U64)), pp):
        return _fail("open1")
    T5 = T4 = time.perf_counter()
    tm["open1"] = T4 - T3
    if mode == "commit":
        h_terms = _h_terms(z)
        if not _check_opening(comH, v_H, proof["openH"], tr,
                              lambda r: weights_eval(geo, h_terms, geo.kH, np.asarray(r, dtype=U64),
                                                     block_of={"H": (0, geo.kH)}), pp):
            return _fail("openH")
        T5 = time.perf_counter()
        tm["openH"] = T5 - T4
    tm["total"] = T5 - T0
    return True


# ----------------------------------------------------------------------------- hand-over
def mono_weights(handle, w_mono, xp=np):
    """Embed weights on the MONO block ((batch * rows * N, 2) E, layout of MonoHandle) into
    a weight table for the whole commitment (zero outside the block)."""
    w_mono = xp.asarray(w_mono)
    assert w_mono.shape == (1 << handle.k_block, 2)
    W = xp.zeros((1 << handle.k, 2), dtype=xp.uint64)
    W[handle.offset:handle.offset + (1 << handle.k_block)] = w_mono
    return W


def _bind_mono(tr, com, weights_id, claim):
    """Absorbed before every later MONO opening: the commitment, the caller's description of
    how the weights were derived (weights_id: non-empty bytes, e.g. a domain label and the
    digest of the inputs of the weight derivation), and the claim."""
    if type(weights_id) is not bytes or not weights_id:
        raise ValueError("weights_id must be non-empty bytes")
    tr.absorb("pbs/mono/com", _com_bytes(com))
    tr.absorb("pbs/mono/weights", weights_id)
    tr.absorb("pbs/mono/claim", np.asarray(claim, dtype=U64))


def open_mono(handle, w_mono, claim, tr, xp=np, *, weights_id):
    """Prover of a later proof: serialised opening of  <w_mono, MONO> = claim  against the
    blind-rotation commitment.  The commitment, weights_id and the claim are absorbed here;
    the caller's transcript ``tr`` must in addition already be bound to its own context and to
    whatever weights_id summarises (the weights are not absorbed, only their description)."""
    _bind_mono(tr, handle.commitment, weights_id, claim)
    return _open(handle.state, mono_weights(handle, w_mono, xp), claim, tr)


def verify_mono(handle, claim, opening, tr, w_mono_eval, pcs_params=None, *, weights_id):
    """Verifier of a later proof.  ``handle`` must be the object the verifier's OWN call of
    verify_blind_rotation_batch returned (never one supplied by the prover); ``claim`` and
    ``opening`` come from the prover.  w_mono_eval(r) must return the multilinear extension
    of the MONO weights at r in E^k_block (variables: c, then s, then b).  True / False."""
    try:
        pp = default_pcs_params() if pcs_params is None else pcs_params
        claim, opening = canon(claim), canon(opening)
        claim = _canon(claim, (2,))
        s, k, off = int(handle.k_block), int(handle.k), int(handle.offset)
        com = _make_com(bytes(handle.commitment.root), k, pp)
        _bind_mono(tr, com, weights_id, claim)

        def w_eval(r):
            r = np.asarray(r, dtype=U64)
            return e_mul(eq_bits(r[s:k], off >> s), np.asarray(w_mono_eval(r[:s]), dtype=U64))
        return _check_opening(com, claim, opening, tr, w_eval, pp)
    except Exception:
        return False


def check_mono(params, handle, a_tilde, b_tilde, table):
    """Test helper: does the MONO block of a committed table (host array) match (a~, b~)?"""
    a_t = np.asarray(a_tilde, dtype=np.int64).reshape(-1, params.n_s)
    pad = handle.batch - a_t.shape[0]
    b_t = [int(v) for v in b_tilde]
    if pad:
        a_t = np.concatenate([a_t, np.repeat(a_t[-1:], pad, axis=0)])
        b_t = b_t + [b_t[-1]] * pad
    want = hooks.mono_table(params.N, params.n_s, a_t, b_t).reshape(-1)
    got = np.asarray(to_np(table))[handle.offset:handle.offset + (1 << handle.k_block)]
    return bool(np.array_equal(got, want))


# ----------------------------------------------------------------------------- sizes
def proof_size_breakdown(proof):
    """Bytes per part: sumcheck messages (GKR layers included), scalar values, commitment
    roots, the openings (stored serialised, so these are exact wire sizes)."""
    msg_keys = ("main_msgs", "mono_msgs", "logup_msgs", "gkr_msgs")
    val_keys = ("v_cur", "v_next", "v_mono", "v_D", "v_m", "S", "v_H", "v_D2", "gkr_root", "gkr_vals")
    out = {"sumcheck_msgs": int(sum(np.asarray(proof[k]).size for k in msg_keys if k in proof) * 8),
           "values": int(sum(np.asarray(proof[k]).size for k in val_keys if k in proof) * 8),
           "commitments": len(proof["com"]) + len(proof.get("comH", b"")),
           "open1": len(proof["open1"]), "openH": len(proof.get("openH", b""))}
    out["total"] = sum(out.values())
    return out


def proof_size_bytes(proof):
    return proof_size_breakdown(proof)["total"]
