"""CuPy implementations of the pbsproof_c hooks.

Two levels:
  * install() / installed(): versions built ONLY from generic CuPy array operations and the
    kernels zkprobe/cuda had before this package (mul_ext, mul_ext_base, mul_base, add_base,
    sub_base, fold_base, fold_ext, sumcheck_round_*, row_combine, matvec_t, eq_table, ntt,
    intt).  Every extension-field product is one kernel launch instead of ~100 elementwise
    launches of the generic path, but a round is still tens to hundreds of launches.
  * install_fused() / fused(): the above, then the fused kernels of zkprobe/cuda/sc_kernels.py
    (one launch per round, per fold, per witness step) and of zkprobe/cuda/fri_kernels.py (the
    basefold commitment), plus the single-launch main-sumcheck round (round_groups).

    from zkprobe.pbsproof_c import gpu
    with gpu.fused():
        proof, handle = prove_blind_rotation_batch(..., xp=cupy)      # same bytes as xp=numpy

Each function has the signature and the exact semantics of the reference in hooks.py and is
checked against it by hooks.check_hook (tests/test_pbsproof_c.py --gpu).
"""
import contextlib

import numpy as np

from ..field import P, to_np, e_add, e_sub, e_mul, e_from_base, e_inv, fsum
from ..threshold import _gl as tgl
from . import hooks
from .sc import interp, E

U64 = np.uint64
_P = np.uint64(P)
_HALF = np.uint64(tgl.HALF_P)
_M32 = np.uint64(0xFFFFFFFF)
_S32 = np.uint64(32)
TENSOR_CHUNK = 1 << 24          # output entries per launch of tensor_ext
INV_TABLE_MAX = 1 << 20         # inv_h: largest digit span served by a lookup table
INV_TABLE_HOST = 1 << 12        # ... below this span the table is inverted on the host


def _cp():
    import cupy
    return cupy


def _K():
    from ..cuda import kernels
    return kernels


def _c(a):
    cp = _cp()
    return a if a.flags.c_contiguous else cp.ascontiguousarray(a)


def _dot(eq, v):
    """Host E scalar sum_j eq[j] * v[j] for an E table eq and a base or E table v of even
    length: the product-sumcheck kernel returns the sums over even and over odd indices."""
    K = _K()
    r = K.sumcheck_round_base_ext(v, eq) if v.ndim == 1 else K.sumcheck_round_ext_ext(v, eq)
    r = _cp().asnumpy(r)
    return e_add(r[0], r[1])


def _mulx(a, b):
    K = _K()
    ea, eb = a.ndim == 2, b.ndim == 2
    if ea and eb:
        return K.mul_ext(a, b)
    if ea:
        return K.mul_ext_base(a, b)
    if eb:
        return K.mul_ext_base(b, a)
    return K.mul_base(a, b)


def _addx(a, b):
    if a.ndim != b.ndim:
        a = a if a.ndim == 2 else e_from_base(a)
        b = b if b.ndim == 2 else e_from_base(b)
    return _K().add_base(a, b)


def round_eq_terms(tables, eq, terms, deg):
    cp, K = _cp(), _K()
    n = eq.shape[0]
    if n < 4 or n % 4:                                   # the kernels need an even half length
        return hooks.reference("round_eq_terms")(tables, eq, terms, deg)
    out = np.zeros((deg + 1, 2), dtype=U64)
    eq = _c(eq)
    # terms with a single table: sum eq * T is a degree-2 round polynomial -> one fused launch
    groups = {}
    for c, idx in terms:
        if len(idx) == 1:
            t = _c(tables[idx[0]])
            h = K.sumcheck_round_base_ext(t, eq) if t.ndim == 1 else K.sumcheck_round_ext_ext(t, eq)
            h = cp.asnumpy(h)
            for e in range(deg + 1):
                v = h[e] if e < 3 else interp(h, E(e))
                out[e] = e_add(out[e], v if c is None else e_mul(v, np.asarray(c, dtype=U64)))
        else:
            key = None if c is None else np.asarray(c, dtype=U64).tobytes()
            groups.setdefault(key, (c, []))[1].append(idx)
    if not groups:
        return out
    used = sorted({a for _, idxs in groups.values() for idx in idxs for a in idx})
    lo = {a: _c(tables[a][0::2]) for a in used}
    df = {a: K.sub_base(_c(tables[a][1::2]), lo[a]) for a in used}
    eq_cur = _c(eq[0::2])
    eq_df = K.sub_base(_c(eq[1::2]), eq_cur)
    cur = lo
    for e in range(deg + 1):
        if e:
            cur = {a: K.add_base(cur[a], df[a]) for a in used}
            eq_cur = K.add_base(eq_cur, eq_df)
        for c, idxs in groups.values():
            acc = None
            for idx in idxs:
                p = cur[idx[0]]
                for a in idx[1:]:
                    p = _mulx(p, cur[a])
                acc = p if acc is None else _addx(acc, p)
            v = _dot(eq_cur, acc)
            out[e] = e_add(out[e], v if c is None else e_mul(v, np.asarray(c, dtype=U64)))
    return out


def fold_tables(tables, r):
    cp, K = _cp(), _K()
    rg = cp.asarray(np.ascontiguousarray(r, dtype=U64).reshape(2))
    return [K.fold_base(_c(t), rg) if t.ndim == 1 else K.fold_ext(_c(t), rg) for t in tables]


def logup_round(eq, H, D, alpha, beta):
    cp, K = _cp(), _K()
    n = eq.shape[0]
    if n < 4 or n % 4:
        return hooks.reference("logup_round")(eq, H, D, alpha, beta)
    alpha, beta = np.asarray(alpha, dtype=U64), np.asarray(beta, dtype=U64)
    eq, H, D = _c(eq), _c(H), _c(D)
    h2 = cp.asnumpy(K.sumcheck_round_ext_ext(H, eq))                   # sum eq_e H_e, e = 0, 1, 2
    eq_cur, h_cur, d_cur = _c(eq[0::2]), _c(H[0::2]), _c(D[0::2])
    eq_df = K.sub_base(_c(eq[1::2]), eq_cur)
    h_df = K.sub_base(_c(H[1::2]), h_cur)
    d_df = K.sub_base(_c(D[1::2]), d_cur)
    s_lo = cp.asnumpy(fsum(h_cur, axis=0))                             # sum H_e = s_lo + e * s_df
    s_df = cp.asnumpy(fsum(h_df, axis=0))
    out = np.zeros((4, 2), dtype=U64)
    s_cur = s_lo
    for e in range(4):
        if e:
            eq_cur, h_cur, d_cur = K.add_base(eq_cur, eq_df), K.add_base(h_cur, h_df), K.add_base(d_cur, d_df)
            s_cur = e_add(s_cur, s_df)
        ehd = _dot(K.mul_ext(eq_cur, h_cur), d_cur)                    # sum eq_e H_e D_e
        eh = h2[e] if e < 3 else interp(h2, E(e))
        out[e] = e_add(e_sub(e_mul(alpha, eh), ehd), e_mul(beta, s_cur))
    return out


def inv_h(alpha, D):
    """Digits span a small interval around 0: invert the distinct values once (on the GPU,
    generic field code) and gather.  Falls back to the reference for a wide span."""
    cp = _cp()
    D = _c(D)
    v = cp.where(D > _HALF, D - _P, D).view(cp.int64)                  # centred representative
    lo, hi = int(v.min()), int(v.max())
    if hi - lo >= INV_TABLE_MAX:
        return hooks.reference("inv_h")(alpha, D)
    al = np.asarray(alpha, dtype=U64)[None, :]
    if hi - lo < INV_TABLE_HOST:                     # a few hundred inversions: host numpy is faster
        table = cp.asarray(e_inv(e_sub(al, e_from_base(tgl.from_signed(np.arange(lo, hi + 1, dtype=np.int64))))))
    else:
        vals = cp.arange(lo, hi + 1, dtype=cp.int64)
        vals = cp.where(vals < 0, vals.view(cp.uint64) + _P, vals.view(cp.uint64))
        table = e_inv(e_sub(cp.asarray(al), e_from_base(vals)))
    return table[v - np.int64(lo)]


def gkr_layer(p, q):
    K = _K()
    if q.shape[0] < 2:
        return hooks.reference("gkr_layer")(p, q)
    q0, q1 = _c(q[0::2]), _c(q[1::2])
    qq = K.mul_ext(q0, q1)
    if p is None:
        return K.add_base(q0, q1), qq
    return K.add_base(K.mul_ext(_c(p[0::2]), q1), K.mul_ext(_c(p[1::2]), q0)), qq


def _bit_reverse(N):
    bits = N.bit_length() - 1
    idx = np.arange(N)
    out = np.zeros(N, dtype=np.int64)
    for k in range(bits):
        out |= ((idx >> k) & 1) << (bits - 1 - k)
    return out


_PERM = {}


def _perm(N):
    """Index array p with  numpy_order = kernel_order[..., p]  (checked once per N)."""
    if N not in _PERM:
        cp, K = _cp(), _K()
        p = _bit_reverse(N)
        x = np.random.default_rng(N).integers(0, P, size=(2, N), dtype=np.uint64)
        want = tgl.NegacyclicNTT(N).fwd(x)
        got = cp.asnumpy(K.ntt(cp.asarray(x)))[:, p]
        _PERM[N] = cp.asarray(p) if np.array_equal(want, got) else None
    return _PERM[N]


def _kernel_ntt_ok(N):
    from ..cuda import _layout
    return N in _layout.NTT_SIZES and _perm(N) is not None


def ntt_fwd(x, N):
    if not _kernel_ntt_ok(N):
        return hooks.reference("ntt_fwd")(x, N)
    cp, K = _cp(), _K()
    shape = x.shape
    out = K.ntt(_c(x).reshape(-1, N))
    return cp.ascontiguousarray(out[:, _perm(N)]).reshape(shape)


def row_combine(M, w):
    return _K().row_combine(_c(M), _c(w))


def col_combine(w, M):
    cp, K = _cp(), _K()
    M = _c(M)
    return cp.stack([K.matvec_t(M, _c(w[:, 0])), K.matvec_t(M, _c(w[:, 1]))], axis=1)


def tensor_ext(hi, lo):
    cp, K = _cp(), _K()
    m, n = hi.shape[0], lo.shape[0]
    out = cp.empty((m * n, 2), dtype=cp.uint64)
    step = max(1, TENSOR_CHUNK // n)
    lo_t = None
    for s in range(0, m, step):
        e = min(m, s + step)
        if lo_t is None or lo_t.shape[0] != (e - s) * n:
            lo_t = cp.tile(lo, (e - s, 1))
        out[s * n:e * n] = K.mul_ext(cp.repeat(hi[s:e], n, axis=0), lo_t)
    return out


def eq_table(r, xp=None):
    cp = _cp()
    r = np.ascontiguousarray(r, dtype=U64).reshape(-1, 2)
    return _K().eq_table(cp.asarray(r))


_BSK_CACHE = {}


def _bsk_kernel_order(bsk, N):
    """The key in the slot order of kernels.ntt (cached for the last key object)."""
    cp = _cp()
    hit = _BSK_CACHE.get("k")
    if hit is not None and hit[0] is bsk:
        return hit[1]
    g = cp.ascontiguousarray(cp.asarray(bsk)[..., _perm(N)])
    _BSK_CACHE["k"] = (bsk, g)
    return g


def witness_tables(params, bsk, a_tilde, b_tilde, xp=None):
    """Batched blind rotation on the GPU with capture of the digits and of the accumulator
    before every step (same steps as zkprobe.threshold.tfhe_gpu.blind_rotate_batch, which is
    bit-identical to tfhe.blind_rotate; here no step is skipped)."""
    cp, K = _cp(), _K()
    N, n, L, Bg = params.N, params.n_s, params.bsk_levels, params.bsk_base_log2
    if not _kernel_ntt_ok(N) or not 0 < Bg * (L - 1) < 63:
        return hooks.reference("witness_tables")(params, bsk, a_tilde, b_tilde, cp)
    n_p, L_p = max(2, hooks._np2(n)), hooks._np2(L)
    a_t = np.asarray(a_tilde, dtype=np.int64).reshape(-1, n)
    Bt = a_t.shape[0]
    perm = _perm(N)
    bsk_g = _bsk_kernel_order(bsk, N)
    tv = np.full(N, params.out_value, dtype=np.uint64)
    acc0 = np.zeros((Bt, 2, N), dtype=np.uint64)
    for k in range(Bt):
        acc0[k, 1] = tgl.negacyclic_rotate(tv, -int(b_tilde[k]))
    acc = cp.asarray(acc0)
    a_gpu = cp.asarray(np.ascontiguousarray(a_t.T))                      # (n, Bt)
    j = cp.arange(N, dtype=cp.int64)[None, :]
    mask = np.int64((1 << Bg) - 1)
    half = np.int64(1 << (Bg - 1))
    offset = np.uint64(sum((1 << (Bg - 1)) << (Bg * l) for l in range(L - 1)))
    shifts = cp.asarray(np.arange(L - 1, dtype=np.int64) * Bg).reshape(1, 1, L - 1, 1)
    top_shift = np.int64(Bg * (L - 1))
    wrap_fix = np.int64(1 << (64 - Bg * (L - 1)))
    two32 = cp.full((Bt, 2, N), 1 << 32, dtype=cp.uint64)
    shape4 = (Bt, 2 * L, 2, N)
    D = cp.zeros((Bt, n_p, 2, L_p, N), dtype=cp.uint64)
    ACC = cp.zeros((Bt, 2 * n_p, 2, N), dtype=cp.uint64)

    def acc_hat():
        return K.ntt(acc.reshape(Bt * 2, N))[:, perm].reshape(Bt, 2, N)

    for i in range(n):
        ACC[:, i] = acc_hat()
        # X^{a_i} * acc - acc (per-row monomial rotation: gather + sign fix-up)
        idx = (j - a_gpu[i][:, None]) & np.int64(2 * N - 1)
        src = cp.broadcast_to((idx & np.int64(N - 1))[:, None, :], acc.shape)
        flip = (idx >= N)[:, None, :]
        rot = cp.take_along_axis(acc, src, axis=2)
        rot = cp.where(flip & (rot != 0), _P - rot, rot)
        diff = K.sub_base(rot, acc)
        # exact signed gadget decomposition (closed form of tfhe.signed_decompose)
        v = cp.where(diff > _HALF, diff - _P, diff)
        u = (v + offset).view(cp.int64)
        low = ((u[:, :, None, :] >> shifts) & mask) - half
        lowu = low.view(cp.uint64)
        dig = cp.empty((Bt, 2, L, N), dtype=cp.uint64)
        dig[:, :, :L - 1, :] = cp.where(low < 0, lowu + _P, lowu)
        top = u >> top_shift
        top = cp.where((v.view(cp.int64) >= 0) & (u < 0), top + wrap_fix, top)
        topu = top.view(cp.uint64)
        dig[:, :, L - 1, :] = cp.where(top < 0, topu + _P, topu)
        D[:, i, :, :L] = dig
        dhat = K.ntt(dig.reshape(Bt * 2 * L, N)).reshape(Bt, 2 * L, 1, N)
        prod = K.mul_base(cp.broadcast_to(dhat, shape4), cp.broadcast_to(bsk_g[i][None], shape4))
        lo = (prod & _M32).sum(axis=1, dtype=cp.uint64)
        hi = (prod >> _S32).sum(axis=1, dtype=cp.uint64)
        s = K.add_base(lo, K.mul_base(hi, two32))
        acc = K.add_base(acc, K.intt(s.reshape(Bt * 2, N)).reshape(Bt, 2, N))
    ACC[:, n:n_p + 1] = acc_hat()[:, None]
    MONO = cp.asarray(hooks.mono_table(N, n, a_t, b_tilde))
    return D, ACC, MONO


GPU_HOOKS = {"round_eq_terms": round_eq_terms, "fold_tables": fold_tables, "logup_round": logup_round,
             "inv_h": inv_h, "gkr_layer": gkr_layer, "witness_tables": witness_tables, "ntt_fwd": ntt_fwd,
             "row_combine": row_combine, "col_combine": col_combine, "tensor_ext": tensor_ext,
             "eq_table": eq_table}


def install(names=None):
    """Install the CuPy + existing-kernel hooks (all, or the given names)."""
    hooks.install({k: v for k, v in GPU_HOOKS.items() if names is None or k in names})


def uninstall():
    hooks.uninstall()


@contextlib.contextmanager
def installed(names=None):
    install(names)
    try:
        yield
    finally:
        uninstall()


# ----------------------------------------------------------------------------- fused kernels
def _fused_round_groups(groups, deg):
    """round_groups through zkprobe.cuda.sc_kernels.round_groups (one launch for the message)
    when its limits allow (at most two groups, 64 products, degree 2..4), else the reference."""
    from ..cuda import sc_kernels
    if 1 <= len(groups) <= 2 and deg in (2, 3, 4) and sum(len(g[2]) for g in groups) <= 64 \
            and all(len(idx) <= 3 for g in groups for _, idx in g[2]):
        return np.ascontiguousarray(to_np(sc_kernels.round_groups(groups, deg)), dtype=U64)
    return hooks.reference("round_groups")(groups, deg)


def install_fused():
    """Install the fused CUDA kernels written for these hooks (zkprobe/cuda/sc_kernels.py) and
    for the commitment (zkprobe/cuda/fri_kernels.py); hooks they do not cover keep the
    versions of this file.  sc_kernels.install() also sets sc.HOST_BELOW = 0 (small tables
    stay on the GPU)."""
    from ..cuda import fri_kernels, sc_kernels
    install()
    fri_kernels.install()
    sc_kernels.install()
    hooks.install({"round_groups": _fused_round_groups})


def uninstall_fused():
    from ..cuda import fri_kernels, sc_kernels
    hooks.uninstall(["round_groups"])
    sc_kernels.uninstall()
    fri_kernels.uninstall()
    uninstall()


@contextlib.contextmanager
def fused():
    install_fused()
    try:
        yield
    finally:
        uninstall_fused()
