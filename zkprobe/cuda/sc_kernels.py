"""Fused CuPy hooks for zkprobe.pbsproof_c. No CuPy import until first use."""
from operator import index

import numpy as np

from ..pbsproof_c import gpu, hooks, sc
from ..threshold import _gl
from . import _layout
from .fri_kernels import _cupy, _grid, _launch, _round


def _scalar(x):
    return np.void(np.asarray(x, np.uint64).reshape(2).tobytes())


def _program(groups):
    """Pack pointers and host coefficients into one kernel argument.

    Keep the contiguous arrays alive through launch, including any strided
    inputs which needed copies. Groups use disjoint ranges of pair indices.
    """
    cp = _cupy()
    meta = np.zeros(5 + 6 * 64, np.uint64)
    keep = []
    pairs = count = 0
    for g, (tables, eq, terms) in enumerate(groups):
        if eq is None:
            n = len(tables[terms[0][1][0]])
        else:
            eq = _layout.table(cp, eq, True)
            meta[g] = eq.data.ptr
            keep.append(eq)
            n = len(eq)
        pairs += n // 2
        used = {}
        for c, idx in terms:
            if not 1 <= len(idx) <= 3:
                raise ValueError("expected one to three factors per product")
            start = 5 + 6 * count
            flags = 0
            for pos, a in enumerate(idx):
                if a not in used:
                    t = tables[a]
                    t = _layout.table(cp, t, t.ndim == 2)
                    if len(t) != n:
                        raise ValueError("inconsistent summation domain")
                    used[a] = t
                    keep.append(t)
                t = used[a]
                meta[start+pos] = t.data.ptr
                flags |= (t.ndim == 2) << pos
            if c is not None:
                meta[start+4:start+6] = c
                flags |= 8
            meta[start+3] = flags
            count += 1
        if not g:
            meta[2:4] = pairs, count
    meta[4] = count
    return np.void(meta.tobytes()), pairs, keep


def round_groups(groups, deg):
    """One message for one or two (tables, eq, terms) groups, eq=None for plain terms."""
    if not 1 <= len(groups) <= 2 or sum(len(g[2]) for g in groups) > 64:
        raise ValueError("expected one or two groups, at most 64 products total")
    deg = index(deg)
    if deg not in (2, 3, 4):
        raise ValueError("expected degree 2, 3 or 4")
    program, pairs, keep = _program(groups)
    return _round(f"sc_terms{deg}", pairs, deg+1, program)


def round_eq_terms(tables, eq, terms, deg):
    if len(terms) > 64 or deg not in (2, 3, 4):
        return hooks.reference("round_eq_terms")(tables, eq, terms, deg)
    return round_groups([(tables, eq, terms)], deg)


def fold_tables(tables, r):
    cp = _cupy()
    result = []
    for start in range(0, len(tables), 120):
        ts = [_layout.table(cp, t, t.ndim == 2) for t in tables[start:start+120]]
        meta = np.zeros((120, 4), np.uint64)
        for i, t in enumerate(ts):
            y = cp.empty((len(t)//2, 2), cp.uint64)
            result.append(y)
            meta[i] = t.data.ptr, y.data.ptr, len(y), int(t.ndim == 2)
        tiles = min(65535 // len(ts), _grid(max(map(len, ts)) // 2))
        _launch("sc_fold", tiles*len(ts), np.void(meta.tobytes()), len(ts), tiles, _scalar(r))
    return result


def logup_round(eq, H, D, alpha, beta):
    cp = _cupy()
    D, eq = _layout.round_inputs(cp, D, eq, D.ndim == 2)
    H = _layout.table(cp, H, True)
    if len(H) != len(eq):
        raise ValueError("inconsistent LogUp domains")
    return _round("sc_logup", len(eq)//2, 4, eq, H, D, int(D.ndim == 2),
                  _scalar(alpha), _scalar(beta))


def inv_h(alpha, D):
    cp = _cupy()
    D = _layout.array(cp, D, rank=1)
    out = cp.empty((len(D), 2), cp.uint64)
    _launch("sc_inverse", _grid((len(D)+7)//8), D, out, len(D), _scalar(alpha))
    return out


def digit_counts(D, base_log2):
    cp = _cupy()
    D = _layout.array(cp, D)
    B = 1 << index(base_log2)
    counts = cp.zeros(2*B, cp.uint64)
    _launch("sc_counts", _grid(D.size), D, counts, D.size, B)
    return counts


def tensor_ext(hi, lo):
    cp = _cupy()
    hi = _layout.array(cp, hi, rank=1, ext=True)
    lo = _layout.array(cp, lo, rank=1, ext=True)
    size = len(hi)*len(lo)
    out = cp.empty((size, 2), cp.uint64)
    _launch("sc_tensor", _grid(size), hi, lo, out, len(lo), size)
    return out


def _twiddles(N):
    t = _gl.NegacyclicNTT(N)
    return _cupy().asarray(np.concatenate((t.twist, t.untwist, t.w[N//2], t.w_inv[N//2])))


def _forward(x, N, powers):
    y = _cupy().empty_like(x)
    rows = x.size // N
    _launch("sc_forward", min(65535, rows), x, y, powers, N, rows)
    return y


def ntt_fwd(x, N):
    x = _layout.array(_cupy(), x)
    N = index(N)
    if x.shape[-1] != N or N < 2 or N & (N-1):
        raise ValueError("bad NTT length")
    if N > 4096:
        return gpu.ntt_fwd(x, N)
    return _forward(x, N, _twiddles(N))


def witness_tables(params, bsk, a_tilde, b_tilde, xp=None):
    """Capture the rotation trace on device in three launches per key row."""
    cp = _cupy()
    N, n, L, bits = map(index, (params.N, params.n_s, params.bsk_levels, params.bsk_base_log2))
    if N > 4096 or not 1 <= bits <= 31:
        return hooks.reference("witness_tables")(params, bsk, a_tilde, b_tilde, cp)
    npad, lp = max(2, hooks._np2(n)), hooks._np2(L)
    a = np.asarray(a_tilde, np.int64).reshape(-1, n)
    batch = len(a)
    exp = np.zeros((batch, 2*npad), np.uint64)
    exp[:, :n] = a % (2*N)
    exp[:, npad] = [(-int(b)) % (2*N) for b in b_tilde]
    exp = cp.asarray(exp)
    key = _layout.array(cp, cp.asarray(bsk), rank=4)
    if key.shape != (n, 2*L, 2, N):
        raise ValueError("unexpected bootstrap key shape")
    D = cp.zeros((batch, npad, 2, lp, N), cp.uint64)
    ACC = cp.zeros((batch, 2*npad, 2, N), cp.uint64)
    mono = cp.empty((batch, 2*npad, N), cp.uint64)
    acc = cp.empty((batch, 2, N), cp.uint64)
    digits = cp.empty((batch, 2*L, N), cp.uint64)
    _launch("sc_init", _grid(mono.size), exp, mono, acc, N, npad, batch, int(params.out_value))
    powers = _twiddles(N)
    hat = _forward(acc, N, powers)
    for i in range(n):
        _launch("sc_digits", _grid(acc.size), acc, exp, hat, D, ACC,
                batch, N, npad, L, lp, bits, i)
        _launch("sc_digit_ntt", min(65535, batch*2*L), D, digits, powers,
                batch, N, npad, L, lp, i)
        _launch("sc_update", min(65535, batch*2), digits, key[i], hat, acc, powers, batch, N, L)
    ACC[:, n:npad+1] = hat[:, None]
    return D, ACC, mono


HOOKS = dict(gpu.GPU_HOOKS, round_eq_terms=round_eq_terms, fold_tables=fold_tables,
             logup_round=logup_round, inv_h=inv_h, digit_counts=digit_counts,
             tensor_ext=tensor_ext, ntt_fwd=ntt_fwd, witness_tables=witness_tables)
_previous = None


def install():
    global _previous
    if _previous is None:
        _previous = hooks.installed(), sc.HOST_BELOW
        hooks.install(HOOKS)
        sc.HOST_BELOW = 0  # keep small GPU tables resident until finals()


def uninstall():
    global _previous
    if _previous is not None:
        saved, threshold = _previous
        current = hooks.installed()
        names = [k for k, fn in HOOKS.items() if current.get(k) is fn]
        hooks.uninstall(names)
        hooks.install({k: saved[k] for k in names if k in saved})
        if sc.HOST_BELOW == 0:
            sc.HOST_BELOW = threshold
        _previous = None
