"""Hot spots of the pbsproof_c prover, as swappable module-level functions.

Every function here is the REFERENCE implementation: it defines the exact semantics.  All of
them only use zkprobe.field arithmetic, so they run unchanged on numpy AND on CuPy arrays
(generic CuPy path: many small elementwise launches).  The prover always calls them through
the module attribute (``hooks.round_eq_terms(...)``), which is a dispatcher: numpy inputs run
the reference, CuPy inputs run the implementation registered with ``install({name: fn})`` if
any (``uninstall()`` removes them).  zkprobe/pbsproof_c/gpu.py registers versions built from
the kernels zkprobe.cuda had before this package (gpu.install) and the fused kernels of
zkprobe/cuda/sc_kernels.py (gpu.install_fused).

Conventions (identical to the rest of the project):
  * base-field array: uint64, canonical in [0, p), p = 2^64 - 2^32 + 1;
  * E array: trailing axis of size 2, value a[..., 0] + a[..., 1] X, X^2 = 7;
  * a TABLE is a flat array, shape (n,) [base] or (n, 2) [E]; it is told apart by ndim, never
    by its length; variable 0 of its multilinear extension is the least significant index bit;
  * "xp array" = numpy or CuPy array; all array arguments of one call live on the same device;
  * challenges / coefficients are HOST numpy E scalars of shape (2,);
  * round messages are returned as HOST numpy arrays.
Exact field arithmetic: any implementation returning the same field elements is
byte-identical, whatever the order of the additions.

check_hook(name, impl) compares a replacement with the reference on random inputs (numpy
inputs are uploaded with ``to_xp`` and results downloaded); tests/test_pbsproof_c.py runs it
on the reference itself and on the GPU versions when a GPU is present.
"""
import time

import numpy as np

from ..field import (P, xp_of, to_np, add, sub, mul, fsum, e_add, e_sub, e_mul, e_mul_base,
                     e_from_base, e_inv, e_sum)
from ..threshold import _gl as tgl
from ..threshold import tfhe

U64 = np.uint64

HOOKS = ("round_eq_terms", "round_groups", "fold_tables", "logup_round", "inv_h", "gkr_layer", "witness_tables",
         "ntt_fwd", "row_combine", "col_combine", "tensor_ext", "eq_table", "digit_counts")


def _E(x):
    return np.array([int(x) % P, 0], dtype=U64)


def _mulx(a, b):
    """Product of two tables of the same length, each base (n,) or E (n, 2)."""
    ea, eb = a.ndim == 2, b.ndim == 2
    if ea and eb:
        return e_mul(a, b)
    if ea:
        return e_mul_base(a, b)
    if eb:
        return e_mul_base(b, a)
    return mul(a, b)


# ----------------------------------------------------------------------------- sumcheck rounds
def round_eq_terms(tables, eq, terms, deg):
    """Round polynomial of   sum_x eq(x) * sum_{(c, idx) in terms} c * prod_{a in idx} T_a(x).

    tables : list of xp tables, each (n,) base or (n, 2) E, the same even n for all;
             entries that no term refers to may be None.
    eq     : xp E table (n, 2) (any E table: it is not assumed to be an eq table).
    terms  : list of (c, idx); c is None (coefficient 1) or a host E scalar (2,); idx is a
             non-empty tuple of indices into ``tables`` (repetitions allowed, e.g. (1, 1, 1)).
    deg    : 1 + the largest len(idx).
    Returns host uint64 (deg + 1, 2):
        out[e] = sum_{j < n/2} eq_e[j] * sum_{(c, idx)} c * prod_{a in idx} T_{a,e}[j]
    where for every table T (eq included)  T_e[j] = T[2j] + e * (T[2j+1] - T[2j]),  e = 0..deg.
    """
    xp = xp_of(eq)
    used = sorted({a for _, idx in terms for a in idx})
    lo = {a: tables[a][0::2] for a in used}
    df = {a: sub(tables[a][1::2], tables[a][0::2]) for a in used}
    eq_lo, eq_df = eq[0::2], sub(eq[1::2], eq[0::2])
    coefs = [None if c is None else xp.asarray(np.asarray(c, dtype=U64)) for c, _ in terms]
    out = np.zeros((deg + 1, 2), dtype=U64)
    cur, eq_cur = dict(lo), eq_lo
    for e in range(deg + 1):
        if e > 0:
            cur = {a: add(cur[a], df[a]) for a in used}
            eq_cur = add(eq_cur, eq_df)
        acc = None
        for c, (_, idx) in zip(coefs, terms):
            p = cur[idx[0]]
            for a in idx[1:]:
                p = _mulx(p, cur[a])
            if p.ndim == 1:
                p = e_from_base(p) if c is None else e_mul_base(c[None, :], p)
            elif c is not None:
                p = e_mul(p, c[None, :])
            acc = p if acc is None else e_add(acc, p)
        out[e] = to_np(e_sum(e_mul(eq_cur, acc), 0))
    return out


def round_groups(groups, deg):
    """Round polynomial of a sum of several round_eq_terms problems that share the folded
    variable but not the table length (the main sumcheck: part A without, part B with the
    batch dimension).

    groups : list of (tables, eq, terms), each exactly as the arguments of round_eq_terms;
             all arrays of all groups live on the same device.
    Returns host uint64 (deg + 1, 2):  sum over the groups of round_eq_terms(tables, eq, terms, deg).
    The reference just adds the per-group results (through the round_eq_terms hook); a fused
    implementation can produce the message in one launch.
    """
    out = np.zeros((deg + 1, 2), dtype=U64)
    for tables, eq, terms in groups:
        out = e_add(out, round_eq_terms(tables, eq, terms, deg))
    return out


def fold_tables(tables, r):
    """Fold variable 0 of every table by the challenge r (host E scalar (2,)).

    tables : list of xp tables (n,) base or (n, 2) E, n even (possibly different n).
    Returns a list of xp E tables (n/2, 2):  out[j] = T[2j] + r * (T[2j+1] - T[2j]).
    """
    out = []
    for t in tables:
        xp = xp_of(t)
        rg = xp.asarray(np.asarray(r, dtype=U64))[None, :]
        lo, d = t[0::2], sub(t[1::2], t[0::2])
        if t.ndim == 1:
            out.append(e_add(e_from_base(lo), e_mul_base(rg, d)))
        else:
            out.append(e_add(lo, e_mul(d, rg)))
    return out


def logup_round(eq, H, D, alpha, beta):
    """Round polynomial of the LogUp sumcheck
        sum_x eq(x) * H(x) * (alpha - D(x)) + beta * H(x).

    eq, H : xp E tables (n, 2);  D : xp table (n,) base or (n, 2) E;  n even.
    alpha, beta : host E scalars (2,).
    Returns host uint64 (4, 2):
        out[e] = sum_{j < n/2} [ eq_e[j] * H_e[j] * (alpha - D_e[j]) + beta * H_e[j] ],  e = 0..3,
    with T_e[j] = T[2j] + e * (T[2j+1] - T[2j]) as in round_eq_terms.
    """
    xp = xp_of(eq)
    al = xp.asarray(np.asarray(alpha, dtype=U64))[None, :]
    be = xp.asarray(np.asarray(beta, dtype=U64))
    d_ext = D.ndim == 2
    eq_c, h_c, d_c = eq[0::2], H[0::2], D[0::2]
    eq_d, h_d, d_d = sub(eq[1::2], eq_c), sub(H[1::2], h_c), sub(D[1::2], d_c)
    out = np.zeros((4, 2), dtype=U64)
    for e in range(4):
        if e > 0:
            eq_c, h_c, d_c = add(eq_c, eq_d), add(h_c, h_d), add(d_c, d_d)
        den = e_sub(al, d_c if d_ext else e_from_base(d_c))
        s1 = e_sum(e_mul(eq_c, e_mul(h_c, den)), 0)
        s2 = e_mul(e_sum(h_c, 0), be)
        out[e] = to_np(e_add(s1, s2))
    return out


# ----------------------------------------------------------------------------- LogUp helper
def inv_h(alpha, D):
    """H[x] = 1 / (alpha - D[x]) in E.

    alpha : host E scalar (2,);  D : xp base table (n,).  Returns xp E table (n, 2).
    (alpha - d has a nonzero X-coordinate with overwhelming probability; if alpha - d = 0 the
    result is 0, as zkprobe.field.e_inv.)  The reference inverts each DISTINCT value once.
    """
    xp = xp_of(D)
    vals, inverse = xp.unique(D, return_inverse=True)
    al = xp.asarray(np.asarray(alpha, dtype=U64))[None, :]
    inv = e_inv(e_sub(al, e_from_base(vals)))
    return inv[inverse.reshape(-1)]


def gkr_layer(p, q):
    """One layer of the fraction-sum tree of the GKR form of LogUp: node j of the output has
    the children 2j and 2j+1 of the input and holds the sum of their fractions p/q.

    q : xp E table (n, 2), n even;  p : xp E table (n, 2), or None for the constant table 1
    (the leaf layer).  Returns (p', q'), xp E tables (n/2, 2):
        p'[j] = p[2j] * q[2j+1] + p[2j+1] * q[2j]        (p = None:  q[2j] + q[2j+1])
        q'[j] = q[2j] * q[2j+1].
    """
    q0, q1 = q[0::2], q[1::2]
    if p is None:
        return e_add(q0, q1), e_mul(q0, q1)
    return e_add(e_mul(p[0::2], q1), e_mul(p[1::2], q0)), e_mul(q0, q1)


def digit_counts(D, base_log2):
    """Multiplicities of the signed digits: xp uint64 array of length 2B, B = 2^base_log2,
    out[y] = #{x : D[x] = y - B/2 (mod p)} for y in [0, B], and 0 for y > B.
    Entries of D outside the digit range are not counted.  D : xp base array (any shape)."""
    xp = xp_of(D)
    B = 1 << base_log2
    idx = add(D.reshape(-1), xp.asarray(np.uint64(B // 2)))        # d + B/2 mod p
    idx = idx[idx <= xp.asarray(np.uint64(B))]
    return xp.bincount(idx.astype(xp.int64), minlength=2 * B).astype(xp.uint64)


# ----------------------------------------------------------------------------- linear algebra
def ntt_fwd(x, N):
    """Negacyclic forward NTT of size N along the last axis of an xp base array, in the slot
    order of zkprobe.threshold._gl.NegacyclicNTT(N).fwd (the order of the bootstrapping key)."""
    ntt = tgl.NegacyclicNTT(N)
    xp = xp_of(x)
    if xp is np:
        return ntt.fwd(np.ascontiguousarray(x, dtype=U64))
    lead = x.shape[:-1]
    x = mul(x, xp.asarray(ntt.twist))
    ln = N // 2
    while ln >= 1:
        x = x.reshape(lead + (N // (2 * ln), 2, ln))
        u, v = x[..., 0, :], x[..., 1, :]
        x = xp.stack([add(u, v), mul(sub(u, v), xp.asarray(ntt.w[ln]))], axis=-2)
        ln //= 2
    return x.reshape(lead + (N,))


def row_combine(M, w):
    """M : xp base matrix (R, n);  w : xp E vector (n, 2).
    Returns xp E (R, 2):  out[r] = sum_c M[r, c] * w[c]."""
    R, n = M.shape
    xp = xp_of(M)
    out = xp.zeros((R, 2), dtype=xp.uint64)
    step = max(1, (1 << 22) // max(n, 1))
    for s in range(0, R, step):
        blk = M[s:s + step]
        out[s:s + step, 0] = fsum(mul(blk, w[None, :, 0]), axis=1)
        out[s:s + step, 1] = fsum(mul(blk, w[None, :, 1]), axis=1)
    return out


def col_combine(w, M):
    """w : xp E vector (R, 2);  M : xp base matrix (R, n).
    Returns xp E (n, 2):  out[c] = sum_r w[r] * M[r, c]."""
    R, n = M.shape
    xp = xp_of(M)
    out = xp.zeros((n, 2), dtype=xp.uint64)
    step = max(1, (1 << 22) // max(n, 1))
    for s in range(0, R, step):
        blk = M[s:s + step]
        out[:, 0] = add(out[:, 0], fsum(mul(blk, w[s:s + step, 0][:, None]), axis=0))
        out[:, 1] = add(out[:, 1], fsum(mul(blk, w[s:s + step, 1][:, None]), axis=0))
    return out


def tensor_ext(hi, lo):
    """hi : xp E vector (m, 2);  lo : xp E vector (n, 2).
    Returns xp E (m * n, 2):  out[i * n + j] = hi[i] * lo[j]."""
    return e_mul(hi[:, None, :], lo[None, :, :]).reshape(-1, 2)


def eq_table(r, xp=np):
    """r : host E point (k, 2).  Returns the xp E table (2^k, 2) with
    out[i] = prod_j (r_j if bit_j(i) else 1 - r_j)   (k = 0: the single entry 1)."""
    r = np.asarray(r, dtype=U64).reshape(-1, 2)
    t = xp.zeros((1, 2), dtype=xp.uint64)
    t[0, 0] = 1
    for j in range(r.shape[0]):
        hi = e_mul(t, xp.asarray(r[j])[None, :])
        t = xp.concatenate([e_sub(t, hi), hi], axis=0)
    return t


# ----------------------------------------------------------------------------- witness
def witness_tables(params, bsk, a_tilde, b_tilde, xp=np):
    """Witness tables of a batch of blind rotations, from the inputs alone.

    params : SignParams (N, n_s = n, bsk_levels = L, bsk_base_log2);  bsk : host uint64
    (n, 2L, 2, N) as tfhe.keygen;  a_tilde : host int64 (Bt, n) in [0, 2N);  b_tilde : host
    ints (Bt,).  With n_p = max(2, pow2(n)), L_p = pow2(L), returns xp uint64 arrays
      D    (Bt, n_p, 2, L_p, N)  D[b, i, k, j] = digit polynomial j of component k of
                                 (X^{a~_i} - 1) * acc_i, exactly tfhe.signed_decompose (the
                                 SignTrace.ext_digits of tfhe.blind_rotate), as field
                                 elements, coefficient form; zero for i >= n or j >= L;
      ACC  (Bt, 2 n_p, 2, N)     ACC[b, i] = ntt_fwd(accumulator before step i) for i < n,
                                 ACC[b, i] = ntt_fwd(final accumulator) for n <= i <= n_p,
                                 zero for i > n_p;
      MONO (Bt, 2 n_p, N)        coefficient vectors of the monomials X^{a~_i} (i < n),
                                 X^{-b~} (i = n_p) and 1 (all other i), mod X^N + 1.
    """
    N, n, L = params.N, params.n_s, params.bsk_levels
    n_p, L_p = max(2, _np2(n)), _np2(L)
    a_tilde = np.asarray(a_tilde, dtype=np.int64).reshape(-1, n)
    Bt = a_tilde.shape[0]
    ntt = tgl.NegacyclicNTT(N)
    evk = tfhe.EvalKeys(ksk_lo=None, ksk_hi=None, bsk=bsk, params=params)
    D = np.zeros((Bt, n_p, 2, L_p, N), dtype=U64)
    ACC = np.zeros((Bt, 2 * n_p, 2, N), dtype=U64)
    for b in range(Bt):
        trace = tfhe.SignTrace()
        acc = tfhe.blind_rotate(a_tilde[b], int(b_tilde[b]), evk, trace)
        D[b, :n, :, :L] = tgl.from_signed(np.stack(trace.ext_digits).astype(np.int64))
        ACC[b, :n] = ntt.fwd(np.stack(trace.acc_inputs))
        ACC[b, n:n_p + 1] = ntt.fwd(acc)
    MONO = mono_table(N, n, a_tilde, b_tilde)
    return xp.asarray(D), xp.asarray(ACC), xp.asarray(MONO)


def mono_table(N, n, a_tilde, b_tilde):
    """Host MONO table (Bt, 2 n_p, N) (see witness_tables): X^e mod X^N + 1 is +1 at position e
    for e < N and -1 at position e - N for N <= e < 2N."""
    n_p = max(2, _np2(n))
    a = np.asarray(a_tilde, dtype=np.int64).reshape(-1, n) % (2 * N)
    Bt = a.shape[0]
    MONO = np.zeros((Bt, 2 * n_p, N), dtype=U64)
    MONO[:, :, 0] = 1
    MONO[:, :n, 0] = 0
    bi, ii = np.meshgrid(np.arange(Bt), np.arange(n), indexing="ij")
    MONO[bi, ii, a % N] = np.where(a >= N, U64(P - 1), U64(1))
    eb = (-np.asarray([int(v) for v in b_tilde], dtype=np.int64)) % (2 * N)
    MONO[:, n_p, 0] = 0
    MONO[np.arange(Bt), n_p, eb % N] = np.where(eb >= N, U64(P - 1), U64(1))
    return MONO


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


# ----------------------------------------------------------------------------- dispatch / install
# The public name of every hook is a DISPATCHER: numpy inputs always run the reference above;
# CuPy inputs run the implementation registered with install() if there is one, and the
# reference otherwise (the reference is generic array code, valid on CuPy arrays too).
_REFERENCE = {name: globals()[name] for name in HOOKS}
_GPU = {}
_DEVICE = {     # which argument decides the device
    "round_eq_terms": lambda tables, eq, terms, deg: xp_of(eq),
    "round_groups": lambda groups, deg: xp_of(groups[0][1]) if len(groups) else np,
    "fold_tables": lambda tables, r: xp_of(tables[0]) if len(tables) else np,
    "logup_round": lambda eq, H, D, alpha, beta: xp_of(eq),
    "inv_h": lambda alpha, D: xp_of(D),
    "gkr_layer": lambda p, q: xp_of(q),
    "digit_counts": lambda D, base_log2: xp_of(D),
    "ntt_fwd": lambda x, N: xp_of(x),
    "row_combine": lambda M, w: xp_of(M),
    "col_combine": lambda w, M: xp_of(M),
    "tensor_ext": lambda hi, lo: xp_of(hi),
    "eq_table": lambda r, xp=np: xp,
    "witness_tables": lambda params, bsk, a_tilde, b_tilde, xp=np: xp,
}


def _dispatcher(name):
    ref, device = _REFERENCE[name], _DEVICE[name]

    def hook(*args, **kwargs):
        impl = _GPU.get(name)
        if impl is not None and device(*args, **kwargs) is not np:
            return impl(*args, **kwargs)
        return ref(*args, **kwargs)
    hook.__name__, hook.__doc__ = name, ref.__doc__
    return hook


for _name in HOOKS:
    globals()[_name] = _dispatcher(_name)


def install(mapping):
    """Register GPU implementations: mapping name -> callable with the reference's signature
    and semantics.  They are called for CuPy inputs only."""
    for name, fn in mapping.items():
        if name not in HOOKS:
            raise KeyError("unknown hook %r" % (name,))
        _GPU[name] = fn


def uninstall(names=None):
    """Remove the registered implementations of the given hooks (default: all)."""
    for name in (HOOKS if names is None else names):
        _GPU.pop(name, None)


def installed():
    return dict(_GPU)


def reference(name):
    """The reference implementation of a hook (numpy or CuPy inputs)."""
    return _REFERENCE[name]


class timed:
    """Context manager: accumulate the wall time spent inside every hook into
    stats["hook/<name>"] (GPU streams are synchronised before and after each call, which
    slows the run slightly but makes the attribution exact)."""

    def __init__(self, stats):
        self.stats = stats
        self.saved = {}

    @staticmethod
    def _sync():
        try:
            import cupy
            cupy.cuda.get_current_stream().synchronize()
        except Exception:
            pass

    def __enter__(self):
        for name in HOOKS:
            fn = globals()[name]
            self.saved[name] = fn

            def wrapped(*a, _fn=fn, _key="hook/" + name, **kw):
                self._sync()
                t0 = time.perf_counter()
                try:
                    return _fn(*a, **kw)
                finally:
                    self._sync()
                    self.stats[_key] = self.stats.get(_key, 0.0) + time.perf_counter() - t0
            globals()[name] = wrapped
        return self

    def __exit__(self, *exc):
        for name, fn in self.saved.items():
            globals()[name] = fn
        return False


# ----------------------------------------------------------------------------- hook checker
def _rand_base(rng, shape):
    return rng.integers(0, P, size=shape, dtype=np.uint64)


def _rand_ext(rng, n):
    return _rand_base(rng, (n, 2))


def check_hook(name, impl, to_xp=None, seed=0, sizes=(2, 8, 64, 1024), witness_cases=None):
    """Compare ``impl`` with the reference implementation of hook ``name`` on random inputs.

    to_xp : callable moving a host numpy array to the device ``impl`` expects (default:
            identity, i.e. impl takes numpy arrays).  Results are moved back with to_np.
    Raises AssertionError on the first mismatch; returns the number of cases checked.
    witness_cases : for "witness_tables", list of (N, n, base_log2, levels, batch); the default
            uses small rings only (the kernels of zkprobe.cuda need N >= 1024: pass such a
            case explicitly on a GPU machine)."""
    if name not in HOOKS:
        raise KeyError(name)
    ref = _REFERENCE[name]
    up = (lambda a: a) if to_xp is None else to_xp
    rng = np.random.default_rng(seed)
    cases = 0

    def same(a, b, what):
        a, b = np.asarray(to_np(a)), np.asarray(to_np(b))
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b), \
            "hook %s: mismatch (%s)" % (name, what)

    def tbl(n, ext):
        return _rand_ext(rng, n) if ext else _rand_base(rng, n)

    if name == "round_eq_terms":
        for n in sizes:
            for kinds in ((0, 0, 0), (1, 1, 1), (0, 1, 0), (1, 0, 1)):
                tabs = [tbl(n, k) for k in kinds] + [None]
                eq = _rand_ext(rng, n)
                c = _rand_base(rng, 2)
                for terms, deg in (([(None, (0, 1)), (c, (2,))], 3),
                                   ([(c, (0, 1, 2)), (None, (0,)), (c, (1, 1))], 4),
                                   ([(None, (2, 2, 2)), (_E(P - 1), (2,))], 4),
                                   ([(c, (0,))], 2),
                                   ([(None, (0, 1)), (None, (1, 2)), (c, (0, 2)), (c, (1,))], 3)):
                    want = ref(tabs, eq, terms, deg)
                    got = impl([None if t is None else up(t) for t in tabs], up(eq), terms, deg)
                    same(got, want, "n=%d kinds=%s terms=%s" % (n, kinds, [i for _, i in terms]))
                    cases += 1
    elif name == "round_groups":
        rre = _REFERENCE["round_eq_terms"]
        for n in sizes:
            for mult in (1, 4):
                c = _rand_base(rng, 2)
                ta = [tbl(n, 1) for _ in range(5)]
                tb = [tbl(mult * n, 0), tbl(mult * n, 1)]
                ea, eb = _rand_ext(rng, n), _rand_ext(rng, mult * n)
                terms_a = [(c, (0,)), (None, (1, 2)), (None, (3, 4)), (c, (4,))]
                terms_b = [(c, (0, 1))]
                want = e_add(rre(ta, ea, terms_a, 3), rre(tb, eb, terms_b, 3))
                got = impl([([up(t) for t in ta], up(ea), terms_a), ([up(t) for t in tb], up(eb), terms_b)], 3)
                same(got, want, "n=%d mult=%d" % (n, mult))
                same(impl([([up(t) for t in ta], up(ea), terms_a)], 3), rre(ta, ea, terms_a, 3), "single n=%d" % n)
                cases += 2
    elif name == "fold_tables":
        for n in sizes:
            tabs = [tbl(n, 0), tbl(n, 1), tbl(2 * n, 1), tbl(2 * n, 0)]
            r = _rand_base(rng, 2)
            want, got = ref(tabs, r), impl([up(t) for t in tabs], r)
            assert len(want) == len(got)
            for a, b in zip(got, want):
                same(a, b, "n=%d" % n)
            cases += 1
    elif name == "logup_round":
        for n in sizes:
            for d_ext in (0, 1):
                eq, H, D = _rand_ext(rng, n), _rand_ext(rng, n), tbl(n, d_ext)
                al, be = _rand_base(rng, 2), _rand_base(rng, 2)
                same(impl(up(eq), up(H), up(D), al, be), ref(eq, H, D, al, be),
                     "n=%d d_ext=%d" % (n, d_ext))
                cases += 1
    elif name == "inv_h":
        for n in sizes:
            for B in (4, 256):
                al = _rand_base(rng, 2)
                D = tgl.from_signed(rng.integers(-B // 2, B // 2 + 1, size=n))
                same(impl(al, up(D)), ref(al, D), "digits n=%d" % n)
                D2 = D.copy()
                D2[rng.integers(0, n)] = _rand_base(rng, ())       # one out-of-range entry
                D2[0] = B                                           # just outside the range
                same(impl(al, up(D2)), ref(al, D2), "out of range n=%d" % n)
                cases += 2
    elif name == "gkr_layer":
        for n in sizes:
            p, q = _rand_ext(rng, n), _rand_ext(rng, n)
            for pp in (p, None):
                want = ref(pp, q)
                got = impl(None if pp is None else up(pp), up(q))
                same(got[0], want[0], "p' n=%d leaf=%s" % (n, pp is None))
                same(got[1], want[1], "q' n=%d leaf=%s" % (n, pp is None))
                cases += 1
    elif name == "digit_counts":
        for n in sizes:
            for lb in (2, 8):
                B = 1 << lb
                D = tgl.from_signed(rng.integers(-B // 2, B // 2 + 1, size=(n // 2, 2)))
                same(impl(up(D), lb), ref(D, lb), "n=%d" % n)
                D[0, 0] = B // 2 + 1
                D[-1, -1] = P - B // 2 - 1
                same(impl(up(D), lb), ref(D, lb), "out of range n=%d" % n)
                cases += 2
    elif name == "ntt_fwd":
        for N in (4, 64, 1024, 2048):
            x = _rand_base(rng, (3, 2, N))
            same(impl(up(x), N), ref(x, N), "N=%d" % N)
            cases += 1
    elif name == "row_combine":
        for R, n in ((1, 2), (5, 64), (300, 1024), (4097, 16)):
            M, w = _rand_base(rng, (R, n)), _rand_ext(rng, n)
            same(impl(up(M), up(w)), ref(M, w), "R=%d n=%d" % (R, n))
            cases += 1
    elif name == "col_combine":
        for R, n in ((1, 2), (5, 64), (300, 1024), (4097, 16)):
            M, w = _rand_base(rng, (R, n)), _rand_ext(rng, R)
            same(impl(up(w), up(M)), ref(w, M), "R=%d n=%d" % (R, n))
            cases += 1
    elif name == "tensor_ext":
        for m, n in ((1, 1), (2, 8), (64, 4), (33, 1024)):
            a, b = _rand_ext(rng, m), _rand_ext(rng, n)
            same(impl(up(a), up(b)), ref(a, b), "m=%d n=%d" % (m, n))
            cases += 1
    elif name == "eq_table":
        xp = xp_of(up(np.zeros(1, dtype=U64)))
        for k in (0, 1, 5, 11):
            r = _rand_ext(rng, k)
            same(impl(r, xp), ref(r, np), "k=%d" % k)
            cases += 1
    elif name == "witness_tables":
        from ..threshold.params import SignParams
        xp = xp_of(up(np.zeros(1, dtype=U64)))
        for N, n, lb, L, Bt in (witness_cases or ((64, 5, 16, 4, 2), (128, 4, 8, 8, 1))):
            params = SignParams(n=8, n_s=n, N=N, bsk_base_log2=lb, bsk_levels=L)
            _, evk = tfhe.keygen(rng.integers(-1, 2, size=8).astype(np.int8), params, rng)
            a_t = rng.integers(0, 2 * N, size=(Bt, n), dtype=np.int64)
            a_t[0, 0] = 0                                           # a step with X^0
            b_t = [int(v) for v in rng.integers(0, 2 * N, size=Bt)]
            want = ref(params, evk.bsk, a_t, b_t, np)
            got = impl(params, evk.bsk, a_t, b_t, xp)
            for a, b, nm in zip(got, want, ("D", "ACC", "MONO")):
                same(a, b, "%s N=%d n=%d" % (nm, N, n))
            cases += 1
    return cases
