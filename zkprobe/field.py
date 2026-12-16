"""Goldilocks field F_p (p = 2^64 - 2^32 + 1) and its quadratic extension.

Conventions
-----------
* Base-field elements are uint64 arrays, canonical in [0, p).
* Extension field E = F_p[X]/(X^2 - 7).  An E-array has a trailing axis of
  size 2: value = a[..., 0] + a[..., 1] * X.
* Every routine works on numpy OR cupy arrays and only uses operations that
  exist in both (wrapping uint64 arithmetic, shifts, masks, comparisons).
"""
import numpy as np

try:  # pragma: no cover - cupy is only present on the GPU pod
    import cupy as _cp
except Exception:  # pragma: no cover
    _cp = None

# uint64 wrap-around is intended everywhere in this module.
np.seterr(over="ignore")

P = 2**64 - 2**32 + 1
NONRESIDUE = 7  # E = F_p[X]/(X^2 - 7); 7 generates F_p^*, so it is a non-residue

_U = np.uint64
_P = _U(P)
_EPS = _U(0xFFFFFFFF)  # 2^32 - 1 = 2^64 mod p
_M32 = _U(0xFFFFFFFF)
_S32 = _U(32)
_W = _U(NONRESIDUE)


def xp_of(a):
    """Array module of ``a``: cupy.get_array_module(a) if cupy is importable, else numpy."""
    if _cp is not None:
        return _cp.get_array_module(a)
    return np


def _xp2(a, b):
    if _cp is not None:
        return _cp.get_array_module(a, b)
    return np


def to_np(a):
    """Move an array to host memory (no-op for numpy)."""
    if hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def _u(xp, a):
    return xp.asarray(a, dtype=xp.uint64)


# ----------------------------------------------------------------------------
# base field
# ----------------------------------------------------------------------------
def add(a, b):
    xp = _xp2(a, b)
    a = _u(xp, a)
    b = _u(xp, b)
    s = a + b
    s = s + (s < a).astype(xp.uint64) * _EPS  # wrapped: 2^64 = 2^32 - 1 (mod p)
    return s - (s >= _P).astype(xp.uint64) * _P


def sub(a, b):
    xp = _xp2(a, b)
    a = _u(xp, a)
    b = _u(xp, b)
    d = a - b
    return d - (a < b).astype(xp.uint64) * _EPS


def neg(a):
    xp = xp_of(a)
    a = _u(xp, a)
    return (_P - a) * (a != 0).astype(xp.uint64)


def mul(a, b):
    """Modular product. 128-bit product from four 32x32 partial products,
    then Goldilocks reduction using 2^64 = 2^32 - 1 and 2^96 = -1 (mod p)."""
    xp = _xp2(a, b)
    a = _u(xp, a)
    b = _u(xp, b)
    al = a & _M32
    ah = a >> _S32
    bl = b & _M32
    bh = b >> _S32
    ll = al * bl
    lh = al * bh
    hl = ah * bl
    hh = ah * bh
    mid = lh + (ll >> _S32)            # <= (2^32-1)^2 + 2^32 - 1 < 2^64
    mid2 = (mid & _M32) + hl           # < 2^64
    lo = (mid2 << _S32) | (ll & _M32)
    hi = hh + (mid >> _S32) + (mid2 >> _S32)
    # reduce hi*2^64 + lo, hi = h_hi*2^32 + h_lo  ->  lo - h_hi + h_lo*(2^32-1)
    h_hi = hi >> _S32
    h_lo = hi & _M32
    t0 = lo - h_hi
    t0 = t0 - (lo < h_hi).astype(xp.uint64) * _EPS
    t1 = h_lo * _EPS
    res = t0 + t1
    res = res + (res < t1).astype(xp.uint64) * _EPS
    return res - (res >= _P).astype(xp.uint64) * _P


def sqr(a):
    return mul(a, a)


def pow_scalar(a, e):
    """a ** e for a python-int exponent e >= 0 (square and multiply)."""
    xp = xp_of(a)
    a = _u(xp, a)
    e = int(e)
    result = xp.ones_like(a)
    base = a
    while e > 0:
        if e & 1:
            result = mul(result, base)
        e >>= 1
        if e:
            base = sqr(base)
    return result


def inv(a):
    """Multiplicative inverse by Fermat (inv(0) = 0)."""
    return pow_scalar(a, P - 2)


def fsum(a, axis=None):
    """Exact modular sum along ``axis``: 32-bit halves are summed separately in
    uint64 (no overflow for fewer than 2^32 terms) and recombined mod p."""
    xp = xp_of(a)
    a = _u(xp, a)
    sl = (a & _M32).sum(axis=axis, dtype=xp.uint64)
    sh = (a >> _S32).sum(axis=axis, dtype=xp.uint64)
    sl = sl - (sl >= _P).astype(xp.uint64) * _P
    sh = sh - (sh >= _P).astype(xp.uint64) * _P
    return add(sl, mul(sh, _U(1 << 32)))


def dot(a, b):
    """Inner product along the last axis."""
    return fsum(mul(a, b), axis=-1)


def from_int(x, xp=None):
    """Embed python ints or (signed) integer arrays as canonical uint64 mod p."""
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return (xp or np).asarray(x % P, dtype=np.uint64)
    if isinstance(x, (list, tuple)):
        return (xp or np).asarray(
            np.array([int(v) % P for v in x], dtype=np.uint64))
    m = xp_of(x)
    if x.dtype == m.uint64:
        out = x - (x >= _P).astype(m.uint64) * _P
    else:
        s = x.astype(m.int64)
        u = s.astype(m.uint64)  # negatives wrap to 2^64 + x; p + x = that - (2^32 - 1)
        out = u - (s < 0).astype(m.uint64) * _EPS
    if xp is not None and xp is not m:
        out = xp.asarray(to_np(out))
    return out


def to_centered(a):
    """Signed representative in (-p/2, p/2] as int64."""
    xp = xp_of(a)
    a = _u(xp, a)
    big = (a > _U((P - 1) // 2)).astype(xp.uint64)
    return (a - big * _P).astype(xp.int64)


def to_pyint(a):
    """Base-field array/scalar -> python int or nested list of python ints."""
    return to_np(a).tolist()


# ----------------------------------------------------------------------------
# extension field E = F_p[X]/(X^2 - 7)
# ----------------------------------------------------------------------------
def e_from_base(a):
    xp = xp_of(a)
    a = _u(xp, a)
    return xp.stack([a, xp.zeros_like(a)], axis=-1)


def e_zero(xp=np):
    return xp.zeros(2, dtype=xp.uint64)


def e_one(xp=np):
    return xp.asarray(np.array([1, 0], dtype=np.uint64))


def e_add(a, b):
    return add(a, b)


def e_sub(a, b):
    return sub(a, b)


def e_neg(a):
    return neg(a)


def e_mul(a, b):
    xp = _xp2(a, b)
    a0, a1 = a[..., 0], a[..., 1]
    b0, b1 = b[..., 0], b[..., 1]
    c0 = add(mul(a0, b0), mul(_W, mul(a1, b1)))
    c1 = add(mul(a0, b1), mul(a1, b0))
    return xp.stack([c0, c1], axis=-1)


def e_mul_base(e, b):
    """E-array times base-field array (b broadcasts against e[..., 0])."""
    xp = _xp2(e, b)
    b = _u(xp, b)
    return mul(e, b[..., None])


def e_sqr(a):
    return e_mul(a, a)


def e_inv(a):
    """(a0 + a1 X)^-1 = (a0 - a1 X) / (a0^2 - 7 a1^2)."""
    xp = xp_of(a)
    a0, a1 = a[..., 0], a[..., 1]
    norm = sub(sqr(a0), mul(_W, sqr(a1)))
    ni = inv(norm)
    return xp.stack([mul(a0, ni), mul(neg(a1), ni)], axis=-1)


def e_pow(a, e):
    xp = xp_of(a)
    e = int(e)
    result = xp.zeros_like(a)
    result[..., 0] = 1
    base = a
    while e > 0:
        if e & 1:
            result = e_mul(result, base)
        e >>= 1
        if e:
            base = e_sqr(base)
    return result


def e_sum(a, axis=0):
    """Sum of an E-array along a (non-trailing) axis."""
    nd = a.ndim - 1
    if axis is None:
        xp = xp_of(a)
        return fsum(a.reshape(-1, 2), axis=0) if nd else xp.asarray(a)
    if axis < 0:
        axis += nd
    assert 0 <= axis < nd
    return fsum(a, axis=axis)


def e_powers(g, count):
    """[g^0, g^1, ..., g^(count-1)] as an E[count] array (log-depth doubling)."""
    xp = xp_of(g)
    out = xp.zeros((1, 2), dtype=xp.uint64)
    out[0, 0] = 1
    step = g  # g^len(out)
    while out.shape[0] < count:
        out = xp.concatenate([out, e_mul(out, step[None, :])], axis=0)
        step = e_sqr(step)
    return out[:count]


def e_eq(a, b):
    return bool(to_np(a == b).all())


def e_to_ints(a):
    """E scalar/array -> (c0, c1) python-int tuple, or nested lists for arrays."""
    h = to_np(a)
    if h.ndim == 1:
        return (int(h[0]), int(h[1]))
    return h.tolist()


def e_from_ints(c0, c1=0, xp=np):
    return xp.asarray(np.array([int(c0) % P, int(c1) % P], dtype=np.uint64))
