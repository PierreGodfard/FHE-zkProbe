"""Self-contained Goldilocks helpers for the PCS module (numpy only).

p = 2^64 - 2^32 + 1.  Base-field arrays are uint64, canonical in [0, p).
E = F_p[X]/(X^2 - 7): arrays with a trailing axis of size 2.
"""
from functools import lru_cache

import numpy as np

P = (1 << 64) - (1 << 32) + 1
U64 = np.uint64
_P = U64(P)
_EPS = U64((1 << 32) - 1)  # 2^64 mod p
_M32 = U64(0xFFFFFFFF)
_S32 = U64(32)
GEN = 7
NONRES = 7  # X^2 = 7


def _u(a):
    return np.asarray(a, dtype=U64)


def is_canonical(a):
    a = np.asarray(a)
    return a.dtype == U64 and bool(np.all(a < _P))


def from_signed(x):
    """Embed signed integers (int64 range) into F_p."""
    x = np.asarray(x)
    if x.dtype == U64:
        return x % _P
    x = x.astype(np.int64)
    out = x.view(U64).copy() if x.ndim else np.array(x).view(U64).copy()
    neg = x < 0
    with np.errstate(over="ignore"):
        out[neg] -= _EPS  # x + 2^64 - (2^32 - 1) = x + p
    return out


def add(a, b):
    a = _u(a); b = _u(b)
    with np.errstate(over="ignore"):
        s = a + b
        s = s + (s < a).astype(U64) * _EPS
        s = s - (s >= _P).astype(U64) * _P
    return s


def sub(a, b):
    a = _u(a); b = _u(b)
    with np.errstate(over="ignore"):
        d = a - b
        d = d - (a < b).astype(U64) * _EPS
    return d


def neg(a):
    return sub(U64(0), a)


def _reduce128(lo, hi):
    """(hi * 2^64 + lo) mod p, canonical.  Uses 2^64 = 2^32 - 1, 2^96 = -1."""
    with np.errstate(over="ignore"):
        hh = hi >> _S32
        hl = hi & _M32
        t0 = lo - hh
        t0 = t0 - (lo < hh).astype(U64) * _EPS
        t1 = hl * _EPS
        r = t0 + t1
        r = r + (r < t1).astype(U64) * _EPS
        r = r - (r >= _P).astype(U64) * _P
    return r


def mul(a, b):
    """Vectorised product mod p via 32-bit limbs (broadcasting)."""
    a = _u(a); b = _u(b)
    with np.errstate(over="ignore"):
        a0 = a & _M32; a1 = a >> _S32
        b0 = b & _M32; b1 = b >> _S32
        ll = a0 * b0; lh = a0 * b1; hl = a1 * b0; hh = a1 * b1
        t = (ll >> _S32) + (lh & _M32) + (hl & _M32)
        lo = (ll & _M32) | (t << _S32)
        hi = hh + (lh >> _S32) + (hl >> _S32) + (t >> _S32)
    return _reduce128(lo, hi)


def msum(a, axis=None):
    """Exact sum mod p along an axis (fewer than 2^32 terms)."""
    a = _u(a)
    lo = (a & _M32).sum(axis=axis, dtype=U64)
    hi = (a >> _S32).sum(axis=axis, dtype=U64)
    with np.errstate(over="ignore"):
        L = lo + (hi << _S32)
        H = (hi >> _S32) + (L < lo).astype(U64)
    return _reduce128(L, H)


def dot(a, b, axis=-1):
    return msum(mul(a, b), axis=axis)


# ---------------------------------------------------------------- extension
def emul(a, b):
    a = _u(a); b = _u(b)
    a0, a1 = a[..., 0], a[..., 1]
    b0, b1 = b[..., 0], b[..., 1]
    c0 = add(mul(a0, b0), mul(U64(NONRES), mul(a1, b1)))
    c1 = add(mul(a0, b1), mul(a1, b0))
    return np.stack([c0, c1], axis=-1)


def eadd(a, b):
    return add(a, b)


def esub(a, b):
    return sub(a, b)


def e_one():
    return np.array([1, 0], dtype=U64)


def base_to_ext(a):
    a = _u(a)
    return np.stack([a, np.zeros_like(a)], axis=-1)


def eq_table(r):
    """eq(r, i) for i in [0, 2^k); r has shape (k, 2); variable 0 = LSB."""
    r = _u(r).reshape(-1, 2)
    t = e_one().reshape(1, 2)
    one = e_one()
    for j in range(r.shape[0]):
        hi = emul(t, r[j])
        lo = esub(t, hi)  # t * (1 - r_j)
        t = np.concatenate([lo, hi], axis=0)
    return t


def edot_base(e, b):
    """sum_i e[i] * b[i] for e of shape (n, 2) in E and b of shape (n,) in F."""
    return np.stack([dot(e[..., 0], b), dot(e[..., 1], b)], axis=-1)


def edot(e, f):
    """sum_i e[i] * f[i], both (n, 2) in E."""
    return msum(emul(e, f), axis=0)


def ext_combine_rows(coef, M, chunk=1 << 22):
    """coef^T M for coef of shape (R, 2) in E and M of shape (R, K) in F.

    Returns an E-row of shape (K, 2).  Chunked over rows to bound memory.
    """
    R, K = M.shape
    step = max(1, chunk // max(K, 1))
    out = np.zeros((K, 2), dtype=U64)
    for c in range(2):
        acc = np.zeros(K, dtype=U64)
        for s in range(0, R, step):
            part = msum(mul(coef[s:s + step, c][:, None], M[s:s + step]), axis=0)
            acc = add(acc, part)
        out[:, c] = acc
    return out


# ---------------------------------------------------------------------- NTT
@lru_cache(maxsize=None)
def root_of_unity(n):
    assert n & (n - 1) == 0 and n <= (1 << 32)
    return pow(GEN, (P - 1) // n, P)


@lru_cache(maxsize=None)
def _bitrev(n):
    bits = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


@lru_cache(maxsize=None)
def _powers(w, n):
    """[w^0, ..., w^(n-1)] as a uint64 array (n a power of two)."""
    arr = np.array([1], dtype=U64)
    while arr.shape[0] < n:
        k = arr.shape[0]
        arr = np.concatenate([arr, mul(arr, U64(pow(w, k, P)))])
    return arr


def ntt(a, inverse=False):
    """Radix-2 NTT over F_p along the last axis (length a power of two).

    forward: out[k] = sum_j a[j] w^(jk), w = 7^((p-1)/n).  inverse undoes it.
    """
    a = _u(a)
    n = a.shape[-1]
    assert n & (n - 1) == 0
    if n == 1:
        return a.copy()
    w_n = root_of_unity(n)
    if inverse:
        w_n = pow(w_n, P - 2, P)
    a = a[..., _bitrev(n)]
    shp = a.shape
    h = 1
    while h < n:
        tw = _powers(pow(w_n, n // (2 * h), P), h)
        a = a.reshape(shp[:-1] + (n // (2 * h), 2, h))
        u = a[..., 0, :]
        v = mul(a[..., 1, :], tw)
        a = np.stack([add(u, v), sub(u, v)], axis=-2)
        h *= 2
    a = a.reshape(shp)
    if inverse:
        a = mul(a, U64(pow(n, P - 2, P)))
    return a


def intt(a):
    return ntt(a, inverse=True)


def rs_encode(rows, blowup=4):
    """Reed-Solomon encode along the last axis: the row holds the K
    coefficients of a polynomial of degree < K; the codeword is its
    evaluations on the subgroup of order blowup*K (rate 1/blowup)."""
    rows = _u(rows)
    K = rows.shape[-1]
    padded = np.zeros(rows.shape[:-1] + (blowup * K,), dtype=U64)
    padded[..., :K] = rows
    return ntt(padded)


def rs_encode_ext(rows, blowup=4):
    """Encode an E-row of shape (K, 2): F-linear, so coordinate-wise."""
    rows = _u(rows)
    return np.stack([rs_encode(rows[..., 0], blowup), rs_encode(rows[..., 1], blowup)], axis=-1)
