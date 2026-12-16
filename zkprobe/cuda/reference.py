"""Vectorized NumPy reference for the Goldilocks CUDA kernels."""
from functools import lru_cache

import numpy as np

from . import _layout
from ._layout import P

_MASK = np.uint64(2**32 - 1)
_SHIFT = np.uint64(32)
_P = np.uint64(P)
_SEVEN = np.uint64(7)
_CHUNK = 1 << 18  # bound temporary storage for large matrices and tables


def _add(a, b):
    s = np.add(a, b)
    # Adding EPS with word wrap also subtracts P when s >= P.
    return np.add(s, ((s < a) | (s >= _P)) * _MASK)


def _sub(a, b):
    return np.subtract(np.subtract(a, b), (a < b) * _MASK)


def _reduce(lo, hi):
    low = np.where(lo >= _P, np.subtract(lo, _P), lo)
    return _add(_sub(low, hi >> _SHIFT), (hi & _MASK) * _MASK)


def _mul(a, b):
    # Compute the high word from four 32-bit products. Each intermediate
    # fits uint64. Only the low word multiplication intentionally wraps.
    a0, a1 = a & _MASK, a >> _SHIFT
    b0, b1 = b & _MASK, b >> _SHIFT
    t = a1 * b0 + ((a0 * b0) >> _SHIFT)
    u = a0 * b1 + (t & _MASK)
    hi = a1 * b1 + (t >> _SHIFT) + (u >> _SHIFT)
    return _reduce(np.multiply(a, b), hi)


def _emul(x, y):
    a, b = x[..., 0], x[..., 1]
    c, d = y[..., 0], y[..., 1]
    return np.stack((_add(_mul(a, c), _mul(_SEVEN, _mul(b, d))),
                     _add(_mul(a, d), _mul(b, c))), axis=-1)


def add_base(a, b):
    return np.asarray(_add(*_layout.elementwise(np, a, b)))


def sub_base(a, b):
    return np.asarray(_sub(*_layout.elementwise(np, a, b)))


def mul_base(a, b):
    return np.asarray(_mul(*_layout.elementwise(np, a, b)))


def mul_ext(a, b):
    return _emul(*_layout.elementwise(np, a, b, ext=True))


def mul_ext_base(a, b):
    a, b = _layout.elementwise(np, a, b, ext=True, scale=True)
    return _mul(a, b[..., None])


def fold_base(f, r):
    f = _layout.table(np, f, False)
    r = _layout.array(np, r, ext=True, rank=0)
    low = f[::2]
    out = _mul(_sub(f[1::2], low)[:, None], r)
    out[:, 0] = _add(out[:, 0], low)
    return out


def fold_ext(f, r):
    f = _layout.table(np, f, True)
    r = _layout.array(np, r, ext=True, rank=0)
    low = f[::2]
    return _add(low, _emul(_sub(f[1::2], low), r))


def _sum0(a):
    """Tree of modular sums down axis zero, carrying odd tails separately."""
    result = np.zeros(a.shape[1:], dtype=np.uint64)
    while len(a):
        if len(a) % 2:
            result = _add(result, a[-1])
            a = a[:-1]
        a = _add(a[::2], a[1::2])
    return result


def _sumcheck(f, g, ext):
    f, g = _layout.round_inputs(np, f, g, ext)
    result = np.zeros((3, 2), dtype=np.uint64)
    for start in range(0, len(f), _CHUNK):
        stop = start + _CHUNK
        a, b = f[start:stop:2], f[start+1:stop:2]
        c, d = g[start:stop:2], g[start+1:stop:2]
        f2 = _sub(_add(b, b), a)
        g2 = _sub(_add(d, d), c)
        for i, (x, y) in enumerate(((a, c), (b, d), (f2, g2))):
            products = _emul(x, y) if ext else _mul(x[:, None], y)
            result[i] = _add(result[i], _sum0(products))
    return result


def sumcheck_round_base_ext(f, g):
    return _sumcheck(f, g, False)


def sumcheck_round_ext_ext(f, g):
    return _sumcheck(f, g, True)


def matvec_t(A, x):
    A, x = _layout.matrix_inputs(np, A, x, transpose=True)
    d, n = A.shape
    result = np.zeros(n, dtype=np.uint64)
    step = max(1, _CHUNK // max(1, n))
    for i in range(0, d, step):
        products = _mul(A[i:i+step], x[i:i+step, None])
        result = _add(result, _sum0(products))
    return result


def row_combine(A, g):
    A, g = _layout.matrix_inputs(np, A, g, transpose=False)
    d, n = A.shape
    result = np.empty((d, 2), dtype=np.uint64)
    step = max(1, _CHUNK // max(1, n))
    for i in range(0, d, step):
        products = _mul(A[i:i+step, :, None], g)
        result[i:i+step] = _sum0(products.swapaxes(0, 1))
    return result


def eq_table(r):
    r = _layout.point(np, r)
    one = np.array([[1, 0]], dtype=np.uint64)
    table = one
    for x in r:
        table = np.concatenate((_emul(table, _sub(one, x)), _emul(table, x)))
    return table


@lru_cache(maxsize=8)
def _roots(n, inverse):
    psi = pow(7, (P-1) // (2*n), P)
    if inverse:
        psi = pow(psi, -1, P)
    powers = np.array([pow(psi, j, P) for j in range(n)], dtype=np.uint64)
    order = np.arange(n)
    rev = np.zeros_like(order)
    for _ in range(n.bit_length() - 1):
        rev = (rev << 1) | (order & 1)
        order >>= 1
    return powers, rev


def _ntt(a, inverse):
    # Decimation in frequency, with bit reversal on output.
    a = _layout.batch(np, a)
    rows, n = a.shape
    powers, rev = _roots(n, inverse)
    work = a.copy() if inverse else _mul(a, powers)
    span = n // 2
    while span:
        blocks = work.reshape(rows, n // (2*span), 2*span)
        left, right = blocks[..., :span], blocks[..., span:]
        diff = _sub(left, right)
        left[...] = _add(left, right)
        right[...] = _mul(diff, powers[::n//span])
        span //= 2
    result = np.ascontiguousarray(work[:, rev])
    if inverse:
        result = _mul(result, _mul(powers, np.uint64(pow(n, -1, P))))
    return result


def ntt(a):
    return _ntt(a, False)


def intt(a):
    return _ntt(a, True)
