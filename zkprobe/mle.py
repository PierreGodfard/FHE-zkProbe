"""Multilinear extensions.

INDEX CONVENTION (shared by the whole project): a table v of length 2^k is the
evaluation table of a multilinear polynomial v~(z_0, ..., z_{k-1}) with
    v[i] = v~(bit_0(i), ..., bit_{k-1}(i)),
i.e. VARIABLE 0 IS THE LEAST SIGNIFICANT BIT of the table index.  Sumcheck
folds variable 0 first, so the challenge vector r = (r_0, ..., r_{k-1}) it
produces is directly a point in this convention.
For a flattened tensor X[T, d] with flat index t * 2^m + i the first m
variables address i and the remaining ones address t.
"""
import numpy as np

from .field import (xp_of, add, sub, e_add, e_sub, e_mul, e_mul_base,
                    e_from_base, e_sum)


def log2_exact(n):
    k = int(n).bit_length() - 1
    if n <= 0 or (1 << k) != n:
        raise ValueError("length %d is not a power of two" % n)
    return k


def pad_pow2(v, axis=0):
    """Zero-pad ``v`` along ``axis`` to the next power of two."""
    xp = xp_of(v)
    n = v.shape[axis]
    size = 1
    while size < n:
        size *= 2
    if size == n:
        return v
    shape = list(v.shape)
    shape[axis] = size - n
    return xp.concatenate([v, xp.zeros(tuple(shape), dtype=v.dtype)], axis=axis)


def eq_table(r, xp=None):
    """E[2^k] table with entry i = prod_j (r_j if bit_j(i) else 1 - r_j)."""
    if xp is None:
        xp = xp_of(r)
    r = xp.asarray(r)
    k = r.shape[0]
    t = xp.zeros((1, 2), dtype=xp.uint64)
    t[0, 0] = 1
    for j in range(k):
        hi = e_mul(t, r[j][None, :])      # bit j = 1
        lo = e_sub(t, hi)                 # bit j = 0
        t = xp.concatenate([lo, hi], axis=0)
    return t


def is_ext_table(v, k=None):
    return v.ndim == 2 and v.shape[-1] == 2 and v.dtype == xp_of(v).uint64


def mle_eval(v, r, base=None):
    """Evaluate the MLE of table v (base: shape [2^k]; E: shape [2^k, 2]) at
    r in E^k.  ``base`` forces the interpretation (needed only for the
    ambiguous case of a base table of length 2)."""
    xp = xp_of(v)
    r = xp.asarray(r)
    k = r.shape[0]
    if base is None:
        base = v.ndim == 1
    if v.shape[0] != (1 << k):
        raise ValueError("table length %d != 2^%d" % (v.shape[0], k))
    if base:
        if k == 0:
            return e_from_base(v[0])
        lo, hi = v[0::2], v[1::2]
        v = e_add(e_from_base(lo), e_mul_base(r[0][None, :], sub(hi, lo)))
        start = 1
    else:
        start = 0
    for j in range(start, k):
        lo, hi = v[0::2], v[1::2]
        v = e_add(lo, e_mul(e_sub(hi, lo), r[j][None, :]))
    return v[0]
