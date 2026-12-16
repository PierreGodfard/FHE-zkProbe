"""Common input contracts. Field values are assumed canonical on entry."""
import numpy as np

P = (1 << 64) - (1 << 32) + 1
NTT_SIZES = (1024, 2048, 4096, 8192)


def array(xp, x, *, ext=False, rank=None):
    if not isinstance(x, xp.ndarray) or x.dtype != np.uint64:
        raise TypeError(f"expected a {xp.__name__} uint64 array")
    if xp is not np and x.device.id != xp.cuda.runtime.getDevice():
        raise ValueError("expected an array on the current CUDA device")
    if ext and x.shape[-1:] != (2,):
        raise ValueError("extension elements require a final axis of length 2")
    if rank is not None and x.ndim != rank + int(ext):
        raise ValueError(f"expected {rank} logical dimensions")
    return x if x.flags.c_contiguous else xp.ascontiguousarray(x)


def elementwise(xp, a, b, *, ext=False, scale=False):
    a = array(xp, a, ext=ext)
    b = array(xp, b, ext=ext and not scale)
    if (a.shape[:-1] if scale else a.shape) != b.shape:
        raise ValueError("elementwise inputs must have the same logical shape")
    return a, b


def table(xp, f, ext):
    f = array(xp, f, ext=ext, rank=1)
    if len(f) % 2:
        raise ValueError("table length must be even")
    return f


def round_inputs(xp, f, g, ext):
    f = table(xp, f, ext)
    g = array(xp, g, ext=True, rank=1)
    if len(f) != len(g):
        raise ValueError("sumcheck tables must have the same length")
    return f, g


def matrix_inputs(xp, A, v, *, transpose):
    A = array(xp, A, rank=2)
    v = array(xp, v, ext=not transpose, rank=1)
    if A.shape[0 if transpose else 1] != len(v):
        raise ValueError("matrix and vector dimensions do not match")
    return A, v


def point(xp, r):
    r = array(xp, r, ext=True, rank=1)
    # A signed array byte count needs k bits for the index and four for E.
    if len(r) >= np.iinfo(np.intp).bits - 5:
        raise ValueError("equality table exceeds addressable memory")
    return r


def batch(xp, a):
    a = array(xp, a, rank=2)
    if a.shape[1] not in NTT_SIZES:
        raise ValueError(f"expected N in {NTT_SIZES}")
    return a
