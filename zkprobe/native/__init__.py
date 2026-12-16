"""ctypes wrapper for the plain-C Goldilocks hot loops (gl.c).

Build first with ``sh zkprobe/native/build.sh``.  Inputs must be canonical
(< p) uint64 arrays; layouts are those of zkprobe/cuda/reference.py.
"""
import ctypes
import os

import numpy as np

P = 2**64 - 2**32 + 1
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgl.so")
_lib = None


class NativeNotBuilt(RuntimeError):
    pass


def available():
    return os.path.exists(_PATH)


def _load():
    global _lib
    if _lib is None:
        if not available():
            raise NativeNotBuilt(
                f"{_PATH} not found: build it with 'sh zkprobe/native/build.sh' "
                "(needs gcc with OpenMP)")
        lib = ctypes.CDLL(_PATH)
        p, z = ctypes.c_void_p, ctypes.c_size_t
        lib.gl_row_combine.argtypes = [p, p, p, z, z]
        lib.gl_matvec_t.argtypes = [p, p, p, z, z]
        lib.gl_sumcheck_round_base_ext.argtypes = [p, p, p, z]
        lib.gl_fold_ext.argtypes = [p, p, p, z]
        lib.gl_set_threads.argtypes = [ctypes.c_int]
        lib.gl_max_threads.restype = ctypes.c_int
        for f in (lib.gl_row_combine, lib.gl_matvec_t,
                  lib.gl_sumcheck_round_base_ext, lib.gl_fold_ext,
                  lib.gl_set_threads):
            f.restype = None
        _lib = lib
    return _lib


def _arr(a, shape_tail=()):
    a = np.ascontiguousarray(a, dtype=np.uint64)
    if shape_tail and a.shape[-len(shape_tail):] != shape_tail:
        raise ValueError(f"expected trailing shape {shape_tail}, got {a.shape}")
    return a


def _ptr(a):
    return a.ctypes.data


def set_threads(t):
    _load().gl_set_threads(int(t))


def max_threads():
    return _load().gl_max_threads()


def row_combine(A, g):
    """A: uint64[d, n], g: ext[n] -> ext[d], out[i] = sum_k g[k] * A[i, k]."""
    lib = _load()
    A, g = _arr(A), _arr(g, (2,))
    d, n = A.shape
    if g.shape != (n, 2):
        raise ValueError("g must have shape (n, 2)")
    out = np.empty((d, 2), dtype=np.uint64)
    lib.gl_row_combine(_ptr(A), _ptr(g), _ptr(out), d, n)
    return out


def matvec_t(A, x):
    """A: uint64[d, n], x: uint64[d] -> uint64[n], out[k] = sum_i x[i] * A[i, k]."""
    lib = _load()
    A, x = _arr(A), _arr(x)
    d, n = A.shape
    if x.shape != (d,):
        raise ValueError("x must have shape (d,)")
    out = np.empty(n, dtype=np.uint64)
    lib.gl_matvec_t(_ptr(A), _ptr(x), _ptr(out), d, n)
    return out


def sumcheck_round_base_ext(f, g):
    """f: uint64[2m], g: ext[2m] -> uint64[3, 2] = h(0), h(1), h(2)."""
    lib = _load()
    f, g = _arr(f), _arr(g, (2,))
    if f.ndim != 1 or len(f) % 2 or g.shape != (len(f), 2):
        raise ValueError("f must have even length 2m and g shape (2m, 2)")
    out = np.empty((3, 2), dtype=np.uint64)
    lib.gl_sumcheck_round_base_ext(_ptr(f), _ptr(g), _ptr(out), len(f) // 2)
    return out


def fold_ext(f, r):
    """f: ext[2m], r: ext -> ext[m], out[j] = f[2j] + r * (f[2j+1] - f[2j])."""
    lib = _load()
    f, r = _arr(f, (2,)), _arr(r)
    if f.ndim != 2 or len(f) % 2 or r.shape != (2,):
        raise ValueError("f must have shape (2m, 2) and r shape (2,)")
    out = np.empty((len(f) // 2, 2), dtype=np.uint64)
    lib.gl_fold_ext(_ptr(f), _ptr(r), _ptr(out), len(f) // 2)
    return out
