"""CuPy entry points. CuPy import, NVRTC compilation and uploads are lazy."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _layout
from ._layout import P

_BLOCK = 256  # must match BLOCK in goldilocks.cuh
_MAX_GRID = 65535


@lru_cache(maxsize=1)
def _cupy():
    import cupy
    return cupy


@lru_cache(maxsize=None)
def _module(device):
    # Separate module and function caches per current CUDA device.
    source = Path(__file__).with_name("goldilocks.cuh").read_text(encoding="utf-8")
    return _cupy().RawModule(code=source, options=("--std=c++14",))


@lru_cache(maxsize=None)
def _kernel(device, name):
    return _module(device).get_function("zk_" + name)


def _grid(n):
    return min(_MAX_GRID, (n + _BLOCK - 1) // _BLOCK)


def _launch(name, blocks, *args):
    if blocks:
        kernel = _kernel(_cupy().cuda.runtime.getDevice(), name)
        # All scalar kernel parameters have the same 64-bit unsigned ABI.
        packed = tuple(np.uint64(x) if isinstance(x, int) else x for x in args)
        kernel((blocks,), (_BLOCK,), packed)


def _elementwise(name, a, b, *, ext=False, scale=False):
    cp = _cupy()
    a, b = _layout.elementwise(cp, a, b, ext=ext, scale=scale)
    out = cp.empty(a.shape, dtype=cp.uint64)
    n = a.size // 2 if ext else a.size
    _launch(name, _grid(n), a, b, out, n)
    return out


def add_base(a, b):
    return _elementwise("add_base", a, b)


def sub_base(a, b):
    return _elementwise("sub_base", a, b)


def mul_base(a, b):
    return _elementwise("mul_base", a, b)


def mul_ext(a, b):
    return _elementwise("mul_ext", a, b, ext=True)


def mul_ext_base(a, b):
    return _elementwise("mul_ext_base", a, b, ext=True, scale=True)


def _fold(name, f, r, ext):
    cp = _cupy()
    f = _layout.table(cp, f, ext)
    r = _layout.array(cp, r, ext=True, rank=0)
    m = len(f) // 2
    out = cp.empty((m, 2), dtype=cp.uint64)
    _launch(name, _grid(m), f, r, out, m)
    return out


def fold_base(f, r):
    return _fold("fold_base", f, r, False)


def fold_ext(f, r):
    return _fold("fold_ext", f, r, True)


def _sumcheck(name, f, g, ext):
    cp = _cupy()
    f, g = _layout.round_inputs(cp, f, g, ext)
    m = len(f) // 2
    blocks = max(1, min(4096, _grid(m)))
    partial = cp.empty((blocks, 3, 2), dtype=cp.uint64)
    out = cp.empty((3, 2), dtype=cp.uint64)
    _launch(name, blocks, f, g, partial, m, blocks)
    _launch("sumcheck_finish", 1, partial, out, blocks)
    return out


def sumcheck_round_base_ext(f, g):
    return _sumcheck("sumcheck_round_base_ext", f, g, False)


def sumcheck_round_ext_ext(f, g):
    return _sumcheck("sumcheck_round_ext_ext", f, g, True)


def matvec_t(A, x):
    cp = _cupy()
    A, x = _layout.matrix_inputs(cp, A, x, transpose=True)
    d, n = A.shape
    out = cp.empty(n, dtype=cp.uint64)
    slices = max(1, min(128, (d + 127) // 128))
    partial = out if slices == 1 else cp.empty((slices, n), dtype=cp.uint64)
    _launch("matvec_t", _grid(n * slices), A, x, partial, d, n, slices)
    if slices > 1:
        _launch("matvec_finish", _grid(n), partial, out, n, slices)
    return out


def row_combine(A, g):
    cp = _cupy()
    A, g = _layout.matrix_inputs(cp, A, g, transpose=False)
    d, n = A.shape
    out = cp.empty((d, 2), dtype=cp.uint64)
    _launch("row_combine", min(d, _MAX_GRID), A, g, out, d, n)
    return out


def eq_table(r):
    cp = _cupy()
    r = _layout.point(cp, r)
    out = cp.empty((1 << len(r), 2), dtype=cp.uint64)
    out[0, 0] = 1
    out[0, 1] = 0
    for bit in range(len(r)):
        _launch("eq_expand", _grid(1 << bit), r, out, bit)
    return out


def _host_powers(n, inverse, negacyclic=True):
    psi = pow(7, (P-1) // (2*n if negacyclic else n), P)
    if inverse:
        psi = pow(psi, -1, P)
    powers = np.empty(n, dtype=np.uint64)
    value = 1
    for j in range(n):
        powers[j] = value
        value = value * psi % P
    return powers


@lru_cache(maxsize=None)
def _powers(device, n, inverse, negacyclic=True):
    cp = _cupy()
    powers = cp.asarray(_host_powers(n, inverse, negacyclic))
    # A later call on a different stream may immediately use this cache.
    cp.cuda.get_current_stream().synchronize()
    return powers


def _ntt(a, inverse):
    cp = _cupy()
    a = _layout.batch(cp, a)
    n, total = a.shape[1], a.size
    work = cp.empty(a.shape, dtype=cp.uint64)
    if not total:
        return work
    powers = _powers(cp.cuda.runtime.getDevice(), n, inverse)
    _launch("ntt_prepare", _grid(total), a, powers, work, total, n.bit_length()-1, inverse)
    _ntt_stages(work, powers, 2 * n)
    if inverse:
        _launch("ntt_finish", _grid(total), work, powers, total, n, pow(n, -1, P))
    return work


def _ntt_stages(work, powers, twiddle_order):
    n = work.shape[1]
    span = 1
    while span < n:
        stride = twiddle_order // (2 * span)
        _launch("ntt_stage", _grid(work.size // 2), work, powers, work.size, stride, span)
        span *= 2


def ntt(a):
    return _ntt(a, False)


def intt(a):
    return _ntt(a, True)
