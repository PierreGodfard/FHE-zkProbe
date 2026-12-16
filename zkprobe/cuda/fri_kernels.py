"""CuPy hooks for zkprobe.pcs.basefold. Call install() before proving."""
from contextvars import ContextVar
from functools import lru_cache, wraps
from operator import index
from pathlib import Path

import numpy as np

from ..pcs import basefold as bf
from . import _layout, pcs_gpu
from .kernels import _cupy, _grid


def _source(name):
    """Inline local headers for NVRTC (no include path on the pod)."""
    src = Path(__file__).with_name(name).read_text(encoding="utf-8")
    for header in ("round_reduce.cuh", "goldilocks.cuh", "sha256.cuh"):
        directive = f'#include "{header}"'
        if directive in src:
            src = src.replace(directive, _source(header))
    return src


@lru_cache(None)
def _module(device, header):
    return _cupy().RawModule(code=_source(header), options=("--std=c++14",))


@lru_cache(None)
def _kernel(device, name):
    return _module(device, name.split("_")[0] + ".cuh").get_function(name)


def _launch(name, blocks, *args):
    if blocks:
        fn = _kernel(_cupy().cuda.runtime.getDevice(), name)
        fn((blocks,), (256,), tuple(np.uint64(x) if isinstance(x, int) else x for x in args))


def _round(name, pairs, width, *args):
    cp = _cupy()
    blocks = max(1, min(_grid(pairs), 2048))
    partial = cp.empty((blocks, width, 2), cp.uint64)
    output = cp.empty((width, 2), cp.uint64)
    counter = cp.zeros(1, cp.uint32)
    _launch(name, blocks, *args, pairs, output, partial, counter, blocks)
    return output.get()


def _log(n):
    if not 1 <= n <= 2**32 or n & (n - 1):
        raise ValueError("expected a power of two up to 2^32")
    return n.bit_length() - 1


def rs_encode(table, log_blowup):
    cp = _cupy()
    table = _layout.array(cp, table, rank=1)
    k, lb = _log(len(table)), index(log_blowup)
    if lb < 0 or k + lb > 32:
        raise ValueError("bad blowup or domain size")
    n = 1 << (k + lb)
    span = 1 << lb
    work = cp.empty(n, cp.uint64)
    _launch("fri_prepare", _grid(n), table, work, k, span)
    radix = 1 << ((k + lb) // 2)
    count = radix + n // radix
    powers = cp.empty(count, cp.uint64)
    root = bf._root(n)
    _launch("fri_powers", _grid(count), powers, root, pow(root, radix, bf.P), radix, count)
    while span < n:
        r = min(8, n // span)
        _launch("fri_ntt", _grid(n // r), work, powers, radix, n, span, r)
        span *= r
    return work


def merkle_layers(cols):
    cp = _cupy()
    cols = _layout.array(cp, cols, rank=2)
    rows, count = cols.shape
    _log(count)
    tree = cp.empty((2 * count - 1, 32), cp.uint8)
    if rows % 8:
        pcs_gpu._launch_hash("hash_columns", count, cols, tree, rows, count)
    else:
        _launch("fri_hash", _grid(count), cols, tree, rows, count, 0)
    start = 0
    while count > 1:
        end = start + count
        count //= 2
        _launch("fri_hash", _grid(count), tree[start:end], tree[end:], 8, count, 1)
        start = end
    return tree


@lru_cache(None)
def _inverse_powers(n, m):
    inv = pow(bf._root(n), bf.P - 2, bf.P)
    return ([pow(inv, 1 << i, bf.P) for i in range(32)]
            + [pow(inv, m * i, bf.P) for i in range(16)])


def fold_codeword(codeword, r, arity_log):
    cp = _cupy()
    ext = codeword.ndim == 2
    codeword = _layout.array(cp, codeword, rank=1, ext=ext)
    s, n = index(arity_log), len(codeword)
    if not 1 <= s <= min(_log(n), 5) or np.shape(r) != (s, 2):
        raise ValueError("bad coset size or challenges")
    m = n >> s
    params = np.zeros(58, np.uint64)
    params[:2*s] = np.asarray(r).ravel()
    params[10:] = _inverse_powers(n, m)
    result = cp.empty((m, 2), cp.uint64)
    _launch("fri_cosets", _grid(m), codeword, result, m, s, int(ext), np.void(params.tobytes()))
    return result


# The hook interface calls fold_table twice with the same transcript
# challenge. Pair only those calls inside a single open_linear invocation.
# There is no cache of array results across proofs or standalone hook calls.
_opening = ContextVar("fri_opening", default=None)


def sumcheck_round(f, W):
    x, y = _layout.round_inputs(_cupy(), f, W, f.ndim == 2)
    msg = _round("fri_round", len(f) // 2, 3, x, y, int(x.ndim == 2))
    ctx = _opening.get()
    if ctx is not None:
        ctx["inputs"] = f, W, x, y
    return msg


def fold_tables(f, W, r):
    """Fold one or both tables using a single launch."""
    cp = _cupy()
    if W is None:
        f = _layout.table(cp, f, f.ndim == 2)
    else:
        f, W = _layout.round_inputs(cp, f, W, f.ndim == 2)
    m = len(f) // 2
    a = cp.empty((m, 2), cp.uint64)
    b = cp.empty_like(a) if W is not None else None
    challenge = np.void(np.asarray(r, np.uint64).reshape(2).tobytes())
    _launch("fri_tables", _grid(m), f, W if W is not None else 0, a,
            b if b is not None else 0, m, int(f.ndim == 2), challenge)
    return a, b


def fold_table(f, r):
    ctx = _opening.get()
    if ctx is not None:
        pair = ctx.pop("inputs", None)
        if pair is not None and pair[0] is f:
            a, b = fold_tables(pair[2], pair[3], r)
            ctx["next"] = pair[1], r, b
            return a
        pending = ctx.pop("next", None)
        if pending is not None and pending[0] is f and pending[1] is r:
            return pending[2]
    return fold_tables(f, None, r)[0]


HOOKS = {name: globals()[name] for name in bf.HOOK_NAMES}
_previous = None


def install():
    global _previous
    if _previous is not None:
        return
    original = bf.open_linear

    @wraps(original)
    def opening(*args, **kwargs):
        token = _opening.set({})
        try:
            return original(*args, **kwargs)
        finally:
            _opening.reset(token)

    _previous = bf.GPU_HOOKS.copy(), original, opening, bf._HOST_BELOW
    bf._HOST_BELOW = 0
    bf.GPU_HOOKS.update(HOOKS)
    bf.open_linear = opening


def uninstall():
    global _previous
    if _previous is None:
        return
    saved, original, opening, threshold = _previous
    if bf._HOST_BELOW == 0:
        bf._HOST_BELOW = threshold
    if bf.open_linear is opening:
        bf.open_linear = original
    for name, fn in HOOKS.items():
        if bf.GPU_HOOKS.get(name) is fn:
            del bf.GPU_HOOKS[name]
            if name in saved:
                bf.GPU_HOOKS[name] = saved[name]
    _previous = None
