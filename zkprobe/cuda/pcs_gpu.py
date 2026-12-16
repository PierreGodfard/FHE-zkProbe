"""Reed-Solomon encoding and SHA-256 Merkle commitments for Ligero."""
from dataclasses import dataclass, replace
from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np

from zkprobe.pcs import ligero
from . import _layout, kernels

_HASH_THREADS = 64


@dataclass
class GPUProverState:
    commitment: ligero.Commitment
    M: "cupy.ndarray"
    enc_t: "cupy.ndarray"
    layers: list[list[bytes]]

    def to_host(self):
        """Materialize the NumPy state consumed by `ligero.open`."""
        cp = kernels._cupy()
        return ligero.ProverState(self.commitment, cp.asnumpy(self.M),
                                  cp.asnumpy(self.enc_t, order="C"), self.layers)


def _log2(n):
    if n <= 0 or n & (n - 1):
        raise ValueError("table dimensions and encoding blowup must be powers of two")
    return n.bit_length() - 1


def _matrix(a, params):
    """Use an explicit matrix split or the same default split as Ligero."""
    if a.ndim == 1:
        m = _log2(a.size)
        m1 = m // 2 if params.m1 is None else index(params.m1)
        if not 0 <= m1 <= m:
            raise ValueError("bad m1")
        return a.reshape(1 << m1, 1 << (m - m1)), m1, m - m1
    if a.ndim == 2:
        m1, m2 = map(_log2, a.shape)
        if params.m1 is not None and params.m1 != m1:
            raise ValueError("m1 does not match the matrix row count")
        return a, m1, m2
    raise ValueError("expected a table or a matrix")


def _codeword_size(cols, blowup):
    bits = _log2(cols) + _log2(index(blowup))
    if bits > 32:
        raise ValueError("Goldilocks NTT length exceeds 2^32")
    return 1 << bits, bits


def rs_encode_gpu(M, blowup=4):
    """Encode coefficient rows as evaluations at consecutive powers of w."""
    cp = kernels._cupy()
    M = _layout.array(cp, M, rank=2)
    rows, cols = M.shape
    n, bits = _codeword_size(cols, blowup)
    work = cp.empty((rows, n), dtype=cp.uint64)
    if work.size:
        kernels._launch("rs_prepare", kernels._grid(work.size), M, work, work.size, cols, bits)
        if n > 1:
            powers = kernels._powers(cp.cuda.runtime.getDevice(), n, False, False)
            kernels._ntt_stages(work, powers, n)
    return work


@lru_cache(maxsize=None)
def _hash_module(device):
    source = Path(__file__).with_name("sha256.cuh").read_text(encoding="utf-8")
    return kernels._cupy().RawModule(code=source, options=("--std=c++14",))


@lru_cache(maxsize=None)
def _hash_kernel(device, name):
    return _hash_module(device).get_function("zk_pcs_" + name)


def _launch_hash(name, size, *args):
    device = kernels._cupy().cuda.runtime.getDevice()
    fn = _hash_kernel(device, name)
    packed = tuple(np.uint64(arg) if isinstance(arg, int) else arg for arg in args)
    blocks = min(kernels._MAX_GRID, (size + _HASH_THREADS - 1) // _HASH_THREADS)
    fn((blocks,), (_HASH_THREADS,), packed)


def _hash_tree(encoded):
    cp = kernels._cupy()
    rows, cols = encoded.shape
    # Pack all levels together for a single device-to-host transfer.
    tree = cp.empty((2 * cols - 1, 32), dtype=cp.uint8)
    _launch_hash("hash_columns", cols, encoded, tree[:cols], rows, cols)
    first, count = 0, cols
    levels = [(first, count)]
    while count > 1:
        next_first = first + count
        pairs = count // 2
        _launch_hash("merkle_level", pairs, tree[first:next_first],
                     tree[next_first:next_first + pairs], pairs)
        first, count = next_first, pairs
        levels.append((first, count))
    raw = cp.asnumpy(tree).tobytes()
    return [[raw[i * 32:(i + 1) * 32] for i in range(first, first + count)]
            for first, count in levels]


def commit_gpu(M, params=None):
    """Return (Commitment, GPUProverState) for a canonical uint64 table or matrix.

    NumPy inputs are uploaded. CuPy inputs must be on the current device. The
    original matrix and the encoded columns stay on the GPU. Tree layers are
    returned as lists of bytes in the same order as the NumPy commitment.
    """
    params = params or ligero.PCSParams()
    cp = kernels._cupy()
    if isinstance(M, np.ndarray):
        M = _layout.array(np, M)
        if not ligero.g.is_canonical(M):
            raise ValueError("table entries must be canonical field elements")
        M, m1, m2 = _matrix(M, params)
        M = cp.asarray(M)
    else:
        M = _layout.array(cp, M)
        M, m1, m2 = _matrix(M, params)
        if int(cp.max(M).item()) >= _layout.P:
            raise ValueError("table entries must be canonical field elements")
    encoded = rs_encode_gpu(M, params.blowup)
    layers = _hash_tree(encoded)
    com = ligero.Commitment(layers[-1][0], m1 + m2, m1, m2, params.blowup, params.queries)
    return com, GPUProverState(com, M, encoded.T, layers)


def commit_reference(M, params=None):
    """NumPy/hashlib commitment with the same matrix and table entry points."""
    params = params or ligero.PCSParams()
    M, m1, _ = _matrix(_layout.array(np, M), params)
    _codeword_size(M.shape[1], params.blowup)
    return ligero.commit(M.reshape(-1), replace(params, m1=m1))
