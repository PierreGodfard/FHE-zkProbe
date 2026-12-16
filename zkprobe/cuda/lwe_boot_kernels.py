"""Exact digit-by-GSW GEMM and kernels for the plain-LWE bootstrap.

Choose the fewest equal-width limbs such that even the sum of absolute
products in a dot fits in 53 bits. Every FP64 product and partial sum is
therefore exact in any order. The only floating-point arithmetic on field
elements is this GEMM and conversion of small integers. Recompose by Horner
mod p. For lwe1024 this gives two 32-bit limbs, for lwe2048 three 22-bit
limbs. One batch is one tall matrix, sharing the packed key across inputs.
"""
from functools import lru_cache

import numpy as np

from .kernels import _cupy, _grid
from .fri_kernels import _module


@lru_cache(None)
def _kernel(device, name):
    return _module(device, "lwe_boot.cuh").get_function(name)


def _launch(name, blocks, *args):
    fn = _kernel(_cupy().cuda.runtime.getDevice(), name)
    fn((blocks,), (256,), tuple(np.uint64(x) if isinstance(x, int) else x for x in args))


def layout(p):
    d = (p.width + 15) // 16 * 16
    for limbs in (2, 3, 4):
        bits = (64 + limbs - 1) // limbs
        if p.rows * (1 << (p.bsk_base_log2 - 1)) * ((1 << bits) - 1) < 2**53:
            return d, limbs, bits
    raise ValueError("gadget too large for exact GEMM")


def fill_body(matrix, z, errors, gadget, bit):
    """In-place on freshly sampled contiguous uint64 rows (benchmark only)."""
    _launch("lwe_body", len(matrix), matrix, z, errors, gadget, int(bit),
            matrix.shape[1], len(gadget))


class Workspace:
    def __init__(self, p, batch):
        cp = _cupy()
        self.p = p
        self.batch = batch
        d, limbs, self.bits = layout(p)
        self.d, self.limbs = d, limbs
        self.packed = cp.zeros((p.bsk_levels*d, limbs*d), cp.float64)
        self.digits = cp.zeros((batch*p.T, p.bsk_levels*d), cp.float64)
        self.sums = cp.empty((batch*p.T, limbs*d), cp.float64)

    def step(self, acc, shifts, matrix):
        """One CMux, with contiguous GPU buffers and in-place acc update."""
        cp = _cupy()
        p, d = self.p, self.d
        for x, shape, dtype in ((acc, (self.batch, p.T, p.width), cp.uint64),
                                (shifts, (self.batch,), cp.int64),
                                (matrix, (p.rows, p.width), cp.uint64)):
            if x.shape != shape or x.dtype != dtype or not x.flags.c_contiguous:
                raise ValueError("invalid CMux operand")
        _launch("lwe_pack", _grid(matrix.size), matrix, self.packed,
                p.width, d, p.bsk_levels, self.limbs, self.bits)
        _launch("lwe_digits", _grid(acc.size), acc, shifts, self.digits, self.batch,
                p.T, p.width, d, p.bsk_levels, p.bsk_base_log2)
        cp.matmul(self.digits, self.packed, out=self.sums)
        _launch("lwe_update", _grid(acc.size), acc, self.sums, acc.size, p.width,
                d, self.limbs, self.bits)
