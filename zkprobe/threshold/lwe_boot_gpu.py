"""Batched plain-LWE sign on CuPy. Steps 1-3 are tfhe_gpu.prepare_small_batch.

For real evaluation supply public matrices (evk.bsk or a matrix_at(i)
callback returning a numpy/CuPy matrix). BenchmarkMatrices is a separate
secret-key simulation of streaming. It samples a new BSK on device as it
goes and must never be given to an evaluator in a two-party protocol.
"""
import numpy as np

from . import tfhe, tfhe_gpu
from ._gl import P
from ..cuda import lwe_boot_kernels as kernels


class GpuEvalKeys:
    def __init__(self, evk):
        import cupy as cp
        self.ksk_lo = cp.asarray(evk.ksk_lo)
        self.ksk_hi = cp.asarray(evk.ksk_hi)
        self.params = evk.params


class BenchmarkMatrices:
    """Generate a single step's GSW with fresh masks and errors per call."""
    def __init__(self, key, seed):
        import cupy as cp
        self.key = key
        self.rng = cp.random.RandomState(seed)
        self.z = cp.asarray(key.Z)
        p = key.params
        self.gadget = cp.asarray([pow(2, j*p.bsk_base_log2, P) for j in range(p.bsk_levels)],
                                 dtype=cp.uint64)

    def __call__(self, i):
        import cupy as cp
        p = self.key.params
        matrix = self.rng.randint(0, P, size=(p.rows, p.width), dtype=cp.uint64)
        errors = cp.rint(self.rng.normal(0, p.sigma_bsk, size=p.rows)).astype(cp.int64)
        kernels.fill_body(matrix, self.z, errors, self.gadget, self.key.s_small[i])
        return matrix


class Rotation:
    """Keep only the current accumulator, shifts and reusable GEMM buffers."""
    def __init__(self, a_t, b_t, params):
        import cupy as cp
        self.shifts = cp.asarray(np.ascontiguousarray(a_t.T, dtype=np.int64))
        self.acc = cp.zeros((len(b_t), params.T, params.width), cp.uint64)
        j = cp.arange(params.T)[None, :] + cp.asarray(b_t)[:, None]
        self.acc[:, :, -1] = cp.where((j & params.T) == 0, np.uint64(params.out_value),
                                      np.uint64(P - params.out_value))
        self.work = kernels.Workspace(params, len(b_t))

    def step(self, i, matrix_at):
        import cupy as cp
        self.work.step(self.acc, self.shifts[i], cp.ascontiguousarray(cp.asarray(matrix_at(i))))

    def outputs(self):
        import cupy as cp
        return [tfhe.LweCt(row[:-1], row[-1]) for row in cp.asnumpy(self.acc[:, 0, :])]


def eval_sign_batch_gpu(cts, evk, params, score_max, matrix_at=None, gk=None):
    if not cts:
        return []
    if matrix_at is None:
        matrix_at = evk.matrix_at
    if gk is None:
        gk = GpuEvalKeys(evk)
    a, b = tfhe_gpu.prepare_small_batch(cts, evk, gk, params, score_max)
    rotation = Rotation(a, b, params)
    for i in range(params.n_s):
        rotation.step(i, matrix_at)
    return rotation.outputs()


def eval_sign_gpu(ct, evk, params, score_max, matrix_at=None, gk=None):
    return eval_sign_batch_gpu([ct], evk, params, score_max, matrix_at, gk)[0]
