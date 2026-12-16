"""Exercise the CUDA source as serial C++ with the repository's g++ harness."""
from dataclasses import replace
import numpy as np

from fri_host import P, random, run_host
from zkprobe.cuda.lwe_boot_kernels import layout
from zkprobe.threshold import _gl as gl, lwe_boot, tfhe


def check(call):
    rng = np.random.default_rng(88)
    for params in lwe_boot.PRESETS.values():
        p = replace(params, N=8, n_acc=34)
        w, L = p.width, p.bsk_levels
        d, limbs, bits = layout(p)
        z = rng.integers(0, 2, p.n_acc, dtype=np.int8)
        errors = rng.integers(-2**42, 2**42, p.rows, dtype=np.int64)
        g = np.array([pow(2, j*p.bsk_base_log2, P) for j in range(L)], np.uint64)
        matrix = random((p.rows, w))
        for bit in (0, 1):
            call("body", matrix, z, errors, g, bit, w, L)
            expected = (np.append(-z, 1).astype(object)[:, None]*g.astype(object)*bit).ravel()
            phase = gl.sub(matrix[:, -1], tfhe._dot_small(matrix[:, :-1], z))
            np.testing.assert_array_equal(phase, (expected + errors) % P)
        packed = np.zeros((d*L, d*limbs))
        call("pack", matrix, packed, w, d, L, limbs, bits)
        shifts = np.array([0, 1, p.T, 2*p.T-1], np.int64)
        acc = random((len(shifts), p.T, w))
        acc[:, 0, :5] = [0, 1, P//2, P//2+1, P-1]
        acc[:, -1] = 0
        digits = np.zeros((len(shifts)*p.T, L*d))
        call("digits", acc, shifts, digits, len(shifts), p.T, w, d, L, p.bsk_base_log2)
        diffs = [gl.sub(gl.negacyclic_rotate(a.T, int(s)).T, a) for a, s in zip(acc, shifts)]
        want = tfhe.signed_decompose(np.stack(diffs), p.bsk_base_log2, L)
        np.testing.assert_array_equal(digits.reshape(len(shifts), p.T, L, d)[..., :w],
                                      want.swapaxes(-1, -2))
        sums = digits @ packed
        expected = gl.add(acc, np.stack([lwe_boot.external_product(matrix, x, p) for x in diffs]))
        call("update", acc, sums, acc.size, w, d, limbs, bits)
        np.testing.assert_array_equal(acc, expected)
    print("Plain LWE serial kernels OK")


if __name__ == "__main__":
    run_host("lwe_boot", check)
