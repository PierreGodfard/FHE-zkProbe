"""Cross-check CuPy kernels on a CUDA device, then time the requested sizes."""
import argparse
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zkprobe.cuda import kernels, reference as ref
if __package__:
    from .gen_vectors import EDGES, P
else:
    from gen_vectors import EDGES, P


def detect_gpu():
    try:
        import cupy as cp
    except ImportError as exc:
        return None, f"CuPy unavailable ({exc})"
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return None, "no CUDA device found"
    except cp.cuda.runtime.CUDARuntimeError as exc:
        return None, f"CUDA device unavailable ({exc})"
    return cp, ""


cp, reason = detect_gpu()


def random_array(rng, shape, *, edges=True):
    a = rng.integers(0, P, size=shape, dtype=np.uint64)
    if edges:
        count = min(a.size, len(EDGES))
        a.flat[:count] = EDGES[:count]
    return a


@unittest.skipIf(cp is None, reason)
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(127)

    def compare(self, name, *inputs):
        expected = getattr(ref, name)(*inputs)
        actual = getattr(kernels, name)(*(cp.asarray(x) for x in inputs))
        self.assertEqual(actual.dtype, cp.uint64)
        np.testing.assert_array_equal(cp.asnumpy(actual), expected, err_msg=name)

    def test_elementwise(self):
        # All pairs of edge values, plus a multidimensional random batch.
        edges = np.asarray(EDGES, dtype=np.uint64)
        x, y = np.meshgrid(edges, edges)
        for a, b in [(x, y), (random_array(self.rng, (201, 53)),
                              random_array(self.rng, (201, 53), edges=False))]:
            for op in ('mul_base', 'add_base', 'sub_base'):
                self.compare(op, a, b)
            u = np.stack((a, b), axis=-1)
            v = np.stack((b[::-1], a[:, ::-1]), axis=-1)
            self.compare('mul_ext', u, v)
            self.compare('mul_ext_base', u, a)
        # A strided device view must be made contiguous before raw-pointer access.
        a = cp.asarray(x)
        np.testing.assert_array_equal(cp.asnumpy(kernels.mul_base(a.T, a)),
                                      ref.mul_base(x.T, x))

    def test_folds_and_rounds(self):
        for n in (0, 2, 30, 510, 512, 514, 131586):
            f = random_array(self.rng, n)
            u = random_array(self.rng, (n, 2))
            g = random_array(self.rng, (n, 2))
            if n == 2:
                f.fill(P-1)
                u.fill(P-1)
                g.fill(P-1)
            for r in [np.array([1, 0], np.uint64), np.array([P-1, 2**63], np.uint64),
                      random_array(self.rng, 2, edges=False)]:
                self.compare('fold_base', f, r)
                self.compare('fold_ext', u, r)
            self.compare('sumcheck_round_base_ext', f, g)
            self.compare('sumcheck_round_ext_ext', u, g)

    def test_matrices(self):
        for d, n in [(0, 17), (17, 0), (1, 1), (19, 13), (259, 513),
                     (320, 1024), (16385, 7)]:
            A = random_array(self.rng, (d, n))
            self.compare('matvec_t', A, random_array(self.rng, d))
            self.compare('row_combine', A, random_array(self.rng, (n, 2)))

    def test_strided_round(self):
        # More pairs than the 4096-block grid can visit in one iteration.
        n = (1 << 21) + 2
        g = random_array(self.rng, (n, 2))
        self.compare('sumcheck_round_base_ext', random_array(self.rng, n), g)
        self.compare('sumcheck_round_ext_ext', random_array(self.rng, (n, 2)), g)

    def test_equality(self):
        for k in (0, 1, 5, 12, 16):
            self.compare('eq_table', random_array(self.rng, (k, 2), edges=False))
        self.compare('eq_table', np.array(EDGES, np.uint64).reshape(-1, 2))
        self.compare('eq_table', np.array([[0, 0], [1, 0], [1, 0]], np.uint64))

    def test_transforms(self):
        for n in (1024, 2048, 4096, 8192):
            a = random_array(self.rng, (3, n))
            a[1, :] = P-1
            a[2, :] = 0
            a[2, -1] = 1
            self.compare('ntt', a)
            self.compare('intt', a)
            result = kernels.intt(kernels.ntt(cp.asarray(a)))
            np.testing.assert_array_equal(cp.asnumpy(result), a)


def elapsed_ms(fn, *args, repeats=5):
    fn(*args)  # warm up compilation, allocations and caches
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(repeats):
        fn(*args)
    stop.record()
    stop.synchronize()
    return cp.cuda.get_elapsed_time(start, stop) / repeats


def benchmarks():
    rng = np.random.default_rng(241)

    def device_array(shape):
        return cp.asarray(random_array(rng, shape))

    print("Mean CUDA event time over 5 warm runs (ms), inputs already on device")
    for d in (4096, 16384):
        A = device_array((d, 1024))
        x = device_array(d)
        g = device_array((1024, 2))
        print(f"A=({d}, 1024)  matvec_t={elapsed_ms(kernels.matvec_t, A, x):.3f}  "
              f"row_combine={elapsed_ms(kernels.row_combine, A, g):.3f}", flush=True)
        del A, x, g

    # Reuse one allocation per table across all sizes.
    size = 1 << 24
    f = device_array(size)
    u = device_array((size, 2))
    g = device_array((size, 2))
    for bits in range(20, 25):
        n = 1 << bits
        print(f"entries=2^{bits}  "
              f"base_ext={elapsed_ms(kernels.sumcheck_round_base_ext, f[:n], g[:n]):.3f}  "
              f"ext_ext={elapsed_ms(kernels.sumcheck_round_ext_ext, u[:n], g[:n]):.3f}",
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='skip benchmarks')
    args = parser.parse_args()
    if cp is None:
        print(f"SKIP: {reason}. GPU checks and timings require CuPy and a CUDA device.")
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(KernelTests)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            sys.exit(1)
        if not args.check_only:
            benchmarks()
