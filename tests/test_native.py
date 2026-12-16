"""Plain-C Goldilocks loops (zkprobe/native) against zkprobe/cuda/reference.py.

Uses unittest only (runs under pytest too, or directly:
``PYTHONPATH=. python3 -B tests/test_native.py``).  Skips cleanly when
zkprobe/native/libgl.so is not built.
"""
import unittest

import numpy as np

from zkprobe import native
from zkprobe.cuda import reference as ref

P = native.P
EDGE = np.array([0, 1, P - 1, 2**32, 2**32 - 1, 2**63], dtype=np.uint64)


def rnd(rng, shape):
    return rng.integers(0, P, size=shape, dtype=np.uint64)


def edge(rng, shape):
    return rng.choice(EDGE, size=shape)


def mixed(rng, shape):
    a = np.atleast_1d(rnd(rng, shape))
    mask = rng.random(a.shape) < 0.5
    a[mask] = edge(rng, a.shape)[mask]
    return a


GENS = [rnd, edge, mixed]


@unittest.skipUnless(native.available(),
                     "zkprobe/native/libgl.so not built (sh zkprobe/native/build.sh)")
class NativeVsReference(unittest.TestCase):
    def eq(self, a, b, msg):
        self.assertEqual(a.shape, b.shape, msg)
        self.assertTrue(np.array_equal(a, b), msg)

    def threads(self):
        return (1, 3, native.max_threads())

    def test_matrix_kernels(self):
        for gen in GENS:
            for d, n in [(1, 1), (3, 5), (37, 64), (130, 257), (2, 100)]:
                rng = np.random.default_rng(d * 1000 + n)
                A, x, g = gen(rng, (d, n)), gen(rng, d), gen(rng, (n, 2))
                want_m, want_r = ref.matvec_t(A, x), ref.row_combine(A, g)
                for t in self.threads():
                    native.set_threads(t)
                    msg = f"{gen.__name__} d={d} n={n} threads={t}"
                    self.eq(native.matvec_t(A, x), want_m, "matvec_t " + msg)
                    self.eq(native.row_combine(A, g), want_r, "row_combine " + msg)

    def test_table_kernels(self):
        for gen in GENS:
            for m in [1, 2, 7, 512, 4097]:
                rng = np.random.default_rng(m)
                f, g = gen(rng, 2 * m), gen(rng, (2 * m, 2))
                fe = gen(rng, (2 * m, 2))
                rs = [gen(rng, 2), np.array([P - 1, P - 1], dtype=np.uint64),
                      np.array([0, 0], dtype=np.uint64),
                      np.array([1, 0], dtype=np.uint64)]
                want_s = ref.sumcheck_round_base_ext(f, g)
                want_f = [ref.fold_ext(fe, r) for r in rs]
                for t in self.threads():
                    native.set_threads(t)
                    msg = f"{gen.__name__} m={m} threads={t}"
                    self.eq(native.sumcheck_round_base_ext(f, g), want_s,
                            "sumcheck " + msg)
                    for r, w in zip(rs, want_f):
                        self.eq(native.fold_ext(fe, r), w, "fold_ext " + msg)

    def test_constant_edge_inputs(self):
        # every entry the same edge value (all p-1 is the worst case for carries)
        native.set_threads(native.max_threads())
        for v in EDGE:
            f = np.full(2048, v, dtype=np.uint64)
            g = np.full((2048, 2), v, dtype=np.uint64)
            A = np.full((64, 32), v, dtype=np.uint64)
            r = np.array([v, v], dtype=np.uint64)
            msg = f"constant {int(v)}"
            self.eq(native.sumcheck_round_base_ext(f, g),
                    ref.sumcheck_round_base_ext(f, g), msg)
            self.eq(native.fold_ext(g, r), ref.fold_ext(g, r), msg)
            self.eq(native.matvec_t(A, f[:64]), ref.matvec_t(A, f[:64]), msg)
            self.eq(native.row_combine(A, g[:32]), ref.row_combine(A, g[:32]), msg)


if __name__ == "__main__":
    unittest.main()
