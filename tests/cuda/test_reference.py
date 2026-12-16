"""Run directly with python3 tests/cuda/test_reference.py. No CuPy required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zkprobe.cuda import kernels, reference as ref
if __package__:
    from .gen_vectors import EDGES, P, cases
else:
    from gen_vectors import EDGES, P, cases


def evaluate(name, inputs):
    """Restore logical shapes from the host test's flat integer vectors."""
    a, *args = [np.asarray(x, dtype=np.uint64) for x in inputs]
    if name == 'reduce':
        return ref._reduce(a, args[0])
    if name == 'neg':
        return ref._sub(np.uint64(0), a)
    if name in ('add_ext', 'sub_ext'):
        return (ref._add if name == 'add_ext' else ref._sub)(a, args[0])
    if name in ('ntt', 'intt'):
        powers, inv_n = args
        n = len(powers)
        np.testing.assert_array_equal(kernels._host_powers(n, name == 'intt'), powers)
        assert int(inv_n[0]) * n % P == 1
        return getattr(ref, name)(a.reshape(-1, n)).ravel()
    if name == 'eq_table':
        a = a.reshape(-1, 2)
    elif name in ('fold_base', 'fold_ext'):
        args[0] = args[0][0]
    elif name.startswith('sumcheck_round_'):
        args[0] = args[0].reshape(-1, 2)
        if name == 'sumcheck_round_ext_ext':
            a = a.reshape(-1, 2)
    elif name == 'matvec_t':
        a = a.reshape(len(args[0]), -1)
    elif name == 'row_combine':
        a = a.reshape(-1, len(args[0]))
    return getattr(ref, name)(a, *args)


class ReferenceTests(unittest.TestCase):
    def test_bigint_vectors(self):
        # Exercise chunk boundaries on the larger generated inputs.
        with patch.object(ref, '_CHUNK', 65536):
            for i, (name, inputs, expected) in enumerate(cases()):
                with self.subTest(case=i, operation=name):
                    actual = evaluate(name, inputs)
                    self.assertEqual(actual.dtype, np.uint64)
                    np.testing.assert_array_equal(actual, np.array(expected, dtype=np.uint64))

    def test_ntt_ring(self):
        # X^(N-1) * X = -1 and X^(N-1) * X^2 = -X.
        for n in (1024, 2048, 4096, 8192):
            a = np.zeros((2, n), dtype=np.uint64)
            b = np.zeros_like(a)
            a[:, -1] = 1
            b[0, 1] = b[1, 2] = 1
            expected = np.zeros_like(a)
            expected[0, 0] = expected[1, 1] = P - 1
            np.testing.assert_array_equal(
                ref.intt(ref.mul_base(ref.ntt(a), ref.ntt(b))), expected)
            np.testing.assert_array_equal(ref.intt(ref.ntt(a)), a)

    def test_shapes(self):
        v = np.array(EDGES, dtype=np.uint64)
        x = v.reshape(3, 4).T
        squares = np.array([[int(y)**2 % P for y in row] for row in x], dtype=np.uint64)
        np.testing.assert_array_equal(ref.mul_base(x, x), squares)
        self.assertEqual(ref.mul_ext(x[:2].T, x[:2].T).shape, (3, 2))
        self.assertEqual(ref.mul_base(v[0:1].reshape(()), v[0:1].reshape(())).shape, ())
        with self.assertRaises(TypeError):
            ref.mul_base(x, x.astype(np.float64))
        with self.assertRaises(ValueError):
            ref.mul_ext(x, x)
        with self.assertRaises(ValueError):
            ref.fold_base(v[:3], v[:2])
        with self.assertRaises(ValueError):
            ref.fold_ext(v.reshape(-1, 2), v[:1])
        with self.assertRaises(ValueError):
            ref.sumcheck_round_base_ext(v, v.reshape(-1, 2))
        with self.assertRaises(ValueError):
            ref.row_combine(x, v.reshape(-1, 2))
        with self.assertRaises(ValueError):
            ref.matvec_t(x, v)
        with self.assertRaises(ValueError):
            ref.ntt(x)
        with self.assertRaises(ValueError):
            ref.eq_table(np.zeros((64, 2), np.uint64))

    def test_empty(self):
        v = np.empty(0, dtype=np.uint64)
        e = np.empty((0, 2), dtype=np.uint64)
        self.assertEqual(ref.fold_base(v, np.array([1, 0], np.uint64)).shape, (0, 2))
        np.testing.assert_array_equal(ref.matvec_t(v.reshape(0, 4), v), np.zeros(4))
        np.testing.assert_array_equal(ref.row_combine(v.reshape(4, 0), e), np.zeros((4, 2)))
        self.assertEqual(ref.ntt(v.reshape(0, 1024)).shape, (0, 1024))


if __name__ == '__main__':
    unittest.main(verbosity=2)
