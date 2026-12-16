"""Serial checks for CUDA kernels with g++ and Python integers."""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from zkprobe.cuda import fri_kernels as fri
from zkprobe.pcs import basefold as bf

P = bf.P
rng = np.random.default_rng(847)


def run_host(name, test):
    with tempfile.TemporaryDirectory(dir=HERE, prefix="host_") as d:
        lib = str(Path(d) / "test.so")
        subprocess.run(["g++", "-O2", "-std=c++14", "-shared", "-fPIC",
                        str(HERE / (name + "_host.cpp")), "-o", lib], check=True)
        obj = ctypes.CDLL(lib)

        def call(fn, *args):
            f = getattr(obj, fn)
            f.restype = None
            f(*(ctypes.c_void_p(v.ctypes.data) if isinstance(v, np.ndarray)
                else ctypes.c_uint64(v) for v in args))

        test(call)


def random(shape):
    return rng.integers(0, P, shape, dtype=np.uint64)


def check(call):
    for k, lb in [(1, 1), (2, 2), (3, 3), (6, 1), (8, 2), (11, 3), (14, 3)]:
        f = random(1 << k)
        n = len(f) << lb
        out = np.empty(n, np.uint64)
        w = pow(7, (P-1)//n, P)
        call("encode", f, out, k, lb, w, pow(w, 1 << ((k+lb)//2), P))
        np.testing.assert_array_equal(out, bf.rs_encode_ref(f, lb))
        for j in (0, 1, n//3, n-1):
            v = 0
            for a in f[::-1]:
                v = (v * pow(w, j, P) + int(a)) % P
            assert int(out[j]) == v
    for rows, m in [(3, 1), (8, 2), (7, 16), (16, 128), (64, 4)]:
        cols = random((rows, m))
        out = np.empty((2*m-1, 32), np.uint8)
        call("tree", cols, out, rows, m)
        np.testing.assert_array_equal(out, bf.merkle_layers_ref(cols))
    for ext in (0, 1):
        for s in range(1, 6):
            n = 2048
            m = n >> s
            f = random((n, 2) if ext else n)
            r = random((s, 2))
            args = np.zeros(58, np.uint64)
            args[:2*s] = r.ravel()
            args[10:] = fri._inverse_powers(n, m)
            out = np.empty((m, 2), np.uint64)
            call("coset", f, out, m, s, ext, args)
            np.testing.assert_array_equal(out, bf.fold_codeword_ref(f, r, s))
        for m in (1, 17, 257, 2003):
            f = random((2*m, 2) if ext else 2*m)
            g, r = random((2*m, 2)), random(2)
            a, b = np.empty((m, 2), np.uint64), np.empty((m, 2), np.uint64)
            h = np.empty((3, 2), np.uint64)
            call("dot", f, g, h, a, b, m, ext, r)
            np.testing.assert_array_equal(h, bf.sumcheck_round_ref(f, g))
            np.testing.assert_array_equal(a, bf.fold_table_ref(f, r))
            np.testing.assert_array_equal(b, bf.fold_table_ref(g, r))
    print("FRI serial kernels OK")


if __name__ == "__main__":
    run_host("fri", check)
