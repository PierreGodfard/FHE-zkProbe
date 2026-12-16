"""Run directly, optionally with --bench 20 22 24 26 for JSON timings."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from zkprobe.cuda import fri_kernels as fri, pcs_gpu
from zkprobe.pcs import basefold as bf
from zkprobe.transcript import Transcript
from test_basefold import check_hooks, prove, ver


def check(cp):
    original = bf.open_linear
    before = bf.GPU_HOOKS.copy()
    fri.install()
    try:
        check_hooks(xp=cp, max_log=17)
        rng = np.random.default_rng(831)
        rand = lambda shape: rng.integers(0, bf.P, shape, dtype=np.uint64)
        for m in (1, 7, 257, 65539, 525311):
            g, r = rand((2*m, 2)), rand(2)
            for f in (rand(2*m), rand((2*m, 2))):
                x, y = cp.asarray(f), cp.asarray(g)
                np.testing.assert_array_equal(fri.sumcheck_round(x, y), bf.sumcheck_round_ref(f, g))
                a, b = fri.fold_tables(x, y, r)
                np.testing.assert_array_equal(a.get(), bf.fold_table_ref(f, r))
                np.testing.assert_array_equal(b.get(), bf.fold_table_ref(g, r))
        for k, arity in [(9, 1), (13, 3), (16, 5)]:
            table, W = rand(1 << k), rand((1 << k, 2))
            params = bf.Params(arity_log=arity, final_log=5)
            ref, _, claim, proof = prove(table, W, params)
            com, state = bf.commit(cp.asarray(table), params, xp=cp)
            with patch.object(fri, "fold_tables", wraps=fri.fold_tables) as folds:
                got = bf.open_linear(state, cp.asarray(W), claim, Transcript(b"t"))
                assert folds.call_count == k
                assert all(c.args[1] is not None for c in folds.call_args_list)
            assert com.to_bytes() == ref.to_bytes()
            assert bf.to_bytes(got) == bf.to_bytes(proof)
            assert ver(com, claim, got, W, params)
        print("Installed BaseFold proofs byte-identical and verified, paired folds OK")
    finally:
        fri.uninstall()
    assert bf.open_linear is original and bf.GPU_HOOKS == before


def check_large(cp):
    """Check all transform lengths with independently evaluated sparse polynomials."""
    rng = np.random.default_rng(71)
    for bits in range(14, 30):
        n = 1 << bits
        for lb in (2, 3):
            m = n >> lb
            exponents = rng.choice(m, size=31, replace=False)
            coeffs = rng.integers(0, bf.P, size=len(exponents), dtype=np.uint64)
            table = cp.zeros(m, cp.uint64)
            table[cp.asarray(exponents)] = cp.asarray(coeffs)
            code = fri.rs_encode(table, lb)
            indices = [0, 1, n//2, n-1, *rng.integers(0, n, size=127).tolist()]
            root = pow(7, (bf.P-1)//n, bf.P)
            terms = list(zip(exponents.tolist(), coeffs.tolist()))
            expected = [sum(c*pow(root, j*i, bf.P) for i, c in terms) % bf.P for j in indices]
            np.testing.assert_array_equal(code[cp.asarray(indices)].get(), np.array(expected, np.uint64))
            del code, table
            cp.get_default_memory_pool().free_all_blocks()
    print("32 NTT cases through 2^29 matched direct evaluation")


def measure(cp, k, fused):
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    stream = cp.cuda.get_current_stream()
    events = []
    phase = "commit"

    def timed(fn, label):
        def wrapper(*args, **kwargs):
            key = label(*args) if callable(label) else label
            if key is None:
                return fn(*args, **kwargs)
            start, end = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            events.append((phase + "_" + key, start, end))
            return result
        return wrapper

    def hash_label(name, *args):
        if name == "fri_hash":
            return "tree" if args[-1] else "leaf"
        if name in ("hash_columns", "merkle_level"):
            return "leaf" if name == "hash_columns" else "tree"

    if fused:
        fri.install()
    try:
        with ExitStack() as stack:
            for obj, fn, label in [(bf, "rs_encode", "ntt"), (bf, "fold_codeword", "folds"),
                                   (bf, "sumcheck_round", "sumcheck"), (bf, "fold_table", "sumcheck"),
                                   (fri, "_launch", hash_label), (pcs_gpu, "_launch_hash", hash_label)]:
                stack.enter_context(patch.object(obj, fn, timed(getattr(obj, fn), label)))
            table = cp.arange(1 << k, dtype=cp.uint64)
            W = cp.ones((1 << k, 2), cp.uint64)
            claim = np.full(2, ((1 << k)-1)*(1 << (k-1)) % bf.P, np.uint64)
            stream.synchronize()
            start = time.perf_counter()
            com, state = bf.commit(table, xp=cp)
            stream.synchronize()
            middle = time.perf_counter()
            phase = "open"
            proof = bf.open_linear(state, W, claim, Transcript(b"bench"))
            stream.synchronize()
            end = time.perf_counter()
        assert bf.verify_linear(com, claim, proof, Transcript(b"bench"),
                                lambda r: np.ones(2, np.uint64), bf.Params(), k=k)
        row = dict(k=k, path="fused" if fused else "default", commit=1000*(middle-start),
                   open=1000*(end-middle), pool_MiB=pool.total_bytes()/2**20,
                   digest=hashlib.sha256(com.to_bytes()+bf.to_bytes(proof)).hexdigest())
        for key, a, b in events:
            row[key] = row.get(key, 0) + cp.cuda.get_elapsed_time(a, b)
        return row
    finally:
        fri.uninstall()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=int, nargs="+")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    try:
        import cupy as cp
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("no CUDA device")
    except (ImportError, RuntimeError) as exc:
        print("SKIP", exc)
        return
    if args.bench:
        for fused in (False, True):
            measure(cp, 18, fused)
        for k in args.bench:
            rows = [measure(cp, k, mode) for mode in (False, True)]
            assert rows[0]["digest"] == rows[1]["digest"]
            print(json.dumps(rows), flush=True)
    else:
        check(cp)
        if args.large:
            check_large(cp)


if __name__ == "__main__":
    main()
