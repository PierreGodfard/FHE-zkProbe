"""Check the batched prover, or benchmark full proofs with --bench 1 8."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from zkprobe import field as F
from zkprobe.cuda import fri_kernels as fri, sc_kernels as sk
from zkprobe.pbsproof_c import blindrot as br, hooks, sc
from zkprobe.pbsproof_c.bench import make_keys, outputs_from_witness, proof_digest
from test_pbsproof_c import CTX, make_batch


def check(cp):
    for name, fn in sk.HOOKS.items():
        cases = hooks.check_hook(name, fn, cp.asarray, sizes=(2, 14, 514, 32768),
                                 witness_cases=[(64, 5, 13, 5, 3), (128, 1, 16, 4, 1),
                                                (1024, 3, 8, 8, 2), (2048, 2, 16, 4, 1),
                                                (4096, 2, 16, 4, 1)])
        print(name, cases, "OK")
    rng = np.random.default_rng(99)
    rand = lambda shape: rng.integers(0, F.P, shape, dtype=np.uint64)
    for n in (1, 19, 2049, 65539):
        d = rand(n)
        d[::7] = 39
        for alpha in [np.array([39, 0], np.uint64), rand(2)]:
            want = hooks.inv_h(alpha, d)
            np.testing.assert_array_equal(sk.inv_h(alpha, cp.asarray(d)).get(), want)
    for n in (18, 4096):
        tabs = [rand(n if i%2 else (n, 2)) for i in range(40)]
        terms = [(rand(2), (i, i+1)) for i in range(0, 40, 2)]
        dt = list(map(cp.asarray, tabs))
        extra, eq = rand(3*n), rand((3*n, 2))
        plain = [(None, (0, 0))]
        left = hooks.round_eq_terms(tabs, tabs[0], terms, 3)
        for weighted in (False, True):
            q = eq if weighted else F.e_from_base(np.ones(3*n, np.uint64))
            want = F.e_add(left, hooks.round_eq_terms([extra], q, plain, 3))
            got = sk.round_groups([(dt, dt[0], terms),
                                   ([cp.asarray(extra)], cp.asarray(eq) if weighted else None, plain)], 3)
            np.testing.assert_array_equal(got, want)
        r = rand(2)
        folded = sk.fold_tables(dt+[cp.asarray(extra)], r)
        for got, want in zip(folded, hooks.fold_tables(tabs+[extra], r)):
            np.testing.assert_array_equal(got.get(), want)

    saved = hooks.installed(), sc.HOST_BELOW
    fri.install()
    sk.install()
    try:
        for case in [(64, 5, 13, 5, 3), (1024, 3, 8, 8, 1)]:
            params, evk, a, b, cts, _ = make_batch(*case)
            args = params, evk.bsk, cts, a, b
            ref, _ = br.prove_blind_rotation_batch(*args, context=CTX)
            got, _ = br.prove_blind_rotation_batch(*args, xp=cp, context=CTX)
            assert proof_digest(ref) == proof_digest(got)
            for name, value in ref.items():
                assert bytes(value) == bytes(got[name]), name
            assert br.verify_blind_rotation_batch(params, evk.bsk, cts, got, batch=len(cts), context=CTX)[0]
            print(case, "identical proof verified", proof_digest(got))
    finally:
        sk.uninstall()
        fri.uninstall()
    assert saved == (hooks.installed(), sc.HOST_BELOW)


def measure(cp, params, key, batch, fused, witness, args):
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    # Same PCS in both runs. The lower expansion keeps the two concurrent
    # prover states under the shared pod's memory budget at batch eight.
    pp = br.PCS.Params.for_security(log_blowup=1, arity_log=5)
    tm = {}
    if fused:
        sk.install()
    # The generic tensor product for WH alone exceeds the remaining
    # memory budget. Share the weight builder outside the measured phases.
    build = br.build_weights

    def weights(*a, **kw):
        with patch.object(hooks, "tensor_ext", sk.tensor_ext):
            return build(*a, **kw)

    try:
        with patch.object(br, "build_weights", weights):
            proof, handle = br.prove_blind_rotation_batch(params, key, *args, xp=cp, witness=witness,
                                                          timings=tm, pcs_params=pp, context=CTX)
        peak = pool.total_bytes()
        del handle
        assert br.verify_blind_rotation_batch(params, key, args[0], proof, pcs_params=pp,
                                             batch=batch, context=CTX)[0]
        row = dict(batch=batch, path="fused" if fused else "default",
                   pool_MiB=peak/2**20, digest=proof_digest(proof))
        for name in ["main_sumcheck", "main_tables", "main_rounds_ti", "main_tail", "logup", "inv_h"]:
            row[name] = 1000*tm[name]
        return row
    finally:
        sk.uninstall()


def benchmark(cp, batches):
    fri.install()
    try:
        for n, sizes in [(2, [1]), (512, batches)]:
            params, key = make_keys(1024, n, 8, 8)
            for batch in sizes:
                rng = np.random.default_rng(1)
                a = rng.integers(0, 2048, (batch, n))
                b = rng.integers(0, 2048, batch).tolist()
                witness = sk.witness_tables(params, key, a, b, cp)
                args = outputs_from_witness(params, witness[1]), a, b
                rows = [measure(cp, params, key, batch, fused, witness, args) for fused in (False, True)]
                assert rows[0]["digest"] == rows[1]["digest"]
                if n == 512:
                    print(json.dumps(rows), flush=True)
                del witness
    finally:
        fri.uninstall()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=int, nargs="+")
    args = parser.parse_args()
    try:
        import cupy as cp
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("no CUDA device")
    except (ImportError, RuntimeError) as exc:
        print("SKIP", exc)
        return
    if args.bench:
        benchmark(cp, args.bench)
    else:
        check(cp)


if __name__ == "__main__":
    main()
