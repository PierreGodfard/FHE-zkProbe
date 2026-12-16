"""The encrypted linear step alone (score ciphertext + its proof), d = 4096, n = 2560, one
activation vector, with every repetition kept.

Same calls and same checks as `bench_config` of bench/bench_prover.py (which keeps only the
fastest run and walks a grid of six (d, n) pairs): numpy on the pod CPU (`lwe.eval_probe`,
`probe.prove_probe`, `probe._verify_probe_nocontext`) and the CUDA-kernel mode of zkprobe/gpu
(`eval_probe_gpu`, `prove_probe_gpu`, `_verify_probe_gpu_nocontext`), A, b and x already on
the device, one untimed warm-up, stream synchronised around every timed call.  Aborts unless
the GPU ciphertext and proof equal numpy's byte for byte and both verifiers accept.

    python3 bench/final_runs/linear_headline.py --out FILE [--reps 15] [--reps-numpy 5]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from zkprobe import gpu, lwe                                   # noqa: E402
from zkprobe.field import P, to_np                             # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext  # noqa: E402
from zkprobe.transcript import Transcript                      # noqa: E402


def timed(fn, reps, sync=lambda: None, warm=True):
    if warm:
        fn()
    ts, out = [], None
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        ts.append(time.perf_counter() - t)
    return out, {"min_ms": round(1e3 * min(ts), 4), "median_ms": round(1e3 * statistics.median(ts), 4),
                 "max_ms": round(1e3 * max(ts), 4), "reps": reps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--n", type=int, default=2560)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--reps-numpy", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import cupy as cp
    d, n = args.d, args.n
    rng = np.random.default_rng(1)
    A = rng.integers(0, P, size=(d, n), dtype=np.uint64)
    b = rng.integers(0, P, size=d, dtype=np.uint64)
    pc = lwe.ProbeCiphertext(seed=b"bench", b=b, d=d, n=n, delta_bits=30)
    x = rng.integers(-128, 128, size=d).astype(np.int64)
    tag = b"bench"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    res = {"d": d, "n": n, "vectors": 1, "gpu_before": smi, "loadavg_start": open("/proc/loadavg").read().split()[:3],
           "cupy": cp.__version__, "numpy": np.__version__, "A_bytes": int(A.nbytes),
           "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    sync = gpu.synchronize
    A_dev, b_dev, x_dev = gpu.to_device(A), gpu.to_device(b), cp.asarray(x)

    # numpy, one thread
    ct, res["eval_numpy"] = timed(lambda: lwe.eval_probe(A, b, x), args.reps_numpy, warm=False)
    (proof_np, claim_np), res["prove_numpy"] = timed(lambda: prove_probe(pc, A, x, ct, Transcript(tag)),
                                                     args.reps_numpy, warm=False)
    _, res["verify_numpy"] = timed(lambda: _verify_probe_nocontext(pc, A, ct, proof_np, Transcript(tag)),
                                   args.reps_numpy, warm=False)
    # GPU, CUDA kernels
    ct_dev, res["eval_gpu_kernels"] = timed(lambda: gpu.eval_probe_gpu(A_dev, b_dev, x_dev, use_kernels=True),
                                            args.reps, sync)
    assert np.array_equal(to_np(ct_dev[0]), ct[0]) and int(to_np(ct_dev[1])) == int(ct[1])
    (proof, claim), res["prove_gpu_kernels"] = timed(
        lambda: gpu.prove_probe_gpu(pc, A_dev, x_dev, ct_dev, Transcript(tag), use_kernels=True), args.reps, sync)
    assert proof.to_bytes() == proof_np.to_bytes() and claim.to_bytes() == claim_np.to_bytes()
    _, res["verify_gpu_kernels"] = timed(
        lambda: gpu._verify_probe_gpu_nocontext(pc, A_dev, ct_dev, proof, Transcript(tag)), args.reps, sync)
    _verify_probe_nocontext(pc, A, ct, proof, Transcript(tag))          # numpy verifier accepts the GPU proof
    res.update({"proof_bytes": int(proof.size_bytes), "ciphertext_bytes": 8 * (n + 1),
                "gpu_equals_numpy": True, "numpy_verifier_accepts_gpu_proof": True,
                "loadavg_end": open("/proc/loadavg").read().split()[:3]})
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
