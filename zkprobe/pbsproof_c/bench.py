"""Benchmark driver for the batched blind-rotation proof.

    python3 -m zkprobe.pbsproof_c.bench --N 1024 --n 512 --base 8 --levels 8 --batches 1,2,4,8 \\
        --mode gpu --out out.json [--log-blowup 3] [--mem-gb 45] [--no-verify-tfhe]

mode: cpu (numpy reference), gpu-generic (reference hooks on CuPy arrays), gpu (hooks of
gpu.py: the pre-existing zkprobe.cuda kernels), gpu-fused (zkprobe/cuda/sc_kernels.py and
fri_kernels.py installed).  For every batch size it prints one JSON line and
appends it to --out: prover phase times, time per hook, proof size breakdown, verifier
times (numpy, one thread), PCS soundness, CuPy pool figures and a digest of the proof.
The inputs are random modulus-switched ciphertexts (a~, b~);
the public outputs are read off the witness and, for bootstrap 0, compared with
tfhe.blind_rotate + sample_extract.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from ..field import to_np
from ..threshold import tfhe, _gl as tgl
from ..threshold.params import SignParams
from . import blindrot as br, hooks

U64 = np.uint64
BENCH_CONTEXT = b"pbsproof_c/bench/run-context"


def proof_digest(obj):
    """SHA-256 over a canonical walk of a proof object (to compare CPU and GPU proofs)."""
    h = hashlib.sha256()

    def walk(x):
        if isinstance(x, dict):
            for k in sorted(x):
                h.update(b"k" + str(k).encode())
                walk(x[k])
        elif isinstance(x, (bytes, bytearray)):
            h.update(b"b" + bytes(x))
        elif isinstance(x, np.ndarray):
            h.update(b"a" + str(x.shape).encode() + str(x.dtype).encode())
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, (list, tuple)):
            h.update(b"l%d" % len(x))
            for y in x:
                walk(y)
        elif hasattr(x, "__dict__"):
            walk(vars(x))
        else:
            h.update(b"s" + repr(x).encode())

    walk(obj)
    return h.hexdigest()


def make_keys(N, n_s, base_log2, levels, seed=0, cache_dir=None, preset=None):
    """Keys for the bench.  With preset (a name of zkprobe.threshold.params.SIGN_PRESETS) the
    ring, the gadget and the key noise are the preset's; the input dimension n (irrelevant
    for the blind rotation, it only sizes the key-switching key) is set to 8."""
    if preset:
        import dataclasses
        from ..threshold.params import sign_preset
        params = dataclasses.replace(sign_preset(preset), n=8)
        tag = preset
    else:
        params = SignParams(n=8, n_s=n_s, N=N, bsk_base_log2=base_log2, bsk_levels=levels)
        tag = "%d_%d_%d_%d" % (N, n_s, base_log2, levels)
    path = None
    if cache_dir:
        path = os.path.join(cache_dir, "bsk_%s_%d.npy" % (tag, seed))
        if os.path.exists(path):
            return params, np.load(path)
    rng = np.random.default_rng(seed)
    S_big = rng.integers(-1, 2, size=params.n).astype(np.int8)
    _, evk = tfhe.keygen(S_big, params, rng)
    if path:
        np.save(path, evk.bsk)
    return params, evk.bsk


def outputs_from_witness(params, ACC):
    """ct_bit of every bootstrap from the final accumulator slice of the witness."""
    ntt = tgl.NegacyclicNTT(params.N)
    fin = ntt.inv(np.ascontiguousarray(to_np(ACC[:, params.n_s])))        # (Bt, 2, N)
    return [tfhe.sample_extract(fin[b]) for b in range(fin.shape[0])]


def _peak_hook(pool):
    """CuPy memory hook recording the high-water mark of LIVE pool bytes (arrays in use)."""
    import cupy

    class PeakHook(cupy.cuda.MemoryHook):
        name = "PeakHook"

        def __init__(self):
            self.peak = 0

        def malloc_postprocess(self, **kwargs):
            used = pool.used_bytes()
            if used > self.peak:
                self.peak = used
    return PeakHook()


def run_one(params, bsk, count, mode, pcs_params, seed=1, check_tfhe=True, bsk_hash=None, logup=None,
            track_peak=False):
    xp = np
    pool = hook = None
    if mode != "cpu":
        import cupy as cp
        xp = cp
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        if track_peak:
            hook = _peak_hook(pool)
            hook.__enter__()
    N, n = params.N, params.n_s
    rng = np.random.default_rng(seed)
    a_t = rng.integers(0, 2 * N, size=(count, n), dtype=np.int64)
    b_t = [int(v) for v in rng.integers(0, 2 * N, size=count)]
    geo = br.Geometry(params, count)
    stats, tm, tv = {}, {}, {}
    t0 = br._now(xp)
    with hooks.timed(stats):
        D, ACC, MONO = hooks.witness_tables(params, bsk, a_t, b_t, xp)
        t_wit = br._now(xp) - t0
        cts = outputs_from_witness(params, ACC)
        t1 = br._now(xp)
        wit = [D, ACC, MONO]
        del D, ACC, MONO
        proof, handle = br.prove_blind_rotation_batch(params, bsk, cts, a_t, b_t, xp=xp, pcs_params=pcs_params,
                                                      timings=tm, witness=wit, bsk_hash=bsk_hash,
                                                      logup=logup, context=BENCH_CONTEXT)
        t_prove = br._now(xp) - t1
    del handle
    peak = live_peak = None
    if pool is not None:
        peak = pool.total_bytes()
        if hook is not None:
            hook.__exit__(None, None, None)
            live_peak = hook.peak
        pool.free_all_blocks()
    tfhe_ok = None
    if check_tfhe:
        evk = tfhe.EvalKeys(ksk_lo=None, ksk_hi=None, bsk=bsk, params=params)
        want = tfhe.sample_extract(tfhe.blind_rotate(a_t[0], b_t[0], evk, tfhe.SignTrace()))
        tfhe_ok = bool(np.array_equal(want.a, cts[0].a) and int(want.b) == int(cts[0].b))
    t0 = time.perf_counter()
    ok, _ = br.verify_blind_rotation_batch(params, bsk, cts, proof, pcs_params=pcs_params, timings=tv, logup=logup,
                                           batch=len(cts), context=BENCH_CONTEXT)
    t_ver = time.perf_counter() - t0
    bad = list(cts)
    bad[-1] = tfhe.LweCt(cts[-1].a, U64((int(cts[-1].b) + 1) % br.P))
    rej, _ = br.verify_blind_rotation_batch(params, bsk, bad, proof, pcs_params=pcs_params, logup=logup,
                                            batch=len(bad), context=BENCH_CONTEXT)
    size = br.proof_size_breakdown(proof)
    sound = {}
    if hasattr(br.PCS, "soundness_bits"):
        sound = {"open1": br.PCS.soundness_bits(geo.k1, pcs_params)}
        if "openH" in proof:
            sound["openH"] = br.PCS.soundness_bits(geo.kH, pcs_params)
    r3 = lambda d: {k: round(float(v), 4) for k, v in d.items()}
    return {"mode": mode, "N": N, "n": n, "base_log2": params.bsk_base_log2, "levels": params.bsk_levels,
            "batch": count, "logup": br.DEFAULT_LOGUP if logup is None else logup,
            "k1": geo.k1, "kH": geo.kH, "pcs": br.PCS.__name__.split(".")[-1],
            "pcs_params": repr(pcs_params),
            "witness_s": round(t_wit, 4), "prove_s": round(t_prove, 4),
            "total_s": round(t_wit + t_prove, 4), "per_bootstrap_s": round((t_wit + t_prove) / count, 4),
            "phases_s": r3(tm), "hooks_s": r3(stats),
            "verify_s": round(t_ver, 4), "verify_phases_s": r3(tv), "accepted": bool(ok),
            "wrong_output_rejected": not rej, "output0_equals_tfhe": tfhe_ok,
            "proof_bytes": size, "per_bootstrap_bytes": round(size["total"] / count, 1),
            "soundness_bits": {k: r3({a: b for a, b in v.items() if b is not None}) for k, v in sound.items()},
            "gpu_pool_end_gib": None if peak is None else round(peak / 2 ** 30, 2),
            "gpu_live_peak_gib": None if live_peak is None else round(live_peak / 2 ** 30, 2),
            "proof_sha256": proof_digest(proof)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--base", type=int, default=8)
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--preset", default=None, help="a SIGN_PRESETS name (overrides --N/--n/--base/--levels)")
    ap.add_argument("--batches", default="1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", default="cpu", choices=("cpu", "gpu-generic", "gpu", "gpu-fused"))
    ap.add_argument("--logup", default=None, choices=br.LOGUP_MODES)
    ap.add_argument("--log-blowup", type=int, default=3)
    ap.add_argument("--bits", type=int, default=100)
    ap.add_argument("--mem-gb", type=float, default=45.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--no-verify-tfhe", action="store_true")
    ap.add_argument("--warmup", action="store_true", help="run a tiny proof first (kernel compilation)")
    ap.add_argument("--peak", action="store_true",
                    help="record the peak of live GPU pool bytes (a Python hook on every allocation: timings of such a run are slightly inflated)")
    args = ap.parse_args(argv)
    pp = br.PCS.Params.for_security(bits=args.bits, log_blowup=args.log_blowup, regime="unique")
    t0 = time.time()
    params, bsk = make_keys(args.N, args.n, args.base, args.levels, cache_dir=args.cache, preset=args.preset)
    print("# keys ready in %.1fs" % (time.time() - t0), file=sys.stderr)
    ctx = None
    if args.mode != "cpu":
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=int(args.mem_gb * 2 ** 30))
        if args.mode == "gpu":
            from . import gpu
            gpu.install()
        if args.mode == "gpu-fused":
            from . import gpu
            gpu.install_fused()
        if args.warmup:
            wp, wb = make_keys(params.N, 2, params.bsk_base_log2, params.bsk_levels, cache_dir=args.cache)
            run_one(wp, wb, 1, args.mode, pp, check_tfhe=False, logup=args.logup)
    h = br.bsk_digest(bsk)
    for count in [int(x) for x in args.batches.split(",")]:
        try:
            res = run_one(params, bsk, count, args.mode, pp, seed=args.seed, check_tfhe=not args.no_verify_tfhe, bsk_hash=h,
                          logup=args.logup, track_peak=args.peak)
            res["preset"], res["tag"] = args.preset or "demo-shape", args.tag
        except Exception as exc:                      # e.g. out of GPU memory: report, keep going
            res = {"mode": args.mode, "N": params.N, "n": params.n_s, "batch": count, "preset": args.preset,
                   "tag": args.tag, "error": repr(exc)[:400]}
            if args.mode != "cpu":
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
        print(json.dumps(res), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
