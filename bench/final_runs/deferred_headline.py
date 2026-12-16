"""Headline run of the deferred route with repetitions (idle machine).

This is NOT a new benchmark: every timed object comes from the module's own
driver, bench/bench_deferred.py (``load_real`` for the data, ``e2e_run`` for one
complete run through zkprobe/deferred/session.py, which also checks that a
tampered submission is refused and that every decision equals the plaintext
rule).  The driver's ``e2e_n`` fixes the plan (80 single proofs each verified in
NumPy, one CPU proof of 256, one key proof per key); this script only changes
the plan so that every headline figure has at least ``--reps`` samples:

  key "mean" (trained probe, one decision per prompt)
      key generation x reps; Alice's key proof x reps (GPU when --gpu, else the C
      helpers with --threads encoding processes); without --gpu also Bob's key
      check (receive the key, expand the seed, verify the proof) x reps in NumPy
      and with the C helper on one thread;
      proofs of one score on all 80 prompts (with --gpu, first a run on the first
      --single-prompts prompts in which Alice also verifies in NumPy, about 3 s
      per proof); proofs of 16 on all 80 prompts (5 proofs).
  key "any" (latent 4517, one score per token)
      256 token scores in one proof: x reps with --gpu, once without;
      the any-token run: all 80 prompts with --gpu, the first --any-prompts
      prompts without (their full proofs of 256 are further samples).

Two invocations, one after the other (never in parallel):
    OPENBLAS_NUM_THREADS=12 python3 bench/final_runs/deferred_headline.py --gpu --out GPU.json
    OPENBLAS_NUM_THREADS=12 python3 bench/final_runs/deferred_headline.py --any-prompts 12 --out CPU.json
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import bench_deferred as BD                                   # noqa: E402
from zkprobe import native                                    # noqa: E402
from zkprobe.deferred import keys as K                        # noqa: E402
from zkprobe.deferred import protocol as PR                   # noqa: E402
from zkprobe.deferred import session as S                     # noqa: E402

log = BD.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3072)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--gpu-mem-gb", type=float, default=16.0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--qs", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--single-prompts", type=int, default=16)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--any-prompts", type=int, default=0, help="0 = all prompts")
    ap.add_argument("--mean-prompts", type=int, default=0, help="0 = all prompts (smoke tests only)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cp = None
    have_native = native.available()
    fast = "native" if have_native else None
    out = {"date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "machine": platform.node(),
           "cpu": BD._cpu_name(), "cpu_count": os.cpu_count(), "numpy": np.__version__,
           "python": platform.python_version(), "native_available": have_native,
           "prover_native_threads": args.threads, "blas_threads_env": os.environ.get("OPENBLAS_NUM_THREADS", ""),
           "args": vars(args), "standin": "revealed-table", "loadavg_start": BD._loadavg(),
           "gpu_start": BD._gpu_state(), "keys": {}, "runs": []}
    try:
        out["cpu_quota"] = open("/sys/fs/cgroup/cpu.max").read().split()
    except OSError:
        out["cpu_quota"] = None
    if args.gpu:
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=int(args.gpu_mem_gb * (1 << 30)))
        out["gpu"] = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                      "cupy": cp.__version__, "memory_pool_limit_gib": args.gpu_mem_gb}

    def save():
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    log("loading the real activations")
    data_any, data_mean = BD.load_real()
    n, R = args.n, args.reps
    prm = K.EncParams(n=n, name="n=%d" % n)
    d = data_any["X"].shape[1]
    out["params"] = {"n": n, "m": prm.m_rows, "d": d, "slots": K.SLOTS}
    cname, xp, backend = ("gpu", cp, "gpu") if args.gpu else ("native", np, fast)
    verifiers_full = [("numpy", None, 0)] + ([("native_1_thread", "native", 1)] if have_native else [])
    verifiers_fast = [("native_1_thread", "native", 1)] if have_native else [("numpy", None, 0)]
    sizes_any = data_any["sizes"]
    off = np.r_[0, np.cumsum(sizes_any)]

    for key_tag, data in (("mean", data_mean), ("any", data_any)):
        reps = R if key_tag == "mean" else 1
        rng = np.random.default_rng(3000 + n + (0 if key_tag == "mean" else 1))
        kinfo = {"keygen_s": [], "key_proof": {"prove_backend": backend or "numpy", "prove_s": [],
                                               "prove_phases": [], "encoding_processes": args.threads,
                                               "bob_check_s": {}}}
        out["keys"][key_tag] = kinfo
        for _ in range(reps):
            t = time.perf_counter()
            sk, pk = K.keygen(data["w"], prm, rng)
            kinfo["keygen_s"].append(time.perf_counter() - t)
        kinfo["pk_bytes"] = pk.size_bytes()
        standin = S.RevealedTableStandIn()
        alice = S.AliceSession(sk, pk, BD.MODEL_ID, BD.LAYER_ID, standin=standin, verify_backend=fast)
        kinfo["alice_prepare_relation_s"] = alice.prepare_s
        for _ in range(reps):
            if have_native:
                native.set_threads(args.threads)
            tk = {}
            t = time.perf_counter()
            key_proof = alice.prove_key(data["w"], backend=backend, threads=args.threads, timings=tk)
            kinfo["key_proof"]["prove_s"].append(time.perf_counter() - t)
            kinfo["key_proof"]["prove_phases"].append(tk)
            if cp is not None:
                cp.get_default_memory_pool().free_all_blocks()
        kinfo["key_proof"]["bytes"] = key_proof.size_bytes()
        kinfo["key_proof"]["proven_bounds"] = BD._keyproof_bounds(d, prm)
        log("n=%d key %r: keygen %.2f s (min of %d), public key %.2f MB, key proof %.2f MB in %.2f s (min of %d, %s)"
            % (n, key_tag, min(kinfo["keygen_s"]), reps, pk.size_bytes() / 1e6, key_proof.size_bytes() / 1e6,
               min(kinfo["key_proof"]["prove_s"]), reps, backend or "numpy"))
        if key_tag == "mean" and not args.gpu:
            # Bob's key check as BobSession times it: receive the key, expand the seed, verify the proof
            for label, kb in (("numpy", None),) + ((("native_1_thread", "native"),) if have_native else ()):
                ts = []
                for _ in range(reps):
                    if have_native:
                        native.set_threads(1)
                    t = time.perf_counter()
                    PR.Bob(pk, key_proof, prm, key_proof_backend=kb)
                    ts.append(time.perf_counter() - t)
                kinfo["key_proof"]["bob_check_s"][label] = ts
                log("  Bob's key check, %s: %.2f s (min of %d)" % (label, min(ts), reps))
        save()

        if have_native:
            native.set_threads(args.threads)
        t = time.perf_counter()
        bob = S.BobSession(pk, key_proof, prm, BD.MODEL_ID, BD.LAYER_ID, standin=standin, xp=xp, backend=backend,
                           key_proof_backend=fast)
        bob.bob._matrices()
        setup = {"total_s": time.perf_counter() - t, "prepare_relation_s": bob.prepare_s,
                 "key_check_s": bob.key_check_s, "key_check_backend": fast or "numpy",
                 "key_check_threads": args.threads}
        t = time.perf_counter()
        for q in (args.qs if key_tag == "mean" else [args.batch]):       # untimed warm-up at every proof size
            if cname == "gpu" or q == 1:
                bob.proof_batch = q
                bob.phase1(data["X"][:q], os.urandom(16))
        if cp is not None:
            cp.cuda.Stream.null.synchronize()
        setup["warmup_s"] = time.perf_counter() - t
        kinfo["bob_setup_s"] = setup

        def run(tag, X, sizes, s_plain, labels, Q, verifiers, rep=0):
            if have_native:
                native.set_threads(args.threads)
            row = BD.e2e_run(alice, bob, X, sizes, data["t"], s_plain, labels, Q, verifiers, tag, fast)
            row.update({"n": n, "config": cname, "key": key_tag, "rep": rep, "gpu_state": BD._gpu_state()})
            out["runs"].append(row)
            save()

        if key_tag == "mean":
            Xm, sm, lm = data["X"], data["s"], data["labels"]
            if args.mean_prompts > 0:
                Xm, sm, lm = Xm[:args.mean_prompts], sm[:args.mean_prompts], lm[:args.mean_prompts]
            for Q in args.qs:
                if Q == 1 and cname == "gpu" and 0 < args.single_prompts < len(Xm):
                    k = args.single_prompts              # NumPy verification of a proof takes about 3 s:
                    run("mean", Xm[:k], None, sm[:k], lm[:k], Q, verifiers_full, 0)   # only on the first k
                    run("mean", Xm, None, sm, lm, Q, verifiers_fast, 1)
                else:
                    run("mean", Xm, None, sm, lm, Q, verifiers_full if cname == "gpu" else verifiers_fast)
        else:
            nb = args.batch
            for rep in range(R if cname == "gpu" else 1):
                run("token", data["X"][:nb], None, data["s"][:nb], None, nb,
                    verifiers_full if cname == "gpu" else verifiers_fast, rep)
            k = len(sizes_any) if args.any_prompts <= 0 else min(args.any_prompts, len(sizes_any))
            run("any", data["X"][:off[k]], sizes_any[:k], data["s"][:off[k]], data["labels"][:k], nb,
                verifiers_fast if cname == "gpu" else verifiers_full)
        del bob, alice, sk, pk
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
    out["loadavg_end"] = BD._loadavg()
    out["gpu_end"] = BD._gpu_state()
    save()
    log("wrote", args.out)


if __name__ == "__main__":
    main()
