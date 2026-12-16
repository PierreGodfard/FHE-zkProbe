"""Prover benchmark: numpy (CPU) vs generic cupy vs cupy + CUDA kernels.

Run on a GPU machine from the repository root:
    PYTHONPATH=. python3 bench/bench_prover.py [--quick] [--out bench/prover_gpu]

For every (d, n, T): homomorphic evaluation, probe proof, pooling reduction in
the three prover modes, plus the numpy verifier on the CPU.  The proof bytes of
the three modes are compared and the numpy verifier is run on the GPU proof.

Timing rules: GPU calls are warmed up once, then timed ``--reps`` times
(fastest run kept) with a stream synchronise before each clock read.  The matrix A, the
vector b and the token tensor X are already on the device when the clock
starts; the host-to-device copy of A is timed separately (h2d_A).  The timed
proof calls include their unavoidable device-to-host traffic (round messages,
hashing of the transcript on the CPU).  numpy runs are timed three times and the
fastest run is kept; numpy's elementwise field arithmetic is single threaded.
The numpy probe proof and the CPU verifier do not depend on T, so they are
timed once per (d, n) (at the first T) and reused for the other T.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zkprobe import gpu, lwe, pooling  # noqa: E402
from zkprobe.field import P, to_np  # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext  # noqa: E402
from zkprobe.transcript import Transcript  # noqa: E402


def t_cpu(fn, runs=3):
    """Best of ``runs`` (the pod is shared; a single run is easily disturbed)."""
    best = None
    out = None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return best, out


def t_gpu(fn, reps):
    fn()                      # warm up (kernel compilation, memory pool)
    gpu.synchronize()
    ts = []
    out = None
    for _ in range(reps):
        gpu.synchronize()
        t = time.perf_counter()
        out = fn()
        gpu.synchronize()
        ts.append(time.perf_counter() - t)
    return min(ts), out          # fastest run: the pod is shared with other jobs


def bench_config(d, n, Ts, reps, rng, log):
    import cupy as cp
    rows = []
    A = rng.integers(0, P, size=(d, n), dtype=np.uint64)
    b = rng.integers(0, P, size=d, dtype=np.uint64)
    pc = lwe.ProbeCiphertext(seed=b"bench", b=b, d=d, n=n, delta_bits=30)
    # host -> device transfer of A (pageable host memory), reported separately
    h2d = []
    A_dev = None
    for _ in range(3):
        del A_dev
        gpu.synchronize()
        t = time.perf_counter()
        A_dev = gpu.to_device(A)
        gpu.synchronize()
        h2d.append(time.perf_counter() - t)
    b_dev = gpu.to_device(b)
    np_probe = None
    for T in Ts:
        X = rng.integers(-128, 128, size=(T, d)).astype(np.int64)
        x = pooling.pool_sum(X)
        X_dev = cp.asarray(X)
        x_dev = cp.asarray(x)
        row = {"d": d, "n": n, "T": T, "h2d_A_s": min(h2d),
               "A_bytes": int(A.nbytes)}
        tag = b"bench"

        # ---- homomorphic evaluation
        row["eval_numpy_s"], ct = t_cpu(lambda: lwe.eval_probe(A, b, x))
        for mode, uk in (("cupy", False), ("kernels", True)):
            row["eval_%s_s" % mode], ctg = t_gpu(
                lambda: gpu.eval_probe_gpu(A_dev, b_dev, x_dev, use_kernels=uk), reps)
            assert np.array_equal(to_np(ctg[0]), ct[0]) and int(to_np(ctg[1])) == int(ct[1])
        ct_dev = ctg

        # ---- probe proof
        gp = {}
        for mode, uk in (("cupy", False), ("kernels", True)):
            row["prove_%s_s" % mode], gp[mode] = t_gpu(
                lambda: gpu.prove_probe_gpu(pc, A_dev, x_dev, ct_dev, Transcript(tag),
                                            use_kernels=uk), reps)
        assert gp["cupy"][0].to_bytes() == gp["kernels"][0].to_bytes()
        proof, claim = gp["kernels"]
        if np_probe is None:
            tn, (proof_np, claim_np) = t_cpu(
                lambda: prove_probe(pc, A, x, ct, Transcript(tag)))
            assert proof_np.to_bytes() == proof.to_bytes()
            assert claim_np.to_bytes() == claim.to_bytes()
            tv, _ = t_cpu(lambda: _verify_probe_nocontext(pc, A, ct, proof, Transcript(tag)))
            np_probe = (tn, tv)
            row["probe_numpy_measured_here"] = True
        else:
            # cheaper check for the other T: GPU verifier (kernel mode) accepts
            gpu._verify_probe_gpu_nocontext(pc, A_dev, ct_dev, proof, Transcript(tag))
            row["probe_numpy_measured_here"] = False
        row["prove_numpy_s"], row["verify_probe_cpu_s"] = np_probe
        row["verify_probe_gpu_s"], _ = t_gpu(
            lambda: gpu._verify_probe_gpu_nocontext(pc, A_dev, ct_dev, proof, Transcript(tag)), reps)
        row["probe_proof_bytes"] = proof.size_bytes

        # ---- pooling reduction (each run: fresh transcript, same claim)
        row["pool_numpy_s"], (pp_np, pc_np) = t_cpu(
            lambda: pooling.prove_pooled_claim(X, claim, Transcript(tag)))
        for mode, uk in (("cupy", False), ("kernels", True)):
            row["pool_%s_s" % mode], (pp, pcl) = t_gpu(
                lambda: gpu.prove_pooled_claim_gpu(X_dev, claim, Transcript(tag),
                                                   use_kernels=uk), reps)
            assert pp.to_bytes() == pp_np.to_bytes() and pcl.to_bytes() == pc_np.to_bytes()
        Tp, dp = 1 << (T - 1).bit_length(), 1 << (d - 1).bit_length()
        row["verify_pool_cpu_s"], _ = t_cpu(
            lambda: pooling.verify_pooled_claim(Tp, dp, claim, pp, Transcript(tag), n_tokens=T))
        row["pool_proof_bytes"] = pp.size_bytes
        # the asserts above passed
        row["probe_proof_identical"] = ("numpy+cupy+kernels" if row["probe_numpy_measured_here"]
                                        else "cupy+kernels")
        row["probe_verified_by"] = ("numpy verifier" if row["probe_numpy_measured_here"]
                                    else "gpu verifier")
        row["pool_proof_identical"] = "numpy+cupy+kernels"
        row["pool_verified_by"] = "numpy verifier"
        rows.append(row)
        log("  " + json.dumps(row))
    del A_dev
    cp.get_default_memory_pool().free_all_blocks()
    return rows


def ms(v):
    return "%.1f" % (1e3 * v) if v >= 1e-3 else "%.2f" % (1e3 * v)


def write_markdown(path, meta, rows, notes):
    L = ["# Prover on the GPU: measurements", "",
         "Machine: %s, %s; cupy %s, numpy %s, python %s.  Date: %s."
         % (meta["gpu"], meta["cpu"], meta["cupy"], meta["numpy"], meta["python"], meta["date"]),
         "", "All times in milliseconds.  GPU numbers: fastest of %d runs after one warm-up, "
         "stream synchronised before each clock read, A / b / X already on the device.  "
         "numpy: fastest of 3 runs, single-threaded elementwise arithmetic on the pod CPU "
         "(the pod was shared with other jobs during the measurement; 'eval numpy' is the "
         "fastest over the T values of that (d, n)).  "
         "Checks made while timing (the run aborts if one fails): at the first T of every "
         "(d, n) the probe proof bytes of numpy, generic cupy and kernels are identical and the "
         "numpy verifier accepts the GPU proof; at the other T the two GPU modes give identical "
         "bytes and the GPU verifier accepts them (the numpy probe prover is not re-run).  The "
         "pooling proof bytes of all three modes are identical in every row and the numpy "
         "pooling verifier accepts them." % meta["reps"], ""]
    first = [r for r in rows if r["probe_numpy_measured_here"]]
    L += ["## Homomorphic evaluation and probe proof (independent of T)", "",
          "| d | n | eval numpy | eval cupy | eval kernels | prove numpy | prove cupy | "
          "prove kernels | speed-up kernels vs numpy (prove) | verify CPU (numpy) | "
          "verify GPU (kernels) | H2D copy of A | proof bytes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in first:
        # the numpy evaluation was timed at every T: keep the fastest (shared pod)
        ev_np = min(q["eval_numpy_s"] for q in rows if (q["d"], q["n"]) == (r["d"], r["n"]))
        L.append("| %d | %d | %s | %s | %s | %s | %s | %s | %.0fx | %s | %s | %s (%.0f MB) | %d |" % (
            r["d"], r["n"], ms(ev_np), ms(r["eval_cupy_s"]), ms(r["eval_kernels_s"]),
            ms(r["prove_numpy_s"]), ms(r["prove_cupy_s"]), ms(r["prove_kernels_s"]),
            r["prove_numpy_s"] / r["prove_kernels_s"], ms(r["verify_probe_cpu_s"]),
            ms(r["verify_probe_gpu_s"]), ms(r["h2d_A_s"]), r["A_bytes"] / 1e6,
            r["probe_proof_bytes"]))
    L += ["", "## Pooling reduction (token sumcheck; independent of n, shown for each n measured)", "",
          "| d | n | T | pool numpy | pool cupy | pool kernels | verify CPU | proof bytes |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %d | %d | %d | %s | %s | %s | %s | %d |" % (
            r["d"], r["n"], r["T"], ms(r["pool_numpy_s"]), ms(r["pool_cupy_s"]),
            ms(r["pool_kernels_s"]), ms(r["verify_pool_cpu_s"]), r["pool_proof_bytes"]))
    L += ["", "## GPU timings for every (d, n, T)", "",
          "| d | n | T | eval cupy | eval kernels | prove cupy | prove kernels |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %d | %d | %d | %s | %s | %s | %s |" % (
            r["d"], r["n"], r["T"], ms(r["eval_cupy_s"]), ms(r["eval_kernels_s"]),
            ms(r["prove_cupy_s"]), ms(r["prove_kernels_s"])))
    L += ["", "## Where the time goes", ""] + notes + [""]
    Path(path).write_text("\n".join(L))


def breakdown(d, n, reps, rng):
    """Kernel-mode split of one probe proof: row_combine vs sumcheck loop."""
    import cupy as cp
    from zkprobe.cuda import kernels as K
    from zkprobe.field import from_int
    from zkprobe.mle import pad_pow2
    A_dev = gpu.to_device(rng.integers(0, P, size=(d, n), dtype=np.uint64))
    g = gpu.to_device(rng.integers(0, P, size=(n, 2), dtype=np.uint64))
    t_rc, c = t_gpu(lambda: K.row_combine(A_dev, g), reps)
    x = pad_pow2(from_int(cp.asarray(rng.integers(-128, 128, size=d))), axis=0)
    c = pad_pow2(c, axis=0)
    t_sc, _ = t_gpu(lambda: gpu._sumcheck_k(x, c, np.zeros(2, np.uint64), Transcript(b"x")), reps)
    from zkprobe.sumcheck import prove_product_sumcheck
    t_sg, _ = t_gpu(lambda: prove_product_sumcheck(x, c, np.zeros(2, np.uint64), Transcript(b"x")), reps)
    from zkprobe.probe import batch_columns
    b0 = cp.zeros(d, dtype=cp.uint64)
    g1 = cp.concatenate([g, g[:1]])
    t_bc, _ = t_gpu(lambda: batch_columns(A_dev, b0, g1), reps)
    # whole kernel-mode proof at the same size, to expose the remainder
    b = rng.integers(0, P, size=d, dtype=np.uint64)
    pc = lwe.ProbeCiphertext(seed=b"bench", b=b, d=d, n=n, delta_bits=30)
    xi = cp.asarray(rng.integers(-128, 128, size=d))
    ct = gpu.eval_probe_gpu(A_dev, b, xi)
    t_all, _ = t_gpu(lambda: gpu.prove_probe_gpu(pc, A_dev, xi, ct, Transcript(b"x")), reps)
    return {"d": d, "n": n, "prove_kernels_total_s": t_all, "row_combine_kernel_s": t_rc, "batch_columns_cupy_s": t_bc,
            "sumcheck_kernels_s": t_sc, "sumcheck_cupy_s": t_sg}


def pool_breakdown(T, d, reps, rng):
    """The per-token weighted sums f(t) = sum_i eq(r, i) X[t, i] of the pooling
    reduction: as the core computes them (generic cupy, 64-row chunks) versus
    one row_combine kernel launch (not wired in: it needs a hook in the core)."""
    import cupy as cp
    from zkprobe.cuda import kernels as K
    from zkprobe.field import from_int, e_sum, e_mul_base
    X = cp.asarray(rng.integers(-128, 128, size=(T, d)).astype(np.int64))
    r = cp.asarray(rng.integers(0, P, size=((d - 1).bit_length(), 2), dtype=np.uint64))
    eq = K.eq_table(r)

    def generic():
        f = cp.zeros((T, 2), dtype=cp.uint64)
        for s in range(0, T, 64):
            f[s:s + 64] = e_sum(e_mul_base(eq[None, :, :], from_int(X[s:s + 64])), 1)
        return f

    t_gen, f1 = t_gpu(generic, reps)
    t_ker, f2 = t_gpu(lambda: K.row_combine(from_int(X), eq), reps)
    assert bool(to_np((f1 == f2).all()))
    t_eq, _ = t_gpu(lambda: K.eq_table(r), reps)
    return {"T": T, "d": d, "weighted_sums_cupy_s": t_gen,
            "weighted_sums_row_combine_s": t_ker, "eq_table_kernel_s": t_eq}


def build_notes(bd, pb):
    notes = []
    for x in pb:
        notes.append("- pooling, T = %d, d = %d: per-token weighted sums as the core computes them "
                     "(generic cupy): %s ms; the same vector from one row_combine launch: %s ms "
                     "(measured stand-alone, identical output, NOT used by the prover yet because "
                     "the core computes these sums inline); eq_table kernel: %s ms." % (
                         x["T"], x["d"], ms(x["weighted_sums_cupy_s"]),
                         ms(x["weighted_sums_row_combine_s"]), ms(x["eq_table_kernel_s"])))
    for x in bd:
        notes.append("- d = %d, n = %d: batched coefficient vector c: %s ms with the row_combine "
                     "kernel vs %s ms with generic cupy; sumcheck loop (%d rounds, including CPU "
                     "hashing and one device-to-host copy per round): %s ms with kernels vs %s ms "
                     "with generic cupy." % (
                         x["d"], x["n"], ms(x["row_combine_kernel_s"]), ms(x["batch_columns_cupy_s"]),
                         (x["d"] - 1).bit_length(), ms(x["sumcheck_kernels_s"]), ms(x["sumcheck_cupy_s"]))
                     + "  Whole kernel-mode proof: %s ms; the remainder (%s ms) is setup outside "
                     "the kernels: SHA-256 of b and a_out, canonicality checks on the host, powers "
                     "of gamma, and a few small generic-cupy operations." % (
                         ms(x["prove_kernels_total_s"]),
                         ms(max(0.0, x["prove_kernels_total_s"] - x["row_combine_kernel_s"]
                                - x["sumcheck_kernels_s"]))))
    notes = [
        "With generic cupy the probe proof costs roughly the same 0.3-0.4 s at every size: it is "
        "bound by Python and kernel-launch overhead (one extension-field multiplication is about a "
        "hundred or more tiny cupy launches), mostly in the sumcheck loop and then in the chunked "
        "computation of c; the arithmetic itself is negligible.  With the CUDA kernels both hot "
        "spots drop to a few milliseconds or less, and what is left of the ~10 ms proof is setup "
        "outside the kernels.  The homomorphic evaluation is a single matvec_t launch (under 2 ms "
        "at every size), the pooling reduction in kernel mode is dominated by the per-token "
        "weighted sums that the core still computes with generic cupy, and the CPU verifier costs "
        "as much as the numpy prover because it recomputes c in O(d n).", ""] + notes
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one small configuration")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default="bench/prover_gpu")
    ap.add_argument("--from-json", action="store_true",
                    help="only rebuild <out>.md from an existing <out>.json (no GPU needed)")
    args = ap.parse_args()
    if args.from_json:
        j = json.loads(Path(args.out + ".json").read_text())
        write_markdown(args.out + ".md", j["meta"], j["rows"],
                       build_notes(j.get("breakdown", []), j.get("pool_breakdown", [])))
        print("rebuilt %s.md" % args.out)
        return 0
    ok, reason = gpu.gpu_available()
    if not ok:
        print("SKIP: " + reason)
        return 0
    import cupy as cp
    ds, ns, Ts = (3584, 4096, 16384), (1024, 2560), (64, 512)
    if args.quick:
        ds, ns, Ts = (4096,), (1024,), (64,)

    def log(s):
        print(s, flush=True)

    cpu = "unknown CPU"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        import subprocess
        gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                   "--format=csv,noheader"], capture_output=True,
                                  text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        gpu_name = "unknown GPU"
    meta = {"gpu": gpu_name,
            "cpu": cpu, "cupy": cp.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "reps": args.reps,
            "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "units": "seconds", "context": "legacy transcript (context=None)"}
    rng = np.random.default_rng(1)
    rows = []
    out_json = Path(args.out + ".json")
    for d in ds:
        for n in ns:
            log("config d=%d n=%d" % (d, n))
            rows += bench_config(d, n, Ts, args.reps, rng, log)
            out_json.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    bd = [breakdown(d, n, args.reps, rng) for (d, n) in ([(ds[-1], ns[-1]), (4096, 1024)]
                                                          if not args.quick else [(ds[0], ns[0])])]
    for x in bd:
        log("breakdown " + json.dumps(x))
    pb = [pool_breakdown(T, d, args.reps, rng)
          for (T, d) in ([(512, 4096), (512, 16384)] if not args.quick else [(Ts[0], ds[0])])]
    for x in pb:
        log("pool breakdown " + json.dumps(x))
    out_json.write_text(json.dumps({"meta": meta, "rows": rows, "breakdown": bd,
                                    "pool_breakdown": pb}, indent=1))
    notes = build_notes(bd, pb)
    write_markdown(args.out + ".md", meta, rows, notes)
    log("wrote %s.md and %s.json" % (args.out, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
