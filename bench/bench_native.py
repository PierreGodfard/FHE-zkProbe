"""CPU baseline in plain C for the Goldilocks hot loops (zkprobe/native).

Run from the repository root after ``sh zkprobe/native/build.sh``:
    PYTHONPATH="$PWD" python3 -B bench/bench_native.py
Writes bench/cpu_native.md and bench/cpu_native.json.
"""
import json
import os
import platform
import subprocess
import time

import numpy as np

from zkprobe import native
from zkprobe.cuda import reference as ref

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = 5
P = native.P
MATS = [(4096, 1024), (4096, 2560), (16384, 2560)]
LOGS = [20, 22, 24]


def best_ms(fn, *args):
    fn(*args)  # warm-up
    best = float("inf")
    for _ in range(RUNS):
        t = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - t)
    return best * 1e3


def cpu_name():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    with open(os.path.join(HERE, "kernels_gpu.json")) as fh:
        gpu = json.load(fh)
    gpu_rows = {(r["kernel"], r["size"]): r for r in gpu["results"]}
    rng = np.random.default_rng(2026)
    nthreads = native.max_threads()
    cases = []
    for d, n in MATS:
        A = rng.integers(0, P, size=(d, n), dtype=np.uint64)
        x = rng.integers(0, P, size=d, dtype=np.uint64)
        g = rng.integers(0, P, size=(n, 2), dtype=np.uint64)
        size = f"({d}, {n})"
        cases.append(("matvec_t", size, native.matvec_t, (A, x), ref.matvec_t, d * n))
        cases.append(("row_combine", size, native.row_combine, (A, g), ref.row_combine, d * n))
    for k in LOGS:
        f = rng.integers(0, P, size=1 << k, dtype=np.uint64)
        g = rng.integers(0, P, size=(1 << k, 2), dtype=np.uint64)
        r = rng.integers(0, P, size=2, dtype=np.uint64)
        size = f"2^{k} entries"
        cases.append(("sumcheck_round_base_ext", size, native.sumcheck_round_base_ext,
                      (f, g), ref.sumcheck_round_base_ext, 1 << k))
        cases.append(("fold_ext", size, native.fold_ext, (g, r), ref.fold_ext, 1 << k))

    rows = []
    for name, size, fn, args, ref_fn, work in cases:
        native.set_threads(1)
        c1 = best_ms(fn, *args)
        native.set_threads(nthreads)
        cm = best_ms(fn, *args)
        half = max(1, nthreads // 2)  # one thread per physical core with SMT
        native.set_threads(half)
        ch = best_ms(fn, *args)
        native.set_threads(nthreads)
        row = {"kernel": name, "size": size, "c_1thread_ms": c1,
               "c_allthreads_ms": cm, "threads": nthreads,
               "c_halfthreads_ms": ch, "half_threads": half,
               "c_best_ms": min(c1, ch, cm),
               "local_numpy_seconds": None, "checked_against_reference": False}
        # Exact check against the numpy reference (and a local numpy time,
        # one call) for the smaller cases only, to save time.
        if work <= (1 << 22) + 1:
            t = time.perf_counter()
            want = ref_fn(*args)
            row["local_numpy_seconds"] = time.perf_counter() - t
            if not np.array_equal(fn(*args), want):
                raise SystemExit(f"MISMATCH {name} {size}")
            row["checked_against_reference"] = True
        gr = gpu_rows.get((name, size))
        row["numpy_seconds_gpu_pod"] = gr["numpy_seconds"] if gr else None
        row["a100_ms"] = gr["gpu_milliseconds"] if gr else None
        row["gpu_vs_c_mt"] = cm / gr["gpu_milliseconds"] if gr else None
        row["c_mt_vs_numpy"] = gr["numpy_seconds"] * 1e3 / cm if gr else None
        row["gpu_vs_c_best"] = row["c_best_ms"] / gr["gpu_milliseconds"] if gr else None
        row["c_1t_vs_numpy"] = gr["numpy_seconds"] * 1e3 / c1 if gr else None
        rows.append(row)
        print(row, flush=True)

    load = os.getloadavg()
    meta = {
        "cpu": cpu_name(), "threads": nthreads, "runs": RUNS,
        "statistic": "best of 5 after one warm-up",
        "compiler": subprocess.run(["gcc", "--version"], capture_output=True,
                                   text=True).stdout.splitlines()[0],
        "flags": "-O3 -march=native -fopenmp -shared -fPIC",
        "python": platform.python_version(), "numpy": np.__version__,
        "loadavg_at_end": load,
        "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "numpy_and_gpu_source": "bench/kernels_gpu.json (A100 pod, not this machine)",
    }
    with open(os.path.join(HERE, "cpu_native.json"), "w") as fh:
        json.dump({"metadata": meta, "results": rows}, fh, indent=2)

    ratios = [r["gpu_vs_c_mt"] for r in rows]
    r1 = [r["c_1thread_ms"] / r["a100_ms"] for r in rows]
    cn = [r["c_mt_vs_numpy"] for r in rows]
    old = [r["numpy_seconds_gpu_pod"] * 1e3 / r["a100_ms"] for r in rows]
    L = []
    L.append("# CPU baseline in plain C for the Goldilocks hot loops\n")
    L.append(f"CPU **{meta['cpu']}**, {nthreads} threads, {meta['compiler']}, "
             f"flags `{meta['flags']}`, Python {meta['python']}, NumPy {meta['numpy']}. "
             f"Date: {meta['date_utc']} UTC.\n")
    L.append("Run `sh zkprobe/native/build.sh && PYTHONPATH=\"$PWD\" python3 -B "
             "bench/bench_native.py` from the repository root.\n")
    L.append(f"C times are the **best of {RUNS} calls after one warm-up**, timed from Python "
             "around the ctypes call (output allocation included, input generation excluded). "
             "Other jobs were running on the machine (load average "
             f"{load[0]:.1f} / {load[1]:.1f} / {load[2]:.1f} at the end of the run), so the "
             "timings are noisy and the multi-thread column in particular is pessimistic. "
             "The NumPy seconds and the A100 milliseconds are **copied from "
             "bench/kernels_gpu.json, not re-measured**: the NumPy column was therefore "
             "measured on the GPU pod's CPU (one call, single-threaded), not on this machine, "
             "and the A100 figure is a median of 5 CUDA-event timings. "
             "The C code uses `unsigned __int128` products with lazy 128-bit accumulation "
             "for the sums and OpenMP; it is plain scalar C, with no hand-written SIMD.\n")
    half = rows[0]["half_threads"]
    L.append("| Kernel | Size | NumPy seconds (GPU pod CPU) | C 1 thread ms | "
             f"C {nthreads} threads ms | C {half} threads ms | A100 ms | GPU vs C multi-thread | "
             "C multi-thread vs NumPy |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        L.append(f"| {r['kernel']} | {r['size']} | {r['numpy_seconds_gpu_pod']:.6f} | "
                 f"{r['c_1thread_ms']:.3f} | {r['c_allthreads_ms']:.3f} | {r['c_halfthreads_ms']:.3f} | "
                 f"{r['a100_ms']:.6f} | {r['gpu_vs_c_mt']:.1f}× | "
                 f"{r['c_mt_vs_numpy']:.0f}× |")
    L.append("")
    best = [r["gpu_vs_c_best"] for r in rows]
    L.append(f"The two ratio columns use the all-threads ({nthreads}) time, as specified. "
             "On this busy machine a parallel call cannot finish before its slowest thread "
             "gets a time slice, which puts a floor of a few milliseconds under the "
             "multi-thread columns: the all-threads figure flips between runs from well under 1 ms to about 6 ms at the small sizes, and "
             f"the {half}-thread column (extra, one thread per physical core) is shown for "
             "comparison. Taking the fastest of the three C columns in each row, the A100 is "
             f"{min(best):.0f}× to {max(best):.0f}× faster.\n")
    chk = [r for r in rows if r["checked_against_reference"]]
    L.append(f"Exact equality with `zkprobe/cuda/reference.py` was checked in this run for "
             f"{len(chk)} of the {len(rows)} rows (those with at most 2^22 entries); the "
             "larger rows run the same code and are covered only by tests/test_native.py "
             "at small sizes. NumPy reference timed once on this machine for those rows:\n")
    L.append("| Kernel | Size | NumPy seconds, this machine (one call) | "
             "NumPy seconds, GPU pod (from kernels_gpu.json) |")
    L.append("| --- | --- | ---: | ---: |")
    for r in chk:
        L.append(f"| {r['kernel']} | {r['size']} | {r['local_numpy_seconds']:.3f} | "
                 f"{r['numpy_seconds_gpu_pod']:.3f} |")
    L.append("")
    med = sorted(best)[len(best) // 2]
    L.append("The larger cases are probably limited by memory bandwidth rather than arithmetic (inferred from the sizes, not measured) "
             "(the (16384, 2560) matrix is 336 MB and is read once per call), which is why "
             "they scale poorly with threads.\n")
    L.append(f"The fair GPU-versus-CPU speed-up for these loops on this hardware is "
             f"{min(best):.0f}× to {max(best):.0f}× (median {med:.0f}×) taking the fastest "
             f"C column in each row, or {min(ratios):.0f}× to {max(ratios):.0f}× taking the "
             f"noisy {nthreads}-thread column at face value, and {min(r1):.0f}× to "
             f"{max(r1):.0f}× against one thread; it is not the {min(old):.0f}× to "
             f"{max(old):.0f}× reported against NumPy, which the C code itself beats by "
             f"{min(cn):.0f}× to {max(cn):.0f}×. The GPU and the CPU are different machines "
             "(an A100 in a data centre versus a laptop-class Ryzen 9 8945HX that was busy "
             "with other jobs), so these ratios compare two platforms, not two "
             "implementations on one host.")
    with open(os.path.join(HERE, "cpu_native.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
