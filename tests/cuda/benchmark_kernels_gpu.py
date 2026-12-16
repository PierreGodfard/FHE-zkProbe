"""Benchmark Goldilocks kernels against NumPy on the same machine."""
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import signal
from statistics import median
from time import perf_counter

import numpy as np

from zkprobe.cuda import kernels, reference

if __package__:
    from .test_kernels_gpu import cp, random_array, reason
else:
    from test_kernels_gpu import cp, random_array, reason

ROOT = Path(__file__).resolve().parents[2]
COMMAND = 'PYTHONPATH="$PWD" python3 -B tests/cuda/benchmark_kernels_gpu.py'
GPU_RUNS = 5
NUMPY_CASE_LIMIT = 20.0
NUMPY_TOTAL_LIMIT = 140.0


@dataclass(frozen=True)
class Case:
    kernel: str
    size: str
    work: int
    shapes: tuple


def cases():
    for d, n in ((4096, 1024), (4096, 2560), (16384, 2560)):
        size = f"({d}, {n})"
        yield Case("matvec_t", size, d * n, ((d, n), (d,)))
        yield Case("row_combine", size, d * n, ((d, n), (n, 2)))

    for bits in (20, 22, 24):
        n = 1 << bits
        size = f"2^{bits} entries"
        yield Case("sumcheck_round_base_ext", size, n, ((n,), (n, 2)))
        yield Case("sumcheck_round_ext_ext", size, n, ((n, 2), (n, 2)))
        yield Case("fold_base", size, n, ((n,), (2,)))
        yield Case("fold_ext", size, n, ((n, 2), (2,)))
        yield Case("eq_table", f"{bits} variables", n, ((bits, 2),))

    # Interleave lengths so each kernel's reference work grows with each case.
    for batch in (16, 256, 4096):
        for n in (1024, 2048):
            size = f"N={n}, batch={batch}"
            work = batch * n * (n.bit_length() - 1)
            yield Case("ntt", size, work, ((batch, n),))
            yield Case("intt", size, work, ((batch, n),))


def time_gpu(kernel, inputs):
    stream = cp.cuda.get_current_stream()
    # Keep the warm-up output for validation after both timed measurements.
    warmup = kernel(*inputs)
    events = [(cp.cuda.Event(), cp.cuda.Event()) for _ in range(GPU_RUNS)]
    stream.synchronize()
    for start, stop in events:
        start.record(stream)
        result = kernel(*inputs)
        stop.record(stream)
        del result
    stream.synchronize()
    return median(cp.cuda.get_elapsed_time(a, b) for a, b in events), warmup


class ReferenceTimeout(Exception):
    pass


def _reference_timeout(_signum, _frame):
    raise ReferenceTimeout


def time_numpy(kernel, inputs, limit):
    previous = signal.signal(signal.SIGALRM, _reference_timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, limit)
        start = perf_counter()
        result = kernel(*inputs)
        return perf_counter() - start, result
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class NumpyBudget:
    def __init__(self):
        self.spent = 0.0
        self.last_run = {}

    def measure(self, case, inputs):
        limit = min(NUMPY_CASE_LIMIT, NUMPY_TOTAL_LIMIT - self.spent)
        if limit <= 0:
            return None, None, "NumPy suite time budget exhausted"

        # Extrapolate from the preceding measured size for this operation.
        previous = self.last_run.get(case.kernel)
        if previous is not None:
            work, seconds = previous
            predicted = seconds * case.work / work
            if predicted > limit:
                return None, None, f"NumPy estimated at {predicted:.1f} s (limit {limit:.1f} s)"

        start = perf_counter()
        try:
            seconds, result = time_numpy(getattr(reference, case.kernel), inputs, limit)
        except ReferenceTimeout:
            self.last_run[case.kernel] = case.work, limit
            return None, None, f"NumPy exceeded the {limit:.1f} s time limit"
        finally:
            self.spent += perf_counter() - start
        self.last_run[case.kernel] = case.work, seconds
        return seconds, result, None


def check_result(expected, device_result):
    if (expected.shape, expected.dtype) != (device_result.shape, device_result.dtype):
        raise AssertionError("NumPy and CUDA outputs differ in shape or dtype")
    expected = expected.ravel()
    device_result = device_result.ravel()
    block = 1 << 20
    for start in range(0, expected.size, block):
        stop = start + block
        np.testing.assert_array_equal(expected[start:stop], cp.asnumpy(device_result[start:stop]))


def run_case(case, rng, budget):
    # Use nontrivial, reproducible field values for both backends.
    host = tuple(random_array(rng, shape, edges=False) for shape in case.shapes)
    device = tuple(cp.asarray(x) for x in host)
    gpu_ms, actual = time_gpu(getattr(kernels, case.kernel), device)
    seconds, expected, skipped = budget.measure(case, host)
    if skipped is None:
        check_result(expected, actual)
    speedup = seconds * 1000 / gpu_ms if seconds is not None else None
    return {
        "kernel": case.kernel,
        "size": case.size,
        "numpy_seconds": seconds,
        "gpu_milliseconds": gpu_ms,
        "speedup": speedup,
        "numpy_skip_reason": skipped,
    }


def markdown(results, metadata):
    lines = [
        "# Goldilocks kernel benchmarks",
        "",
        f"GPU **{metadata['gpu']}**, Python {metadata['python']}, "
        f"NumPy {metadata['numpy']}, CuPy {metadata['cupy']}.",
        "",
        f"Run `{COMMAND}` from the repository root.",
        "",
        f"GPU times are the median of {GPU_RUNS} CUDA event measurements after one "
        "warm-up, with the stream synchronized before reading the events. Each "
        "NumPy time is one call. Input generation, transfers, and result checks "
        "are outside both timings. All measured NumPy outputs are checked for "
        f"exact equality against CUDA. NumPy is limited to {NUMPY_CASE_LIMIT:g} s "
        f"per case and {NUMPY_TOTAL_LIMIT:g} s across the suite.",
        "",
        "| Kernel | Size | NumPy seconds | GPU milliseconds | Speed-up |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in results:
        if row["numpy_skip_reason"] is None:
            cpu = f'{row["numpy_seconds"]:.6f}'
            speedup = f'{row["speedup"]:.2f}×'
        else:
            cpu = f'Skipped ({row["numpy_skip_reason"]})'
            speedup = "—"
        lines.append(f'| {row["kernel"]} | {row["size"]} | {cpu} | '
                     f'{row["gpu_milliseconds"]:.6f} | {speedup} |')
    return "\n".join(lines) + "\n"


def main():
    if cp is None:
        raise SystemExit(f"CUDA benchmark unavailable. {reason}")

    start = perf_counter()
    device = cp.cuda.Device().id
    gpu = cp.cuda.runtime.getDeviceProperties(device)["name"]
    metadata = {
        "gpu": gpu.decode() if isinstance(gpu, bytes) else gpu,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "gpu_runs": GPU_RUNS,
        "gpu_warmups": 1,
        "numpy_runs": 1,
        "numpy_case_limit_seconds": NUMPY_CASE_LIMIT,
        "numpy_total_limit_seconds": NUMPY_TOTAL_LIMIT,
        "command": COMMAND,
    }
    rng = np.random.default_rng(241)
    budget = NumpyBudget()
    results = []
    for case in cases():
        print(f"{case.kernel} {case.size}", end=" ", flush=True)
        row = run_case(case, rng, budget)
        results.append(row)
        print(f"GPU {row['gpu_milliseconds']:.6f} ms, "
              + (row["numpy_skip_reason"] or f"NumPy {row['numpy_seconds']:.6f} s"),
              flush=True)
        cp.get_default_memory_pool().free_all_blocks()

    metadata["numpy_wall_seconds"] = budget.spent
    metadata["benchmark_wall_seconds"] = perf_counter() - start
    output = ROOT / "bench"
    output.mkdir(exist_ok=True)
    (output / "kernels_gpu.md").write_text(markdown(results, metadata), encoding="utf-8")
    (output / "kernels_gpu.json").write_text(
        json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    checked = sum(row["numpy_skip_reason"] is None for row in results)
    print(f"Checked {checked}/{len(results)} cases against NumPy in "
          f"{metadata['benchmark_wall_seconds']:.2f} s overall. "
          "Wrote bench/kernels_gpu.md and bench/kernels_gpu.json.")


if __name__ == "__main__":
    main()
