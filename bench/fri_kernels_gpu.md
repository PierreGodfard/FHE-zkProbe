# BaseFold and batched blind rotation on an A100

Measurements used a shared NVIDIA A100-SXM4-80GB, CuPy 14.2.0, CUDA
runtime 12.9 and Python 3.12.3. Each time is the median of three warm
measurements in **milliseconds**. Each pair of runs produced the same
proof digest and both proofs verified. [Raw measurements and SHA-256
digests](fri_kernels_gpu.json) include all three repetitions.

The GPU was shared with other processes. The fused batch-eight main
sumcheck ranged from 345 to 1068 ms. Some smaller transforms took longer
than larger ones on the default path. Use the figures as shared-pod
measurements. Timings in each column were aggregated independently.

## BaseFold

The default path is the CuPy implementation in `basefold.py`, including
its existing CUDA primitives. The fused path uses `fri_kernels.install()`.
Both use log_blowup 3, arity_log 3, final_log 10 and 121 queries. The
input is the table of indices and every weight is 1 + X. Inputs are
resident before timing. Commit and open are synchronized wall times.
Verification runs afterward.

| k | Path | Commit | Open | Pool GiB |
| ---: | --- | ---: | ---: | ---: |
| 20 | default | 179.29 | 151.3 | 2.52 |
| 20 | fused | 5.4 | 23.1 | 0.20 |
| 22 | default | 144.97 | 208.44 | 5.39 |
| 22 | fused | 15.83 | 29.94 | 0.82 |
| 24 | default | 139 | 630.46 | 7.43 |
| 24 | fused | 35.08 | 30.89 | 3.27 |
| 26 | default | 548.82 | 2252.8 | 15.74 |
| 26 | fused | 129.56 | 78.75 | 13.06 |

### Commit breakdown

| k | Path | NTT | Leaf SHA-256 | Tree |
| ---: | --- | ---: | ---: | ---: |
| 20 | default | 165.87 | 0.81 | 2.01 |
| 20 | fused | 1.79 | 0.66 | 1.11 |
| 22 | default | 133.23 | 3.06 | 5.39 |
| 22 | fused | 5.26 | 2.22 | 2.86 |
| 24 | default | 104.14 | 13.02 | 19.73 |
| 24 | fused | 14.94 | 8.56 | 9.37 |
| 26 | default | 413.36 | 54.03 | 79.78 |
| 26 | fused | 56.81 | 34.16 | 35.79 |

### Opening breakdown

| k | Path | Codeword folds | Sumcheck and table folds | Leaf SHA-256 | Tree |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20 | default | 128.03 | 15.31 | 0.27 | 1.6 |
| 20 | fused | 1.33 | 9.14 | 0.28 | 1.26 |
| 22 | default | 181.94 | 16.05 | 0.66 | 2.27 |
| 22 | fused | 4.63 | 14.43 | 0.57 | 1.49 |
| 24 | default | 596.62 | 17.6 | 2.21 | 4.87 |
| 24 | fused | 7.36 | 8.43 | 1.89 | 2.95 |
| 26 | default | 2194.39 | 22.9 | 8.49 | 13.47 |
| 26 | fused | 29.17 | 23.16 | 7.06 | 7.36 |

The breakdown sums CUDA event intervals around the indicated calls.
Intervals can include host delays and contention. NTT includes twiddle
generation and input preparation. The sumcheck column includes the
round messages and the folds of f and W. Totals also include validation,
transcript handling, layout conversion, query planning and path gathering
where applicable. Event instrumentation adds overhead to small calls.

The largest transform used 4 GiB for the in-place codeword, 512 MiB
for the unchanged input and 384 KiB for twiddles. The first tree adds
4 GiB minus 32 bytes. The largest fused BaseFold pool was 13.06 GiB
through the opening, including weights and retained folded oracles.

## Blind rotation

The demo uses N = 1024, n_s = 512, eight base-256 digits, key seed 0 and
input seed 1. The default row uses the generic CuPy reference in
`pbsproof_c.hooks` during the measured phases. The fused row uses
`sc_kernels.install()`. Phase boundaries use the prover's synchronized
wall clock. Main includes table construction, the (t, i) rounds and
the (k, b) tail. The inverse is separate from LogUp. The two main
groups are still submitted separately by the prover.

| Batch | Path | Main | Main tables | Main (t, i) | Main tail | LogUp | Inversion | Pool GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | default | 5151.59 | 509.83 | 4172.32 | 163.16 | 2585.68 | 87.11 | 5.91 |
| 1 | fused | 415.87 | 170.24 | 136.66 | 92 | 177.57 | 4.46 | 4.88 |
| 8 | default | 6257.97 | 379.8 | 4867.49 | 566.88 | 11734.43 | 119.4 | 23.39 |
| 8 | fused | 549.92 | 198.57 | 150.78 | 196.48 | 697.94 | 19.81 | 18.81 |

Both paths share a precomputed witness, fused BaseFold and a fused
tensor product for building opening weights outside the measured phases.
The generic tensor product exceeded the 25 GiB pool limit during the
second opening's weight construction. For this comparison only, both
paths use `Params.for_security(log_blowup=1, arity_log=5)` to fit two
live commitment states. The table covers the requested prover phases
only. It excludes witness generation, commitments, openings and verification.

Pool sizes are CuPy's reserved bytes after proving, including cached
blocks. The scripts release unused blocks before each measurement.
The largest observed reservation was 23.39 GiB on the default batch-eight
run and 18.81 GiB on the fused one. The allocator limit was 25 GiB.
Pool figures exclude CUDA context and driver memory.

## Reproduce

Run from the repository root. The scripts warm up both paths before
printing a JSON pair for each size.

```sh
export CUPY_GPU_MEMORY_LIMIT=26843545600
python3 -B tests/cuda/test_fri_kernels_gpu.py --bench 20 22 24 26 20 22 24 26 20 22 24 26
python3 -B tests/cuda/test_sc_kernels_gpu.py --bench 8 1 8 1 8 1
```
