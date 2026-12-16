# Prover on the GPU: measurements

Machine: NVIDIA A100-SXM4-80GB, 81920 MiB, AMD EPYC 7742 64-Core Processor; cupy 14.2.0, numpy 2.1.2, python 3.12.3.  Date: 2026-12-15 15:26:10 UTC.

All times in milliseconds.  GPU numbers: fastest of 7 runs after one warm-up, stream synchronised before each clock read, A / b / X already on the device.  numpy: fastest of 3 runs, single-threaded elementwise arithmetic on the pod CPU (the pod was shared with other jobs during the measurement; 'eval numpy' is the fastest over the T values of that (d, n)).  Checks made while timing (the run aborts if one fails): at the first T of every (d, n) the probe proof bytes of numpy, generic cupy and kernels are identical and the numpy verifier accepts the GPU proof; at the other T the two GPU modes give identical bytes and the GPU verifier accepts them (the numpy probe prover is not re-run).  The pooling proof bytes of all three modes are identical in every row and the numpy pooling verifier accepts them.

## Homomorphic evaluation and probe proof (independent of T)

| d | n | eval numpy | eval cupy | eval kernels | prove numpy | prove cupy | prove kernels | speed-up kernels vs numpy (prove) | verify CPU (numpy) | verify GPU (kernels) | H2D copy of A | proof bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3584 | 1024 | 33.9 | 2.8 | 1.7 | 427.6 | 297.7 | 9.8 | 43x | 419.4 | 17.5 | 2.9 (29 MB) | 592 |
| 3584 | 2560 | 81.4 | 2.8 | 1.6 | 881.2 | 300.2 | 10.4 | 85x | 876.7 | 18.0 | 7.6 (73 MB) | 592 |
| 4096 | 1024 | 38.3 | 2.8 | 1.6 | 476.1 | 298.0 | 9.7 | 49x | 475.0 | 17.3 | 3.4 (34 MB) | 592 |
| 4096 | 2560 | 94.5 | 2.8 | 1.7 | 1005.3 | 305.3 | 10.3 | 98x | 992.9 | 17.9 | 8.4 (84 MB) | 592 |
| 16384 | 1024 | 121.3 | 6.5 | 1.6 | 1780.3 | 407.1 | 10.1 | 177x | 1770.9 | 19.0 | 13.3 (134 MB) | 688 |
| 16384 | 2560 | 369.0 | 6.5 | 1.7 | 3947.0 | 413.5 | 10.7 | 368x | 3942.8 | 19.8 | 33.1 (336 MB) | 688 |

## Pooling reduction (token sumcheck; independent of n, shown for each n measured)

| d | n | T | pool numpy | pool cupy | pool kernels | verify CPU | proof bytes |
|---|---|---|---|---|---|---|---|
| 3584 | 1024 | 64 | 56.5 | 147.5 | 3.3 | 4.8 | 304 |
| 3584 | 1024 | 512 | 326.1 | 214.2 | 16.2 | 7.2 | 448 |
| 3584 | 2560 | 64 | 56.1 | 145.9 | 3.3 | 4.9 | 304 |
| 3584 | 2560 | 512 | 274.8 | 214.8 | 16.4 | 7.2 | 448 |
| 4096 | 1024 | 64 | 56.3 | 146.7 | 3.2 | 4.9 | 304 |
| 4096 | 1024 | 512 | 364.7 | 215.6 | 16.1 | 7.1 | 448 |
| 4096 | 2560 | 64 | 55.6 | 147.3 | 3.3 | 4.8 | 304 |
| 4096 | 2560 | 512 | 366.4 | 213.1 | 16.2 | 7.2 | 448 |
| 16384 | 1024 | 64 | 174.2 | 152.7 | 4.0 | 4.8 | 304 |
| 16384 | 1024 | 512 | 1271.8 | 220.2 | 22.0 | 7.1 | 448 |
| 16384 | 2560 | 64 | 170.0 | 152.9 | 4.0 | 4.8 | 304 |
| 16384 | 2560 | 512 | 1276.6 | 220.6 | 21.8 | 7.1 | 448 |

## GPU timings for every (d, n, T)

| d | n | T | eval cupy | eval kernels | prove cupy | prove kernels |
|---|---|---|---|---|---|---|
| 3584 | 1024 | 64 | 2.8 | 1.7 | 297.7 | 9.8 |
| 3584 | 1024 | 512 | 2.8 | 1.7 | 296.6 | 9.8 |
| 3584 | 2560 | 64 | 2.8 | 1.6 | 300.2 | 10.4 |
| 3584 | 2560 | 512 | 2.8 | 1.6 | 304.1 | 10.5 |
| 4096 | 1024 | 64 | 2.8 | 1.6 | 298.0 | 9.7 |
| 4096 | 1024 | 512 | 2.8 | 1.6 | 298.3 | 9.7 |
| 4096 | 2560 | 64 | 2.8 | 1.7 | 305.3 | 10.3 |
| 4096 | 2560 | 512 | 2.8 | 1.6 | 304.8 | 10.3 |
| 16384 | 1024 | 64 | 6.5 | 1.6 | 407.1 | 10.1 |
| 16384 | 1024 | 512 | 6.5 | 1.6 | 406.6 | 10.1 |
| 16384 | 2560 | 64 | 6.5 | 1.7 | 413.5 | 10.7 |
| 16384 | 2560 | 512 | 6.5 | 1.6 | 412.4 | 10.7 |

## Where the time goes

With generic cupy the probe proof costs roughly the same 0.3-0.4 s at every size: it is bound by Python and kernel-launch overhead (one extension-field multiplication is about a hundred or more tiny cupy launches), mostly in the sumcheck loop and then in the chunked computation of c; the arithmetic itself is negligible.  With the CUDA kernels both hot spots drop to a few milliseconds or less, and what is left of the ~10 ms proof is setup outside the kernels.  The homomorphic evaluation is a single matvec_t launch (under 2 ms at every size), the pooling reduction in kernel mode is dominated by the per-token weighted sums that the core still computes with generic cupy, and the CPU verifier costs as much as the numpy prover because it recomputes c in O(d n).

- pooling, T = 512, d = 4096: per-token weighted sums as the core computes them (generic cupy): 14.2 ms; the same vector from one row_combine launch: 0.19 ms (measured stand-alone, identical output, NOT used by the prover yet because the core computes these sums inline); eq_table kernel: 0.15 ms.
- pooling, T = 512, d = 16384: per-token weighted sums as the core computes them (generic cupy): 20.1 ms; the same vector from one row_combine launch: 0.64 ms (measured stand-alone, identical output, NOT used by the prover yet because the core computes these sums inline); eq_table kernel: 0.16 ms.
- d = 16384, n = 2560: batched coefficient vector c: 0.42 ms with the row_combine kernel vs 97.0 ms with generic cupy; sumcheck loop (14 rounds, including CPU hashing and one device-to-host copy per round): 2.3 ms with kernels vs 246.9 ms with generic cupy.  Whole kernel-mode proof: 10.8 ms; the remainder (8.1 ms) is setup outside the kernels: SHA-256 of b and a_out, canonicality checks on the host, powers of gamma, and a few small generic-cupy operations.
- d = 4096, n = 1024: batched coefficient vector c: 0.07 ms with the row_combine kernel vs 24.7 ms with generic cupy; sumcheck loop (12 rounds, including CPU hashing and one device-to-host copy per round): 2.0 ms with kernels vs 209.2 ms with generic cupy.  Whole kernel-mode proof: 9.7 ms; the remainder (7.6 ms) is setup outside the kernels: SHA-256 of b and a_out, canonicality checks on the host, powers of gamma, and a few small generic-cupy operations.
