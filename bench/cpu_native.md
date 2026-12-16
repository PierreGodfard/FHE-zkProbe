# CPU baseline in plain C for the Goldilocks hot loops

CPU **AMD Ryzen 9 8945HX with Radeon Graphics**, 32 threads, gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0, flags `-O3 -march=native -fopenmp -shared -fPIC`, Python 3.14.4, NumPy 2.3.5. Date: 2026-12-15 15:50:09 UTC.

Run `sh zkprobe/native/build.sh && PYTHONPATH="$PWD" python3 -B bench/bench_native.py` from the repository root.

C times are the **best of 5 calls after one warm-up**, timed from Python around the ctypes call (output allocation included, input generation excluded). Other jobs were running on the machine (load average 2.9 / 4.1 / 4.3 at the end of the run), so the timings are noisy and the multi-thread column in particular is pessimistic. The NumPy seconds and the A100 milliseconds are **copied from bench/kernels_gpu.json, not re-measured**: the NumPy column was therefore measured on the GPU pod's CPU (one call, single-threaded), not on this machine, and the A100 figure is a median of 5 CUDA-event timings. The C code uses `unsigned __int128` products with lazy 128-bit accumulation for the sums and OpenMP; it is plain scalar C, with no hand-written SIMD.

| Kernel | Size | NumPy seconds (GPU pod CPU) | C 1 thread ms | C 32 threads ms | C 16 threads ms | A100 ms | GPU vs C multi-thread | C multi-thread vs NumPy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| matvec_t | (4096, 1024) | 0.123658 | 3.030 | 3.914 | 0.389 | 0.104736 | 37.4× | 32× |
| row_combine | (4096, 1024) | 0.550616 | 4.542 | 0.279 | 0.543 | 0.060416 | 4.6× | 1973× |
| matvec_t | (4096, 2560) | 0.257380 | 7.415 | 5.973 | 1.571 | 0.130272 | 45.8× | 43× |
| row_combine | (4096, 2560) | 1.265653 | 11.504 | 4.005 | 1.306 | 0.132736 | 30.2× | 316× |
| matvec_t | (16384, 2560) | 1.018425 | 29.932 | 9.522 | 6.871 | 0.333568 | 28.5× | 107× |
| row_combine | (16384, 2560) | 5.164703 | 46.038 | 10.093 | 6.224 | 0.490272 | 20.6× | 512× |
| sumcheck_round_base_ext | 2^20 entries | 0.192915 | 4.911 | 0.324 | 0.322 | 0.049280 | 6.6× | 595× |
| fold_ext | 2^20 entries | 0.126005 | 4.294 | 5.976 | 0.281 | 0.023936 | 249.7× | 21× |
| sumcheck_round_base_ext | 2^22 entries | 0.754072 | 19.744 | 3.929 | 2.469 | 0.127200 | 30.9× | 192× |
| fold_ext | 2^22 entries | 0.650325 | 18.227 | 8.530 | 3.981 | 0.070368 | 121.2× | 76× |
| sumcheck_round_base_ext | 2^24 entries | 2.895619 | 79.889 | 7.206 | 10.379 | 0.345856 | 20.8× | 402× |
| fold_ext | 2^24 entries | 6.944958 | 73.179 | 20.799 | 16.181 | 0.259712 | 80.1× | 334× |

The two ratio columns use the all-threads (32) time, as specified. On this busy machine a parallel call cannot finish before its slowest thread gets a time slice, which puts a floor of a few milliseconds under the multi-thread columns: the all-threads figure flips between runs from well under 1 ms to about 6 ms at the small sizes, and the 16-thread column (extra, one thread per physical core) is shown for comparison. Taking the fastest of the three C columns in each row, the A100 is 4× to 62× faster.

Exact equality with `zkprobe/cuda/reference.py` was checked in this run for 6 of the 12 rows (those with at most 2^22 entries); the larger rows run the same code and are covered only by tests/test_native.py at small sizes. NumPy reference timed once on this machine for those rows:

| Kernel | Size | NumPy seconds, this machine (one call) | NumPy seconds, GPU pod (from kernels_gpu.json) |
| --- | --- | ---: | ---: |
| matvec_t | (4096, 1024) | 0.075 | 0.124 |
| row_combine | (4096, 1024) | 0.391 | 0.551 |
| sumcheck_round_base_ext | 2^20 entries | 0.142 | 0.193 |
| fold_ext | 2^20 entries | 0.072 | 0.126 |
| sumcheck_round_base_ext | 2^22 entries | 0.530 | 0.754 |
| fold_ext | 2^22 entries | 0.318 | 0.650 |

The larger cases are probably limited by memory bandwidth rather than arithmetic (inferred from the sizes, not measured) (the (16384, 2560) matrix is 336 MB and is read once per call), which is why they scale poorly with threads.

The fair GPU-versus-CPU speed-up for these loops on this hardware is 4× to 62× (median 13×) taking the fastest C column in each row, or 5× to 250× taking the noisy 32-thread column at face value, and 29× to 282× against one thread; it is not the 1181× to 26741× reported against NumPy, which the C code itself beats by 21× to 1973×. The GPU and the CPU are different machines (an A100 in a data centre versus a laptop-class Ryzen 9 8945HX that was busy with other jobs), so these ratios compare two platforms, not two implementations on one host.
