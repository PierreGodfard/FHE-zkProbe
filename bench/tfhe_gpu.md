# Sign bootstrap on the GPU (zkprobe/threshold/tfhe_gpu.py)

Measured on 2026-12-15 on a rented machine: one NVIDIA A100-SXM4-80GB, AMD EPYC 7742
(128 threads, shared with other jobs, load average about 17 during the runs),
Python 3.12.3, CuPy 14.2.0, NumPy 2.1.2. Default `SignParams()`: N = 1024, n_s = 512,
n = 1024, 8 levels of base 2^8 for both gadgets. `score_max = 2^20`.

Commands (from the repository root, PYTHONPATH set to it):

    python tests/test_tfhe_gpu.py            # bit-identity and decrypted bits
    python -m zkprobe.threshold.tfhe_gpu     # the tables below

## Correctness

`tests/test_tfhe_gpu.py` (run as a script; pytest is not installed on either machine,
so the pytest path, including its module-level skip, was NOT run): 8 ciphertexts
(scores +-300000, +-70000, 0, -1, 511111, -498765), batch of 8 and three single calls.
All outputs are bit-identical (`a` and `b`) to `tfhe.eval_sign`, and Alice decrypts the
right bit for the 6 scores outside the fuzz band. On the local machine (no GPU) the
script prints `SKIP` and exits 0. In the benchmark, the first 3 outputs of every batch
were compared with numpy (identical) and all decrypted bits were right, up to batch 1024.

NTT convention: same root psi = 7^((p-1)/(2N)) on both sides; numpy returns the values
in bit-reversed order, the CUDA kernel in natural order. The key is re-indexed once on
upload; the permutation is checked on one key row against "numpy inverse, then GPU
forward" (the check passed: "BSK ordering: bit-reversal permutation").

## Time per bootstrap

numpy `tfhe.eval_sign` on that machine: 3.25 s per bootstrap (one core, mean of 3;
3.24 s in a second run; the machine was loaded, and the task description quotes
about 1.6 s on an idle core, which was not re-measured).

GPU: wall time of `eval_sign_batch_gpu` from numpy ciphertexts in to numpy ciphertexts
out (ends with a download, then an explicit stream synchronisation), best of 2 warm
runs, keys already on the GPU (upload: 0.5 s once; 4.6 s the first time including
kernel compilation).

| batch | GPU total (s) | GPU per bootstrap (ms) | versus numpy (3.25 s) | second run: total (s), per bootstrap (ms) |
|---|---|---|---|---|
| 1 | 0.683 | 683 | 4.8x | 0.707, 707 |
| 16 | 0.704 | 44.0 | 74x | 0.721, 45.1 |
| 64 | 0.754 | 11.8 | 276x | 0.742, 11.6 |
| 256 | 0.972 | 3.80 | 856x | 1.295, 5.06 |
| 1024 (extra) | 3.585 | 3.50 | 928x | 3.787, 3.70 |

The two runs are separate processes a few minutes apart; the GPU and CPU are shared
with other jobs, which probably explains the batch-256 difference (0.97 s versus 1.30 s;
load average rose from 17 to 46 during the second run). No idle-machine measurement.

The total is nearly flat up to batch 256 (the 512 sequential steps cost about 1.3 to 2.5 ms
each whatever the batch) and proportional to the batch beyond: the GPU saturates at
about 3.5 ms per bootstrap, i.e. about 285 bootstraps per second on one A100.
CuPy memory pool after the batch-1024 run: 2.55 GiB.

## Where the time goes

Per-phase wall time with a stream synchronisation after each phase (this slows the
run: totals are higher than above).

| phase | batch 1 (0.732 s) | batch 256 (1.266 s) |
|---|---|---|
| steps 1-3: scale, key switch, modulus switch (CPU, int64 matmul on GPU) | 0.016 s (2%) | 0.128 s (10%) |
| rotation X^a * acc - acc (gather, sign fix-up, sub) | 0.203 s (28%) | 0.201 s (16%) |
| signed gadget decomposition | 0.221 s (30%) | 0.217 s (17%) |
| forward NTT (B x 16 rows) | 0.077 s (10%) | 0.288 s (23%) |
| products with the key rows | 0.036 s (5%) | 0.146 s (12%) |
| modular sum over the 16 rows | 0.089 s (12%) | 0.184 s (15%) |
| inverse NTT (B x 2 rows) + add | 0.090 s (12%) | 0.091 s (7%) |
| download, sample extract | 0.000 s | 0.009 s (1%) |

The table is from the first run (second run, batch 256: 1.944 s in total, same ranking,
forward NTT 22%, decomposition 16%, row sum 16%, products 15%, rotation 12%).
At batch 1 the time is Python / CuPy call and kernel-launch overhead (roughly 60 small
GPU calls per step, 512 steps), not arithmetic. At batch 256 real work appears (forward
NTT, products, row sum) but overhead is still a large part, and steps 1-3 cost 0.5 ms
per ciphertext on the CPU (probably the Python loop of the modulus switch; not profiled
further).

## What would be needed to go faster

Not done, not measured; estimates are reasoning only.

1. One fused CUDA kernel per CMux step (rotate, subtract, decompose, and the first NTT
   stages reading the digits directly), and one for "multiply by the key rows and
   accumulate the 16 rows" instead of materialising the broadcast (B, 16, 2, N) product
   and two limb arrays. This removes most launches and most memory traffic.
2. NTT with several butterfly stages per launch (the current kernels use one launch per
   stage: 11 launches forward, 12 inverse), or a radix-4/8 shared-memory NTT.
3. Fewer transforms: an approximate gadget decomposition (for example 3 or 4 levels of
   a larger base instead of 8 exact levels) halves the forward NTT work and the key
   size, but the output is then no longer bit-identical to the current numpy code and
   the noise analysis and the proof trace change.
4. Steps 1-3 fully on the GPU (exact 128-bit rounding for the modulus switch).
5. Several GPUs: the batch is embarrassingly parallel over ciphertexts; each GPU needs
   its own copy of the key (134 MB for the bootstrapping key). Not tested here (one GPU).
6. Larger batches per GPU only help up to saturation, which is reached at about 256.
