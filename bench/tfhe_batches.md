# Batch timings of the homomorphic sign, demo and 128-bit sets

Measured on 2026-12-15 between 20:54 and 22:01 UTC on the rented pod: one NVIDIA A100-SXM4-80GB,
AMD EPYC 7742 (the container is limited to 13.6 CPU cores), Python 3.12.3, CuPy 14.2.0, NumPy 2.1.2.
**The GPU and the CPU were shared** with the benchmarks of several other jobs the whole time; see
"Shared machine" below for what that does to the numbers.

Command (one process per parameter set, keys generated in that process):

    python bench/bench_sign_params.py sign --preset <demo|sec128|sec128_fast|sec128_lean> \
        --far 1024 --near-sigmas "" --ks-samples 0 --numpy-check 0 \
        --batches 1,4,16,64,256,1024,2048,4096 --reps 3 --mem-gib 11.5 --out <file>.json

Raw output of every pass: `bench/tfhe_batches.json`. Parameter sets: `docs/PARAMETERS.md`, section 5.

## What is timed

One call of `tfhe_gpu.eval_sign_batch_gpu` on B ciphertexts: from B input ciphertexts as numpy arrays
(dimension n = 2560, or 1024 for the demo) to B output ciphertexts as numpy arrays, i.e. scaling, key switch,
modulus switch (steps 1 to 3, on the CPU except the two integer matrix products of the key switch), the n_s
steps of the blind rotation on the GPU, download and sample extraction. Keys are already on the GPU. Each
figure is the mean of 3 runs after one warm-up run at the same batch size, with a stream synchronisation
before each clock read; "steps 1-3 alone" is one separate call of `prepare_small_batch`. All output bits were
decrypted and compared with the sign of the score (scores at least 8 sigma away from the boundaries).

"CuPy pool" is the size of the CuPy memory pool after the runs at that batch size (the pool was emptied
before each size); it includes the keys and whatever blocks the pool kept, so it is an upper bound on what
the batch needs. The pool was capped at 11.5 GiB so that the process stays under 12 GB on the shared GPU; a
batch that does not fit is reported as such.

## Results

### `demo`: N = 1024, n_s = 512, n = 1024, bootstrapping-key gadget 2^8 x 8, key-switch gadget 2^8 x 8

| batch | total (s), mean of 3 | min .. max of the 3 runs (s) | ms per bootstrap | bootstraps per s | steps 1-3 alone (s) | CuPy pool after the run (GiB) | bits right | other passes: mean total (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.701 | 0.699 .. 0.703 | 701.06 | 1.4 | 0.020 | 0.25 | all | 0.711 |
| 4 | 0.702 | 0.701 .. 0.703 | 175.50 | 5.7 | 0.021 | 0.25 | all | 0.704 |
| 16 | 0.711 | 0.709 .. 0.714 | 44.44 | 22.5 | 0.025 | 0.25 | all | 0.716 |
| 64 | 0.729 | 0.727 .. 0.732 | 11.39 | 87.8 | 0.041 | 0.33 | all | 0.741 |
| 256 | 0.964 | 0.962 .. 0.967 | 3.77 | 265.4 | 0.128 | 0.74 | all | 0.967 |
| 1024 | 3.539 | 3.531 .. 3.547 | 3.46 | 289.4 | 0.448 | 2.25 | all | 3.631 |
| 2048 | 7.116 | 7.102 .. 7.128 | 3.47 | 287.8 | 0.916 | 4.31 | all | 8.348 |
| 4096 | 16.091 | 16.020 .. 16.158 | 3.93 | 254.6 | 1.865 | 8.44 | all | 19.818 |

Keys on the GPU: 0.25 GiB (bootstrapping key 134 MB, key-switching key 2 x 34 MB). Load average during the passes: 10.32 to 10.31; 8.81 to 8.78.

### `sec128`: N = 2048, n_s = 1024, n = 2560, bootstrapping-key gadget 2^8 x 8, key-switch gadget 2^4 x 16

| batch | total (s), mean of 3 | min .. max of the 3 runs (s) | ms per bootstrap | bootstraps per s | steps 1-3 alone (s) | CuPy pool after the run (GiB) | bits right | other passes: mean total (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.482 | 1.479 .. 1.488 | 1482.27 | 0.7 | 0.078 | 1.31 | all | 1.491 |
| 4 | 1.482 | 1.481 .. 1.482 | 370.48 | 2.7 | 0.138 | 1.31 | all | 1.492 |
| 16 | 1.497 | 1.481 .. 1.524 | 93.55 | 10.7 | 0.183 | 1.31 | all | 1.504 |
| 64 | 1.571 | 1.561 .. 1.589 | 24.55 | 40.7 | 0.149 | 1.41 | all | 1.586 |
| 256 | 3.558 | 3.557 .. 3.560 | 13.90 | 71.9 | 0.360 | 2.23 | all | 4.024 |
| 1024 | 16.023 | 15.364 .. 16.658 | 15.65 | 63.9 | 1.283 | 5.56 | all | 21.072 |
| 2048 | 37.115 | 33.927 .. 42.315 | 18.12 | 55.2 | 2.826 | 9.25 | all | 38.652 |
| 4096 | does not fit under the 11.5 GiB cap (both passes) | | | | | | | |

Keys on the GPU: 1.31 GiB (bootstrapping key 537 MB, key-switching key 2 x 336 MB). Load average during the passes: 22.71 to 17.25; 14.90 to 9.77.

### `sec128_fast`: N = 2048, n_s = 1024, n = 2560, bootstrapping-key gadget 2^16 x 4, key-switch gadget 2^4 x 16

| batch | total (s), mean of 3 | min .. max of the 3 runs (s) | ms per bootstrap | bootstraps per s | steps 1-3 alone (s) | CuPy pool after the run (GiB) | bits right | other passes: mean total (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.457 | 1.449 .. 1.465 | 1456.53 | 0.7 | 0.078 | 0.88 | all | 1.499 |
| 4 | 1.469 | 1.459 .. 1.488 | 367.30 | 2.7 | 0.101 | 0.88 | all | 1.555 |
| 16 | 1.507 | 1.493 .. 1.514 | 94.17 | 10.6 | 0.092 | 0.91 | all | 1.717 |
| 64 | 1.596 | 1.528 .. 1.728 | 24.93 | 40.1 | 0.143 | 1.02 | all | 1.598 |
| 256 | 2.739 | 2.179 .. 3.316 | 10.70 | 93.5 | 0.367 | 1.46 | all | 3.841 |
| 1024 | 10.396 | 8.836 .. 11.481 | 10.15 | 98.5 | 1.304 | 3.23 | all | 12.621 |
| 2048 | 18.826 | 17.698 .. 20.564 | 9.19 | 108.8 | 2.678 | 5.58 | all | 21.361 |
| 4096 | 36.239 | 34.055 .. 37.743 | 8.85 | 113.0 | 5.347 | 10.28 | all | 42.866 |

Keys on the GPU: 1.13 GiB (bootstrapping key 268 MB, key-switching key 2 x 336 MB). Load average during the passes: 17.25 to 13.49; 9.77 to 10.46.

### `sec128_lean`: N = 1024, n_s = 1024, n = 2560, bootstrapping-key gadget 2^6 x 11, key-switch gadget 2^4 x 16

| batch | total (s), mean of 3 | min .. max of the 3 runs (s) | ms per bootstrap | bootstraps per s | steps 1-3 alone (s) | CuPy pool after the run (GiB) | bits right | other passes: mean total (s) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.406 | 1.405 .. 1.407 | 1406.06 | 0.7 | 0.078 | 1.00 | all | 1.447, 1.441 |
| 4 | 1.429 | 1.419 .. 1.439 | 357.22 | 2.8 | 0.081 | 1.00 | all | 1.463, 1.521 |
| 16 | 1.432 | 1.431 .. 1.434 | 89.51 | 11.2 | 0.107 | 1.02 | all | 1.469, 1.466 |
| 64 | 1.485 | 1.480 .. 1.487 | 23.20 | 43.1 | 0.143 | 1.16 | all | 1.521, 1.604 |
| 256 | 2.514 | 2.510 .. 2.517 | 9.82 | 101.8 | 0.343 | 1.67 | all | 3.004, 3.282 |
| 1024 | 9.423 | 9.410 .. 9.434 | 9.20 | 108.7 | 1.346 | 3.69 | all | 10.821, 9.446 |
| 2048 | 19.112 | 19.074 .. 19.133 | 9.33 | 107.2 | 2.690 | 6.38 | all | 22.818 |
| 4096 | does not fit under the 11.5 GiB cap (both passes) | | | | | | | |

Keys on the GPU: 1.00 GiB (bootstrapping key 369 MB, key-switching key 2 x 336 MB). Load average during the passes: 13.49 to 10.32; 10.46 to 8.81; 17.24 to 20.64.

## Reading

| preset | batch 1 (s) | batch 64: ms each | batch 256: ms each | batch 1024: ms each | best throughput (bootstraps per s, at batch) | largest batch under the 11.5 GiB cap |
|---|---|---|---|---|---|---|
| `demo` | 0.70 | 11.4 | 3.77 | 3.46 | 289 (batch 1024) | 4096 |
| `sec128` | 1.48 | 24.5 | 13.90 | 15.65 | 72 (batch 256) | 2048 |
| `sec128_fast` | 1.46 | 24.9 | 10.70 | 10.15 | 113 (batch 4096) | 4096 |
| `sec128_lean` | 1.41 | 23.2 | 9.82 | 9.20 | 109 (batch 1024) | 2048 |

(Each cell is the faster of the passes; "ms each" is the mean total divided by the batch.)

- **One bootstrap alone is not the unit of cost.** A single bootstrap takes 0.70 s at the demo set and 1.4 to
  1.5 s at the 128-bit sets, whatever N and the gadget: 512 or 1024 sequential steps at about 1.4 ms of launch
  overhead each (roughly 60 small GPU calls per step). The total hardly moves up to 64 ciphertexts
  (1.5 to 1.6 s), so at batch 64 a bootstrap already costs 23 to 25 ms.
- **Saturated GPU.** Between batch 256 and 1024 the arithmetic takes over and the cost per bootstrap
  settles: 3.5 ms for the demo (289 per second), **13.9 to 15.7 ms for `sec128`** (64 to 72 per second),
  **8.9 to 10.7 ms for `sec128_fast`** (94 to 113 per second), **9.2 to 9.8 ms for `sec128_lean`** (102 to 109 per
  second). So 128-bit security costs a factor 4.0 with the demo gadget and 2.6 to 2.7 with the cheaper
  gadgets, per decision bit, on this code. The earlier extrapolation in `docs/PARAMETERS.md` (4.4 times the
  demo, about 15 ms) was close for `sec128`.
- **What the gadget buys.** `sec128_fast` does 8 forward transforms per step instead of 16 and is 1.4 to 1.6
  times faster than `sec128` at saturation, not 2 times: rotation, decomposition, inverse transforms and steps
  1 to 3 do not shrink. `sec128_lean` (N = 1024, 22 transforms per step) and `sec128_fast` (N = 2048, 8
  transforms per step) cost the same within the noise of these measurements.
- **Memory.** Working memory per ciphertext in the batch (pool minus keys, at the largest batch): about 2.0 MB
  (demo), 3.9 MB (`sec128`), 2.2 MB (`sec128_fast`), 2.6 MB (`sec128_lean`). Under the 11.5 GiB cap the largest
  batch is 2048 for `sec128` and `sec128_lean` and 4096 for the other two. Near the cap the pool has to free
  and reallocate blocks and the time per bootstrap gets worse (`sec128`: 18 to 19 ms at batch 2048), so
  batches beyond 1024 bring nothing on one GPU.
- **Steps 1 to 3** (CPU, apart from two matrix products) cost 1.3 ms per ciphertext at the 128-bit sets (0.45 ms
  for the demo): 8 to 9 % of the total for `sec128`, 13 to 15 % for the two faster sets. They are a Python loop for
  the modulus switch and a numpy decomposition; they would be the next thing to move to the GPU.
- **Where the time goes.** Per-phase wall time of one extra run with a synchronisation after each phase (which
  slows the run; totals in the header). At batch 1 it is launch overhead everywhere; at batch 1024 the forward
  transforms, the sum over the rows and the decomposition take about 70 % for `sec128`.

Batch 1:

| phase | `demo` (0.73 s) | `sec128` (1.54 s) | `sec128_fast` (1.51 s) | `sec128_lean` (1.45 s) |
|---|---|---|---|---|
| steps 1 to 3 (CPU) | 0.02 s (3 %) | 0.10 s (6 %) | 0.08 s (5 %) | 0.08 s (5 %) |
| rotation X^a acc - acc | 0.20 s (28 %) | 0.40 s (26 %) | 0.40 s (27 %) | 0.39 s (27 %) |
| signed gadget decomposition | 0.21 s (30 %) | 0.44 s (28 %) | 0.43 s (29 %) | 0.42 s (29 %) |
| forward transforms (B x 2 x levels rows) | 0.08 s (11 %) | 0.16 s (11 %) | 0.16 s (11 %) | 0.15 s (10 %) |
| products with the key rows | 0.04 s (5 %) | 0.07 s (5 %) | 0.07 s (5 %) | 0.07 s (5 %) |
| modular sum over the rows | 0.09 s (12 %) | 0.18 s (11 %) | 0.17 s (12 %) | 0.17 s (12 %) |
| inverse transforms (B x 2 rows) and add | 0.09 s (12 %) | 0.19 s (12 %) | 0.19 s (12 %) | 0.17 s (12 %) |

Batch 1024:

| phase | `demo` (3.72 s) | `sec128` (17.21 s) | `sec128_fast` (9.37 s) | `sec128_lean` (9.93 s) |
|---|---|---|---|---|
| steps 1 to 3 (CPU) | 0.46 s (12 %) | 1.27 s (7 %) | 1.30 s (14 %) | 1.50 s (15 %) |
| rotation X^a acc - acc | 0.22 s (6 %) | 0.80 s (5 %) | 0.73 s (8 %) | 0.43 s (4 %) |
| signed gadget decomposition | 0.66 s (18 %) | 3.24 s (19 %) | 1.55 s (17 %) | 1.72 s (17 %) |
| forward transforms (B x 2 x levels rows) | 1.05 s (28 %) | 5.56 s (32 %) | 2.45 s (26 %) | 2.87 s (29 %) |
| products with the key rows | 0.49 s (13 %) | 2.05 s (12 %) | 1.05 s (11 %) | 1.33 s (13 %) |
| modular sum over the rows | 0.67 s (18 %) | 3.37 s (20 %) | 1.43 s (15 %) | 1.77 s (18 %) |
| inverse transforms (B x 2 rows) and add | 0.13 s (4 %) | 0.87 s (5 %) | 0.79 s (8 %) | 0.27 s (3 %) |

Not measured: several GPUs (the batch is independent per ciphertext; each GPU needs its own copy of the
keys), a fused kernel per step, and a GPU with no other job on it.

## Shared machine

Other jobs ran GPU benchmarks on the same card during these measurements (a blind-rotation proof, a
commitment-scheme benchmark, a proof benchmark of another protocol: between 0.4 and 30 GB of GPU memory in
other processes, GPU utilisation between 0 and 100 % when sampled), and the container's CPU quota of 13.6
cores was at times exhausted, which stalls every process in it. Two things were done about it:

- every parameter set was timed in two independent passes, 20 to 25 minutes apart. The tables show, for each
  batch size, the pass with the lower mean, and the mean of the other pass in the last column. For
  `sec128_lean` the first run of the evening (20:54, same process as its validation, 12 GiB cap) is kept as a
  third pass, without its batch-4096 row (it fitted under 12 GiB with a pool of 11.78 GiB, at 16.3 ms per
  bootstrap, while the CPU quota was saturated);
- from the second pass on, the utilisation and memory of the other GPU processes were sampled before each
  batch size and are stored in the JSON (`gpu_util_percent_before`, `other_processes_mib`).

Size of the effect: the same measurement differed between passes by up to 40 % (`sec128_fast`, batch 256:
2.74 s and 3.84 s; `sec128`, batch 1024: 16.0 s and 21.1 s), and the three runs inside one pass spread by up
to 41 % of their mean. Batch sizes up to 64 agree between passes within 8 % (one case at 14 %): they are bound
by launch overhead on the CPU side rather than by the GPU. The second pass of the demo set happened to run
with no other process on the GPU; it is the cleanest series (3.46, 3.47 and 3.93 ms per bootstrap at batch
1024, 2048 and 4096). Read the saturated figures of the 128-bit sets as "within 15 %", not to the digit.

The estimator scans of this same task (CPU only) were suspended during the timing passes.

## Linear step (the encrypted score and its proof)

`python bench/bench_sign_params.py linear --n 2560,2048,1024 --d 4096 --batches 1,16,64,256 --reps 3`
(and `--n 2560 --d 16384 --batches 1,16,64`). For each activation vector: `gpu.eval_probe_gpu` (the encrypted
score, one `matvec_t` kernel launch), `gpu.prove_probe_gpu` (kernel mode) and the GPU verifier without a
statement context (`gpu._verify_probe_gpu_nocontext`, the benchmark entry point also used by
`bench/bench_prover.py`), with the matrix A, the vector b and the activations already on the GPU, as in
`bench/prover_gpu.md`. Mean of 3 runs after a warm-up.

**The prover has no batched entry point**: `eval_probe_gpu` and `prove_probe_gpu` take one activation vector.
"16 / 64 / 256 vectors" below is a Python loop over that many calls, so the time per vector cannot improve
with the batch, and it does not. A batched evaluation (one matrix product for all vectors) and one sumcheck
over a random combination of the vectors would be the way to amortise; neither exists in the code and
neither was written for this measurement.

**d = 4096 (load average ['8.78', '9.07', '11.28'])**

| n | vectors | evaluation: total (s) / per vector (ms) | proof: total (s) / per vector (ms) | verification on the GPU: total (s) / per vector (ms) | proof bytes per vector | matrix A |
|---|---|---|---|---|---|---|
| 2560 | 1 | 0.0016 / 1.64 | 0.0097 / 9.66 | 0.0153 / 15.31 | 592 | 84 MB |
| 2560 | 16 | 0.0257 / 1.61 | 0.1570 / 9.82 | 0.2455 / 15.34 | 592 | 84 MB |
| 2560 | 64 | 0.1029 / 1.61 | 0.6206 / 9.70 | 0.9820 / 15.34 | 592 | 84 MB |
| 2560 | 256 | 0.4192 / 1.64 | 2.5725 / 10.05 | 3.9766 / 15.53 | 592 | 84 MB |
| 2048 | 1 | 0.0017 / 1.66 | 0.0098 / 9.76 | 0.0155 / 15.51 | 592 | 67 MB |
| 2048 | 16 | 0.0278 / 1.74 | 0.1705 / 10.66 | 0.2500 / 15.63 | 592 | 67 MB |
| 2048 | 64 | 0.1045 / 1.63 | 0.6278 / 9.81 | 0.9879 / 15.44 | 592 | 67 MB |
| 2048 | 256 | 0.4117 / 1.61 | 2.4831 / 9.70 | 3.9362 / 15.38 | 592 | 67 MB |
| 1024 | 1 | 0.0016 / 1.64 | 0.0092 / 9.16 | 0.0148 / 14.84 | 592 | 34 MB |
| 1024 | 16 | 0.0255 / 1.60 | 0.1464 / 9.15 | 0.2370 / 14.81 | 592 | 34 MB |
| 1024 | 64 | 0.1032 / 1.61 | 0.5880 / 9.19 | 0.9509 / 14.86 | 592 | 34 MB |
| 1024 | 256 | 0.4179 / 1.63 | 2.4255 / 9.47 | 3.8104 / 14.88 | 592 | 34 MB |

**d = 16384 (load average ['8.64', '8.95', '10.99'])**

| n | vectors | evaluation: total (s) / per vector (ms) | proof: total (s) / per vector (ms) | verification on the GPU: total (s) / per vector (ms) | proof bytes per vector | matrix A |
|---|---|---|---|---|---|---|
| 2560 | 1 | 0.0016 / 1.64 | 0.0123 / 12.29 | 0.0169 / 16.89 | 688 | 336 MB |
| 2560 | 16 | 0.0259 / 1.62 | 0.1625 / 10.16 | 0.2723 / 17.02 | 688 | 336 MB |
| 2560 | 64 | 0.1039 / 1.62 | 0.6532 / 10.21 | 1.0840 / 16.94 | 688 | 336 MB |

Per vector, whatever the number of vectors: evaluation 1.6 to 1.7 ms, proof 9.2 to 10.7 ms at d = 4096 (10.2 to
12.3 ms at d = 16384), verification on the GPU 14.8 to 15.6 ms (17 ms at d = 16384), proof 592 bytes (688). The
dimension n of the ciphertext changes the proof time by less than 10 % between 1024 and 2560; these figures
reproduce `bench/prover_gpu.md` (1.7, 10.3 and 17.9 ms at d = 4096, n = 2560). The GPU evaluation of vector 0
was compared with the numpy evaluator in every row (equal); every proof was verified.
