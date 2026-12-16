# Batched blind-rotation proof (pbsproof_c): measurements

Measured on 2026-12-15, 21:32 to 21:55 UTC (the numpy reference run and two of the four version 1 runs at 21:18 to 21:25). Code: `zkprobe/pbsproof_c/` (protocol in the package docstring), tests `tests/test_pbsproof_c.py`, driver `python3 -m zkprobe.pbsproof_c.bench`. Raw rows: `bench/version 1atched.json` (every run, including failed ones and the ones not shown here).

In one line: at the demo size one bootstrap is proven in 0.54 s (best of 6 on a shared GPU, median 2.9 s) with a 297 kB proof verified in 1.8 s; version 1 needs 24 s and 46.3 MB. A batch of 16 is proven in 1.8 s (best; median 4.6 s) with ONE 427 kB proof, i.e. 0.11 s and 26.7 kB per bootstrap, verified in 1.85 s.

**Changes after an external review (16 December), figures to re-measure.** The standalone API
now binds a run context (>= 16 bytes, absorbed after the statement) and requires the verifier's
batch size; a LogUp challenge equal to a public table value is refused by both sides. Proof
bytes and hashes of the rows below change (one more transcript absorption); sizes and timings
should not change measurably but have not been re-run. The PCS stand-in is no longer an import
fallback.

One proof covers B sign bootstraps (blind rotation + sample extraction) under the same bootstrapping key. All witness tables of the batch sit in ONE committed table T1 of 2^k entries (BaseFold over Goldilocks, rate 1/8, 121 queries) that is opened ONCE. The range check of the digits is argued in one of two ways: mode `gkr` (default: a GKR fraction sum, no second commitment) or mode `commit` (a committed helper table TH and a second opening, as in version 1).

## Setup, and how to read the numbers

- Machine: the project pod, one NVIDIA A100-SXM4-80GB, 128 CPU threads, Python 3.12, CuPy 14.2. **The GPU was shared with other jobs**: at the 13 checkpoints between our runs other processes held 0.4 to 11 GB of GPU memory and `nvidia-smi` showed 100 % utilisation at 9 of them (the `progress` lines are copied into the JSON). Launch-bound phases (many small kernel launches, one host round trip per sumcheck round) slow down by a factor 3 to 8 when another job is active, so every timing is given as minimum / median / maximum over the repetitions: the minimum is what the code does on a quiet GPU, the median is what we actually got on the shared pod that evening. Nothing was measured on a dedicated GPU.
- Demo size: N = 1024, n = 512 steps, 8 levels of base 2^8 (the parameters of the version-1 measurement file (since removed)). The inputs are random modulus-switched ciphertexts (a~, b~), one per bootstrap, as in the version 1 benchmark.
- "Prover" = everything Bob does after the modulus switch: the blind rotations themselves with capture of the digits and accumulators (`witness tables`), then the proof. Not included: key generation, and the SHA-256 of the 134 MB key (computed once, passed as `bsk_hash`). The version 1 figures below do NOT include the blind rotation (its benchmark receives the trace).
- GPU prover = `gpu.install_fused()`: the fused CUDA kernels of `zkprobe/cuda/sc_kernels.py` (sumcheck rounds, folds, witness) and `zkprobe/cuda/fri_kernels.py` (BaseFold), written for the hooks of this package by the kernel agent. Comparison rows with the older kernels and with generic CuPy are in section 6.
- Verifier: numpy on the pod, one thread (numpy elementwise code and hashlib; no BLAS call).
- Every row: the verifier accepted, and the same proof was rejected when the body of the last output ciphertext was changed by 1. For each batch size of the demo table one extra run (file `tfhe.json`) recomputed bootstrap 0 with `tfhe.blind_rotate` + `sample_extract` in numpy and found the same ciphertext as the proven public output.
- PCS soundness column: `basefold.soundness_bits(k, params)["total"]`, the proven interactive figure in the unique-decoding regime. The query term is 100.4 bits; the total is BELOW 100 for every row because of the commit-phase term 2^(k+3)/|E| with a 128-bit field (see section 8).

Commands (from the repository copy on the pod):

```
python3 -m zkprobe.pbsproof_c.bench --cache cache --warmup --no-verify-tfhe --mode gpu-fused --logup gkr    --batches 1,2,4,8,1,2,4,8 --mem-gb 45
python3 -m zkprobe.pbsproof_c.bench --cache cache --warmup --no-verify-tfhe --mode gpu-fused --logup gkr    --batches 16,16 --mem-gb 60
python3 -m zkprobe.pbsproof_c.bench --cache cache --warmup --no-verify-tfhe --mode gpu-fused --logup commit --batches 1,2,4,1,2,4 --mem-gb 45     (8,8 with --mem-gb 60)
python3 -m zkprobe.pbsproof_c.bench ... --peak        # separate pass: peak of live GPU memory (allocation hook; its timings are not used)
python3 -m zkprobe.pbsproof_c.bench ... --preset sec128_fast | sec128 | sec128_lean
python3 -m zkprobe.pbsproof_c.bench ... --log-blowup 1 --batches 16,32,64 --mem-gb 60      # rate 1/2, section 5
python3 -m zkprobe.pbsproof_c.bench ... --mode gpu | gpu-generic | cpu                     # section 6
# the same-day baseline of version 1 used its own driver, removed with it
```

## 1. Headline: demo size, batches (GPU, fused kernels)

Same-day baseline, version 1 (one bootstrap, its best GPU mode `gpu3`, blind rotation not included): 4 runs, total 23.6, 24.2, 24.5, 24.9 s (median phases: commitments 3.0 s, main sumcheck 11.4 s, openings 1.4 s, monomial argument 1.5 s, LogUp 7.0 s), proof 46,256,624 bytes, verifier 3.3 to 4.1 s, proof sha256 145a1d6d (the digest recorded in the version-1 measurement file, since removed).

### Mode `gkr` (default)

| B | table (2^k) | reps | prover s: min | median | max | per bootstrap s (min) | proof kB | per bootstrap kB | verifier s (median) | verifier per bootstrap s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 6 | 0.54 | 2.89 | 3.76 | 0.542 | 296.7 | 296.7 | 1.79 | 1.787 | 99.7 | 4.7 |
| 2 | 25 | 6 | 0.87 | 3.27 | 3.37 | 0.437 | 325.5 | 162.8 | 1.81 | 0.907 | 99.2 | 6.9 |
| 4 | 26 | 6 | 0.76 | 3.78 | 4.21 | 0.191 | 363.7 | 90.9 | 1.80 | 0.450 | 98.5 | 12.2 |
| 8 | 27 | 6 | 1.09 | 4.65 | 4.96 | 0.137 | 395.0 | 49.4 | 1.82 | 0.227 | 97.8 | 24.5 |
| 16 | 28 | 6 | 1.78 | 4.65 | 6.80 | 0.111 | 427.2 | 26.7 | 1.85 | 0.115 | 96.9 | 49.0 |

### Mode `commit`

| B | table (2^k) | reps | prover s: min | median | max | per bootstrap s (min) | proof kB | per bootstrap kB | verifier s (median) | verifier per bootstrap s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 6 | 0.52 | 0.72 | 1.79 | 0.522 | 557.0 | 557.0 | 1.76 | 1.759 | 99.7 | 6.9 |
| 2 | 25 | 6 | 0.77 | 2.03 | 2.16 | 0.383 | 613.5 | 306.7 | 1.77 | 0.886 | 99.2 | 11.4 |
| 4 | 26 | 6 | 1.13 | 2.93 | 3.10 | 0.282 | 683.7 | 170.9 | 1.79 | 0.447 | 98.5 | 20.8 |
| 8 | 27 | 6 | 1.70 | 3.21 | 4.63 | 0.213 | 735.1 | 91.9 | 1.78 | 0.223 | 97.8 | 41.5 |

Reading. One bootstrap: the proof goes from 46.26 MB to 0.30 MB (gkr) or 0.56 MB (commit); the prover from 24 s (blind rotation excluded) to about half a second on a quiet GPU (blind rotation included); the verifier from 3.3 to 4.1 s to 1.8 s. Batching: the proof grows by 29 to 38 kB per doubling of the batch, so 16 bootstraps cost 427 kB = 26.7 kB each; the verifier time is independent of the batch size (1.8 s, i.e. 0.115 s per bootstrap at B = 16); the prover is near 0.11 s per bootstrap at B = 16 on a quiet GPU (4.6 s median for the whole batch on the shared pod).

Batches above 16 (gkr) or 8 (commit) do not fit: see section 5.

## 2. Where the prover time goes

Phases of the FASTEST run of each batch size (seconds). The (t, i) rounds of the main sumcheck are batch-independent by construction (see "Prover organisation" in the package docstring).

### Mode `gkr`

| B | witness tables | T1 assembly + MULT | commit T1 | main: collapsed tables | main: (t,i) rounds | main: (k,b) tail | (M) | GKR: tree | GKR: sumchecks | weights W | open T1 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.095 | 0.032 | 0.035 | 0.111 | 0.012 | 0.043 | 0.018 | 0.011 | 0.085 | 0.041 | 0.046 | 0.542 |
| 2 | 0.065 | 0.034 | 0.067 | 0.094 | 0.013 | 0.071 | 0.020 | 0.013 | 0.191 | 0.068 | 0.222 | 0.874 |
| 4 | 0.046 | 0.038 | 0.129 | 0.092 | 0.013 | 0.098 | 0.044 | 0.016 | 0.116 | 0.074 | 0.082 | 0.762 |
| 8 | 0.053 | 0.050 | 0.263 | 0.044 | 0.014 | 0.135 | 0.026 | 0.026 | 0.150 | 0.109 | 0.170 | 1.093 |
| 16 | 0.089 | 0.061 | 0.552 | 0.104 | 0.016 | 0.176 | 0.061 | 0.046 | 0.210 | 0.173 | 0.274 | 1.783 |

### Mode `commit`

| B | witness tables | T1 assembly + MULT | commit T1 | H = 1/(alpha-D) | commit TH | main: collapsed tables | main: (t,i) rounds | main: (k,b) tail | (M) | LogUp sumcheck | weights W + WH | open T1 | open TH | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.051 | 0.032 | 0.032 | 0.001 | 0.032 | 0.048 | 0.012 | 0.043 | 0.039 | 0.070 | 0.045 | 0.028 | 0.025 | 0.522 |
| 2 | 0.075 | 0.040 | 0.093 | 0.009 | 0.090 | 0.042 | 0.012 | 0.070 | 0.020 | 0.102 | 0.086 | 0.048 | 0.036 | 0.767 |
| 4 | 0.072 | 0.040 | 0.193 | 0.006 | 0.133 | 0.041 | 0.013 | 0.099 | 0.044 | 0.201 | 0.081 | 0.068 | 0.069 | 1.128 |
| 8 | 0.103 | 0.048 | 0.260 | 0.006 | 0.260 | 0.050 | 0.017 | 0.139 | 0.029 | 0.372 | 0.150 | 0.127 | 0.116 | 1.702 |

Time inside each hook for the same runs (the hooks are synchronised before and after each call; "sum of hooks" < "prover total" because the commitment, the opening, numpy code on the host and generic CuPy glue are not hooks):

| B | witness_tables | digit_counts | col_combine | ntt_fwd | eq_table | tensor_ext | round_groups | round_eq_terms | fold_tables | gkr_layer | row_combine | sum of hooks | prover total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.095 | 0.002 | 0.017 | 0.002 | 0.008 | 0.002 | 0.006 | 0.057 | 0.042 | 0.005 | 0.001 | 0.235 | 0.542 |
| 2 | 0.065 | 0.004 | 0.007 | 0.002 | 0.010 | 0.005 | 0.006 | 0.131 | 0.096 | 0.006 | 0.001 | 0.333 | 0.874 |
| 4 | 0.045 | 0.007 | 0.019 | 0.004 | 0.010 | 0.006 | 0.006 | 0.131 | 0.070 | 0.009 | 0.001 | 0.308 | 0.762 |
| 8 | 0.053 | 0.014 | 0.003 | 0.001 | 0.011 | 0.008 | 0.007 | 0.162 | 0.085 | 0.015 | 0.001 | 0.359 | 1.093 |
| 16 | 0.089 | 0.028 | 0.016 | 0.002 | 0.013 | 0.013 | 0.008 | 0.230 | 0.133 | 0.026 | 0.002 | 0.560 | 1.783 |

| B | witness_tables | digit_counts | inv_h | col_combine | ntt_fwd | eq_table | tensor_ext | round_groups | round_eq_terms | fold_tables | logup_round | row_combine | sum of hooks | prover total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.051 | 0.002 | 0.001 | 0.003 | 0.001 | 0.004 | 0.002 | 0.006 | 0.024 | 0.033 | 0.004 | 0.001 | 0.131 | 0.522 |
| 2 | 0.075 | 0.004 | 0.009 | 0.002 | 0.003 | 0.006 | 0.013 | 0.006 | 0.043 | 0.044 | 0.005 | 0.001 | 0.211 | 0.767 |
| 4 | 0.072 | 0.007 | 0.006 | 0.002 | 0.001 | 0.008 | 0.009 | 0.006 | 0.062 | 0.061 | 0.008 | 0.001 | 0.243 | 1.128 |
| 8 | 0.103 | 0.017 | 0.006 | 0.002 | 0.001 | 0.011 | 0.016 | 0.008 | 0.086 | 0.104 | 0.015 | 0.001 | 0.371 | 1.702 |

What dominates now, mode `gkr`:
- B = 1 (about 0.5 s): no single item. The batch-/component-collapsed tables of the main sumcheck (0.1 s: generic CuPy field arithmetic on 2 x 16 tables of 2^19 extension elements; only `col_combine` and `ntt_fwd` are kernels), the blind rotations (0.05 to 0.1 s), the GKR sumchecks (0.09 s for 253 rounds, i.e. launch and host-round-trip bound), then the (k, b) tail, the weight table and the opening at about 0.04 s each. The commitment is 0.035 s.
- B = 16 (about 1.8 s): the commitment of the 2^28 table is one third (0.55 s: one NTT of 2^31 values, SHA-256 of 2^28 leaves, the tree); then the opening (0.27 s), the GKR sumchecks (0.21 s, 351 rounds), the (k, b) tail of the main sumcheck (0.18 s: 5 rounds on 37 tables of 32 entries in numpy on the host, pure call overhead), the weight table W (0.17 s: a 4 GB table built with generic CuPy additions), the collapsed tables (0.10 s) and the blind rotations (0.09 s).
- Host transfers: the key is uploaded once per proof (134 MB, inside "T1 assembly + MULT", about 0.03 s); everything else that crosses the bus is round messages, evaluation vectors of at most a few MB, and the queried leaves.
- On the shared GPU the median run is 2.6 to 5.3 times slower than the minimum in mode `gkr` (1.4 to 2.6 times in mode `commit`), and almost all of the difference is in the launch-bound phases (GKR sumchecks, (M), the (t, i) rounds): each sumcheck round waits for a result on the host, and mode `gkr` has about ten times more rounds. The speed comparison of the two modes is therefore not settled by these runs: in the best runs they are equal at B = 1 and `gkr` is faster at B = 4 and 8, in the median `commit` is faster at every batch size.

Next optimisations, in the order of what they would buy at B = 16: (1) the (k, b) tail on the host in Python integers or on the GPU (0.18 s of call overhead for a few thousand field operations); (2) build W with one fused "accumulate tensor product" kernel, or let the PCS take W as a sum of tensor terms instead of a materialised table (0.17 s and 4 GB); (3) a fused kernel for the collapsed tables of the main sumcheck (0.1 s at every batch size); (4) GKR: finish the small layers in one launch each (or on the host), which removes most of the 350 host round trips and most of the sensitivity to GPU sharing; (5) the commitment itself is already one fused NTT + hash pipeline, the remaining lever is the table size (T1 is 31 % padding at the demo size).

## 3. Proof size

| LogUp mode | B | sumcheck messages | values | roots | opening of T1 | opening of TH | total bytes | per bootstrap |
|---|---|---|---|---|---|---|---|---|
| gkr | 1 | 19072 | 1824 | 32 | 275816 | - | 296744 | 296744 |
| gkr | 2 | 20688 | 1888 | 32 | 302904 | - | 325512 | 162756 |
| gkr | 4 | 22368 | 1952 | 32 | 339312 | - | 363664 | 90916 |
| gkr | 8 | 24112 | 2016 | 32 | 368800 | - | 394960 | 49370 |
| gkr | 16 | 25920 | 2080 | 32 | 399184 | - | 427216 | 26701 |
| commit | 1 | 4352 | 368 | 64 | 275432 | 276808 | 557024 | 557024 |
| commit | 2 | 4560 | 368 | 64 | 304760 | 303736 | 613488 | 306744 |
| commit | 4 | 4768 | 368 | 64 | 339472 | 339024 | 683696 | 170924 |
| commit | 8 | 4976 | 368 | 64 | 364640 | 365056 | 735104 | 91888 |

In mode `gkr` 93 % of the proof is the single BaseFold opening (121 queries; it grows by one fold level, about 30 kB, per doubling of the table); the three sumchecks, the 23 to 27 GKR layers and all values together are 21 to 28 kB. In mode `commit` there are two openings of the same size. For comparison version 1: 46,256,624 bytes, of which sumcheck messages are a few kB.

## 4. Verifier

Median over the repetitions, seconds, numpy, one thread.

| LogUp mode | B | statement (incl. SHA-256 of the key) | key evaluation BSK~ | sumchecks + claims | opening T1 | opening TH | total s | per bootstrap s |
|---|---|---|---|---|---|---|---|---|
| gkr | 1 | 0.161 | 1.410 | 0.120 | 0.086 | - | 1.770 | 1.770 |
| gkr | 2 | 0.162 | 1.393 | 0.127 | 0.092 | - | 1.798 | 0.899 |
| gkr | 4 | 0.158 | 1.403 | 0.133 | 0.095 | - | 1.783 | 0.446 |
| gkr | 8 | 0.159 | 1.402 | 0.141 | 0.100 | - | 1.799 | 0.225 |
| gkr | 16 | 0.162 | 1.422 | 0.148 | 0.104 | - | 1.831 | 0.114 |
| commit | 1 | 0.155 | 1.403 | 0.048 | 0.086 | 0.050 | 1.743 | 1.743 |
| commit | 2 | 0.157 | 1.404 | 0.051 | 0.092 | 0.054 | 1.757 | 0.878 |
| commit | 4 | 0.158 | 1.417 | 0.051 | 0.094 | 0.055 | 1.771 | 0.443 |
| commit | 8 | 0.159 | 1.390 | 0.053 | 0.100 | 0.060 | 1.765 | 0.221 |

What dominates: the evaluation of the bootstrapping key at the sumcheck point, BSK~(t*, i*, k*) for the 2L = 16 key rows (2^24 base-field entries times extension weights), 1.4 s of 1.8 s, and the SHA-256 of the key that binds it to the transcript (0.16 s). Both are independent of the batch size and of the proof; the hash can be computed once per key (`bsk_hash=`). Everything that depends on the proof (three sumchecks, the GKR layers, the claim weights, the opening(s) with 121 queries) is 0.18 to 0.25 s. The key evaluation is the next thing to remove: Alice generates the key, so she can commit to it once and let Bob open it at the point (not implemented), or evaluate it with a faster kernel than generic numpy.

## 5. Memory, and larger batches

Peak of LIVE GPU memory (CuPy pool `used_bytes`, sampled at every allocation in a separate pass) is the last column of the tables of section 1: about 3.1 GiB per demo bootstrap in mode `gkr` (4.7 GiB at B = 1, 49.0 GiB at B = 16) and 5.2 GiB per bootstrap in mode `commit` (41.5 GiB at B = 8). What has to stay on the device from the commitment to the opening is the table, its rate-1/8 codeword and the SHA-256 tree: 17 times the table bytes, 2.13 GiB per demo bootstrap and per commitment. The rest is the witness, the fraction tree (mode `gkr`) or the helper H (mode `commit`), and the tables of the opening. The prover returns the pool's cached blocks to the device between phases (`blindrot.TRIM_POOL`), so the footprint stays close to the live figure.

- Memory caps set in the runs (CuPy pool limit): 45 GB for B <= 8 (gkr) and B <= 4 (commit); 60 GB for gkr B = 16 and commit B = 8.
- B = 32 at rate 1/8 does not fit: out of memory at the 60 GB cap when allocating the 2^32-entry codeword (32 GiB); the failed run is in the JSON. It is also the last size the field allows at this rate: 2^(k+3) = 2^32 is the whole 2-adic subgroup of the Goldilocks field, so B = 64 (k = 30) is impossible at rate 1/8 whatever the memory.
- A higher rate (smaller blow-up: 2 instead of 8) buys larger batches at the price of a larger opening: rate 1/2 (`--log-blowup 1`, 241 queries for a 100.0-bit query term), mode `gkr`, fused kernels, shared GPU:

| B | table (2^k) | runs | prover s: min / max | per bootstrap s (min) | proof bytes | per bootstrap kB | verifier s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 28 | 2 | 2.35 / 2.69 | 0.147 | 665072 | 41.6 | 1.83 | 98.4 | 22.0 |
| 32 | 29 | 2 | 2.75 / 7.60 | 0.086 | 730904 | 22.8 | 1.84 | 97.7 | 44.0 |

- B = 64 at rate 1/2 was attempted and failed with the 60 GB cap: `OutOfMemoryError('Out of memory allocating 8,589,934,592 bytes (allocated so far: 55,834,599,424 bytes, limit set to: 64,424,509,440 bytes).')`.

## 6. Implementations compared (demo size)

All rows produce the SAME proof bytes for the same mode and batch (compare the digests).

| prover | LogUp | B | reps | prover total s: min / median | of which witness tables (fastest run) | proof bytes | proof sha256 (first 12 hex) |
|---|---|---|---|---|---|---|---|
| version 1, GPU mode gpu3, 4 run(s) | (committed H) | 1 | 4 | 23.6 / 24.3 | not included (trace given) | 46256624 | 145a1d6d897a |
| v2, numpy reference, one CPU core of the pod | gkr | 1 | 1 | 266 | 5.2 (numpy tfhe) | 296744 | c7fb5045451c |
| v2, generic CuPy | gkr | 1 | 2 | 16.50 / 17.98 | 4.50 | 296744 | c7fb5045451c |
| v2, pre-existing kernels (`gpu.install`) | gkr | 1 | 2 | 4.87 / 5.60 | 0.81 | 296744 | c7fb5045451c |
| v2, pre-existing kernels (`gpu.install`) | gkr | 4 | 2 | 7.31 / 9.04 | 0.82 | 363664 | d4f138b6f08c |
| v2, pre-existing kernels (`gpu.install`) | commit | 1 | 1 | 3.72 / 3.72 | 0.84 | 557024 | 129271efe94a |
| v2, pre-existing kernels (`gpu.install`) | commit | 4 | 1 | 8.26 / 8.26 | 0.81 | 683696 | 9d867795dfab |
| v2, fused kernels (`gpu.install_fused`) | gkr | 1 | 6 | 0.54 / 2.89 | 0.10 | 296744 | c7fb5045451c |
| v2, fused kernels (`gpu.install_fused`) | gkr | 4 | 6 | 0.76 / 3.78 | 0.05 | 363664 | d4f138b6f08c |
| v2, fused kernels (`gpu.install_fused`) | commit | 1 | 6 | 0.52 / 0.72 | 0.05 | 557024 | 129271efe94a |
| v2, fused kernels (`gpu.install_fused`) | commit | 4 | 6 | 1.13 / 2.93 | 0.07 | 683696 | 9d867795dfab |

- version 1 row: `timings_s` of its own benchmark (trace given), phases (median of 4 runs) commit 3.03 s, main sumcheck 11.38 s, openings 1.36 s, mono 1.48 s, LogUp 7.02 s.
- "generic CuPy" is the reference hook code of `hooks.py` run on CuPy arrays (many elementwise launches per field multiplication) with the default CuPy path of basefold.
- "pre-existing kernels" is `gpu.install()`: one launch per field operation on whole tables, kernels that existed in `zkprobe/cuda` before this work.
- The numpy reference prover on one core of the pod takes 266 s for one bootstrap (commitment 122 s, opening 55 s, GKR 46 s, main sumcheck 27 s) and its proof digest is identical to the GPU provers' at the full demo size.
- Byte-identity at small sizes, both modes, four implementations (numpy, generic CuPy, pre-existing kernels, fused): `python3 tests/test_pbsproof_c.py --gpu TestGpu` on the pod, 7 parameter shapes (N = 64, 1024, 2048; bases 2^6, 2^8, 2^16; batches 1 to 4), all digests equal.

## 7. 128-bit parameter sets

Presets of `zkprobe/threshold/params.py` as selected in `bench/params_128.md`. They were marked provisional there when these runs were made; the final table of that file (section 3) has the same ring degree, number of steps and bootstrapping-key gadget for each of the three sets as the headings below, so these rows are for the final sets. Only the blind rotation is concerned: ring N, steps n_s, gadget and key noise are the preset's, the input dimension is irrelevant here (set to 8 in the bench to keep key generation short). GPU, fused kernels, mode `gkr`.

**sec128_fast**: N = 2048, n = 1024, 4 levels of base 2^16 (T1 = 2^25 per bootstrap)

| B | table (2^k) | reps | prover s: min | median | max | per bootstrap s (min) | proof kB | per bootstrap kB | verifier s (median) | verifier per bootstrap s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 25 | 5 | 2.98 | 3.94 | 4.13 | 2.981 | 328.2 | 328.2 | 3.76 | 3.755 | 99.2 | 9.4 |
| 2 | 26 | 5 | 3.41 | 4.40 | 4.46 | 1.706 | 360.9 | 180.5 | 3.77 | 1.883 | 98.5 | 13.9 |
| 4 | 27 | 5 | 1.73 | 5.31 | 5.65 | 0.432 | 391.7 | 97.9 | 3.77 | 0.941 | 97.8 | 24.5 |
| 8 | 28 | 4 | 6.34 | 7.31 | 7.65 | 0.793 | 425.7 | 53.2 | 3.74 | 0.467 | 96.9 | 49.0 |

| B | witness tables | T1 assembly + MULT | commit T1 | main: collapsed tables | main: (t,i) rounds | main: (k,b) tail | (M) | GKR: tree | GKR: sumchecks | weights W | open T1 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.276 | 0.064 | 0.157 | 0.224 | 0.091 | 0.037 | 0.156 | 0.064 | 1.207 | 0.512 | 0.163 | 2.981 |
| 2 | 0.214 | 0.067 | 0.314 | 0.297 | 0.090 | 0.052 | 0.168 | 0.074 | 1.325 | 0.510 | 0.240 | 3.412 |
| 4 | 0.143 | 0.062 | 0.261 | 0.115 | 0.015 | 0.070 | 0.057 | 0.026 | 0.327 | 0.500 | 0.122 | 1.729 |
| 8 | 0.348 | 0.091 | 0.590 | 0.360 | 0.026 | 0.108 | 0.329 | 0.213 | 2.550 | 0.764 | 0.870 | 6.344 |

| LogUp mode | B | statement (incl. SHA-256 of the key) | key evaluation BSK~ | sumchecks + claims | opening T1 | opening TH | total s | per bootstrap s |
|---|---|---|---|---|---|---|---|---|
| gkr | 1 | 0.316 | 2.788 | 0.501 | 0.114 | - | 3.720 | 3.720 |
| gkr | 2 | 0.317 | 2.780 | 0.507 | 0.117 | - | 3.731 | 1.865 |
| gkr | 4 | 0.320 | 2.780 | 0.512 | 0.121 | - | 3.731 | 0.933 |
| gkr | 8 | 0.319 | 2.740 | 0.520 | 0.125 | - | 3.703 | 0.463 |

**sec128**: N = 2048, n = 1024, 8 levels of base 2^8 (T1 = 2^26 per bootstrap)

| B | table (2^k) | reps | prover s: min | median | max | per bootstrap s (min) | proof kB | per bootstrap kB | verifier s (median) | verifier per bootstrap s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 26 | 5 | 1.26 | 4.39 | 4.66 | 1.261 | 362.7 | 362.7 | 6.52 | 6.522 | 98.5 | 18.7 |
| 2 | 27 | 5 | 2.11 | 5.28 | 6.08 | 1.056 | 392.5 | 196.2 | 6.49 | 3.247 | 97.8 | 27.5 |
| 4 | 28 | 4 | 2.00 | 2.46 | 7.15 | 0.499 | 427.3 | 106.8 | 6.48 | 1.619 | 96.9 | 49.0 |

| B | witness tables | T1 assembly + MULT | commit T1 | main: collapsed tables | main: (t,i) rounds | main: (k,b) tail | (M) | GKR: tree | GKR: sumchecks | weights W | open T1 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.369 | 0.091 | 0.180 | 0.198 | 0.019 | 0.051 | 0.021 | 0.016 | 0.116 | 0.091 | 0.075 | 1.261 |
| 2 | 0.353 | 0.127 | 0.455 | 0.287 | 0.029 | 0.079 | 0.050 | 0.049 | 0.344 | 0.115 | 0.121 | 2.111 |
| 4 | 0.260 | 0.151 | 0.539 | 0.138 | 0.021 | 0.120 | 0.036 | 0.046 | 0.208 | 0.153 | 0.262 | 1.997 |

| LogUp mode | B | statement (incl. SHA-256 of the key) | key evaluation BSK~ | sumchecks + claims | opening T1 | opening TH | total s | per bootstrap s |
|---|---|---|---|---|---|---|---|---|
| gkr | 1 | 0.646 | 5.609 | 0.136 | 0.097 | - | 6.482 | 6.482 |
| gkr | 2 | 0.644 | 5.572 | 0.144 | 0.102 | - | 6.463 | 3.231 |
| gkr | 4 | 0.636 | 5.558 | 0.151 | 0.107 | - | 6.447 | 1.612 |

**sec128_lean**: N = 1024, n = 1024, 11 levels of base 2^6 (16 after padding; T1 = 2^26 per bootstrap)

| B | table (2^k) | reps | prover s: min | median | max | per bootstrap s (min) | proof kB | per bootstrap kB | verifier s (median) | verifier per bootstrap s | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 26 | 5 | 1.13 | 4.13 | 4.26 | 1.133 | 364.7 | 364.7 | 4.59 | 4.591 | 98.5 | 15.6 |
| 2 | 27 | 5 | 1.24 | 5.06 | 5.11 | 0.621 | 391.1 | 195.6 | 4.59 | 2.293 | 97.8 | 24.5 |
| 4 | 28 | 4 | 1.93 | 4.16 | 7.21 | 0.483 | 425.9 | 106.5 | 4.55 | 1.137 | 96.9 | 49.0 |

| B | witness tables | T1 assembly + MULT | commit T1 | main: collapsed tables | main: (t,i) rounds | main: (k,b) tail | (M) | GKR: tree | GKR: sumchecks | weights W | open T1 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.299 | 0.070 | 0.126 | 0.091 | 0.018 | 0.062 | 0.030 | 0.019 | 0.120 | 0.076 | 0.108 | 1.133 |
| 2 | 0.132 | 0.088 | 0.269 | 0.135 | 0.018 | 0.097 | 0.021 | 0.026 | 0.149 | 0.136 | 0.122 | 1.242 |
| 4 | 0.198 | 0.129 | 0.539 | 0.096 | 0.019 | 0.147 | 0.053 | 0.049 | 0.208 | 0.213 | 0.247 | 1.934 |

| LogUp mode | B | statement (incl. SHA-256 of the key) | key evaluation BSK~ | sumchecks + claims | opening T1 | opening TH | total s | per bootstrap s |
|---|---|---|---|---|---|---|---|---|
| gkr | 1 | 0.445 | 3.900 | 0.132 | 0.094 | - | 4.575 | 4.575 |
| gkr | 2 | 0.445 | 3.885 | 0.140 | 0.099 | - | 4.569 | 2.285 |
| gkr | 4 | 0.441 | 3.829 | 0.148 | 0.104 | - | 4.523 | 1.131 |

Notes. These rows were taken while the GPU was busy most of the time (for sec128_fast the best run at B = 4 is faster than the best run at B = 1: noise, not an effect of the batch). The batch-size ranges differ because the tables are 2 (sec128_fast) or 4 (sec128, sec128_lean) times the demo table per bootstrap; the largest batch of each set ran with the 60 GB cap. For each set one run per batch size up to the 45 GB cap recomputed bootstrap 0 with numpy `tfhe.blind_rotate` and found the proven output.

The verifier is dominated even more by the key evaluation (the key has 2^25 or 2^26 entries). For sec128_fast (base 2^16) both sides also invert the 2^17-entry digit table alpha - T[y] on the host (about 0.45 s, inside "weights W" for the prover and "sumchecks + claims" for the verifier).

## 8. Caveats

- Shared GPU: see the first section. The minimum over a handful of repetitions is not a benchmark on a dedicated machine; the median is not either.
- Proven PCS soundness is below 100 bits at these sizes: 99.7 bits at 2^24, 96.9 bits at 2^28. The limiting term is 2^(k+3)/|E| (commit phase of BaseFold over the 128-bit extension field), which no number of queries improves. These are interactive figures; no grinding.
- Mode `gkr` adds kD (kD - 1) / 2 sumcheck rounds (253 at B = 1, 351 at B = 16); their soundness error is about 2^10/|E| in total and is not the limiting term.
- Not zero-knowledge (as version 1). This package alone does not link the committed monomials to the modulus-switched ciphertext (hand-over object `MonoHandle`). Since these runs that link exists: `zkprobe/chain_c` proves the linear step, key switch, modulus switch and exponent link in the same committed table and the same opening as the blind rotation; the whole chain is measured in `bench/chain_c.md`.
- "Per bootstrap" figures divide one batch proof by B; a batch is one statement and is accepted or rejected as a whole.
- The version 1 baseline ran from the copies of the repository pushed to the pod at about 21:17 and 21:31 UTC; that module was being changed the same evening. Its proof digest is the one recorded in the version-1 measurement file (since removed).
- The 128-bit presets were provisional when these rows were measured and are final now (`bench/params_128.md`, section 3; `docs/PARAMETERS.md`, section 5). The proof does not depend on the noise parameters, only on N, n_s and the gadget, and those are unchanged.
