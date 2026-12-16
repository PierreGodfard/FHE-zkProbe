# The complete proof of the encrypted one-bit decision, version 2 (`zkprobe/chain_c`): measurements

Measured on 2026-12-15, 22:45 to 22:57 UTC, on the project pod. Code: `zkprobe/chain_c/` (protocol in the package docstring), tests `tests/test_chain_c.py`, driver `python3 -m zkprobe.chain_c.bench`. Raw rows: `bench/chain_c.json` (every run, including the ones that ran out of memory).

In one line: at the 128-bit set `sec128_fast` with a probe of dimension d = 4096, ONE decision (linear step on committed 8-bit activations, scale and shift, key switch, modulus switch, blind rotation, sample extraction) is computed and proven in **0.66 s** (best of 7 runs; median 0.73 s) on the GPU, with ONE proof of **329,368 bytes**, verified in **0.65 s** when the three key evaluations use the C helper (7.6 s in pure numpy). A batch of 4 decisions takes 1.13 s (median 1.22 s) and ONE proof of 394,688 bytes: **0.28 s and 98,672 bytes per decision**.

Everything below is ONE verifier call on ONE commitment: no link is measured side by side. The proof is **not zero-knowledge** (section 9).


## Changes after an external review (16 December): figures to re-measure

The code changed after the measurements below; the rows have NOT been re-run yet.
- **Canonical key-switch digits are now proven** (relations W0, W1: W <= p - 1 for every
  coefficient). Before, K1 allowed the second representative W + p whenever W < 2^32 - 1, and
  the prover chooses the activations, so the "2^-32 per coefficient" in sections 6 and 10 is
  withdrawn. Cost: 65 more committed bits per coefficient; the BITS block grows from 2^20 to 2^21
  entries per query (2^23 to 2^24 at B = 8), the table size 2^k1 is unchanged at every set and
  batch measured, the bit-ness sumcheck has one more round (+64 bytes). Prover time
  (`glue_bits`, `table`, `weights`) and proof bytes must be re-measured; the opening size
  should not change. Proof hashes in the JSON change (two more glue coefficients).
- **score_max**: the verifier now refuses score_max = 4096 x 128 x 127 (no guard margin at the
  wrap-around: +score_max sat 0.125 unit from the wrap). The driver uses
  `ChainPublic.guarded()`: 68,934,760 for `sec128`/`sec128_fast`, 71,400,904 for `sec128_lean`
  (kappa changes accordingly). Timings should not depend on it; the decrypted bits must be
  re-checked.
- **Virtual activations** need ctx.binding (>= 16 bytes) on both sides; `verify_and_decrypt`
  decrypts only after the discharge callback confirms the claim and the range.
- **Benchmark rows**: "accepted" now requires at least one honest verification that returned a
  ChainResult (failures listed in `verify_errors`); the negative check counts only a
  VerificationError as a rejection; `native_threads_used` records the thread count actually in
  force (before, the "all threads" run after a 1-thread run could also be a 1-thread run).
- **Soundness**: `chain_c.soundness` now lists the field terms separately (sumcheck rounds, LogUp
  identity with #D + #distinct table values, LogUp pole, GKR batching, final mixing); the PCS
  figures are the conservative interactive estimate of `basefold.soundness_bits` (see
  bench/basefold.md); none of this is a bound for the non-interactive proof.
- **Decision band** (section 9 bullets): the band figures are model rates per boundary at the
  average key weight; see docs/PARAMETERS.md section 4 for the conservative figures, the wrap
  boundary and the accuracy contract.

## Setup, and how to read the numbers

- Machine: one NVIDIA A100-SXM4-80GB, CuPy 14.2, Python 3.12; the CPU is an AMD EPYC 7742 shared with other jobs. **The GPU was shared**: `nvidia-smi` showed 0.7 to 1.9 GB held by other processes and 0 to 36 % utilisation at the six checkpoints between our runs (list `progress` in the JSON). Every timing is given as minimum / median / maximum over the repetitions; nothing was measured on a dedicated GPU. Memory cap of this job: 46.5 GiB (50 GB) of CuPy pool.
- Statement proven (the statement of version 1 of the chain, for a batch): for public probe ciphertext, key-switching key, bootstrapping key, context and B output ciphertexts, the outputs are the sign bootstraps of the homomorphic probe evaluations on B committed activation vectors with entries in [-128, 127]. d = 4096, score_max = 4096 x 128 x 127 = 66,584,576 (the verifier's lower bound), kappa = 129.
- Parameter sets: `sign_preset(...)` of `zkprobe/threshold/params.py` with `lwe.preset("sec128")` for the probe (n = 2560, n_s = 1024, key-switch gadget 2^4 x 16; N = 2048 with bootstrapping gadget 2^16 x 4 for `sec128_fast`, 2^8 x 8 for `sec128`; N = 1024 with 2^6 x 11 for `sec128_lean`), and the demo set (n = 1024, n_s = 512, N = 1024, gadgets 2^8 x 8, about 54 bits of security) for comparison with the older figures.
- Inputs: a random probe with weights in [-127, 127], encrypted under a fresh ternary key; per query 8-bit activations whose score is about +-15 % of score_max, alternating in sign. Keys from `tfhe.keygen` (numpy generator: prototype).
- "Prover" = everything Bob does from the activations on: the homomorphic computation with capture of every intermediate value, then the proof. Not included: key generation, the upload of the public keys to the GPU and their SHA-256 (once per key epoch, `ChainPublic` / `ProverKeys`).
- GPU prover = `pbsproof_c.gpu.install_fused()` (the fused CUDA kernels of `zkprobe/cuda/sc_kernels.py` and `fri_kernels.py`) plus generic CuPy for the glue; no new kernel was written. The numpy prover produces the SAME proof bytes (section 8).
- PCS: BaseFold over Goldilocks, rate 1/8, 121 queries, the parameters `pbsproof_c.default_pcs_params()` pins.
- Every row: (1) the verifier accepted, (2) the same proof was rejected when the body of the last output ciphertext was changed by 1, (3) every decrypted bit equals the sign of the plaintext score, (4) the proven outputs equal the outputs of the capture-free computation (`tfhe_gpu.blind_rotate_batch` on the same modulus-switched inputs). 37 of 37 rows passed all four checks.
- One deliberate difference with `tfhe.eval_sign`: the key switch uses a canonical digit decomposition (`chain_c.canonical_digits`), see section 10. Cost and noise are the same.

Commands (from the copy of the repository on the pod):

```
python3 -m zkprobe.chain_c.bench --d 4096 --mode gpu-fused --mem-gb 46.5 --cache cache --warmup --preset sec128_fast --batches 1,2,4 --reps 7 --numpy-verify
... --preset sec128 --batches 1,2        ... --preset sec128_lean --batches 1,2        ... --preset demo --batches 1,2,4,8
... --peak --reps 1                      # separate pass: peak of live GPU memory (allocation hook; timings not used)
... --acts virtual                       # section 7
... --log-blowup 1 --batches 4,8         # rate 1/2, section 7
# sections 8 and 10 were measured with version-1 code that has since been removed from the repository
```

## 1. Headline: the whole chain, one proof

| set | B | table 2^k | prover s: min | median | max | per decision s (min) | proof bytes | per decision bytes | verifier s, C helper 1 thread (median) | verifier s, numpy | verifier per decision s (C) | PCS proven bits | GPU live peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 25 | 0.66 | 0.73 | 0.86 | 0.658 | 329368 | 329368 | 0.65 | 7.6 | 0.645 | 99.2 | 10.71 |
| sec128_fast | 2 | 26 | 0.85 | 0.90 | 1.04 | 0.424 | 361584 | 180792 | 0.64 | 7.4 | 0.322 | 98.5 | - |
| sec128_fast | 4 | 27 | 1.13 | 1.22 | 1.29 | 0.282 | 394688 | 98672 | 0.66 | 7.4 | 0.165 | 97.8 | 26.89 |
| sec128 | 1 | 26 | 0.88 | 0.92 | 1.00 | 0.881 | 365456 | 365456 | 0.69 | 10.2 | 0.693 | 98.5 | 20.2 |
| sec128 | 2 | 27 | 1.20 | 1.26 | 2.87 | 0.601 | 394208 | 197104 | 0.69 | 10.2 | 0.345 | 97.8 | 29.05 |
| sec128_lean | 1 | 26 | 0.84 | 0.91 | 0.93 | 0.844 | 366496 | 366496 | 0.62 | 8.5 | 0.623 | 98.5 | 16.91 |
| sec128_lean | 2 | 27 | 1.17 | 1.23 | 1.25 | 0.585 | 393840 | 196920 | 0.62 | 8.4 | 0.311 | 97.8 | 26.8 |
| demo | 1 | 24 | 0.47 | 0.49 | 0.60 | 0.472 | 299720 | 299720 | 0.36 | 2.5 | 0.355 | 99.7 | 4.92 |
| demo | 2 | 25 | 0.57 | 0.62 | 1.31 | 0.284 | 327864 | 163932 | 0.37 | 2.6 | 0.185 | 99.2 | - |
| demo | 4 | 26 | 0.74 | 0.79 | 0.91 | 0.184 | 364688 | 91172 | 0.39 | 2.8 | 0.096 | 98.5 | - |
| demo | 8 | 27 | 1.09 | 1.11 | 1.15 | 0.137 | 395840 | 49480 | 0.40 | 2.5 | 0.050 | 97.8 | 25.56 |

Largest batch under the 46.5 GiB cap at rate 1/8: 4 (`sec128_fast`), 2 (`sec128`, `sec128_lean`), 8 (demo). The next size needs a 2^28 table and ran out of memory in the exploratory runs with a 50 GiB cap (rows tagged `try` in the JSON; `pbsproof_c` alone needs 49 GiB live for a 2^28 table). Section 7 gives larger batches at rate 1/2.

Reading. The proof of the whole chain is the size of the blind-rotation proof alone (`bench/pbsproof_batched.md`: 328.2 kB for one `sec128_fast` bootstrap, 362.7 kB for `sec128`): the glue adds about 3.7 kB of sumcheck messages and no opening, because its tables sit in the free part of the same committed table (3.1 % of it, or 1.6 %). It grows by about 30 kB per doubling of the batch.

## 2. (a) The homomorphic computation itself, on the GPU

Seconds, minimum over the repetitions (totals: minimum / median). Linear step and key switch are one `matvec_t` kernel launch per query each; the modulus switch is host code on 1025 numbers per query.

| set | B | linear step | key switch | modulus switch | blind rotation, `tfhe_gpu` | extraction | total, `tfhe_gpu` path | blind rotation WITH capture (fused kernel, inside the prover) | prover's whole computation with capture |
|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.0003 | 0.0010 | 0.0004 | 1.404 | 0.0000 | 1.406 / 1.415 | 0.070 | 0.078 / 0.079 |
| sec128_fast | 2 | 0.0005 | 0.0018 | 0.0009 | 1.396 | 0.0000 | 1.400 / 1.403 | 0.072 | 0.087 / 0.088 |
| sec128_fast | 4 | 0.0010 | 0.0035 | 0.0018 | 1.411 | 0.0001 | 1.418 / 1.432 | 0.070 | 0.101 / 0.102 |
| sec128 | 1 | 0.0003 | 0.0010 | 0.0004 | 1.371 | 0.0000 | 1.373 / 1.383 | 0.100 | 0.108 / 0.109 |
| sec128 | 2 | 0.0005 | 0.0019 | 0.0009 | 1.372 | 0.0001 | 1.376 / 1.383 | 0.099 | 0.115 / 0.115 |
| sec128_lean | 1 | 0.0003 | 0.0011 | 0.0005 | 1.365 | 0.0000 | 1.367 / 1.374 | 0.067 | 0.075 / 0.075 |
| sec128_lean | 2 | 0.0005 | 0.0019 | 0.0009 | 1.381 | 0.0000 | 1.384 / 1.391 | 0.066 | 0.081 / 0.081 |
| demo | 1 | 0.0002 | 0.0004 | 0.0002 | 0.665 | 0.0000 | 0.666 / 0.674 | 0.028 | 0.033 / 0.033 |
| demo | 2 | 0.0005 | 0.0008 | 0.0005 | 0.672 | 0.0000 | 0.673 / 0.675 | 0.029 | 0.037 / 0.037 |
| demo | 4 | 0.0010 | 0.0014 | 0.0009 | 0.672 | 0.0001 | 0.675 / 0.681 | 0.028 | 0.045 / 0.046 |
| demo | 8 | 0.0018 | 0.0025 | 0.0018 | 0.669 | 0.0001 | 0.675 / 0.677 | 0.030 | 0.064 / 0.067 |

Two implementations of the blind rotation appear. `zkprobe/threshold/tfhe_gpu.py` (the existing FHE code, no capture) issues dozens of small GPU operations per CMux step and is launch-bound: 1.4 s for 1024 steps whether there is one query or four (its batch scaling is in `bench/tfhe_batches.md`). The fused kernel the prover uses (`sc_kernels.witness_tables`, three launches per step) computes the same accumulators AND captures every digit and accumulator in 0.07 to 0.10 s at the 128-bit sets. So the bare computation costs at most the last column; against it the proof multiplies Bob's time by about 8 (B = 1) to 11 (B = 4) at `sec128_fast`. Both paths give identical ciphertexts (check (4) above).

## 3. (b) Prover: where the time goes

Per link, MEDIAN over the repetitions, seconds. The commitment, the weight table and the opening are shared by all links (one table); the last column says how much of the table the glue and the linear step occupy.

| set | B | linear step only | glue only | blind rotation only | shared (table, commitment, weights, opening) | homomorphic computation with capture | total | share of the table: glue blocks |
|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.008 | 0.079 | 0.266 | 0.273 | 0.079 | 0.734 | 3.1 % |
| sec128_fast | 2 | 0.009 | 0.080 | 0.331 | 0.404 | 0.088 | 0.896 | 3.1 % |
| sec128_fast | 4 | 0.009 | 0.100 | 0.383 | 0.578 | 0.102 | 1.219 | 3.1 % |
| sec128 | 1 | 0.008 | 0.061 | 0.375 | 0.349 | 0.109 | 0.921 | 1.6 % |
| sec128 | 2 | 0.008 | 0.080 | 0.470 | 0.564 | 0.115 | 1.256 | 1.6 % |
| sec128_lean | 1 | 0.009 | 0.060 | 0.358 | 0.371 | 0.075 | 0.911 | 1.6 % |
| sec128_lean | 2 | 0.008 | 0.070 | 0.457 | 0.584 | 0.081 | 1.228 | 1.6 % |
| demo | 1 | 0.007 | 0.053 | 0.265 | 0.130 | 0.033 | 0.492 | 3.1 % |
| demo | 2 | 0.006 | 0.079 | 0.276 | 0.232 | 0.037 | 0.617 | 3.1 % |
| demo | 4 | 0.006 | 0.062 | 0.302 | 0.316 | 0.046 | 0.786 | 3.1 % |
| demo | 8 | 0.007 | 0.083 | 0.403 | 0.536 | 0.067 | 1.108 | 3.1 % |

All phases, fastest run of each row (the sum of a row can differ from the fastest total by a few ms):

| set | B | computation with capture | table assembly | commit | blind rotation: main sumcheck | blind rotation: digit range (GKR) | linear step: c = [A b] g and sumcheck | glue: KSK contraction, exponent link + monomials | glue: bit-ness | weights W | opening | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.078 | 0.001 | 0.062 | 0.124 | 0.102 | 0.008 | 0.052 | 0.004 | 0.162 | 0.041 | 0.658 |
| sec128_fast | 2 | 0.087 | 0.005 | 0.124 | 0.173 | 0.126 | 0.007 | 0.065 | 0.005 | 0.155 | 0.068 | 0.848 |
| sec128_fast | 4 | 0.101 | 0.008 | 0.253 | 0.174 | 0.168 | 0.007 | 0.088 | 0.007 | 0.186 | 0.121 | 1.129 |
| sec128 | 1 | 0.108 | 0.008 | 0.124 | 0.206 | 0.126 | 0.008 | 0.053 | 0.006 | 0.138 | 0.068 | 0.881 |
| sec128 | 2 | 0.115 | 0.017 | 0.254 | 0.252 | 0.171 | 0.007 | 0.065 | 0.007 | 0.154 | 0.121 | 1.201 |
| sec128_lean | 1 | 0.075 | 0.017 | 0.125 | 0.183 | 0.125 | 0.008 | 0.049 | 0.006 | 0.139 | 0.068 | 0.844 |
| sec128_lean | 2 | 0.081 | 0.038 | 0.254 | 0.241 | 0.170 | 0.007 | 0.054 | 0.007 | 0.157 | 0.120 | 1.170 |
| demo | 1 | 0.033 | 0.002 | 0.031 | 0.164 | 0.085 | 0.006 | 0.045 | 0.006 | 0.067 | 0.026 | 0.472 |
| demo | 2 | 0.037 | 0.004 | 0.062 | 0.129 | 0.098 | 0.006 | 0.049 | 0.007 | 0.076 | 0.040 | 0.568 |
| demo | 4 | 0.045 | 0.012 | 0.125 | 0.159 | 0.123 | 0.006 | 0.053 | 0.007 | 0.096 | 0.069 | 0.737 |
| demo | 8 | 0.064 | 0.020 | 0.254 | 0.200 | 0.168 | 0.007 | 0.065 | 0.010 | 0.129 | 0.120 | 1.092 |

Median:

| set | B | computation with capture | table assembly | commit | blind rotation: main sumcheck | blind rotation: digit range (GKR) | linear step: c = [A b] g and sumcheck | glue: KSK contraction, exponent link + monomials | glue: bit-ness | weights W | opening | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.079 | 0.001 | 0.062 | 0.157 | 0.109 | 0.008 | 0.074 | 0.004 | 0.168 | 0.042 | 0.734 |
| sec128_fast | 2 | 0.088 | 0.006 | 0.125 | 0.202 | 0.128 | 0.009 | 0.075 | 0.005 | 0.187 | 0.086 | 0.896 |
| sec128_fast | 4 | 0.102 | 0.009 | 0.254 | 0.205 | 0.178 | 0.009 | 0.091 | 0.009 | 0.193 | 0.123 | 1.219 |
| sec128 | 1 | 0.109 | 0.008 | 0.125 | 0.240 | 0.135 | 0.008 | 0.054 | 0.007 | 0.148 | 0.069 | 0.921 |
| sec128 | 2 | 0.115 | 0.020 | 0.254 | 0.281 | 0.188 | 0.008 | 0.069 | 0.011 | 0.165 | 0.125 | 1.256 |
| sec128_lean | 1 | 0.075 | 0.021 | 0.125 | 0.226 | 0.132 | 0.009 | 0.053 | 0.007 | 0.142 | 0.083 | 0.911 |
| sec128_lean | 2 | 0.081 | 0.038 | 0.255 | 0.273 | 0.183 | 0.008 | 0.062 | 0.008 | 0.170 | 0.121 | 1.228 |
| demo | 1 | 0.033 | 0.002 | 0.031 | 0.177 | 0.088 | 0.007 | 0.046 | 0.007 | 0.070 | 0.027 | 0.492 |
| demo | 2 | 0.037 | 0.008 | 0.063 | 0.164 | 0.112 | 0.006 | 0.069 | 0.009 | 0.096 | 0.066 | 0.617 |
| demo | 4 | 0.046 | 0.012 | 0.126 | 0.162 | 0.140 | 0.006 | 0.054 | 0.008 | 0.104 | 0.074 | 0.786 |
| demo | 8 | 0.067 | 0.020 | 0.254 | 0.223 | 0.180 | 0.007 | 0.070 | 0.013 | 0.133 | 0.129 | 1.108 |

What dominates: the blind rotation's own arguments (main sumcheck 0.12 to 0.25 s, of which the batch-collapsed tables, built with generic CuPy, are 0.04 to 0.13 s and the (k, b) tail on the host 0.03 to 0.10 s; the GKR range check 0.09 to 0.17 s, launch-bound) and the shared commitment, weight table and opening, which scale with the table. The linear step (one `row_combine` of the 4096 x 2561 matrix and a 12-round sumcheck) is 8 ms; the glue is 0.06 to 0.10 s, of which the contraction of the 336 MB key-switching key is one kernel launch and the rest the degree-4 sumcheck on the monomial block that the blind rotation needs anyway. "weights W" includes 2 x 2^16 field inversions for the LogUp table of `sec128_fast`; `chain_c` does them with one batch inversion (0.04 s instead of 0.5 s in `pbsproof_c._t1_terms`).

## 4. (c) Proof size

Bytes; the opening is the serialised BaseFold opening, exact wire size. The bit ciphertexts (N + 1 field elements each) are the public outputs, not part of the proof.

| set | B | blind rotation: sumchecks and values | glue: sumchecks and values | linear step: sumcheck and values | root | the one opening | total | per decision | bit ciphertext, each |
|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 20816 | 3088 | 608 | 32 | 304824 | 329368 | 329368 | 16392 |
| sec128_fast | 2 | 22480 | 3232 | 656 | 32 | 335184 | 361584 | 180792 | 16392 |
| sec128_fast | 4 | 24208 | 3376 | 704 | 32 | 366368 | 394688 | 98672 | 16392 |
| sec128 | 1 | 22544 | 3088 | 608 | 32 | 339184 | 365456 | 365456 | 16392 |
| sec128 | 2 | 24272 | 3232 | 656 | 32 | 366016 | 394208 | 197104 | 16392 |
| sec128_lean | 1 | 22576 | 3008 | 608 | 32 | 340272 | 366496 | 366496 | 8200 |
| sec128_lean | 2 | 24304 | 3152 | 656 | 32 | 365696 | 393840 | 196920 | 8200 |
| demo | 1 | 19280 | 2864 | 608 | 32 | 276936 | 299720 | 299720 | 8200 |
| demo | 2 | 20880 | 3008 | 656 | 32 | 303288 | 327864 | 163932 | 8200 |
| demo | 4 | 22544 | 3152 | 704 | 32 | 338256 | 364688 | 91172 | 8200 |
| demo | 8 | 24272 | 3296 | 752 | 32 | 367488 | 395840 | 49480 | 8200 |

92 to 93 % of the proof is the single opening. "glue" counts the degree-4 sumcheck on the monomial block (which also carries the monomial well-formedness of the blind rotation) and the bit-ness sumcheck; the key switch and the modulus switch themselves send nothing: they are linear claims merged into the opening.

## 5. (d) Verifier

Median, seconds. The three large public evaluations (the bootstrapping key at the point of the main sumcheck, the key-switching key contracted with the row weights, the probe matrix contracted with the batching weights) are done once per proof, whatever the batch size.

With the C helper `zkprobe/native` (`gl_row_combine`, plain C with 128-bit products, built with `gcc -O3 -march=native -fopenmp`), **one thread** (`engine="native"`; everything else is numpy and hashlib, one thread):

| set | B | canonicalisation, layout, statement | BSK at the point | KSK . weights | [A b] . weights | sumchecks, claims, weights of W | opening (121 queries) | total s | per decision s |
|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.032 | 0.068 | 0.092 | 0.022 | 0.238 | 0.192 | 0.645 | 0.645 |
| sec128_fast | 2 | 0.032 | 0.068 | 0.092 | 0.023 | 0.233 | 0.196 | 0.644 | 0.322 |
| sec128_fast | 4 | 0.032 | 0.068 | 0.092 | 0.022 | 0.240 | 0.202 | 0.658 | 0.165 |
| sec128 | 1 | 0.031 | 0.154 | 0.093 | 0.022 | 0.220 | 0.174 | 0.693 | 0.693 |
| sec128 | 2 | 0.031 | 0.152 | 0.092 | 0.024 | 0.212 | 0.179 | 0.691 | 0.345 |
| sec128_lean | 1 | 0.016 | 0.095 | 0.094 | 0.022 | 0.221 | 0.173 | 0.623 | 0.623 |
| sec128_lean | 2 | 0.016 | 0.110 | 0.078 | 0.022 | 0.215 | 0.178 | 0.622 | 0.311 |
| demo | 1 | 0.016 | 0.037 | 0.010 | 0.010 | 0.150 | 0.131 | 0.355 | 0.355 |
| demo | 2 | 0.016 | 0.036 | 0.011 | 0.011 | 0.157 | 0.138 | 0.370 | 0.185 |
| demo | 4 | 0.016 | 0.040 | 0.010 | 0.010 | 0.165 | 0.143 | 0.385 | 0.096 |
| demo | 8 | 0.016 | 0.042 | 0.010 | 0.010 | 0.174 | 0.149 | 0.401 | 0.050 |

Same with all OpenMP threads of the (shared) machine:

| set | B | canonicalisation, layout, statement | BSK at the point | KSK . weights | [A b] . weights | sumchecks, claims, weights of W | opening (121 queries) | total s | per decision s |
|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.032 | 0.079 | 0.079 | 0.022 | 0.238 | 0.191 | 0.647 | 0.647 |
| sec128_fast | 2 | 0.032 | 0.075 | 0.093 | 0.022 | 0.232 | 0.197 | 0.650 | 0.325 |
| sec128_fast | 4 | 0.032 | 0.077 | 0.092 | 0.022 | 0.240 | 0.202 | 0.667 | 0.167 |
| sec128 | 1 | 0.031 | 0.129 | 0.093 | 0.022 | 0.219 | 0.174 | 0.671 | 0.671 |
| sec128 | 2 | 0.031 | 0.142 | 0.092 | 0.022 | 0.212 | 0.179 | 0.668 | 0.334 |
| sec128_lean | 1 | 0.016 | 0.110 | 0.093 | 0.022 | 0.219 | 0.173 | 0.634 | 0.634 |
| sec128_lean | 2 | 0.016 | 0.109 | 0.092 | 0.022 | 0.213 | 0.178 | 0.622 | 0.311 |
| demo | 1 | 0.016 | 0.037 | 0.011 | 0.010 | 0.149 | 0.132 | 0.356 | 0.356 |
| demo | 2 | 0.017 | 0.036 | 0.010 | 0.010 | 0.158 | 0.138 | 0.368 | 0.184 |
| demo | 4 | 0.016 | 0.036 | 0.010 | 0.010 | 0.165 | 0.142 | 0.381 | 0.095 |
| demo | 8 | 0.016 | 0.041 | 0.010 | 0.010 | 0.174 | 0.149 | 0.401 | 0.050 |

Pure numpy, one thread (`engine="numpy"`, one run per row):

| set | B | canonicalisation, layout, statement | BSK at the point | KSK . weights | [A b] . weights | sumchecks, claims, weights of W | opening (121 queries) | total s | per decision s |
|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 0.032 | 2.888 | 3.493 | 0.797 | 0.236 | 0.192 | 7.637 | 7.637 |
| sec128_fast | 2 | 0.032 | 2.672 | 3.472 | 0.783 | 0.245 | 0.195 | 7.399 | 3.699 |
| sec128_fast | 4 | 0.032 | 2.678 | 3.473 | 0.784 | 0.255 | 0.202 | 7.423 | 1.856 |
| sec128 | 1 | 0.031 | 5.540 | 3.472 | 0.790 | 0.218 | 0.172 | 10.224 | 10.224 |
| sec128 | 2 | 0.031 | 5.368 | 3.557 | 0.824 | 0.225 | 0.180 | 10.185 | 5.092 |
| sec128_lean | 1 | 0.016 | 3.789 | 3.527 | 0.799 | 0.220 | 0.172 | 8.523 | 8.523 |
| sec128_lean | 2 | 0.017 | 3.636 | 3.548 | 0.807 | 0.227 | 0.178 | 8.413 | 4.206 |
| demo | 1 | 0.016 | 1.450 | 0.369 | 0.376 | 0.148 | 0.131 | 2.491 | 2.491 |
| demo | 2 | 0.016 | 1.507 | 0.392 | 0.382 | 0.157 | 0.139 | 2.592 | 1.296 |
| demo | 4 | 0.016 | 1.648 | 0.423 | 0.422 | 0.162 | 0.142 | 2.813 | 0.703 |
| demo | 8 | 0.016 | 1.466 | 0.372 | 0.372 | 0.171 | 0.148 | 2.546 | 0.318 |

What dominates. In numpy: the key evaluations, 7 to 10 s at the 128-bit sets (33 M to 67 M products for BSK, 42 M for KSK, 10.5 M for the probe matrix, each a base-field element times an extension element), i.e. 92 to 96 % of the verifier. With the C helper they take 0.17 to 0.27 s and the rest is the proof-dependent part: replaying the sumchecks (about 400 rounds, most of them GKR layers) and evaluating the weights of the merged claim (0.22 to 0.24 s of Python and numpy overhead), and the opening with its 121 Merkle paths (0.17 to 0.20 s). More threads do not help on this machine at these sizes (memory-bound, shared CPU). The verifier time does not depend on the batch size: at B = 4 it is 0.16 s per decision (C helper).

Not counted, once per key epoch: expanding A from its seed (SHAKE-256 of 84 MB) and hashing the keys (SHA-256 of 0.6 to 0.9 GB) in `ChainPublic`: about 3 s.

## 6. (e) Keys and soundness

One-time public material (sizes from `bench/params_128.md`, section 3.4; the probe is a 32-byte seed plus d field elements):

| set | LWE security (lattice estimator, weakest instance) | probe ciphertext (d = 4096) | key-switching key | bootstrapping key |
|---|---|---|---|---|
| sec128_fast | 133.6 bits | 32,768 bytes + seed | 335,872,000 bytes | 268,435,456 bytes |
| sec128 | 133.6 bits | 32,768 bytes + seed | 335,872,000 bytes | 536,870,912 bytes |
| sec128_lean | 131.5 bits | 32,768 bytes + seed | 335,872,000 bytes | 369,098,752 bytes |
| demo | 54.5 bits (NOT secure) | 32,768 bytes + seed | 33,619,968 bytes | 134,217,728 bytes |

Proven soundness of the proof system, in bits, interactive protocol. PCS columns: `basefold.soundness_bits(k, params)` in the unique-decoding regime (rate 1/8, 121 queries). Last column: `chain_c.soundness()`, the union bound of the sumchecks (degree x rounds, about 2^10 in all) and of the LogUp challenge (2^(kD+1) / |E|), which is the larger term.

| set | B | table 2^k | PCS: query term | PCS: sumcheck term | PCS: commit-phase term | PCS proven total | sumchecks + LogUp of the chain |
|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 25 | 100.4 | 122.4 | 100.0 | 99.2 | 103 |
| sec128_fast | 2 | 26 | 100.4 | 122.3 | 99.0 | 98.5 | 102 |
| sec128_fast | 4 | 27 | 100.4 | 122.2 | 98.0 | 97.8 | 101 |
| sec128 | 1 | 26 | 100.4 | 122.3 | 99.0 | 98.5 | 102 |
| sec128 | 2 | 27 | 100.4 | 122.2 | 98.0 | 97.8 | 101 |
| sec128_lean | 1 | 26 | 100.4 | 122.3 | 99.0 | 98.5 | 102 |
| sec128_lean | 2 | 27 | 100.4 | 122.2 | 98.0 | 97.8 | 101 |
| demo | 1 | 24 | 100.4 | 122.4 | 101.0 | 99.7 | 104 |
| demo | 2 | 25 | 100.4 | 122.4 | 100.0 | 99.2 | 103 |
| demo | 4 | 26 | 100.4 | 122.3 | 99.0 | 98.5 | 102 |
| demo | 8 | 27 | 100.4 | 122.2 | 98.0 | 97.8 | 101 |

The total is BELOW 100 bits from k = 25 on: the commit-phase term 2^(k+3) / |E| of a 128-bit extension field caps it (98.5 bits at k = 26, 97.8 at k = 27), whatever the number of queries. These are interactive figures; after Fiat-Shamir (SHA-256 transcript, no grinding) subtract log2 of the prover's hash budget from the query term. The LWE column is the security of the encryption, a separate matter.

## 7. Variants: virtual activations, rate 1/2

Virtual activations (`acts="virtual"`): no activation bits are committed; the verifier returns the evaluation claim for the proof of inference, which must then also guarantee the 8-bit range.

| set | B | activations | PCS parameters | table 2^k | prover s: min / median | per decision s (min) | proof bytes | per decision bytes | verifier s (C helper, min / median) | PCS proven bits | GPU pool at the end GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | virtual | rate 2^-3, 121 | 25 | 0.67 / 0.69 | 0.668 | 327576 | 327576 | 0.79 / 0.92 | 99.2 | 6.06 |
| sec128_fast | 4 | virtual | rate 2^-3, 121 | 27 | 1.15 / 1.30 | 0.287 | 392992 | 98248 | 0.64 / 0.66 | 97.8 | 19.5 |

Rate 1/2 (`--log-blowup 1`, 241 queries for the same 100-bit query term): the codeword is 4 times smaller, so twice the batch fits under the same memory cap, with a larger opening.

| set | B | activations | PCS parameters | table 2^k | prover s: min / median | per decision s (min) | proof bytes | per decision bytes | verifier s (C helper, min / median) | PCS proven bits | GPU pool at the end GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| demo | 8 | committed | rate 2^-1, 241 | 27 | 0.89 / 0.90 | 0.111 | 609504 | 76188 | 0.41 / 0.41 | 99.0 | 6.09 |
| demo | 16 | committed | rate 2^-1, 241 | 28 | 1.32 / 1.36 | 0.083 | 666704 | 41669 | 0.42 / 0.43 | 98.4 | 11.78 |
| sec128_fast | 4 | committed | rate 2^-1, 241 | 27 | 0.98 / 1.05 | 0.244 | 605216 | 151304 | 0.67 / 0.67 | 99.0 | 7.5 |
| sec128_fast | 8 | committed | rate 2^-1, 241 | 28 | 1.29 / 1.41 | 0.162 | 663664 | 82958 | 0.68 / 0.68 | 98.4 | 13.5 |

Runs that failed (all out of GPU memory):

- `sec128_fast`, B = 8, tag `try8`: OutOfMemoryError('Out of memory allocating 4,294,967,296 bytes (allocated so far: 51,003,736,064 bytes, limit set to: 53,687,091,200 bytes).')
- `sec128`, B = 4, tag `try`: OutOfMemoryError('Out of memory allocating 4,294,967,296 bytes (allocated so far: 51,003,408,384 bytes, limit set to: 53,687,091,200 bytes).')
- `sec128_lean`, B = 4, tag `try`: OutOfMemoryError('Out of memory allocating 4,294,967,296 bytes (allocated so far: 50,382,675,968 bytes, limit set to: 53,687,091,200 bytes).')
- `demo`, B = 16, tag `try`: OutOfMemoryError('Out of memory allocating 2,147,483,648 bytes (allocated so far: 52,378,542,080 bytes, limit set to: 53,687,091,200 bytes).')

## 8. Version 1 on the same day, and numpy against GPU

The largest size version 1 (since removed: Ligero commitments, separate glue and blind-rotation proofs, numpy, one query, 241 queries) was ever run at: d = 1024, n = 128, n_s = 64, N = 256 (key-switch gadget 2^4 x 16, bootstrapping gadget 2^8 x 8). Same instance for both versions, pod CPU, one thread; version 2 with its pinned parameters (rate 1/8, 121 queries).

| | prover s (min / median) | proof bytes | verifier s | notes |
|---|---|---|---|---|
| version 1, numpy | 6.33 / 6.38 | 7,231,552 | 1.97 | plus 0.04 s to build the dense constraint system (both sides); range proof 209,608 bytes |
| version 2, numpy | 8.04 / 8.05 | 166,936 | 0.26 (numpy) | table 2^19; same bytes as the GPU proof (sha256 33f2e3712300) |
| version 2, GPU (fused kernels) | 0.23 / 0.24 | 166,936 | 0.21 (C helper) | sha256 33f2e3712300 |
| version 2, GPU, batch of 4 | 0.34 / 0.37 | 215,456 (53,864 per decision) | 0.23 (C helper) | |

Version 1 cannot be run at the 128-bit sets: its constraint matrix is dense (rows x committed bits, here 453 rows; at n = 2560, n_s = 1024 it would be 7,685 rows by 2^19 columns, 32 GB), and its sharing of the monomial table restricts the geometry to N = 2 n_p or 4 n_p (which excludes `sec128_lean`). At this toy size the numpy prover of version 2 is slower than version 1's (commitment 2.7 s, opening 1.5 s, GKR range check 1.9 s, main sumcheck 1.0 s of its 8.0 s), its proof is 43 times smaller and its verifier 8 times faster; what matters is the size, and that version 2 runs at full size on the GPU.

Byte-identical proofs, numpy against GPU: `python3 tests/test_chain_c.py --gpu TestGpu` on the pod (numpy, generic CuPy and fused kernels; toy sizes with N = 64 and N = 1024, batches 1 to 3): OK (three instances; proof digests dde7b13892812579, 25d4644b72243b5a, a51c2f165e65480a). The bench rows of the toy instance above have the same digest on CPU and GPU.

Full size against plain numpy: for `sec128_fast` and `sec128`, the output the GPU prover proved for one query of a batch of 2 equals, bit for bit, `chain_c.eval_sign_canonical` computed on one CPU core from `lwe.eval_probe` and the functions of `tfhe.py` (7.8 s and 12.1 s). It differs from `tfhe.eval_sign` (the digit rule of section 10) and decrypts to the same bit (`reference_check` in the JSON).

## 9. What is proven, what is not, assumptions

Proven by one accepting `verify_chain` call (soundness as in section 6): for every query of the batch, the published bit ciphertext is the output of scale-and-shift, key switch with the canonical digits, exact modulus switch, blind rotation with in-range digits at every step and sample extraction, applied to a hidden ciphertext that is the homomorphic probe evaluation on committed integers in [-128, 127]; all of it bound to Alice's nonce, the batch size, the model / layer / query labels and the digests of her probe ciphertext and keys.

Not proven, or assumed:

- **Not zero-knowledge.** The proof contains evaluations and linear combinations, with public coefficients, of the activation bits, of the hidden score ciphertexts, of the key-switch digits, of the switched and rounded ciphertexts and of the blind-rotation witness (values of five sumchecks, 2^10 folded table entries, 121 leaves of the committed codeword). Alice holds the keys: the committed modulus-switched ciphertext decrypts, under her small key, to the score at a precision of 1/2N, and nothing hides it from her except that she sees a few thousand linear functionals of a table of 2^25 entries. No bound on the leakage is claimed; whoever can guess the activations can confirm the guess.
- The output ciphertext is not re-randomised.
- The activations are committed, not proven to be the model's activations (proof of inference, not built). In virtual mode the claim returned by the verifier must be discharged, and the range guaranteed, by that proof.
- |w_i| <= 127 is an assumption on Alice's own probe; with it and the proven range, |score| <= score_max. The bit is the sign of the score only outside the decision band of the bootstrap (`bench/params_128.md`: 1.7 % of score_max at a 2^-20 failure rate for `sec128` / `sec128_fast`, 3.4 % for `sec128_lean`), and assumes well-formed keys.
- Blind rotation digits: in range and recomposing mod p, i.e. some valid decomposition (as in `pbsproof_c`). The choice only changes the noise of the OUTPUT ciphertext, whose honest margin is 7,094 sigma (`sec128_fast`), 1.3 million sigma (`sec128`) and 12.4 sigma (`sec128_lean`): a prover who tries T decompositions gains about sqrt(2 ln T) sigma, so the lean set should be used with care (12.4 sigma is reached around T = 2^111).
- Key-switch digits: canonical (since the review: relations W0, W1; the earlier 2^-32 exception statement is withdrawn).
- Soundness figures are those of the interactive protocol with the standard analyses; no formal proof, no audit. Binding rests on SHA-256.
- Timings: shared GPU and CPU; the verifier in numpy / C on the pod's CPU, not on a small client.
- `chain_c` calls private functions of `zkprobe/pbsproof_c/blindrot.py`; the two packages must change together.

## 10. A weakness of version 1 found while porting, and its cost in this version

Version 1 accepts ANY key-switch digits in the closed interval [-B/2, B/2] that recompose to kappa a_i mod p (its glue proof documented this freedom as harmless). A digit -B/2 can be traded for +B/2 with the next digit lowered by one. Each trade keeps the plaintext but changes every coordinate of the key-switched ciphertext, hence every rounding error of the modulus switch. Bob knows these rounding errors delta_t; the error of the rounded phase is delta_b - sum_t s_t delta_t for Alice's BINARY small key s, which he does not know but whose entries average 1/2: from his side the error has mean delta_b - (1/2) sum_t delta_t. Trying T decompositions and keeping the best one moves the decision threshold in the direction he likes by about sqrt(ln T) honest standard deviations. A test of version 1 (removed with it) showed version 1 accepting two different key switches of one ciphertext.

Measured with Alice's keys (a script removed with version 1, numpy, on the development machine): key-switch parameters of the 128-bit sets (n = 2560, n_s = 1024, N = 2048, gadget 2^4 x 16, sigma_ks = 2^42), 24 random ciphertexts, the decompositions tried being random pairs of trades (about 2250 single trades are available per ciphertext, and trades on different coefficients combine freely). Honest standard deviation of the rounding error for the key drawn (weight 508): 6.51 units; one unit = p / 2N = 1/N of score_max.

| decompositions tried T | mean error of the rounded phase (units of p/2N) | in honest standard deviations | as a share of score_max | std over the ciphertexts | the prover's own prediction | sqrt(ln T) |
|---|---|---|---|---|---|---|
| 1 (honest) | -1.90 | -0.29 | -0.093 % | 5.84 | -0.39 | 0.00 |
| 2^10 | +15.68 | +2.41 | +0.766 % | 5.83 | +15.14 | 2.63 |
| 2^14 | +16.56 | +2.54 | +0.809 % | 3.89 | +17.80 | 3.12 |
| 2^17 | +19.68 | +3.02 | +0.961 % | 3.99 | +20.30 | 3.43 |

With 2^17 tries (seconds of work) the threshold moves by 19.7 units = 3.0 honest sigma = 0.96 % of score_max, and the spread left over is 4.0 units: a score at that distance from zero, which an honest run misclassifies with probability 1.3e-03, is flipped about half of the time, in the direction the prover chooses. The shift grows like sqrt(ln T) (last column; the measured values are a little below it because the tries share trades): about 5 sigma for T = 2^40. The design (`docs/PROTOCOL.md`, section 6.4) states that the band is only statistical if the key switch is canonical; version 1 did not enforce it.

In `chain_c` the 64 bits committed for a coefficient are the binary expansion of ONE integer W in [0, 2^64) with W = kappa a_i + G (mod p): the digits are determined, unless W < 2^32 - 1 (then W + p also fits; probability 2^-32 per coefficient, and the prover cannot steer it without changing the activations). Together with the exact modulus switch the path from the committed activations to the rotation exponents is then deterministic. Cost: none in the proof (4 bits per digit instead of 5). The price is that Bob must use this decomposition (`chain_c.canonical_digits`), which differs from `tfhe.signed_decompose` on the coefficients whose centred value lies within about p / (2 (B - 1)) of +p/2 (3.3 % of the coefficients for B = 16, so practically every ciphertext): `tfhe.eval_sign` and `tfhe_gpu` produce another valid encryption of the same bit, not the one the chain proves. Digit magnitudes and second moments are identical (measured on 200,000 uniform elements at B = 16: E[d^2] = 21.46 for a low digit and 21.51 for the top digit under both rules), so the noise analysis of `bench/params_128.md` is unchanged. `chain_c.eval_sign_canonical` is the numpy reference; the tests compare the proven outputs with it.
