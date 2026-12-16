<!-- chain_c -->

| set | B | PCS rate, queries | table 2^k | prover s: min | median | per decision s (min) | of which the homomorphic computation (with capture), min | proof bytes | proof bytes per decision | output ciphertext bytes per decision | Bob sends per decision (proof + ciphertext) | verifier s, C helper 1 thread: min | median | per decision (median) | verifier s, numpy (1 run) | accepted / changed output rejected / bits right |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 1/8, 121 | 25 | 0.712 | 0.768 | 0.712 | 0.079 | 328,376 | 328,376 | 16,392 | 344,768 | 0.685 | 0.703 | 0.703 | 8.99 | yes |
| sec128_fast | 4 | 1/8, 121 | 27 | 1.20 | 1.27 | 0.299 | 0.101 | 395,424 | 98,856 | 16,392 | 115,248 | 0.691 | 0.715 | 0.179 | 8.66 | yes |
| sec128_fast | 8 | 1/2, 241 | 28 | 1.37 | 1.39 | 0.171 | 0.147 | 663,632 | 82,954 | 16,392 | 99,346 | 0.750 | 0.761 | 0.095 | 9.43 | yes |
| sec128 | 1 | 1/8, 121 | 26 | 0.922 | 0.978 | 0.922 | 0.108 | 367,152 | 367,152 | 16,392 | 383,544 | 0.721 | 0.736 | 0.736 | 12.0 | yes |
| demo | 1 | 1/8, 121 | 24 | 0.444 | 0.458 | 0.444 | 0.033 | 299,240 | 299,240 | 8,200 | 307,440 | 0.379 | 0.382 | 0.382 | 2.85 | yes |
| demo | 8 | 1/8, 121 | 27 | 1.10 | 1.12 | 0.137 | 0.073 | 395,360 | 49,420 | 8,200 | 57,620 | 0.421 | 0.425 | 0.053 | 2.89 | yes |

Against the previous idle pass (15 December, before the review fixes):

| set | B | rate | prover min: previous, change | prover median: previous, change | verifier C (median): previous, change | verifier numpy: previous, change | proof bytes |
|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 1/8 | 0.651 s, +9 % | 0.750 s, +2 % | **0.639 s, +10 %** | **7.55 s, +19 %** | previous 329,368 (-992) |
| sec128_fast | 4 | 1/8 | 1.17 s, +3 % | 1.22 s, +4 % | 0.653 s, +9 % | **7.44 s, +16 %** | previous 394,688 (+736) |
| sec128_fast | 8 | 1/2 | 1.31 s, +4 % | 1.33 s, +5 % | 0.702 s, +8 % | **7.56 s, +25 %** | previous 663,664 (-32) |
| sec128 | 1 | 1/8 | 0.929 s, -1 % | 0.950 s, +3 % | 0.677 s, +9 % | **10.3 s, +16 %** | previous 365,456 (+1,696) |
| demo | 1 | 1/8 | 0.440 s, +1 % | 0.479 s, -4 % | 0.365 s, +4 % | **2.37 s, +20 %** | previous 299,720 (-480) |
| demo | 8 | 1/8 | 1.07 s, +3 % | 1.12 s, -0 % | 0.406 s, +5 % | **2.42 s, +19 %** | previous 395,840 (-480) |

<!-- deferred -->

| proof | Bob's prover | proofs timed | proof ms: min | median | median per score | ciphertext ms per score | Bob per score (median proof + ciphertext) ms | ciphertext bytes | proof bytes | proof bytes per score | Alice verifies, NumPy, ms per proof: min / median (proofs) | per score | Alice verifies, C helper 1 thread, ms per proof: min / median (proofs) | per score | tampered submission refused | decisions = plaintext rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one score proven alone | GPU | 96 | 181 | 184 | 184 | 0.786 (batch of 80) | 185 | 25,608 | 301,956 | 301,956 | 3666 / 3762 (16) | 3762 | 110 / 120 (96) | 120 | yes | 96 / 96 |
| proof of 16 | GPU | 5 | 615 | 619 | 38.7 | 0.279 (batch of 80) | 39.0 | 25,608 | 508,724 | 31,795 | 3789 / 3828 (5) | 239 | 146 / 155 (5) | 9.72 | yes | 80 / 80 |
| proof of 256 | GPU | 5 | 2961 | 3030 | 11.8 | 0.103 (batch of 256) | 11.9 | 25,608 | 1,293,684 | 5,053 | 3240 / 3343 (5) | 13.1 | 327 / 339 (5) | 1.33 | yes | 1280 / 1280 |
| proof of 256, inside the any-token run | GPU | 31 | 2996 | 3038 | 11.9 | 0.124 (batch of 7994) | 12.0 | 25,608 | 1,293,684 | 5,053 | - | - | 384 / 398 (31) | 1.55 | yes | 80 / 80 |
| one score proven alone | CPU, C helpers | 80 | 241 | 244 | 244 | 24.3 (batch of 80) | 268 | 25,608 | 301,956 | 301,956 | - | - | 111 / 114 (80) | 114 | yes | 80 / 80 |
| proof of 16 | CPU, C helpers | 5 | 1655 | 1669 | 104 | 3.02 (batch of 80) | 107 | 25,608 | 508,724 | 31,795 | - | - | 144 / 152 (5) | 9.51 | yes | 80 / 80 |
| proof of 256 | CPU, C helpers | 1 | 35153 | 35153 | 137 | 1.09 (batch of 256) | 138 | 25,608 | 1,293,684 | 5,053 | - | - | 343 / 343 (1) | 1.34 | yes | 256 / 256 |
| proof of 256, inside the any-token run | CPU, C helpers | 5 | 35266 | 35325 | 138 | 1.01 (batch of 1421) | 139 | 25,608 | 1,293,684 | 5,053 | 4035 / 4099 (5) | 16.0 | 391 / 393 (5) | 1.53 | yes | 12 / 12 |

Against the previous idle pass (15 December, before the review fixes):

| proof | Bob's prover | proof, median per proof: previous, change | ciphertext per score: previous, change | Alice NumPy, median per proof: previous, change | Alice C helper, median per proof: previous, change | proof bytes |
|---|---|---|---|---|---|---|
| one score proven alone | GPU | 177 ms, +4 % | 0.732 ms, +7 % | **2860 ms, +32 %** | 110 ms, +9 % | same |
| proof of 16 | GPU | 598 ms, +4 % | 0.271 ms, +3 % | **2907 ms, +32 %** | 143 ms, +9 % | same |
| proof of 256 | GPU | **2648 ms, +14 %** | 0.100 ms, +3 % | **2602 ms, +28 %** | 316 ms, +8 % | same |
| proof of 256, inside the any-token run | GPU | **2645 ms, +15 %** | **0.112 ms, +10 %** | - | 365 ms, +9 % | same |
| one score proven alone | CPU, C helpers | 236 ms, +3 % | **10.00 ms, +143 %** | - | 115 ms, -1 % | same |
| proof of 16 | CPU, C helpers | 1584 ms, +5 % | **1.50 ms, +102 %** | - | 154 ms, -1 % | same |
| proof of 256 | CPU, C helpers | 32864 ms, +7 % | **0.948 ms, +15 %** | - | 333 ms, +3 % | same |
| proof of 256, inside the any-token run | CPU, C helpers | 32780 ms, +8 % | **0.876 ms, +15 %** | **3126 ms, +31 %** | **354 ms, +11 %** | same |

The any-token rule on the real data (one decision per prompt, one score per token, proofs of 256):

| Bob's prover | prompts | tokens | proofs | tokens per prompt | Bob s per prompt (this run's mean length) | Bob s per 100 tokens | previous (per 100 tokens), change | Bob sends per prompt | Alice verifies, NumPy, s per 100 tokens | Alice verifies, C helper, s per 100 tokens | Phase 2: Alice ms per prompt | Phase 2: Bob ms per prompt | Phase 2: Alice sends per prompt | decisions = plaintext rule | = labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPU | 80 | 7994 | 32 | 99.9 | 1.21 | 1.21 | **1.05 s, +15 %** | 3.07 MB | - | 0.165 | 20.3 | 7.61 | 203.1 kB | 80 / 80 | 74 / 80 |
| CPU, C helpers | 12 | 1421 | 6 | 118 | 17.8 | 15.0 | 13.9 s, +8 % | 3.68 MB | 1.73 | 0.169 | 23.3 | 9.20 | 240.7 kB | 12 / 12 | 12 / 12 |

Phase 2 (decrypt, garble, evaluate), single-threaded NumPy and hashlib on both sides:

| batch | runs | Alice us per decision: min / median | of which decrypt / garble (min) | Bob us per decision: min / median | Alice sends per decision | Bob sends per decision | Alice median: previous, change | Bob median: previous, change | Alice sends: previous |
|---|---|---|---|---|---|---|---|---|---|
| 80 decisions (trained probe), proofs of 1 | 2 | 268 / 272 | 71.1 / 197 | 103 / 103 | 2064 B | 16.1 B | - | - | - |
| 80 decisions (trained probe), proofs of 16 | 2 | 271 / 276 | 69.2 / 198 | 104 / 104 | 2064 B | 16.1 B | - | - | - |
| 256 decisions (token scores), proofs of 256 | 6 | 209 / 209 | 45.7 / 162 | 83.1 / 83.4 | 2064 B | 16.1 B | 203 us, +3 % | 82.0 us, +2 % | previous 2032 B |

Once per key:

| one-time step (d = 3584, n = 3072) | seconds: min / median (runs) | bytes | previous, change (median) |
|---|---|---|---|
| key generation (NumPy, one process) | 1.40 / 1.44 (10) | public key 10.07 MB | **1.25 s, +15 %** |
| Alice proves the key well formed, GPU | 4.31 / 4.35 (6) | proof 1.78 MB | **3.70 s, +17 %** |
| Alice proves the key well formed, CPU with C helpers (12 threads, 12 encoding processes) | 12.3 / 12.5 (6) | same proof size | **10.8 s, +16 %** |
| Bob checks the key (receive, expand the seed, verify the proof), C helper 1 thread | 1.30 / 1.31 (5) |  | 1.21 s, +8 % |
| Bob checks the key, NumPy | 4.82 / 4.84 (5) |  | **4.02 s, +20 %** |

<!-- simple_probe -->

| mode | T | outputs | prover ms, pod GPU: best / median | prover ms, pod CPU (numpy, 1 thread) | prover ms, workstation CPU (numpy, 1 thread) | per vector (best, pod GPU) | verifier ms, pod CPU: best / median | verifier ms, workstation CPU | proof bytes | per vector |
|---|---|---|---|---|---|---|---|---|---|---|
| score | 1 | 1 | 2.69 / 2.71 | 17.8 / 18.0 | 7.30 / 7.33 | - | 10.5 / 10.8 | 4.06 / 4.09 | 592 | 592 |
| score | 16 | 1 pooled score | 5.84 / 5.87 | 33.2 / 33.4 | 13.8 / 14.0 | 0.365 | 13.0 / 13.2 | 5.07 / 5.11 | 800 | 50 |
| score | 64 | 1 pooled score | 6.08 / 6.22 | 83.3 / 83.7 | 38.6 / 39.6 | 0.095 | 14.5 / 14.5 | 5.47 / 5.49 | 896 | 14 |
| score | 256 | 1 pooled score | 11.6 / 11.7 | 250 / 251 | 120 / 121 | 0.045 | 15.5 / 15.7 | 5.94 / 5.97 | 992 | 4 |
| bit, transparent | 1 | 1 | 23.1 / 23.3 | 38.3 / 38.8 | 15.6 / 15.7 | - | 25.9 / 26.0 | 10.3 / 10.4 | 7,368 | 7,368 |
| bit, transparent | 16 | 1 pooled bit | 26.2 / 26.4 | 53.8 / 54.2 | 22.0 / 22.3 | 1.64 | 28.6 / 28.7 | 11.3 / 11.4 | 7,576 | 474 |
| bit, transparent | 64 | 1 pooled bit | 26.3 / 26.5 | 104 / 104 | 47.0 / 47.8 | 0.411 | 30.2 / 30.3 | 11.7 / 11.7 | 7,672 | 120 |
| bit, transparent | 256 | 1 pooled bit | 32.0 / 32.3 | 270 / 271 | 128 / 129 | 0.125 | 31.0 / 31.4 | 12.2 / 12.2 | 7,768 | 30 |
| bit, zero-knowledge | 1 | 1 | 32.7 / 33.0 | 48.6 / 49.4 | 20.8 / 20.9 | - | 30.3 / 30.5 | 13.4 / 13.5 | 230,688 | 230,688 |
| bit, zero-knowledge | 16 | T bits | 57.9 / 59.1 | 144 / 145 | 71.0 / 73.0 | 3.62 | 36.2 / 36.7 | 15.9 / 16.0 | 285,696 | 17,856 |
| bit, zero-knowledge | 256 | T bits | 142 / 142 | 1272 / 1299 | 693 / 763 | 0.554 | 44.0 / 44.5 | 18.8 / 19.0 | 474,112 | 1,852 |

Against the previous idle pass (best of the repetitions, d = 4,096; 15 December, before the review fixes):

| mode | T | prover pod GPU: previous, change | prover pod CPU | prover workstation | verifier pod CPU | verifier workstation | bytes |
|---|---|---|---|---|---|---|---|
| score | 1 | 2.54 ms, +6 % | 17.9 ms, -0 % | 7.37 ms, -1 % | 10.8 ms, -2 % | 4.08 ms, -0 % | same |
| score | 16 | 5.42 ms, +8 % | 33.5 ms, -1 % | 13.7 ms, +1 % | 13.5 ms, -4 % | 5.01 ms, +1 % | same |
| score | 64 | 5.73 ms, +6 % | **72.5 ms, +15 %** | 38.1 ms, +1 % | 14.7 ms, -1 % | 5.47 ms, -0 % | same |
| score | 256 | 11.2 ms, +4 % | **209 ms, +20 %** | 119 ms, +1 % | 15.8 ms, -2 % | 5.94 ms, -0 % | same |
| bit, transparent | 1 | 23.6 ms, -2 % | 38.7 ms, -1 % | 15.5 ms, +1 % | 26.8 ms, -3 % | 10.2 ms, +1 % | same |
| bit, transparent | 16 | 26.5 ms, -1 % | 54.6 ms, -1 % | 22.0 ms, +0 % | 29.4 ms, -3 % | 11.3 ms, +1 % | same |
| bit, transparent | 64 | 26.8 ms, -2 % | **93.7 ms, +11 %** | 46.1 ms, +2 % | 30.4 ms, -1 % | 11.7 ms, +0 % | same |
| bit, transparent | 256 | 32.2 ms, -0 % | **230 ms, +17 %** | 128 ms, +0 % | 31.6 ms, -2 % | 12.1 ms, +1 % | same |
| bit, zero-knowledge | 1 | 32.6 ms, +0 % | 48.6 ms, -0 % | 20.7 ms, +0 % | 30.1 ms, +1 % | 13.3 ms, +1 % | same |
| bit, zero-knowledge | 16 | 59.9 ms, -3 % | 140 ms, +3 % | 69.8 ms, +2 % | 36.3 ms, -0 % | 16.0 ms, -0 % | same |
| bit, zero-knowledge | 256 | 137 ms, +4 % | 1197 ms, +6 % | 701 ms, -1 % | 43.4 ms, +2 % | 18.6 ms, +1 % | same |

<!-- linear_step -->

| step (d = 4096, n = 2560, one vector) | runs | ms: min | median | previous idle pass (min): previous, change |
|---|---|---|---|---|
| homomorphic evaluation, GPU (one `matvec_t` launch) | 15 | 1.67 | 1.70 | 1.60 ms, +5 % |
| proof, GPU (CUDA kernels) | 15 | 10.6 | 10.8 | **9.59 ms, +10 %** |
| verification with the GPU kernels | 15 | 15.5 | 16.3 | 15.2 ms, +2 % |
| homomorphic evaluation, numpy on one pod core | 5 | 103 | 272 | **90.6 ms, +13 %** |
| proof, numpy on one pod core | 5 | 1295 | 1301 | **972 ms, +33 %** |
| verification, numpy on one pod core | 5 | 1283 | 1295 | **969 ms, +32 %** |

Proof: 592 bytes. Score ciphertext: 20488 bytes (n + 1 field elements).

The module's own driver (`bench/bench_sign_params.py linear`, 7 runs, minimum, ms per vector; a loop over the vectors, the prover has no batched entry point):

| vectors | evaluation | proof | verification (GPU kernels) | proof bytes each |
|---|---|---|---|---|
| 1 | 1.71 | 9.81 | 15.5 | 592 |
| 16 | 1.69 | 9.80 | 15.3 | 592 |

<!-- sign_without_proof -->

| set | batch | runs | total s: min | median | ms per bootstrap (median) | bootstraps per s | steps 1-3 alone (s, one call) | CuPy pool after the run (GiB) | bits right | median: previous, change | minimum: previous, change |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1 | 5 | 1.48 | 1.48 | 1483 | 0.674 | 0.096 | 0.88 | all | 1.45 s, +2 % | 1.45 s, +2 % |
| sec128_fast | 64 | 5 | 1.57 | 1.59 | 24.8 | 40.4 | 0.146 | 1.02 | all | 1.54 s, +3 % | 1.53 s, +2 % |
| sec128_fast | 256 | 5 | 2.19 | 2.19 | 8.56 | 117 | 0.367 | 1.46 | all | 2.17 s, +1 % | 2.17 s, +1 % |
| sec128_fast | 1024 | 5 | 8.64 | 8.68 | 8.47 | 118 | 1.40 | 3.23 | all | 8.51 s, +2 % | 8.50 s, +2 % |
| demo | 1 | 5 | 0.729 | 0.739 | 739 | 1.35 | 0.020 | 0.25 | all | 0.683 s, +8 % | 0.678 s, +7 % |
| demo | 64 | 5 | 0.761 | 0.769 | 12.0 | 83.2 | 0.040 | 0.33 | all | 0.708 s, +9 % | 0.707 s, +8 % |
| demo | 256 | 5 | 0.967 | 0.968 | 3.78 | 264 | 0.134 | 0.74 | all | 0.963 s, +1 % | 0.962 s, +1 % |
| demo | 1024 | 5 | 3.56 | 3.56 | 3.48 | 287 | 0.478 | 2.25 | all | 3.54 s, +1 % | 3.54 s, +1 % |

Noise of the same runs (units of p/(2N) for the modulus-switched phase; the output residual is signed and centred on the expected phase +-p/8 of the switched bit, so a sign reversal would show as a residual of about p/4):

| set | samples | switched phase: std from the noisy centre | mean | std / mean from the noiseless centre | max abs from the noiseless centre | blind-rotation output residual std | max abs residual / (p/8) | far-from-boundary scores: wrong bits |
|---|---|---|---|---|---|---|---|---|
| sec128_fast | 1024 | 6.364 (model 6.436) | +0.320 | 6.364 / +0.320 | 22.7 | 2^48.21 (model 2^48.21) | 0.0005 | 0 / 1024 |
| demo | 1024 | 4.472 (model 4.537) | +0.001 | 4.472 / +0.001 | 16.0 | 2^55.76 (model 2^55.71) | 0.0858 | 0 / 1024 |

Scores near the wrap at +-score_max (review E6), decided from the switched phase computed with the chain's canonical key-switch digits (numpy):

| set | sigmas inside the wrap | scores | wrong bits | model rate (one-sided) | deviation from the noiseless centre: mean / std (units) |
|---|---|---|---|---|---|
| sec128_fast | 0.000 | 0 | 0 | 0.5 | - |
| sec128_fast | 1.00 | 64 | 5 | 0.16 | -1.500 / 6.112 |
| sec128_fast | 2.00 | 64 | 3 | 0.023 | +0.438 / 6.417 |
| sec128_fast | 4.00 | 64 | 0 | 3.2e-05 | -0.078 / 6.625 |
| sec128_fast | 8.00 | 64 | 0 | 6.2e-16 | -0.484 / 5.748 |
| demo | 0.000 | 0 | 0 | 0.5 | - |
| demo | 1.00 | 64 | 6 | 0.16 | -1.203 / 4.159 |
| demo | 2.00 | 64 | 2 | 0.023 | -0.641 / 4.833 |
| demo | 4.00 | 64 | 0 | 3.2e-05 | -0.062 / 4.002 |
| demo | 8.00 | 64 | 0 | 6.2e-16 | -0.234 / 3.326 |
