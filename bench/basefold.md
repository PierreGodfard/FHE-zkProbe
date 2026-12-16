# BaseFold polynomial commitment: opening sizes and timings

Module `zkprobe/pcs/basefold.py`, tests and drivers in `tests/test_basefold.py`, raw data in
`bench/basefold.json`.  Measured on 2026-12-15.

* Local machine: AMD Ryzen 9 8945HX, Python 3.14.4, NumPy 2.3.5, no GPU.
* Pod: one NVIDIA A100-SXM4-80GB **shared with other jobs** (30 to 100% GPU utilisation from
  other processes during every run), AMD EPYC 7742, Python 3.12.3, CuPy 14.2.0.  The CuPy memory
  pool was capped at 20 GiB.  A timing is the best timed pass over all runs of a configuration
  (each run: one warm-up pass, then 2 or 3 timed passes; one timed pass for arity 1 and 2).  On
  this shared GPU the generic-path time of one configuration varied by up to 3.8x between runs,
  so read the timings as orders of magnitude.

What is measured: one opening of a committed table of 2^k Goldilocks elements at a random point
(`W = eq(z, .)`, through the general `open_linear` path), at the parameters whose query-phase
error is 2^-100.  Sizes are `proof_size_bytes(proof) = len(to_bytes(proof))`: 8 bytes per
base-field element, 16 per extension element, 32 per hash, plus two 4-byte counts per oracle.
The commitment itself is one 32-byte root.

## Summary

* **Size.**  At 100-bit provable (unique-decoding) soundness one opening takes about 174 KiB at
  k = 20, 270 KiB at k = 24 and 331 KiB at k = 26 with the contract defaults (log_blowup 3,
  arity_log 3, 121 queries), and 162 / 250 / 292 KiB with arity_log 4.  One Ligero opening of the
  same table is 2.0 MiB / 7.8 MiB / 15.4 MiB: BaseFold is 12x / 29x / 48x smaller (13x / 32x / 54x
  with arity 4), and the ratio keeps growing with k (Ligero grows like 2^(k/2), BaseFold like k^2).
* **Recommended parameters** (`Params.recommended()`): regime `unique`, log_blowup 3,
  **arity_log 4**, final_log 10, 121 queries.  This is the smallest opening among log_blowup 2..3
  and arity 1..4 for every k >= 16 (Table 1): 7 to 12% below arity 3 for k >= 20, and 9 to 11%
  below log_blowup 2 at the same arity.  The class default stays arity_log 3 as specified;
  `Params.for_security(100, arity_log=4)` or `Params.recommended()` selects the smaller one.
  log_blowup 4 (110 queries) would save a further 1 to 3% for twice the prover memory (size
  formula only, 20 query sets per cell; not recommended).
* **Soundness caveat that the write-up must carry.**  The bound used here (interactive protocol,
  one opening, a conservative estimate argued in the module docstring, not a machine-checked
  proof) has a term 2^(k + log_blowup) / |E| that no number of queries reduces.  With the 128-bit
  extension field it gives 100.4 bits at k = 20, 99.7 at k = 24, 99.2 at k = 25 and 98.5 at
  k = 26 (Table 7).  `Params.for_security(100, k=24)` adds one query to get back to 100 bits;
  from k + log_blowup = 28 on THIS FORMULA cannot reach 100 bits.  That is a limit of the
  conservative formula, not of the field: with the exact sum of the folded lengths,
  N0 - 2^(log_blowup + fv), k = 25 at log_blowup 3 reaches 100 bits with 139 queries.  The
  figures are upper bounds on the interactive error; the non-interactive proof needs in
  addition a random-oracle argument and a budget for the prover's hash evaluations.
* **Other regimes** (Table 3): at k = 24, log_blowup 3, arity 3 the opening is 270 KiB (`unique`,
  121 queries), 163 KiB (`johnson`, 67 queries) and 92 KiB (`conjectured`, 34 queries).  Only
  `unique` is a proven bound here: the proven Johnson-regime proximity gap needs a much larger
  field (its error term is at least 2^-56.25 at k = 20 and at least 2^-44.25 at k = 26 with |E| = 2^128), and
  beyond the unique-decoding radius an opening only binds to a list of polynomials.  See the
  module docstring.
* **Time** (Table 5).  With the dedicated CUDA kernels of `zkprobe/cuda/fri_kernels.py` installed,
  k = 26 at the default parameters commits in 0.24 s and opens in 0.08 s on the shared A100.  The
  generic CuPy path of `basefold.py` (existing kernels of `zkprobe/cuda` plus array operations)
  took 1.6 s and 5.2 s in its best run (up to 2.2 s and 7.7 s in other runs).  Both paths produce
  byte-identical proofs.  The verifier is NumPy on the CPU: 0.04 to 0.11 s on the pod, 0.02 s on
  the local machine at k = 20.
* **Memory.**  Under the 20 GiB pool cap, k = 26 runs for arity 3 and 4 (and arity 2 at
  log_blowup 2); arity 1 at k = 26 and arity 2 at log_blowup 3 exceed the cap (the Merkle tree of
  the first oracle alone has 2^(k + log_blowup - arity) leaves of 32 bytes, twice that with inner
  nodes).

## Proof sizes

### Table 1. Opening size at 100-bit `unique` (KiB, 1 KiB = 1024 bytes)

Each cell: mean of the exact size function over 200 random query sets; in brackets the sizes of real proofs (N = NumPy on the local machine, G = pod GPU).  final_log = 10.

| k | lb 2, arity 1 (q=148) | lb 2, arity 2 (q=148) | lb 2, arity 3 (q=148) | lb 2, arity 4 (q=148) | lb 3, arity 1 (q=121) | lb 3, arity 2 (q=121) | lb 3, arity 3 (q=121) | lb 3, arity 4 (q=121) |
|---|---|---|---|---|---|---|---|---|
| 12 | 64.6 [N 65.2] | 39.5 [N 39.5] | 31.5 [N 31.9] | 31.7 [N 31.8] | 65.5 [N 65.4] | 40.1 [N 39.6] | 32.1 [N 32.0] | 31.7 [N 32.6] |
| 16 | 220.6 [N 218.8] | 122.1 [N 121.4] | 94.5 [N 94.5] | 94.9 [N 94.4] | 212.6 [N 210.4] | 117.5 [N 117.4] | 90.2 [N 91.6] | 89.0 [N 89.1] |
| 20 | 450.6 [N 447.1, G 450.6] | 241.8 [N 236.0, G 243.3] | 188.1 [N 187.9, G 187.2] | 177.9 [N 177.7, G 175.7] | 420.0 [N 419.6, G 417.0] | 225.0 [N 224.2, G 226.9] | 174.3 [N 173.6, G 173.8] | 161.7 [N 161.6, G 163.4] |
| 22 | 593.4 [G 596.8] | 315.6 [G 314.8] | 237.5 [G 238.5] | 219.0 [G 219.5] | 546.5 [G 547.3] | 290.3 [G 292.2] | 216.8 [G 217.8] | 197.0 [G 198.1] |
| 24 | 754.3 [G 752.2] | 398.4 [G 397.6] | 298.3 [G 298.7] | 279.3 [G 279.7] | 688.3 [G 688.7] | 363.1 [G 363.5] | 270.2 [G 269.9] | 249.7 [G 248.7] |
| 26 | 933.9 [G: over the 20 GiB cap] | 490.5 [G 492.8] | 367.9 [G 368.0] | 329.7 [G 332.0] | 844.6 [G: over the 20 GiB cap] | 443.1 [G: over the 20 GiB cap] | 331.2 [G 332.3] | 292.4 [G 293.5] |

The size function is exact for given query positions (`proof_size_for_queries`): the test suite
checks it against every proof it produces, and the benchmark driver re-checked it on GPU proofs
up to k = 26 (`"size_formula_exact": true` in the JSON).  A real proof therefore differs from the
mean only through its own query positions; the spread is about +-1.5% (Table 2).

### Table 2. Spread of the size over query sets, and the no-sharing upper bound (KiB), `unique`, log_blowup 3

| k | arity 3: min / mean / max / bound | arity 4: min / mean / max / bound |
|---|---|---|
| 12 | 31.0 / 32.1 / 33.0 / 61.5 | 30.6 / 31.7 / 32.8 / 61.3 |
| 16 | 87.9 / 90.2 / 91.9 / 149.1 | 86.2 / 89.0 / 91.3 / 148.5 |
| 20 | 171.6 / 174.3 / 176.9 / 292.4 | 159.3 / 161.7 / 163.8 / 250.8 |
| 22 | 213.7 / 216.8 / 219.2 / 334.8 | 194.5 / 197.0 / 199.2 / 285.6 |
| 24 | 267.0 / 270.2 / 273.5 / 417.7 | 246.9 / 249.7 / 252.4 / 368.2 |
| 26 | 327.9 / 331.2 / 334.1 / 508.3 | 289.8 / 292.4 / 294.9 / 410.6 |

"bound" is the size without any sharing between queries (`proof_size_bound`).  Sending one Merkle
multiproof per oracle, and a leaf only once when several queries land in it, saves a third or
more.

Where the bytes go, k = 24, log_blowup 3 (means over 200 query sets, from the size function):

| | arity 3 (5 oracles, final message 2^9) | arity 4 (4 oracles, final message 2^8) |
|---|---|---|
| sumcheck messages (24 rounds x 3 extension elements) | 1,152 | 1,152 |
| oracle roots | 128 | 96 |
| final message | 8,192 | 4,096 |
| opened leaves | 69,421 | 107,423 |
| Merkle multiproofs | 197,601 | 142,779 |
| total (with counts) | 276,534 | 255,578 |

Merkle paths dominate; per query the multiproof holds about 8 hashes fewer per oracle than a
plain path (16.2 instead of 24 for the first oracle at arity 3).

Choice of final_log (mean KiB, `unique`, log_blowup 3, 100 query sets per cell): 10 is the best
value, or tied for best, in all eight rows.

| arity | k | final_log 6 | final_log 7 | final_log 8 | final_log 9 | final_log 10 | final_log 11 | final_log 12 |
|---|---|---|---|---|---|---|---|---|
| 3 | 20 | 186.1 | 186.1 | 174.3 | 174.3 | 174.3 | 175.2 | 175.2 |
| 3 | 22 | 235.3 | 226.0 | 226.0 | 226.0 | 216.8 | 216.8 | 216.8 |
| 3 | 24 | 282.7 | 282.7 | 282.7 | 270.3 | 270.3 | 270.3 | 295.3 |
| 3 | 26 | 342.8 | 342.8 | 331.2 | 331.2 | 331.2 | 332.0 | 332.0 |
| 4 | 20 | 178.9 | 178.9 | 161.7 | 161.7 | 161.7 | 161.7 | 179.9 |
| 4 | 22 | 214.7 | 214.7 | 214.7 | 214.7 | 197.0 | 197.0 | 197.0 |
| 4 | 24 | 266.9 | 266.9 | 249.7 | 249.7 | 249.7 | 249.7 | 267.8 |
| 4 | 26 | 310.2 | 310.2 | 310.2 | 310.2 | 292.5 | 292.5 | 292.5 |

### Table 3. The three regimes (query count for a 2^-100 query-phase error, mean opening size in KiB)

| regime | log_blowup | queries | arity | k=16 | k=20 | k=22 | k=24 | k=26 |
|---|---|---|---|---|---|---|---|---|
| unique | 2 | 148 | 3 | 94.5 | 188.1 | 237.5 | 298.3 | 367.9 |
| unique | 2 | 148 | 4 | 94.9 | 177.9 | 219.0 | 279.3 | 329.7 |
| unique | 3 | 121 | 3 | 90.2 | 174.3 | 216.8 | 270.2 | 331.2 |
| unique | 3 | 121 | 4 | 89.0 | 161.7 | 197.0 | 249.7 | 292.4 |
| johnson | 2 | 100 | 3 | 72.9 | 135.8 | 173.1 | 213.6 | 261.0 |
| johnson | 2 | 100 | 4 | 69.6 | 127.4 | 158.9 | 197.9 | 235.6 |
| johnson | 3 | 67 | 3 | 61.0 | 106.1 | 134.9 | 162.8 | 196.6 |
| johnson | 3 | 67 | 4 | 55.2 | 97.4 | 122.1 | 148.0 | 176.9 |
| conjectured | 2 | 50 | 3 | 48.0 | 76.8 | 101.5 | 119.3 | 142.7 |
| conjectured | 2 | 50 | 4 | 40.5 | 71.2 | 92.8 | 108.1 | 132.8 |
| conjectured | 3 | 34 | 3 | 41.4 | 60.5 | 81.1 | 92.4 | 108.7 |
| conjectured | 3 | 34 | 4 | 32.5 | 55.1 | 73.6 | 81.9 | 102.5 |

The `johnson` and `conjectured` rows are the query counts the write-up may quote next to the
default.  They are NOT 100-bit proven figures for this field (see Summary and the module
docstring).

### Table 4. Against one Ligero opening of the same table (zkprobe/pcs/ligero.py, 241 queries, blow-up 4)

| k | Ligero (bytes) | BaseFold `unique`, lb 3, arity 3 | ratio | arity 4 | ratio |
|---|---|---|---|---|---|
| 12 | 187136 = 0.18 MiB (measured) | 32.1 KiB | 5.7x | 31.7 KiB | 5.8x |
| 16 | 578880 = 0.55 MiB (measured) | 90.2 KiB | 6.3x | 89.0 KiB | 6.4x |
| 20 | 2099584 = 2.00 MiB (measured) | 174.3 KiB | 11.8x | 161.7 KiB | 12.7x |
| 22 | 4114336 = 3.92 MiB (size formula) | 216.8 KiB | 18.5x | 197.0 KiB | 20.4x |
| 24 | 8136128 = 7.76 MiB (size formula) | 270.2 KiB | 29.4x | 249.7 KiB | 31.8x |
| 26 | 16172000 = 15.42 MiB (size formula) | 331.2 KiB | 47.7x | 292.4 KiB | 54.0x |

Ligero sizes: measured with `ligero.commit` / `ligero.open` for k = 12, 16, 20 (equal to the
closed formula 2 * 16 * 2^m2 + 241 * 8 * 2^m1 + 241 * 32 * (m2 + 2), m1 = floor(k/2),
m2 = k - m1); the formula alone for k >= 22.  The two schemes are compared at their own
documented parameters: Ligero's 241 queries are its "(3/4)^t" 100-bit count.

## Timings

### Table 5. Pod GPU timings (seconds), 100-bit `unique`, one opening at a random point

| k | log_blowup | arity | queries | commit: kernels | open: kernels | commit: generic CuPy | open: generic CuPy | verify (CPU) | proof bytes | pool GiB: kernels / generic |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 2 | 1 | 148 | 0.007 | 0.038 | 0.047 | 0.365 | 0.078 | 461392 | 0.5 / 1.5 |
| 20 | 2 | 2 | 148 | 0.003 | 0.013 | 0.029 | 0.434 | 0.060 | 249160 | 0.4 / 1.3 |
| 20 | 2 | 3 | 148 | 0.002 | 0.012 | 0.028 | 0.214 | 0.045 | 191712 | 0.3 / 1.3 |
| 20 | 2 | 4 | 148 | 0.002 | 0.009 | 0.024 | 0.189 | 0.042 | 179928 | 0.3 / 1.3 |
| 20 | 3 | 1 | 121 | 0.008 | 0.045 | 0.792 | 3.203 | 0.075 | 426976 | 0.9 / 1.8 |
| 20 | 3 | 2 | 121 | 0.006 | 0.015 | 0.111 | 0.478 | 0.051 | 232360 | 0.5 / 2.6 |
| 20 | 3 | 3 | 121 | 0.004 | 0.012 | 0.081 | 0.266 | 0.044 | 177952 | 0.4 / 2.5 |
| 20 | 3 | 4 | 121 | 0.003 | 0.009 | 0.034 | 0.238 | 0.041 | 167320 | 0.3 / 2.5 |
| 22 | 2 | 1 | 148 | 0.014 | 0.048 | 0.133 | 0.890 | 0.090 | 611072 | 2.2 / 2.7 |
| 22 | 2 | 2 | 148 | 0.008 | 0.020 | 0.075 | 0.573 | 0.065 | 322352 | 1.5 / 3.0 |
| 22 | 2 | 3 | 148 | 0.006 | 0.013 | 0.068 | 0.377 | 0.052 | 244256 | 1.2 / 5.2 |
| 22 | 2 | 4 | 148 | 0.005 | 0.011 | 0.051 | 0.350 | 0.048 | 224792 | 1.1 / 5.1 |
| 22 | 3 | 1 | 121 | 0.031 | 0.083 | 0.243 | 1.021 | 0.087 | 560400 | 3.5 / 4.0 |
| 22 | 3 | 2 | 121 | 0.016 | 0.076 | 0.121 | 0.628 | 0.070 | 299216 | 2.0 / 3.7 |
| 22 | 3 | 3 | 121 | 0.010 | 0.015 | 0.158 | 0.434 | 0.051 | 222976 | 1.5 / 5.5 |
| 22 | 3 | 4 | 121 | 0.007 | 0.011 | 0.100 | 0.556 | 0.051 | 202904 | 1.3 / 8.9 |
| 24 | 2 | 1 | 148 | 0.050 | 0.095 | 0.400 | 4.700 | 0.101 | 770256 | 8.6 / 8.9 |
| 24 | 2 | 2 | 148 | 0.037 | 0.031 | 0.203 | 3.197 | 0.079 | 407128 | 5.9 / 5.9 |
| 24 | 2 | 3 | 148 | 0.017 | 0.026 | 0.069 | 0.598 | 0.057 | 305864 | 4.6 / 6.5 |
| 24 | 2 | 4 | 148 | 0.014 | 0.016 | 0.174 | 1.024 | 0.054 | 286400 | 4.4 / 11.0 |
| 24 | 3 | 1 | 121 | 0.098 | 0.133 | 0.600 | 5.816 | 0.107 | 705184 | 14.1 / 14.1 |
| 24 | 3 | 2 | 121 | 0.056 | 0.040 | 0.701 | 4.201 | 0.077 | 372216 | 8.1 / 8.1 |
| 24 | 3 | 3 | 121 | 0.034 | 0.031 | 0.200 | 1.507 | 0.057 | 276360 | 6.1 / 7.9 |
| 24 | 3 | 4 | 121 | 0.025 | 0.019 | 0.108 | 0.588 | 0.051 | 254656 | 5.1 / 11.9 |
| 26 | 2 | 1 | - | over cap | over cap | over cap | over cap | - | - | > 20 |
| 26 | 2 | 2 | 148 | 0.166 | 0.076 | 2.400 | 6.211 | 0.088 | 504640 | 12.0 / 12.4 |
| 26 | 2 | 3 | 148 | 0.070 | 0.043 | 0.258 | 1.655 | 0.074 | 376816 | 18.5 / 19.5 |
| 26 | 2 | 4 | 148 | 0.053 | 0.034 | 0.554 | 2.163 | 0.062 | 339968 | 17.5 / 17.5 |
| 26 | 3 | 1 | - | over cap | over cap | over cap | over cap | - | - | > 20 |
| 26 | 3 | 2 | - | over cap | over cap | over cap | over cap | - | - | > 20 |
| 26 | 3 | 3 | 121 | 0.244 | 0.077 | 1.616 | 5.206 | 0.062 | 340240 | 13.0 / 15.4 |
| 26 | 3 | 4 | 121 | 0.325 | 0.052 | 0.556 | 2.112 | 0.060 | 300576 | 9.5 / 15.9 |

"kernels": `zkprobe.cuda.fri_kernels.install()` active (`--bench --gpu --kernels`); the per-step
breakdown of that path is in `bench/fri_kernels_gpu.md`.  "generic CuPy": the default path of
`basefold.py`.  In the generic path the codeword fold dominates (5.1 s of a 5.2 s open at k = 26,
arity 3; raw numbers under `gpu_generic_profile` in the JSON).  "open" includes computing the
claimed value (one pass over the table).  "pool GiB" is the size of the CuPy memory pool after
the run, which includes freed blocks the pool kept: an upper bound on the peak.  "verify" is the
smallest verifier time seen for that configuration (same proof, same NumPy verifier on both
paths; single measurements went up to 0.8 s under CPU load from other jobs).

### Table 6. NumPy timings on the local machine (seconds)

| k | log_blowup | arity | commit | open | verify | proof bytes |
|---|---|---|---|---|---|---|
| 12 | 2 | 3 | 0.004 | 0.009 | 0.009 | 33000 |
| 12 | 2 | 4 | 0.004 | 0.009 | 0.008 | 32200 |
| 12 | 3 | 3 | 0.009 | 0.009 | 0.008 | 32968 |
| 12 | 3 | 4 | 0.007 | 0.009 | 0.008 | 32616 |
| 16 | 2 | 3 | 0.135 | 0.138 | 0.013 | 96176 |
| 16 | 2 | 4 | 0.101 | 0.149 | 0.013 | 98224 |
| 16 | 3 | 3 | 0.295 | 0.194 | 0.013 | 92784 |
| 16 | 3 | 4 | 0.244 | 0.215 | 0.012 | 91216 |
| 20 | 2 | 3 | 2.920 | 2.168 | 0.018 | 191712 |
| 20 | 2 | 4 | 2.788 | 2.409 | 0.017 | 179928 |
| 20 | 3 | 3 | 6.526 | 2.596 | 0.017 | 177952 |
| 20 | 3 | 4 | 5.725 | 2.881 | 0.016 | 167320 |

NumPy is the reference implementation (the Merkle trees are Python loops over hashlib); it is
meant for tests and for the verifier, not for proving large tables.

## Soundness per table size

### Table 7. Proven soundness of one opening, `unique` regime (bits; total = -log2 of the sum of the three terms)

| k | log_blowup | queries | query phase | commit phase | sumcheck | total | queries for a 100-bit total |
|---|---|---|---|---|---|---|---|
| 16 | 2 | 148 | 100.35 | 110.00 | 123.00 | 100.35 | 148 |
| 16 | 3 | 121 | 100.44 | 109.00 | 123.00 | 100.44 | 121 |
| 20 | 2 | 148 | 100.35 | 106.00 | 122.68 | 100.33 | 148 |
| 20 | 3 | 121 | 100.44 | 105.00 | 122.68 | 100.38 | 121 |
| 22 | 2 | 148 | 100.35 | 104.00 | 122.54 | 100.24 | 148 |
| 22 | 3 | 121 | 100.44 | 103.00 | 122.54 | 100.21 | 121 |
| 24 | 2 | 148 | 100.35 | 102.00 | 122.42 | 99.95 | 149 |
| 24 | 3 | 121 | 100.44 | 101.00 | 122.42 | 99.69 | 122 |
| 25 | 2 | 148 | 100.35 | 101.00 | 122.36 | 99.64 | 149 |
| 25 | 3 | 121 | 100.44 | 100.00 | 122.36 | 99.20 | not with this formula (139 with the exact folded lengths) |
| 26 | 2 | 148 | 100.35 | 100.00 | 122.30 | 99.17 | not with this formula |
| 26 | 3 | 121 | 100.44 | 99.00 | 122.30 | 98.55 | not with this formula |

"query phase" = queries * log2(2 / (1 + rho)); "commit phase" = 128 - (k + log_blowup) (an
upper bound on the sum of the unique-decoding proximity-gap errors |D|/|E| over the folds, which
is exactly (N0 - 2^(log_blowup + fv)) / |E|); "sumcheck" = 128 - log2(2k).
Interactive protocol; after Fiat-Shamir subtract log2 of the prover's hash budget from the query
term.  The last column is `Params.for_security(100, log_blowup, k=k).queries`.

## Reproduce

```sh
python3 tests/test_basefold.py                                   # tests (NumPy; GPU part runs if CuPy + CUDA)
python3 tests/test_basefold.py --sizes --measure 12,16,20 --formula 12,16,20,22,24,26 --trials 200
python3 tests/test_basefold.py --bench --k 12,16,20 --log-blowup 2,3 --arity 3,4 --reps 2
python3 tests/test_basefold.py --bench --gpu --kernels --k 20,22,24,26 --log-blowup 2,3 --arity 3,4 --reps 3
python3 tests/test_basefold.py --bench --gpu --k 20,22,24,26 --log-blowup 2,3 --arity 3,4 --reps 3
python3 tests/test_basefold.py --bench --gpu --profile --k 24,26 --log-blowup 3 --arity 3,4 --reps 2
python3 tests/test_basefold.py --hooks zkprobe.cuda.fri_kernels  # validate replacement GPU hooks
```

## Not measured, limits

* No opening was produced for k > 26, nor for k = 26 with arity 1 (both blow-ups) or with arity 2
  at log_blowup 3: over the 20 GiB cap.  Their sizes in Table 1 are size-function values only.
* The `johnson` and `conjectured` sizes are size-function values (no proof was generated with
  those query counts for the tables; the test suite proves and verifies one `johnson` parameter
  set at k = 13).
* GPU timings were taken on a shared device and are noisy; none was taken on an idle GPU.
* The scheme is not zero-knowledge, and one proof opens one table for one linear claim; several
  claims on one table can be batched by the caller into one W.
