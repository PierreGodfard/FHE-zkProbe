# Lattice-estimator results and the 128-bit parameter sets

Run on 2026-12-15, 20:30 to 22:17 UTC, on the GPU pod (one A100-SXM4-80GB; AMD EPYC 7742, the
container is limited to 13.6 CPU cores, shared with the other jobs of that evening).
Explanations and the reading of these numbers are in `docs/PARAMETERS.md`; this file is the data.

- Estimator: https://github.com/malb/lattice-estimator, commit `67e4e7d7f658b572128c22698a0fb6226e1e8358`
  (27 November 2026), under SageMath 10.7 (release 2025-08-09), Python 3.11.18, installed with micromamba from
  conda-forge in a scratch directory on the pod (Ubuntu 24.04 has no `sagemath` package; creating the
  environment took 34 s). Nothing was installed on the development machine.
- Script: `scripts/estimate_lwe.py` (`batch` runs the instances, `table` prints them). Raw output:
  `bench/params_128.json`: for every instance and every attack, log2 of the cost (`log2_rop`), block size
  (`beta`), lattice dimension (`d`), the other fields the estimator returns, its printed line (`repr`) and the
  running time.
- Measurements of the sets (section 3): `bench/bench_sign_params.py sign --preset <name>`; raw output in
  the `sets` entry of `bench/params_128.json`.

To reproduce on a machine with network access:

    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
    export MAMBA_ROOT_PREFIX=$PWD/mamba
    ./bin/micromamba create -y -n sage -c conda-forge sage python=3.11
    git clone https://github.com/malb/lattice-estimator && git -C lattice-estimator checkout 67e4e7d
    RUN="./bin/micromamba run -n sage python scripts/estimate_lwe.py batch --estimator $PWD/lattice-estimator"
    $RUN --groups demo,a,b,c,d --skip bkw --workers 8 --out scan.json      # about 6 core-hours as run here
    $RUN --groups sets --workers 3 --out sets.json                         # every attack, about 1.5 core-hours
    python bench/bench_sign_params.py sign --preset sec128 --out sec128.json   # GPU; also sec128_fast, sec128_lean, demo

## 1. Method

Modulus q = p = 2^64 - 2^32 + 1 for every instance.

| what the code does | what the estimator was given |
|---|---|
| probe key S_big: `rng.integers(-1, 2)` (`zkprobe/lwe.py`, `keygen`) | `ND.Uniform(-1, 1)` (uniform ternary) |
| small key s_small and ring key Z: `rng.integers(0, 2)` (`zkprobe/threshold/tfhe.py`, `keygen`) | `ND.Uniform(0, 1)` (uniform binary) |
| errors: `np.rint(rng.normal(0, sigma))`; the probe errors are also clipped at 6 sigma | `ND.DiscreteGaussian(sqrt(sigma^2 + 1/12))` |
| ring samples of the bootstrapping key (Z_p[X]/(X^N + 1), rank 1) | LWE of dimension N |

Attacks: the table of `LWE.estimate` at that commit (`arora-gb`, `bkw`, `usvp`, `bdd`, `bdd_hybrid`,
`bdd_mitm_hybrid`, `dual`, `dual_hybrid`; in this version of the estimator `dual_hybrid` is the MATZOV dual
attack), with its default models (`RC.MATZOV` for the cost of lattice reduction, GSA for the basis shape), plus
`dual_hybrid_ejk` and `dual_mitm_hybrid` (the Espitau-Joux-Kharchenko dual hybrid without and with
meet-in-the-middle, `estimator.lwe_dual.dual_hybrid`), which `LWE.estimate` no longer runs by default. The
script calls the same functions with the same arguments one by one, to time and time-limit each of them, and
normalises the parameters first as `LWE.estimate` does. "core-SVP" is `LWE.estimate.rough` (usvp and the dual
attack costed at 0.292 x block size).

Deviations from a plain `LWE.estimate` call, all stated here:

- **BKW was skipped in the scans** (groups a to d and demo): it took 106 s of the 170 s of a first test
  instance and costs 2^209 there. It was run for every instance of the chosen sets (section 3): 2^210 to 2^413.
- **Arora-GB has a time limit** (1200 s in the first runs, 240 s later). On a narrow Gaussian error
  (sigma = 3.2 or 2^10 at n >= 1536) it spends minutes computing a degree of regularity and then reports an
  infinite cost; where it finished it reported `inf` (or 2^863 for the binary-error instance at n = 1024).
- Attacks that returned no cost (the other attacks of these instances completed). The `dual_mitm_hybrid`
  errors are exceptions raised by the estimator on instances far above 128 bits; the `bdd_hybrid` time-out
  happened because that process was suspended for 20 minutes while the GPU timings ran (two other instances
  hit by this were re-run):

- a, n = 3072, ternary secret, sigma 3.2, samples unlimited: arora-gb timeout after 240 s
- a, n = 3072, ternary secret, sigma 2^10, samples unlimited: arora-gb timeout after 240 s
- a, n = 3072, ternary secret, sigma 2^20, samples unlimited: bdd_hybrid timeout after 1200 s
- b, n = 630, binary secret, sigma 2^53, samples unlimited: dual_mitm_hybrid error: RuntimeError: β = 901 > d = 820
- b, n = 630, binary secret, sigma 2^54, samples unlimited: dual_mitm_hybrid error: RuntimeError: β = 999 > d = 680
- b, n = 700, binary secret, sigma 2^53, samples unlimited: dual_mitm_hybrid error: RuntimeError: β = 1003 > d = 783

- Samples: unlimited (`m = oo`) in groups a, b, c and demo; m = n in group d; both unlimited and the number of
  samples the keys really contain in section 3.

"Bits" below is log2 of the cheapest attack in the default model; the number after the slash is core-SVP.

## 2. Scans

### a. Probe ciphertexts: ternary secret, Gaussian error, unlimited samples

| n \ sigma | 3.2 | 2^10 | 2^12 | 2^13 | 2^14 | 2^15 | 2^16 | 2^17 | 2^20 | 2^24 | 2^26 | 2^28 | 2^30 | 2^32 | 2^36 | 2^38 | 2^40 | 2^42 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 54.5 / 23.1 | 62.0 / 31.0 |  | 65.2 / 34.5 | 66.4 / 35.9 |  |  | 70.2 / 40.0 | 74.6 / 44.7 |  |  |  |  | 101.0 / 73.0 | 115.1 / 87.3 | 123.2 / 96.7 | 133.0 / 106.8 | 144.0 / 118.6 |
| 1536 | 79.4 / 48.8 | 91.0 / 61.3 |  | 96.3 / 66.9 | 98.2 / 68.9 |  |  | 104.3 / 75.6 | 111.5 / 82.7 | 122.5 / 94.6 | 129.0 / 101.1 | 136.1 / 108.7 | 143.8 / 116.9 |  |  |  |  |  |
| 2048 | 105.7 / 76.2 | 122.2 / 93.4 | 127.1 / 98.7 | 129.6 / 101.1 | 132.3 / 103.7 | 135.1 / 106.8 | 137.9 / 109.8 | 140.7 / 112.9 | 150.5 / 123.0 |  |  |  |  |  |  |  |  |  |
| 2560 | 133.6 / 104.8 | 155.0 / 127.0 |  | 164.2 / 136.8 | 167.7 / 140.5 |  |  | 178.6 / 152.1 | 191.2 / 165.4 |  |  |  |  |  |  |  |  |  |
| 3072 | 162.4 / 134.7 * | 188.7 / 162.2 * |  | 200.3 / 174.3 | 204.5 / 178.7 |  |  | 218.3 / 192.8 | 233.5 / 209.1 * |  |  |  |  |  |  |  |  |  |

An asterisk marks an instance with an attack that returned no cost (list in section 1). Cheapest attack:
primal BDD or the MATZOV dual attack, within a bit or two of each other (per-entry detail in the JSON). Noise
needed for 128 bits at each dimension (among the scanned values):

| n | smallest sigma = 2^k with >= 128 bits | bits there (default / core-SVP) | cheapest attack, block size | one step below |
|---|---|---|---|---|
| 1024 | 2^40 | 133.0 / 106.8 | dual_hybrid, 358 | 123.2 at 2^38 |
| 1536 | 2^26 | 129.0 / 101.1 | dual_hybrid, 341 | 122.5 at 2^24 |
| 2048 | 2^13 | 129.6 / 101.1 | bdd, 345 | 127.1 at 2^12 |
| 2560 | 3.2 | 133.6 / 104.8 | bdd, 358 | not scanned |
| 3072 | 3.2 | 162.4 / 134.7 | dual_hybrid, 458 | not scanned |

`standard` (n = 2560, sigma = 3.2): 133.6. `wide-noise` (n = 2048, sigma = 2^13): 129.6. `demo`
(n = 1024, sigma = 3.2): 54.5, block size 76.

### b. Small key of the bootstrap: binary secret, Gaussian error, unlimited samples

| n | log2 sigma: bits (default model) / core-SVP, cheapest attack in brackets when it is not the MATZOV dual |
|---|---|
| 630 | 2^47: 106.5 / 80.7; 2^48: 111.9 / 87.0; 2^49: 118.3 / 93.2; 2^50: 124.6 / 100.4; 2^51: 132.3 / 108.4; 2^52: 140.8 / 117.5; 2^53: 150.7 / 128.0; 2^54: 161.8 / 139.8 |
| 700 | 2^46: 112.1 / 86.7; 2^47: 117.8 / 92.3; 2^48: 123.6 / 98.8; 2^49: 130.3 / 105.9; 2^50: 137.9 / 114.2; 2^51: 146.4 / 123.0; 2^52: 155.7 / 133.2; 2^53: 166.6 / 144.6 |
| 742 | 2^45: 113.3 / 87.8; 2^46: 118.8 / 93.2; 2^47: 124.4 / 99.4; 2^48: 130.7 / 105.9; 2^49: 138.0 / 113.9; 2^50: 146.0 / 122.1; 2^51: 155.0 / 131.5; 2^52: 165.1 / 142.3 |
| 800 | 2^43: 111.6 / 85.6; 2^44: 116.5 / 90.7; 2^45: 121.7 / 96.1; 2^46: 127.5 / 102.3; 2^47: 133.8 / 108.9; 2^48: 140.8 / 116.4; 2^49: 148.5 / 124.7; 2^50: 157.0 / 133.8 |
| 850 | 2^42: 113.8 / 87.8; 2^43: 118.6 / 92.3; 2^44: 123.6 / 97.9; 2^45: 129.1 / 104.0; 2^46: 135.2 / 110.3; 2^47: 141.8 / 117.5; 2^48: 149.4 / 125.3; 2^49: 157.5 / 134.0 |
| 900 | 2^40: 111.3 / 85.0; 2^41: 115.8 / 89.4; 2^42: 120.4 / 94.3; 2^43: 125.4 / 99.6; 2^44: 130.8 / 105.2; 2^45: 136.7 / 111.6; 2^46: 142.9 / 118.3; 2^47: 150.3 / 125.8 |
| 1024 | 2^37: 113.9 / 87.0; 2^38: 117.7 / 90.9; 2^39: 122.0 / 95.5; 2^40: 126.6 / 100.4; 2^41: 131.5 / 105.4; 2^42: 136.7 / 111.1; 2^43: 142.4 / 117.2; 2^44: 148.4 / 123.8 |

| n | smallest sigma = 2^k with >= 128 bits | bits there (default / core-SVP) | cheapest attack, block size | one step below |
|---|---|---|---|---|
| 630 | 2^51 | 132.3 / 108.4 | dual_hybrid, 359 | 124.6 at 2^50 |
| 700 | 2^49 | 130.3 / 105.9 | dual_hybrid, 350 | 123.6 at 2^48 |
| 742 | 2^48 | 130.7 / 105.9 | dual_hybrid, 351 | 124.4 at 2^47 |
| 800 | 2^47 | 133.8 / 108.9 | dual_hybrid, 363 | 127.5 at 2^46 |
| 850 | 2^45 | 129.1 / 104.0 | dual_hybrid, 346 | 123.6 at 2^44 |
| 900 | 2^44 | 130.8 / 105.2 | dual_hybrid, 350 | 125.4 at 2^43 |
| 1024 | 2^41 | 131.5 / 105.4 | dual_hybrid, 352 | 126.6 at 2^40 |

### c. Ring key of the bootstrapping key, as LWE of dimension N: binary secret, Gaussian error

| n | log2 sigma: bits (default model) / core-SVP, cheapest attack in brackets when it is not the MATZOV dual |
|---|---|
| 1024 | 2^38: 117.7 / 90.9; 2^39: 122.0 / 95.5; 2^40: 126.6 / 100.4; 2^41: 131.5 / 105.4; 2^42: 136.7 / 111.1; 2^43: 142.4 / 117.2; 2^44: 148.4 / 123.8; 2^45: 155.6 / 131.0 |
| 2048 | 2^11: 121.9 / 92.9; 2^12: 123.9 / 95.5; 2^13: 126.3 / 97.9; 2^14: 128.9 / 100.5; 2^15: 131.4 / 103.1; 2^16: 134.2 / 105.9; 2^17: 136.9 / 108.9; 2^18: 139.6 / 111.9; 2^19: 142.8 / 115.3 |

| n | smallest sigma = 2^k with >= 128 bits | bits there (default / core-SVP) | cheapest attack, block size | one step below |
|---|---|---|---|---|
| 1024 | 2^41 | 131.5 / 105.4 | dual_hybrid, 352 | 126.6 at 2^40 |
| 2048 | 2^14 | 128.9 / 100.5 | dual_hybrid, 339 | 126.3 at 2^13 |

### d. Dimension n, secret and error both binary or both ternary, m = n samples

This is LWE with error of standard deviation 0.5 (binary, uniform on {0, 1}) or 0.816 (ternary, uniform on
{-1, 0, 1}) and exactly n samples. It is the hardness behind re-randomising with r^T [A | b] for a small
vector r and M public encryptions of zero [A | b]: seen as a knapsack, that is LWE in dimension
M - (ciphertext length) with error r and (ciphertext length) samples in normal form; M about twice the
ciphertext length gives the instance "n, m = n" of this table.

| n (= number of samples) | binary secret and error: bits / core-SVP | cheapest attack, block size | ternary secret and error: bits / core-SVP | cheapest attack, block size | Arora-GB (binary / ternary) |
|---|---|---|---|---|---|
| 1024 | 51.9 / 20.1 | bdd, 67 | 53.0 / 21.3 | bdd, 71 | 863.4 / inf |
| 2048 | 100.2 / 70.0 | dual_hybrid, 235 | 102.5 / 72.7 | bdd, 247 | inf / inf |
| 2560 | 125.6 / 96.4 | dual_hybrid, 325 | 129.4 / 100.5 | bdd, 343 | inf / inf |
| 3072 | 152.1 / 124.1 | dual_hybrid, 420 | 157.3 / 129.1 | dual_hybrid, 439 | inf / inf |
| 4096 | 208.0 / 182.0 | dual_hybrid, 620 | 215.5 / 189.7 | dual_hybrid, 647 | inf / inf |

128 bits needs n = 2560 with ternary coefficients (129.4, no margin; binary gets 125.6) or n = 3072 with
either (more than 150).

### The demo parameters, for the record

| n | secret | error | samples | cheapest | log2 rop | block size | usvp | bdd | bdd_hybrid | bdd_mitm_hybrid | dual | dual_hybrid | dual_hybrid_ejk | dual_mitm_hybrid | bkw | arora-gb | core-SVP | used by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | binary | sigma 2^36 | unlimited | bdd | 58.1 | 93 | 59.3 | 58.1 | 58.2 | 70.5 | 60.6 | 59.0 | 58.2 | 70.5 | not run | inf | 28.6 | demo small key / KSK |
| 1024 | binary | sigma 2^38 | unlimited | dual_hybrid | 117.7 | 303 | 121.9 | 120.3 | 120.3 | 146.1 | 124.7 | 117.7 | 119.4 | 158.3 | not run | inf | 90.9 | demo ring key / BSK |
| 1024 | ternary | sigma 3.2 | unlimited | bdd | 54.5 | 76 | 55.1 | 54.5 | 54.5 | 67.4 | 56.3 | 55.9 | 55.7 | 60.9 | not run | inf | 23.1 | demo probe LWE |

End to end the demo is at 54.5 bits in this model, with block sizes 76 (probe key) and 93 (small key), which
are practical; core-SVP 23 and 29.

## 3. The 128-bit sets

Presets: `zkprobe/threshold/params.py` (`sign_preset(name)`, `SIGN_PRESETS`) for the bootstrap,
`zkprobe/lwe.py` (`preset("sec128")`, the numbers of `standard`) for the probe ciphertexts.

| preset | n | sigma | Delta | n_s | sigma_ks | KS gadget (base x levels) | N | sigma_bsk | BSK gadget (base x levels) |
|---|---|---|---|---|---|---|---|---|---|
| `sec128` | 2560 | 3.2 | 2^30 | 1024 | 2^42 | 2^4 x 16 | 2048 | 2^22 | 2^8 x 8 |
| `sec128_fast` | 2560 | 3.2 | 2^30 | 1024 | 2^42 | 2^4 x 16 | 2048 | 2^22 | 2^16 x 4 |
| `sec128_lean` | 2560 | 3.2 | 2^30 | 1024 | 2^42 | 2^4 x 16 | 1024 | 2^41 | 2^6 x 11 |
| demo (`SignParams()`) | 1024 | 3.2 | 2^30 | 512 | 2^36 | 2^8 x 8 | 1024 | 2^38 | 2^8 x 8 |

`sec128_fast` has exactly the LWE instances of `sec128`; only the gadget of the bootstrapping key differs.

### 3.1 Estimator, every attack, with unlimited samples and with the samples actually published

| n | secret | error | samples | cheapest | log2 rop | block size | usvp | bdd | bdd_hybrid | bdd_mitm_hybrid | dual | dual_hybrid | dual_hybrid_ejk | dual_mitm_hybrid | bkw | arora-gb | core-SVP | used by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | binary | sigma 2^41 | 23,068,672 | dual_hybrid | 131.5 | 352 | 137.1 | 135.1 | 135.2 | 164.2 | 140.4 | 131.5 | 133.6 | 185.5 | 210.6 | inf | 105.4 | ring key of `sec128_lean` |
| 1024 | binary | sigma 2^41 | unlimited | dual_hybrid | 131.5 | 352 | 137.1 | 135.1 | 135.2 | 164.2 | 140.4 | 131.5 | 133.6 | 185.5 | 210.6 | inf | 105.4 | ring key of `sec128_lean` |
| 1024 | binary | sigma 2^42 | 40,960 | dual_hybrid | 136.7 | 371 | 143.1 | 140.9 | 141.0 | 171.1 | 146.7 | 136.7 | 139.2 | 196.9 | 210.1 | inf | 111.1 | small key of `sec128`, `sec128_fast`, `sec128_lean` |
| 1024 | binary | sigma 2^42 | unlimited | dual_hybrid | 136.7 | 371 | 143.1 | 140.9 | 141.0 | 171.1 | 146.7 | 136.7 | 139.2 | 196.9 | 210.6 | inf | 111.1 | small key of `sec128`, `sec128_fast`, `sec128_lean` |
| 2048 | binary | sigma 2^22 | 33,554,432 | dual_hybrid | 152.7 | 425 | 156.9 | 155.7 | 155.7 | 187.6 | 159.7 | 152.7 | 154.9 | 187.6 | 340.9 | inf | 125.8 | ring key of `sec128`, `sec128_fast` |
| 2048 | binary | sigma 2^22 | unlimited | dual_hybrid | 152.7 | 425 | 156.9 | 155.7 | 155.7 | 187.6 | 159.7 | 152.7 | 154.9 | 187.6 | 340.9 | inf | 125.8 | ring key of `sec128`, `sec128_fast` |
| 2560 | ternary | sigma 3.2 | 4,096 | bdd | 133.6 | 358 | 134.5 | 133.6 | 133.6 | 189.0 | 136.4 | 133.9 | 134.8 | 154.7 | 413.0 | inf | 104.8 | probe LWE of `sec128`, `sec128_fast`, `sec128_lean` |
| 2560 | ternary | sigma 3.2 | unlimited | bdd | 133.6 | 358 | 134.5 | 133.6 | 133.6 | 189.0 | 136.4 | 133.9 | 134.8 | 154.7 | 407.0 | inf | 104.8 | probe LWE of `sec128`, `sec128_fast`, `sec128_lean` |

Weakest instance: 133.6 bits for `sec128` and `sec128_fast` (the probe ciphertexts), 131.5 bits for
`sec128_lean` (the ring key). No attack timed out on these instances.

### 3.2 Noise analysis (model: `sign_noise_model` in `zkprobe/threshold/params.py`)

Unit = p / (2N). Average key weight n_s / 2; input noise taken as sigma x 8192 = 2^14.7 (sigma = 3.2 times
the largest norm of 4096 activations of 8 bits); score_max = 4096 x 127 x 128 = 66,584,576, for which
kappa = 129 and kappa x Delta x score_max = 0.99995 x p / 2.

| preset | rounding | key switch (noise, units) | input | total (units) | one sigma, share of score_max | band 2^-20 | 2^-40 | 2^-64 | 2^-128 | output noise sigma_br | margin (p/8) / sigma_br | log2 P(output wrong) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sec128` | 6.54 | 2^51.9, 0.92 | 7.5e-10 | 6.60 | 0.322 % | 1.70 % | 2.40 % | 3.04 % | 4.29 % | 2^40.7 | 1284218 | below -10^4 |
| `sec128_fast` | 6.54 | 2^51.9, 0.92 | 7.5e-10 | 6.60 | 0.322 % | 1.70 % | 2.40 % | 3.04 % | 4.29 % | 2^48.2 | 7094 | below -10^4 |
| `sec128_lean` | 6.54 | 2^51.9, 0.46 | 3.8e-10 | 6.55 | 0.640 % | 3.37 % | 4.77 % | 6.03 % | 8.53 % | 2^57.4 | 12.4 | -115 |
| `demo` | 4.63 | 2^48.7, 0.05 | 3.8e-10 | 4.63 | 0.452 % | 2.38 % | 3.37 % | 4.26 % | 6.02 % | 2^55.7 | 39.2 | -1115 |

The band columns give the distance r from a decision boundary (score -1/2, or +-score_max), as a share of
score_max, beyond which P(wrong bit) <= 2^-k by the bound exp(-(r N / sigma)^2 / 2).

### 3.3 Measured on the GPU

Each preset: fresh keys (seed 128), 2048 scores drawn uniformly outside 8 sigma of both boundaries, then 256
scores at each of 9 distances from the boundary (alternating sides), all through `tfhe_gpu` (key switch,
modulus switch, blind rotation, extraction) and decrypted with Alice's keys. "Switched phase" is the phase of
the modulus-switched ciphertext under the small key, compared with the exact scaled phase; "output noise" is
the distance of the decrypted output phase from +-p/8. The model column uses the weight of the key that was
drawn (486 of 1024 for the three 128-bit sets, which share the seed; 246 of 512 for the demo).

| preset | wrong bits, far sample | far sample starts at | switched phase: std measured / model (units), samples | mean (units) | largest abs (units) | key-switch noise measured / model | output noise measured / model | largest abs output noise / (p/8) | outputs not matching the switched phase | GPU identical to numpy |
|---|---|---|---|---|---|---|---|---|---|---|
| `sec128` | 0 of 2048 | 2.51 % of score_max | 6.545 / 6.436, 4352 | +0.135 | 22.5 | 2^51.95 / 2^51.87 (64 ciphertexts) | 2^40.69 / 2^40.71 | 3e-06 | 0 of 4352 | 2 of 2 |
| `sec128_fast` | 0 of 2048 | 2.51 % of score_max | 6.405 / 6.436, 4352 | +0.073 | 24.8 | 2^51.82 / 2^51.87 (64 ciphertexts) | 2^48.19 / 2^48.21 | 0.0005 | 0 of 4352 | 2 of 2 |
| `sec128_lean` | 0 of 2048 | 4.99 % of score_max | 6.322 / 6.387, 4352 | +0.202 | 25.9 | 2^51.87 / 2^51.87 (256 ciphertexts) | 2^57.38 / 2^57.37 | 0.29 | 0 of 4352 | 2 of 2 |
| `demo` | 0 of 2048 | 3.54 % of score_max | 4.496 / 4.537, 4352 | -0.012 | 17.6 | 2^48.73 / 2^48.71 (64 ciphertexts) | 2^55.75 / 2^55.71 | 0.096 | 0 of 4352 | 2 of 2 |

Errors near the boundary: wrong bits out of 256 at each distance (measured rate / model 0.5 erfc(k / sqrt 2)).

| distance (sigma of that set) | model rate | `sec128`: share of score_max, wrong (rate) | `sec128_fast`: share of score_max, wrong (rate) | `sec128_lean`: share of score_max, wrong (rate) | `demo`: share of score_max, wrong (rate) |
|---|---|---|---|---|---|
| 0.0 | 0.5000 | 0.000 %, 141 (0.551) | 0.000 %, 123 (0.480) | 0.000 %, 125 (0.488) | 0.000 %, 119 (0.465) |
| 0.5 | 0.3085 | 0.157 %, 70 (0.273) | 0.157 %, 90 (0.352) | 0.312 %, 68 (0.266) | 0.222 %, 74 (0.289) |
| 1.0 | 0.1587 | 0.314 %, 46 (0.180) | 0.314 %, 39 (0.152) | 0.624 %, 42 (0.164) | 0.443 %, 36 (0.141) |
| 1.5 | 0.0668 | 0.471 %, 14 (0.055) | 0.471 %, 17 (0.066) | 0.936 %, 14 (0.055) | 0.665 %, 9 (0.035) |
| 2.0 | 0.0228 | 0.629 %, 3 (0.012) | 0.629 %, 7 (0.027) | 1.248 %, 5 (0.020) | 0.886 %, 7 (0.027) |
| 3.0 | 0.0013 | 0.943 %, 0 (0.000) | 0.943 %, 2 (0.008) | 1.871 %, 0 (0.000) | 1.329 %, 1 (0.004) |
| 4.0 | 0.0000 | 1.257 %, 0 (0.000) | 1.257 %, 0 (0.000) | 2.495 %, 0 (0.000) | 1.772 %, 0 (0.000) |
| 5.0 | 0.0000 | 1.571 %, 0 (0.000) | 1.571 %, 0 (0.000) | 3.119 %, 0 (0.000) | 2.216 %, 0 (0.000) |
| 6.0 | 0.0000 | 1.886 %, 0 (0.000) | 1.886 %, 0 (0.000) | 3.743 %, 0 (0.000) | 2.659 %, 0 (0.000) |

Tail check on `sec128_fast` (same key switch and modulus switch as `sec128`, hence the same decision noise): 8192 more scores at each of three distances from the boundary, fresh keys with the same seed.

| distance (sigma) | share of score_max | wrong bits of 8192 | expected from the model |
|---|---|---|---|
| 2.5 | 0.786 % | 45 | 50.9 |
| 3.0 | 0.943 % | 11 | 11.1 |
| 3.5 | 1.100 % | 1 | 1.9 |

Over these 25088 ciphertexts: standard deviation of the switched phase 6.437 units (model 6.436), mean +0.184; key-switch noise 2^51.85 (model 2^51.87) with mean +0.087 unit on 128 ciphertexts; largest output noise 0.00061 of p/8; 0 outputs not matching the switched phase.


Not measured: failure rates below about 10^-4 (the bands of section 3.2 for 2^-20 and beyond are the model's),
and the wrap-around side at +-score_max (same formula by symmetry; the 2048 "far" scores stay 8 sigma away
from it).

### 3.4 Keys

| preset | bootstrapping key n_s x 2 levels x 2 x N x 8 bytes | key-switching key n x levels x (n_s + 1) x 8 bytes | key generation (numpy, s) | upload to the GPU (s) | numpy `eval_sign`, one bootstrap (s) |
|---|---|---|---|---|---|
| `sec128` | 536,870,912 (537 MB) | 335,872,000 (336 MB) | 18.2 | 0.6 | 13.1 |
| `sec128_fast` | 268,435,456 (268 MB) | 335,872,000 (336 MB) | 15.3 | 0.8 | 9.6 |
| `sec128_lean` | 369,098,752 (369 MB) | 335,872,000 (336 MB) | 13.6 | 0.6 | 9.3 |
| `demo` | 134,217,728 (134 MB) | 33,619,968 (34 MB) | 4.8 | 0.4 | 4.1 |

The key-switching key is held as two int64 halves in memory (twice the figure above). Both keys could be
halved by deriving the masks from a seed; not implemented. Key generation is single-threaded numpy on a shared
CPU.

## 4. Notes for the other modules

- Blind-rotation proof: n_s = 1024 in every set (no padding of the step axis). Levels: 8 (`sec128`, digits in
  [-128, 128] as in the demo), 4 (`sec128_fast`, digits in [-2^15, 2^15]: a range table of 2 x base = 2^17
  entries if the proof keeps its current layout), 11 (`sec128_lean`, digits in [-32, 32]; padded to 16 levels
  by the layout of an early blind-rotation proof, since removed). Key-switch digits: 2560 x 16 of them, in [-8, 8].
- Re-randomisation (section 2.d): n = 3072 for a comfortable margin, n = 2560 with ternary coefficients for
  the bare 128 bits.
- Probe ciphertexts: `lwe.preset("sec128")` is `standard` with an estimator-backed label. `sec128-wide`
  (n = 2048, sigma = 2^14, Delta = 2^37, 132.3 bits) fits the worst-case budget only for one token of 8-bit
  activations at d = 4096.
