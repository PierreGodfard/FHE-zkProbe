# Parameters: lattice-estimator results, the 128-bit sets and their cost

Rewritten on 2026-12-15 (evening). The earlier version of this file held rule-of-thumb
estimates only. This version rests on three things that were actually run:

1. the lattice estimator on every LWE instance of the construction (`scripts/estimate_lwe.py`;
   raw output in `bench/params_128.json`, tables in `bench/params_128.md`);
2. a noise analysis of the sign bootstrap (`sign_noise_model` in `zkprobe/threshold/params.py`),
   compared with measurements on the GPU at each parameter set (`bench/params_128.md`, section 3);
3. timings at the 128-bit sets on the GPU (`bench/tfhe_batches.md`).

What is still an extrapolation, and what was not checked at all, is listed in section 7.

Modulus everywhere: p = 2^64 - 2^32 + 1 (ciphertext modulus = proof field).

## 1. Summary

| | demo (the code defaults) | `sec128` | `sec128_fast` | `sec128_lean` |
|---|---|---|---|---|
| probe ciphertexts: dimension n, secret, error | 1024, ternary, sigma 3.2 | 2560, ternary, sigma 3.2 | same | same |
| estimator | **54.5 bits** (block size 76) | 133.6 | 133.6 | 133.6 |
| small key: n_s, secret, sigma_ks | 512, binary, 2^36 | 1024, binary, 2^42 | same | same |
| estimator | **58.1 bits** (block size 93) | 136.7 | 136.7 | 136.7 |
| ring key: N, secret, sigma_bsk | 1024, binary, 2^38 | 2048, binary, 2^22 | same | 1024, binary, 2^41 |
| estimator | 117.7 bits | 152.7 | 152.7 | 131.5 |
| **weakest instance** | **54.5 bits** | **133.6 bits** | **133.6 bits** | **131.5 bits** |
| lowest core-SVP count over the three instances (0.292 x block size) | 23.1 | 104.8 | 104.8 | 104.8 |
| bootstrapping-key gadget (base, levels) | 2^8, 8 | 2^8, 8 | 2^16, 4 | 2^6, 11 |
| key-switch gadget (base, levels) | 2^8, 8 | 2^4, 16 | 2^4, 16 | 2^4, 16 |
| decision noise, one standard deviation (share of score_max) | 0.45 % | 0.32 % | 0.32 % | 0.64 % |
| band outside which the bit is wrong with probability <= 2^-40 | 3.4 % | 2.4 % | 2.4 % | 4.8 % |
| bootstrapping key / key-switching key | 134 MB / 34 MB | 537 MB / 336 MB | 268 MB / 336 MB | 369 MB / 336 MB |

"Bits" is log2 of the cost of the cheapest attack the estimator finds, in its default cost
model (section 2). The chain is as strong as its weakest instance, because the key-switching
key encrypts the probe key under the small key and the bootstrapping key encrypts the small
key under the ring key.

Three facts to keep in mind.

- **The demo parameters are broken, not merely weak.** 54.5 and 58.1 "bits" come with lattice
  block sizes 76 and 93, which are run in practice today (the core-SVP count gives 23 and 29
  bits). Every result elsewhere in the repository that uses `SignParams()` or
  `lwe.preset("demo")` is a functional demonstration only.
- **The `standard` probe preset (n = 2560, sigma = 3.2) is confirmed: 133.6 bits.** The earlier
  rule-of-thumb figure (about 128 to 136) holds. `wide-noise` (n = 2048, sigma = 2^13) gets 129.6.
- **N = 1024 can reach 128 bits but is not the cheap option.** At N = 1024 the ring key needs
  noise 2^41, and with that much noise the bootstrapping key needs 11 gadget levels instead of 8.
  N = 2048 needs so little noise (2^14 is enough for 128 bits) that 4 levels of base 2^16
  suffice. `sec128_fast` (N = 2048) then costs the same GPU time per bit as `sec128_lean`
  (N = 1024), measured, and has half its decision band. `sec128_lean` exists to show what
  N = 1024 costs.

## 2. What was estimated, and how

**Tools.** SageMath 10.7 (conda-forge, installed with micromamba; Ubuntu 24.04 has no
`sagemath` package) and https://github.com/malb/lattice-estimator at commit `67e4e7d`
(27 November 2026), on the GPU pod. Nothing was installed on the development machine.

**Distributions, read from the code.**

| instance | where | secret | error | samples published |
|---|---|---|---|---|
| probe ciphertexts, key S_big | `lwe.keygen`, `lwe.encrypt_probe` | uniform on {-1, 0, 1} | rounded Gaussian, sigma = 3.2, clipped at 6 sigma | d per probe (4096 here) |
| key-switching key, key s_small | `tfhe.keygen` | uniform on {0, 1} | rounded Gaussian sigma_ks | n x ks_levels |
| bootstrapping key and output bit, key Z | `tfhe.keygen` | uniform on {0, 1} | rounded Gaussian sigma_bsk | n_s x 2 x bsk_levels ring samples, each N coefficients |

The ring instance (Z_p[X]/(X^N + 1)) is estimated as plain LWE of dimension N, which is the
usual practice; no attack on these parameters is known to use the ring. The estimator was
given a discrete Gaussian of the same standard deviation as the rounded one, and unlimited
samples in the scans (the attacker's best case); the chosen sets were also run with the true
sample counts, which changed nothing.

**Attacks and cost model.** Every attack that `LWE.estimate` runs at that commit: primal
uSVP, primal BDD, primal hybrid with and without meet-in-the-middle, dual, the MATZOV dual
attack (which the estimator calls `dual_hybrid`), coded BKW and Arora-GB; plus the
Espitau-Joux-Kharchenko dual hybrid with and without meet-in-the-middle. Cost of lattice
reduction: the estimator's default (`RC.MATZOV`, classical), with the geometric series
assumption for the basis shape. For the parameter scans BKW was skipped (it costs 2^200 and
more on these instances and takes most of the estimator's running time); the final sets were
run with it. Arora-GB was given a time limit; it timed out on two instances of the scan (n = 3072
with sigma 3.2 and 2^10) and reported an infinite or astronomically large cost wherever it
finished, including on every instance of the sets (details in `bench/params_128.md`).

**How to read a figure.** "133.6 bits" means the cheapest of these attacks costs 2^133.6
operations in that model. This is the convention behind the usual "128-bit" parameter sets
(Kyber-512 gets 139.7 in the same model and 115.5 in the core-SVP count, by the estimator's
own documentation). The core-SVP count (`LWE.estimate.rough`), which keeps only
0.292 x block size and drops every lower-order term, gives 105 to 126 for the instances of our
sets; both are reported everywhere. Quantum cost models were not run.

For the binary-key instances of the 128-bit sets (the key-switching and ring rows of section 3)
the cheapest attack is the MATZOV dual attack; for the demo's binary instance (n_s = 512) it is
primal BDD. The MATZOV analysis has been
questioned in the literature (the independence heuristics behind dual-sieve attacks); if it is
discounted, the next attacks (the older dual hybrid, then primal BDD) cost 2 to 4 bits more on
those rows in the estimator's output, so the 128-bit conclusion does not depend on which view
is taken (the per-attack figures are in `bench/params_128.json`).

## 3. Estimator results

Tables give log2 of the cheapest attack (default model), then the core-SVP count after the
slash. Full per-attack output (cost, block size, dimension) is in `bench/params_128.json`.

### 3.1 Probe ciphertexts (ternary secret)

See `bench/params_128.md`, table a, for the full grid (n = 1024 to 3072, sigma = 3.2 to 2^42).
The rows that matter:

| n | sigma = 3.2 | 2^10 | 2^13 | 2^14 | 2^17 | 2^20 |
|---|---|---|---|---|---|---|
| 2048 | 105.7 / 76.2 | 122.2 / 93.4 | 129.6 / 101.1 | 132.3 / 103.7 | 140.7 / 112.9 | 150.5 / 123.0 |
| 2560 | **133.6 / 104.8** | 155.0 / 127.0 | 164.2 / 136.8 | 167.7 / 140.5 | 178.6 / 152.1 | 191.2 / 165.4 |

- n = 2560 with sigma = 3.2 (`standard`, now also `sec128`) is at 133.6 bits.
- n = 2048 needs sigma >= 2^13 (129.6 bits; 2^12 gives 127.1). n = 1024 with sigma = 3.2 (the
  demo) is at 54.5.
- How much noise the linear step can absorb. The proof needs the worst-case noise
  noise_max = d x x_bound x error_bound (error_bound = ceil(6 sigma)) to satisfy two strict
  inequalities, noise_max < Delta / 2 and Delta x (worst-case score) + noise_max < p / 2
  (`lwe.integer_bounds`; it reports a failure as `ok = False` with reasons, and raises only with
  `check=True`). At d = 4096 with 8-bit activations and one token this allows sigma up
  to 2^14, with Delta = 2^37 (for that preset the range inequality holds up to d = 4128 and
  fails from d = 4129); at d = 16384, up to 2^10; with sum pooling over 16 tokens
  up to 2^6 (Delta = 2^33; sigma = 4 already fits at Delta = 2^30), and at sigma = 3.2,
  Delta = 2^30 up to 51 summed tokens at d = 4096 (52 fail). (Powers of two of sigma, every
  figure from `lwe.integer_bounds`; tests/test_params_128.py does not recompute them.) So raising the
  noise buys a smaller dimension (2048 instead of 2560) only for the single-token probe:
  `lwe.preset("sec128-wide")`, n = 2048, sigma = 2^14, Delta = 2^37, 132.3 bits, checked by
  decrypting worst-case scores at d = 4096. It saves 20 % of the matrix and of the
  key-switching key; on the GPU the linear step itself hardly depends on n (section 6).
- If the score is only ever consumed by the sign bootstrap, much more input noise is tolerable:
  the noise e of the evaluated ciphertext adds std(e) x N / (Delta x score_max) units to the
  decision noise (section 4), and std(e) <= sigma x 2^13 at d = 4096 with 8-bit activations.
  With Delta = 2^30 and N = 2048 this stays below a tenth of a unit up to sigma = 2^28, so
  n = 1536 with sigma = 2^26 (129.0 bits) or 2^28 (136.1 bits) would do. n = 1024 needs
  sigma = 2^40 (133.0 bits; 2^38 gives 123.2), which adds about 2 units at N = 2048 with
  Delta = 2^37 (2^53 x 2048 / (p/2) = 2.0). Not pursued:
  Alice could then no longer decrypt a score, and the sets below keep one probe ciphertext
  format for both uses.

### 3.2 Small key (binary secret): noise needed for 128 bits

| n_s | smallest power-of-two sigma_ks with >= 128 bits | bits there | one step below |
|---|---|---|---|
| 630 | 2^51 | 132.3 / 108.4 | 124.6 at 2^50 |
| 700 | 2^49 | 130.3 / 105.9 | 123.6 at 2^48 |
| 742 | 2^48 | 130.7 / 105.9 | 124.4 at 2^47 |
| 800 | 2^47 | 133.8 / 108.9 | 127.5 at 2^46 |
| 850 | 2^45 | 129.1 / 104.0 | 123.6 at 2^44 |
| 900 | 2^44 | 130.8 / 105.2 | 125.4 at 2^43 |
| 1024 | 2^41 | 131.5 / 105.4 | 126.6 at 2^40 |

Each doubling of sigma adds 4 to 8 bits here. The demo small key (n_s = 512, sigma 2^36) is at
58.1 bits.

### 3.3 Ring key (binary secret, treated as LWE of dimension N)

| N | 128 bits needs sigma_bsk >= | bits there | scan |
|---|---|---|---|
| 1024 | 2^41 | 131.5 / 105.4 | 2^38: 117.7 (the demo), 2^40: 126.6, 2^42: 136.7, 2^44: 148.4 |
| 2048 | 2^14 | 128.9 / 100.5 | 2^13: 126.3, 2^16: 134.2, 2^19: 142.8, 2^22: 152.7 |

### 3.4 Small secret and small error with m = n samples (re-randomisation)

The instance behind "add a small random combination of public encryptions of zero": dimension
n, secret and error both uniform binary or both uniform ternary, exactly n samples.

| n | binary | ternary |
|---|---|---|
| 1024 | 51.9 / 20.1 | 53.0 / 21.3 |
| 2048 | 100.2 / 70.0 | 102.5 / 72.7 |
| 2560 | 125.6 / 96.4 | 129.4 / 100.5 |
| 3072 | 152.1 / 124.1 | 157.3 / 129.1 |
| 4096 | 208.0 / 182.0 | 215.5 / 189.7 |

So 128 bits needs n = 2560 with ternary coefficients (129.4, no margin) or n = 3072 (binary or
ternary, more than 150).

## 4. Noise analysis of the sign bootstrap

Notation: unit = p / (2N), the step of the modulus switch. All standard deviations below are
those of `sign_noise_model`; the "measured" column of section 5 checks them.

**Where the bit is decided.** After scaling, the score s sits at angle s / score_max of the
half circle p / 2, that is at (s + 1/2) x N / score_max units from the decision boundary. The bit
is the sign of the modulus-switched phase, which equals that ideal phase plus three errors:

| term | standard deviation, in units | `sec128` | `sec128_lean` | demo |
|---|---|---|---|---|
| rounding of the n_s + 1 coordinates (h + 1 uniforms on [-1/2, 1/2], h = weight of the small key) | sqrt((n_s / 2 + 1) / 12) | 6.54 | 6.54 | 4.63 |
| key switch: sum of n x ks_levels products digit x key error | sigma_ks x sqrt(n x sum_j E[d_j^2]) x 2N / p | 0.92 | 0.46 | 0.05 |
| input noise e of the probe ciphertext | kappa x std(e) x 2N / p | < 10^-6 | < 10^-6 | < 10^-6 |
| total | | 6.60 | 6.55 | 4.63 |
| total, as a share of score_max (divide by N) | | 0.32 % | 0.64 % | 0.45 % |

For the exact signed decomposition in base B, a digit is uniform on [-B/2, B/2), so
E[d^2] = B^2 / 12 + 1/6 per level.

**Why the key-switch gadget had to change.** Security of the small key now needs
sigma_ks = 2^42 instead of 2^36. With the demo gadget (base 2^8, 8 levels) the key-switch noise
would be 2^42 x sqrt(2560 x 8 x 2^16 / 12) = 2^55.4, i.e. 10.3 units at N = 2048: larger than
the rounding term, total 12.2 units, band nearly doubled. Base 2^4 with 16 levels gives
2^51.9 = 0.92 units for twice the key-switching key (336 MB instead of 168 MB). The
decomposition stays exact (4 x 16 = 64 bits), so the proof of the key switch only sees more,
smaller digits.

**Band and failure probability.** Uniform and Gaussian variables are sub-Gaussian with their
own variance, so for a score at distance r x score_max from a boundary (score -1/2, or the
wrap-around at +-score_max):

    P(wrong bit) ~ 0.5 erfc(r N / (sigma sqrt 2))  <=  exp(-(r N / sigma)^2 / 2),   sigma = total above.

There is no band with zero error, only a rate that falls as a Gaussian tail. Margins r for
given failure bounds (average key weight; r is a share of score_max):

| failure probability <= | `sec128`, `sec128_fast` | `sec128_lean` | demo |
|---|---|---|---|
| 2^-20 | 1.70 % | 3.37 % | 2.38 % |
| 2^-40 | 2.40 % | 4.77 % | 3.37 % |
| 2^-64 | 3.04 % | 6.03 % | 4.26 % |
| 2^-128 | 4.29 % | 8.53 % | 6.02 % |

At d = 4096 with 8-bit activations and weights, score_max = 4096 x 127 x 128 = 66,584,576, so
the 2^-40 band of `sec128` is +-1.6 million score units. The band is relative to the proven
bound score_max, not to typical scores; this is the known weakness of the single-bootstrap
design ([LIMITATIONS.md](LIMITATIONS.md), section 1.4) and the 128-bit sets do not change it: they make it
29 % narrower than the demo at N = 2048 and 42 % wider at N = 1024.

The heuristic in this bound is the independence and uniformity of the rounding errors and of
the digits (they are functions of a ciphertext mask that is uniform). The measured standard
deviations agree with the model within 2 % (section 5), and the error rates at 2.5, 3 and 3.5
standard deviations, measured on 8192 scores each, are 45, 11 and 1 against 50.9, 11.1 and 1.9
expected. A second, smaller effect is measurable: the digits have mean -1/2, so for a fixed
key-switching key the key-switch error has a fixed offset (standard deviation over keys:
sigma_ks x sqrt(n x (ks_levels - 1)) / 2, i.e. 0.096 unit for `sec128`). For the key used in the
measurements it is +0.105 unit, computed from the key; the mean measured over 25,088
ciphertexts is +0.18 unit, with a standard error of 0.04. It shifts the threshold by 0.005 % of
score_max and is ignored in the bands above.

**Both boundaries, the guard margin, and what the bands are not.** The table above is a model
figure at the AVERAGE key weight n_s/2 and with the average digit norm of uniform digits; it is
a rate per boundary, not a universal bound for the chain. Corrections (from an external review):

- *Two boundaries.* The bit is also wrong near the wrap-around at +-score_max. With score_max
  equal to the worst-case score, kappa = floor((p/2) / (Delta score_max)) puts +score_max only
  0.125 unit (N = 2048; 0.062 at N = 1024) from the wrap, against about 6.6 units of noise: a
  bit wrong about half the time there (`threshold.params.boundary_distances`; a toy bootstrap
  in tests/test_params_128.py is wrong 24 times in 48 at the wrap). `chain_c`'s verifier now
  refuses such a score_max: it requires every admissible score, after the worst input noise
  d x 2^(act_bits-1) x error_bound, to sit at least sqrt(2 x 40 ln 2) conservative standard
  deviations from the wrap (`params.wrap_guard`; `params.guarded_score_max` gives a passing
  value: 1.035 x the worst-case score for `sec128` and `sec128_fast`, 1.072 x for `sec128_lean`
  at d = 4096). The distances are computed from the kappa and the shift the bootstrap actually
  applies (so a custom shift or `center_rounding=False`, which moves every position by half a
  unit, is accounted for) and rounded down. The guard concerns the wrap only: nothing forces
  individual scores away from the threshold, where scores 0 and -1 sit about half a score step
  from the cut, so the threshold keeps its error band.
- *Key and digit variability.* `params.decision_sigma_bound` replaces the average key weight by
  n_s (any binary key) and the digit second moments by the largest square a canonical key-switch
  digit can take (the KSK errors are independent of the digits, so conditional on the digits the
  key-switch noise is Gaussian with variance sigma_ks^2 sum d^2): 9.38 units instead of 6.60 for
  `sec128`/`sec128_fast` (9.28 instead of 6.55 for `sec128_lean`), i.e. a 2^-40 margin of
  3.41 % of score_max instead of 2.40 % (6.75 % instead of 4.77 %). The rounding term keeps the
  standard TFHE heuristic (independent uniform rounding errors); this is a model, not a theorem.
- *The per-score accuracy figure* is `params.decision_error_bound(params, score_max, s,
  input_noise, worst_digits=True)`: P(wrong bit) <= exp(-(D_thr/sigma)^2/2) +
  exp(-(D_wrap/sigma)^2/2) + P(output), with D_thr and D_wrap the distances (units of p/(2N)) to
  the threshold and to the wrap after the worst input noise, sigma the conservative bound above,
  and P(output) = exp(-(m1/sigma_out)^2/2) + exp(-(m2/sigma_out)^2/2) the output-decryption
  failure below, with both periodic boundaries (m1 = p/out_scale_div to the decoding boundary,
  m2 = p/2 - m1 to the far one). One mode applies to every term: "worst-digit" (the default:
  largest canonical digits for both the key-switch and the blind-rotation noise) or "typical"
  (`worst_digits=False`: average digits of a uniform input for both, an estimate rather than a
  bound for chosen inputs). The routine returns log2 values (`log2_total` and one per term,
  rounded up) so that a tiny probability is never reported as 0. All terms are conditional on
  the rounding heuristic and on the independence of the key errors from the digits, a modelling
  assumption when inputs may be chosen after the keys are public; a norm envelope on the digits
  does not prove that the noise of an adaptively chosen input is Gaussian. Example (d = 4096,
  input noise bound 10,485,760, s = score_max / 2): `sec128_lean` at score_max = 71,400,904
  gives P(output) = 2^-36.7 in worst-digit mode and 2^-110.1 in typical mode.
- *Decision and output failures are separate events.* The 2^-128 decision row does not certify
  `sec128_lean`: its output decryption alone is at 2^-115 in the model with average digits (12.35
  sigma). The blind-rotation proof admits SOME in-range digits at each CMux (ties at +-B_g/2,
  and the 66-bit lean gadget admits congruent lifts), so the prover influences the output noise;
  with every digit at the largest admissible magnitude B_g/2 (a loose upper bound on that
  influence) the lean output margin falls to 6.8 sigma, a modelled failure of about 2^-38 per
  bit. `sec128` and `sec128_fast` keep margins of 7.4 x 10^5 and 4096 sigma under the same
  worst case.
- *What the measurements show.* The counts at 2.5, 3 and 3.5 standard deviations check the model
  near 10^-4, not a 2^-40 tail; they were taken with fresh encryptions, the ordinary signed
  gadget of `tfhe.signed_decompose` and one selected key, not with the chain's canonical
  decomposition. The rule-of-thumb figures of this file are extrapolations of the model.

**Output noise: why N = 1024 needs more levels.** Each of the n_s steps adds 2 x bsk_levels x N
products digit x key error, so the output bit ciphertext carries

    sigma_br = sigma_bsk x sqrt(n_s x 2N x sum_j E[d_j^2]),

and the bit decrypts wrongly, whatever the score, if this noise exceeds p / 8 = 2^61.

| | sigma_bsk | gadget | sigma_br | margin p / 8 over sigma_br | failure probability |
|---|---|---|---|---|---|
| demo | 2^38 | 2^8 x 8 | 2^55.7 | 39 sigma | below 2^-1000 |
| N = 1024 at 128 bits, demo gadget | 2^41 | 2^8 x 8 | 2^59.2 | 3.5 sigma | 2^-12: unusable |
| `sec128_lean` | 2^41 | 2^6 x 11 | 2^57.4 | 12.4 sigma | 2^-115 |
| `sec128` | 2^22 | 2^8 x 8 | 2^40.7 | 10^6 sigma | none |
| `sec128_fast` | 2^22 | 2^16 x 4 | 2^48.2 | 7000 sigma | none |

At N = 2048 the estimator asks for sigma_bsk >= 2^14 only; 2^22 was chosen because noise is
free there (it buys 152.7 bits) and still leaves room for 4 levels. Three levels of base 2^22
would also decrypt (sigma_br = 2^53.7) but the digits would be 23-bit, a large range-check
table for the proof; not offered as a preset.

**Assumption on keys.** For one decision bit the keys form a chain (the bootstrapping key
encrypts s_small under Z, the key-switching key encrypts S_big under s_small), so the usual
hybrid argument applies and no circular-security assumption is needed. The any-token OR tree
(`zkprobe/threshold/any_token.py`) adds a key-switching key from Z to s_small, which closes a
cycle: there, circular security is assumed, as in every programmable-bootstrapping deployment.

## 5. The three sets

`zkprobe/threshold/params.py`: `sign_preset("sec128")`, `"sec128_fast"`, `"sec128_lean"`
(`SIGN_PRESETS`); probe ciphertexts: `lwe.preset("sec128")`. The class defaults (`SignParams()`,
the demo) are unchanged.

| preset | n | n_s | sigma_ks | KS gadget | N | sigma_bsk | BSK gadget |
|---|---|---|---|---|---|---|---|
| `sec128` | 2560 | 1024 | 2^42 | 2^4 x 16 | 2048 | 2^22 | 2^8 x 8 |
| `sec128_fast` | 2560 | 1024 | 2^42 | 2^4 x 16 | 2048 | 2^22 | 2^16 x 4 |
| `sec128_lean` | 2560 | 1024 | 2^42 | 2^4 x 16 | 1024 | 2^41 | 2^6 x 11 |

n_s = 1024 everywhere: it is a power of two, so the step tables of the blind-rotation proof
need no padding, and the alternatives (n_s = 742 to 900 with more noise) save at most 28 % of
the bootstrap time while widening the band.

**Security, per instance, with the real sample counts** (all attacks including BKW; full table in
`bench/params_128.md`, section 3):

| instance | samples | cheapest attack | bits | block size | core-SVP |
|---|---|---|---|---|---|
| probe LWE, n = 2560, ternary, sigma 3.2 | unlimited, and 4096 | primal BDD | 133.6 | 358 | 104.8 |
| small key, n_s = 1024, binary, sigma 2^42 | unlimited, and 40,960 | MATZOV dual | 136.7 | 371 | 111.1 |
| ring key, N = 2048, binary, sigma 2^22 | unlimited, and 2^25 | MATZOV dual | 152.7 | 425 | 125.8 |
| ring key, N = 1024, binary, sigma 2^41 | unlimited, and 2^24.5 | MATZOV dual | 131.5 | 352 | 105.4 |

**Measured on the GPU** (one A100, 4352 encrypted scores per set, score_max = 66,584,576; details
and near-threshold tables in `bench/params_128.md`):

| | `sec128` | `sec128_fast` | `sec128_lean` | demo |
|---|---|---|---|---|
| wrong bits among 2048 scores outside 8 sigma of the boundaries | 0 | 0 | 0 | 0 |
| decision noise, measured / model for that key (units) | 6.55 / 6.44 | 6.41 / 6.44 | 6.32 / 6.39 | 4.50 / 4.54 |
| error rate at 1 sigma from the boundary, measured / model | 0.180 / 0.159 | 0.152 / 0.159 | 0.164 / 0.159 | 0.141 / 0.159 |
| largest offset with an observed error (256 scores per offset) | 2 sigma (0.63 %) | 3 sigma (0.94 %) | 2 sigma (1.25 %) | 3 sigma (1.33 %) |
| key-switch noise, measured / model | 2^51.95 / 2^51.87 | 2^51.82 / 2^51.87 | 2^51.87 / 2^51.87 | 2^48.73 / 2^48.71 |
| output noise, measured / model | 2^40.69 / 2^40.71 | 2^48.19 / 2^48.21 | 2^57.38 / 2^57.37 | 2^55.75 / 2^55.71 |
| largest output noise seen, share of p / 8 | 3 x 10^-6 | 0.0005 | 0.29 | 0.10 |
| GPU output identical to the numpy reference | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| key generation (numpy, one shared core) | 18 s | 15 s | 14 s | 5 s |

(The small key drawn for the 128-bit runs has weight 486 instead of the average 512, hence a
model value of 6.44 instead of 6.60; the demo key has weight 246 of 512. A further run of
`sec128_fast`, which has the key switch and modulus switch of `sec128`, with 8192 scores at each
of 2.5, 3 and 3.5 standard deviations gave 45, 11 and 1 wrong bits against 50.9, 11.1 and 1.9
expected, and a standard deviation of 6.437 units against 6.436 over 25,088 ciphertexts.)

## 6. Measured cost of the 128-bit sets

All on the rented pod (one A100-SXM4-80GB, shared with other jobs at the time; the saturated
GPU figures are good to about 15 %, see `bench/tfhe_batches.md`, "Shared machine").

### 6.1 Sign bootstrap (`tfhe_gpu.eval_sign_batch_gpu`, numpy ciphertexts in and out)

| | demo | `sec128` | `sec128_fast` | `sec128_lean` |
|---|---|---|---|---|
| one bootstrap alone | 0.70 s | 1.48 s | 1.46 s | 1.41 s |
| per bootstrap in a batch of 64 | 11.4 ms | 24.5 ms | 24.9 ms | 23.2 ms |
| per bootstrap, saturated GPU (batch 256 to 1024) | 3.5 ms | 13.9 to 15.7 ms | 8.9 to 10.7 ms | 9.2 to 9.8 ms |
| bootstraps per second on one A100 | 289 | 64 to 72 | 94 to 113 | 102 to 109 |
| largest batch under an 11.5 GiB memory cap | 4096 | 2048 | 4096 | 2048 |
| numpy, one shared core, one bootstrap | 4.1 s | 13.1 s | 9.6 s | 9.3 s |

A single bootstrap is 512 or 1024 sequential steps at about 1.4 ms of launch overhead each, so
it costs the same as a batch of 64. The cost of a decision bit is the saturated figure: 128-bit
security multiplies it by 4.0 with the demo gadget (`sec128`) and by 2.6 to 2.7 with the cheaper
gadgets. The earlier extrapolation of this file (4.4 times, about 15 ms) was close for `sec128`.

### 6.2 Linear step (encrypted score and its proof), per activation vector, d = 4096

| n | Bob: evaluation | Bob: proof | Alice: verification on a GPU (benchmark entry point, without the statement-context check) | proof |
|---|---|---|---|---|
| 1024 (demo) | 1.6 ms | 9.2 to 9.5 ms | 14.8 to 14.9 ms | 592 bytes |
| 2048 (`sec128-wide`) | 1.6 to 1.7 ms | 9.7 to 10.7 ms | 15.4 to 15.6 ms | 592 bytes |
| 2560 (`sec128`) | 1.6 ms | 9.7 to 10.1 ms | 15.3 to 15.5 ms | 592 bytes |

(d = 16384, n = 2560: 1.6 ms, 10.2 to 12.3 ms, 16.9 to 17.0 ms, 688 bytes.) The linear step is
insensitive to the security level on the GPU; only the matrix A grows (84 MB instead of 34 MB at
d = 4096) and the CPU paths, which recompute a vector in O(d n) (`bench/prover_gpu.md`). The
prover has no batched entry point: 16, 64 or 256 vectors were timed as a loop and cost 16, 64
or 256 times one vector, within 10 %.

### 6.3 Keys (Alice, once)

| | demo | `sec128` | `sec128_fast` | `sec128_lean` |
|---|---|---|---|---|
| bootstrapping key | 134 MB | 537 MB | 268 MB | 369 MB |
| key-switching key | 34 MB | 336 MB | 336 MB | 336 MB |
| key generation, numpy, one shared core | 4 to 5 s | 18 s | 10 to 15 s | 14 s |

### 6.4 The price of 128 bits, in one place

- Probe ciphertexts and linear step: dimension 2560 instead of 1024; no measurable change on the
  GPU.
- Decision bit: 2.6 to 4 times the GPU time per bit, 2 to 4 times the bootstrapping key, 10 times
  the key-switching key (larger input dimension, twice the levels, twice the small dimension).
- Decision band: 29 % narrower with N = 2048, 42 % wider with N = 1024.
- Proof of the bootstrap: twice the steps (1024 instead of 512) and, for `sec128`, twice the ring
  degree; `sec128_fast` halves the number of digit polynomials per step (4 levels instead of 8)
  at the price of 17-bit digits to range-check. Measured figures, if any, are in
  `bench/pbsproof_*.md`.

## 7. What is not established

- **Model, not proof.** "Bits" are outputs of the estimator's cost model for known attacks, with
  its heuristics. The core-SVP counts of the instances of the sets are 105 to 126. No quantum
  model was run. Sigmas were scanned on powers of two only.
- **Ring structure and the special modulus** are not used by any attack in the estimator; the
  ring instance is treated as LWE of dimension N. p is a prime for which X^N + 1 splits
  completely, which is the normal NTT-friendly setting.
- **Randomness.** `lwe.keygen` and `tfhe.keygen` draw secrets, errors and masks from a numpy
  generator, which is not cryptographic, and round a floating-point Gaussian. The estimates
  assume proper samplers.
- **Not circuit private, IND-CPA only.** Unchanged by the parameters: the output ciphertext
  depends deterministically on the input, and acting on the bit of an unproven ciphertext is
  a key-recovery oracle (`zkprobe/threshold/tfhe.py`, security caveats).
- **The band** (section 4) is a Gaussian-tail statement under an independence heuristic, checked
  empirically only down to rates of about 10^-4 (1 error in 8192 at 3.5 standard deviations).
- **score_max** must be a proven bound; a score outside +-score_max flips the bit silently, and
  one inside but within the guard margin of +-score_max is misjudged like a score near 0
  (section 4: `params.guarded_score_max`, enforced by `chain_c`).
- **Timings** were taken on a GPU and a CPU shared with other jobs (two passes, the faster one
  reported, about 15 % uncertainty at saturation); nothing was measured on an idle machine or on
  several GPUs. A set with N = 4096, which would halve the band of `sec128` again, was not built.
- **Proof at the 128-bit sets.** Whether the blind-rotation proof was run at these sets is
  reported in `bench/chain_c.md` and `bench/pbsproof_batched.md`, not here. The estimates of the
  earlier version of this file (about 4 times the demo prover time for 1024 steps at N = 2048)
  were extrapolations and are superseded by whatever those files measure.
