# A sign bootstrap with a vector of plain LWE ciphertexts

On one NVIDIA A100-SXM4-80GB on 2026-12-16 UTC, the faster plain implementation
took **8.11 s for one bit**. The ring implementation with the same decision
band took **1.51 s**. Batching widened the gap. The plain version already
keeps the GPU busy multiplying a tall matrix for a single score.

[Raw timings, parameters and counts](lwe_vs_rlwe.json) ·
[Benchmark](bench_lwe_boot.py) · [NumPy and noise analysis](../zkprobe/threshold/lwe_boot.py) ·
[CuPy](../zkprobe/threshold/lwe_boot_gpu.py)

## Comparison

Both timing columns are measured end to end. The best batch is the
fastest **completed** batch per bit for each implementation. The larger
plain batches below have step measurements only. Sizes use decimal units.
GPU memory is the CuPy pool at the end of the single and best completed runs.

| Preset | Alone, s | Best completed, ms/bit (batch) | Full BSK, GB | Seeded BSK, MB | Output, bytes | Blind rotation field products | GPU GB, alone / batch | Padded witness entries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain `lwe1024` | 8.112 | 7,532 (8) | 111.887 | 109.158 | 8,200 | 28,643,164,160,000 | 1.35 / 3.26 | 2^37 |
| Plain `lwe2048` | 13.474 | 11,554 (8) | 137.573 | 67.142 | 16,392 | 35,218,740,215,808 | 1.57 / 3.46 | 2^36 |
| Ring `sec128_fast` | 1.505 | 8.40 (1024) | 0.268 | 134.218 | 16,392 | 178,257,920 | 0.94 / 3.47 | 2^25 |
| Ring `sec128_lean` | 1.503 | 9.29 (1024) | 0.369 | 184.549 | 8,200 | 201,326,592 | 1.07 / 3.96 | 2^26 |

All evaluations start with NumPy score ciphertexts and end with NumPy bit
ciphertexts. Key setup, score encryption and decryption are outside the
clock. Both use the same scale, key switch and modulus switch from
`tfhe_gpu.prepare_small_batch`. The ring BSK is resident. **Every plain
step includes generating a fresh GSW matrix on the GPU from the secrets**,
shared across that batch, packing it, forming the digits, GEMM and updating
the accumulator. This simulates streaming for a benchmark. An actual evaluator
would receive public rows or expand public masks with separately supplied
bodies. The measurement includes no transfer of such a key. The prototype
uses non-cryptographic RNGs and inherits the [TFHE caveats](../zkprobe/threshold/tfhe.py).

## Measurements

Python 3.12.3, CuPy 14.2.0, NumPy 2.1.2. All wall times use synchronized
streams. The GPU was checked with `nvidia-smi` before timing. The 58 GB
plain pool cap leaves room under 60 GB for libraries and the CUDA context.
Pool totals include cached blocks and uploaded keys, exclude the context and
are a memory proxy. For the maximum batch the script starts at an upper bound
from mandatory allocations and decrements by one on allocation failure.
Batches 209 and 210 respectively exceeded the cap. These limits apply to
one dense GEMM per step with all inputs resident.

### Plain LWE

Five warm-up steps followed by 21 consecutive steps. The three projected
columns cover the rotation alone.
Multiply the median by 1,024, then divide by the batch for amortized time.
Scaling, switching and the final download are included only in complete runs.

| Preset | Batch | Median step, ms | Projected rotation, s/batch | Projected s/bit | Projected bits/s | Pool, GB |
|---|---:|---:|---:|---:|---:|---:|
| `lwe1024` | 1 | 7.538 | 7.719 | 7.719 | 0.130 | 1.35 |
| | 8 | 51.520 | 52.756 | 6.595 | 0.152 | 3.25 |
| | 208 | 1,332.836 | 1,364.824 | 6.562 | 0.152 | 57.74 |
| `lwe2048` | 1 | 12.948 | 13.258 | 13.258 | 0.075 | 1.57 |
| | 8 | 90.326 | 92.493 | 11.562 | 0.086 | 3.46 |
| | 209 | 2,327.976 | 2,383.847 | 11.406 | 0.088 | 57.80 |

Complete runs used all 1,024 steps, one timed call per wall time, with score
magnitudes from 25% to 75% of 66,584,576 and input noise of standard
deviation 26,214.4. Each batch of eight reused the singleton as its first
input. The reduced case uses the `lwe1024` gadget and key switch with
T = n_acc = 256. Its accumulator is a correctness fixture with no security
claim. Both the switched bit and the plaintext sign were checked.

| Preset | Batch | Wall s | Correct | Decrypted ones | First score → bit |
|---|---:|---:|---:|---:|---|
| `lwe1024` | 1 | 8.112 | 1/1 | 0 | −36,189,729 → 0 |
| `lwe1024` | 8 | 57.408, 63.097 | 8/8 | 4 | −36,189,729 → 0 |
| `lwe2048` | 1 | 13.474 | 1/1 | 0 | −24,059,117 → 0 |
| `lwe2048` | 8 | 92.435 | 8/8 | 0 | −24,059,117 → 0 |
| Reduced | 128 | 8.690 | 128/128 | 63 | −21,807,629 → 0 |

Reduced output RMS error was 3.51 × 10^16 against a predicted 3.65 × 10^16.
The eight scores drawn for `lwe2048` happened to be negative. A separate
untimed full run on +33,292,288 returned 1. Both eight-input `lwe1024`
runs saw contention. The first overlapped a reduced check and the second
shared the GPU with another process (21% utilization at the start). The
comparison uses their mean. See `shared_batch8_lwe1024` and `batch8.lwe1024`
in the JSON. The reduced timing is a separate repeat. The step sweeps and
the other reported plain timings began with 0% utilization. A small test
process started near the end of the `lwe2048` singleton.

### Ring LWE

`bench_sign_params.py sign` used a warm-up at each batch and the mean of
three complete runs. The far sample of 1,024 scores per preset excludes
eight standard deviations around each boundary. Both had 0/1,024 wrong
and 0/1,024 disagreements with the switched phase. Every timed batch
passed decryption. The load check returned 0% before all six timings.

| Preset | Batch | Mean wall s | ms/bit | Pool, GB |
|---|---:|---:|---:|---:|
| `sec128_fast` | 1 | 1.505 | 1,505.18 | 0.94 |
| | 64 | 1.577 | 24.64 | 1.10 |
| | 1024 | 8.604 | 8.40 | 3.47 |
| `sec128_lean` | 1 | 1.503 | 1,502.93 | 1.07 |
| | 64 | 1.574 | 24.59 | 1.25 |
| | 1024 | 9.517 | 9.29 | 3.96 |

## Parameters and noise

All full sets use p = 2^64 − 2^32 + 1, ternary probe secret, Δ = 2^30,
binary small key, 16 levels of base 16 for key switching and binary
accumulator keys. The estimator source is [params_128.md](params_128.md),
with the default MATZOV model / rough core-SVP in bits. These are attack estimates.
The ring rows use the dimension-N LWE proxy. The unlimited-sample rows
cover the larger number of plain GSW samples.

| Instance | Dimension | σ | Default / core-SVP | Source row |
|---|---:|---:|---:|---|
| Probe, all | 2560 | 3.2 | 133.6 / 104.8 | §3.1 ternary, 4,096 samples |
| Small key, all | 1024 | 2^42 | 136.7 / 111.1 | §3.1 binary, 40,960 samples |
| Plain `lwe1024` | 1024 | 2^41 | 131.5 / 105.4 | §2.b binary, unlimited |
| Plain `lwe2048` | 2048 | 2^14 | 128.9 / 100.5 | §2.c binary LWE, unlimited |
| Ring `sec128_fast` | 2048 | 2^22 | 152.7 / 125.8 | §3.1 binary, 33,554,432 samples |
| Ring `sec128_lean` | 1024 | 2^41 | 131.5 / 105.4 | §3.1 binary, 23,068,672 samples |

Weakest default estimates in comparison-table order are **131.5, 128.9,
133.6 and 131.5 bits**. There is no matching estimator row for the
256-dimensional reduced accumulator or the smaller unit tests.

| Preset | T or N | Gadget base × levels | Output σ, model | (p/8) / σ |
|---|---:|---:|---:|---:|
| `lwe1024` | 2048 | 2^5 × 13 | 7.29 × 10^16 | 31.6 |
| `lwe2048` | 2048 | 2^16 × 4 | 8.98 × 10^11 | 2,567,849 |
| `sec128_fast` | 2048 | 2^16 × 4 | 3.25 × 10^14 | 7,094 |
| `sec128_lean` | 1024 | 2^6 × 11 | 1.87 × 10^17 | 12.4 |

The switched phase chooses the sign. At mean small-key weight 512 the
modeled 2^-128 decision band around zero and wrap is 4.29% of the bound
for both plain sets and fast, 8.53% for lean. Output noise can separately
flip that decision. Following one position through the permutations gives
one row of digits per step, with no extra factor T in variance. Even
bounding all digits by half the base, the rounded Gaussian model gives
log2 failure bounds of −226.06 and below −10^12 for plain 1024 and 2048.
These are modeled tails. The samples only check ordinary noise and signs
well outside the band.

## What is counted

Let w = n_acc + 1, L be the number of levels, m = wL. The plain BSK
has n_s m w field words and only n_s m bodies. The ring BSK has
4 n_s L N words, half bodies. The seeded column counts bodies plus one
32-byte seed for all masks, rounded to MB. This is an analytical storage
option. The plain construction puts all gadget offsets in the body,
giving row phases −s_i z_k g_j + e for mask columns and s_i g_j + e for
the body column. A public seed can reproduce the published masks directly.
Sharing the randomness for the errors would be unsafe. The common KSK
adds 335,872,000 bytes, held as two int64 arrays totaling 671,744,000 bytes.
Outputs contain w or N + 1 field words.

Products count a dense blind rotation, excluding key generation, switches
and extraction. Each plain step has T m w field products. Each digit is
at most 2^(b−1) in magnitude. For h-bit key limbs we require
m 2^(b−1) (2^h − 1) < 2^53, so every partial sum is exact in FP64.
The two presets use two 32-bit or three 22-bit limbs, respectively, packed
side by side in one GEMM. The field count treats that computation as one
modular dot per output entry, excluding limb padding and recomposition.
Ring key products alone are 4 n_s L N (33,554,432 fast, 46,137,344 lean).
The comparison table includes the GPU transforms and row sums. Per step,
the 2L forward and two inverse transforms cost (L+1) N log2 N butterfly
products, 2L N twists and 4N inverse scaling/untwist products. Row sums
add 2N high-limb products. A zero shift may skip a whole ring step.

### Proof feasibility

This is a count for a direct adaptation of the
[`pbsproof_c` witness](../zkprobe/pbsproof_c/__init__.py), per bit.
No proof ran. Unpadded digit counts alone are 27,944,550,400 and
17,188,257,792. Round w and L up separately to powers of two W and J.
Use a signed one-hot shift table and the same multiplicity table as the
ring proof. The digit, accumulator, shift and multiplicity blocks then
have n_s T W J, 2 n_s T W, 2 n_s T and 2 × base entries. Round their
combined size up once more to a power of two.

| Layout | D | ACC | MONO | MULT | Committed entries |
|---|---:|---:|---:|---:|---:|
| Plain 1024 | 2^36 | 2^33 | 2^22 | 64 | 2^37 |
| Plain 2048 | 2^35 | 2^34 | 2^22 | 131,072 | 2^36 |
| Ring demo | 2^23 | 2^21 | 2^20 | 512 | 2^24 |
| Ring fast | 2^24 | 2^23 | 2^22 | 131,072 | 2^25 |
| Ring lean | 2^25 | 2^22 | 2^21 | 128 | 2^26 |

The existing prover cannot handle this layout. Its update check uses
pointwise products with an NTT key and its extraction constraints assume
a ring mask. It would need a matrix-product check and a direct opening of
position zero. Even with those changes, the padded plain witnesses would
occupy 1 TiB and 512 GiB before encoding, far beyond the A100. At rate 1/8,
the codeword domains would be 2^40 and 2^39, beyond the 2^32 limit in
[`basefold.py`](../zkprobe/pcs/basefold.py). Splitting the commitment and
reworking the proof would be necessary. The often quoted 2^24 to 2^25
range covers demo and fast. Lean's 11 levels pad to 16 and require 2^26.

## Reproduction

From the repository root, run the first two commands on a CPU and the
first and third on the A100. The GPU test skips cleanly without CUDA.

```sh
python3 -m unittest discover -s tests -p test_lwe_boot.py -v
python3 tests/cuda/lwe_boot_host.py
python3 bench/bench_lwe_boot.py ring lwe1024 lwe2048 reduced batch8 positive
```

The NumPy tests compare 192 random toy signs against plaintext and
`tfhe.eval_sign` with the same switched inputs. They check output noise,
switched boundaries and exact products against Python integers. The GPU
test compares every word of the output with NumPy for both gadgets and
both CPU- and GPU-generated matrices.
