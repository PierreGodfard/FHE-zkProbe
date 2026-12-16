# Simple zk-probe (Bob knows the weights): measured baseline, and what the FHE probe costs on top

Measured on 15 December 2026 between 21:09 and 21:18 UTC (the same as UK time), after that evening's review fixes.
Code: `zkprobe/simple_probe.py`. Benchmark: `bench/bench_simple_probe.py`. Raw numbers: `bench/simple_probe.json`. Tests: `tests/test_simple_probe.py` (31 test functions; all pass on the pod, where the GPU test runs, and on the workstation, where it is skipped).

## What changed in this file

- **The one-bit mode now hides the score, and that mode is measured.** `prove_bit_zk` / `verify_bit_zk` reveal the decision bit and nothing else about the score or the activations. For one 4,096-dimensional vector it costs Bob 22.6 ms on one CPU core, Alice 13.9 ms, and 230,688 bytes of proof.
- **The earlier estimate is replaced.** The previous version estimated, from another module, that hiding would add about 13 ms, 7 ms and 115 kB to the transparent bit proof. Measured against the transparent proof in the same run: +6.9 ms for Bob, +3.5 ms for Alice, and +223,320 bytes. The size estimate was half the real figure: two hiding openings are needed (the committed bits and the mask polynomial of the sumcheck), about 115 kB each.
- **Every mode was timed again**, in the same runs, on three setups. The old figures appear only under "Previous numbers".
- **The bit modes have a GPU measurement.** On the GPU machine the zero-knowledge prover for one vector takes 32.1 ms with the GPU and 48.8 ms without. That is still slower than the workstation's CPU core (22.6 ms), because 20 ms of the GPU figure is commitment and opening work on the host CPU. With 256 vectors in one proof the GPU prover takes 137.2 ms against 1315.3 ms on the same machine's CPU.

## The three modes

| Mode | Functions | Alice learns | Use |
|---|---|---|---|
| score | `prove_score` / `verify_score` | the score, and what a transparent sumcheck leaks about the activations | baseline for the FHE linear step |
| bit, transparent | `prove_bit` / `verify_bit` | the bit, and also the score (the first round message sums to it) and the bit table | cost baseline only; hides nothing |
| bit, zero-knowledge | `prove_bit_zk` / `verify_bit_zk` | the bit | the plain zk-probe with a one-bit output |

In all three the weights w (8-bit) and the constant c (threshold t = -c) are public, the activations are a virtual polynomial, and the proof ends in one evaluation claim that the proof of inference must discharge. No timing below includes the proof of inference.

### What the zero-knowledge mode proves, and what it shows Alice

- **Statement.** For the activation table X behind the returned claim, bit_t = [<w, X_t> + c >= 0] for each of the T vectors, provided the entries of X are signed 8-bit integers.
- **How.** Bob commits, with the hiding Ligero commitment, to the K low bits of each shifted score S_t + 2^K (K = 27 at d = 4,096, 26 at d = 3,584); the top bit is the public bit. One masked sumcheck of 13 rounds proves three things at once: every committed cell is 0 or 1, the weighted sum of the cells equals <w, X_t> + c + (1 - bit_t) 2^K, and the padding cells are zero. The inner product never appears as a value.
- **Integers, not residues.** The public bound B = d * 128 * 128 + |c| satisfies B < 2^K and 2^(K+1) <= 2^63 < p, so the field equation between a K-bit integer and the score cannot hide a multiple of p. The argument is written out in the module docstring.
- **What the proof contains.** Two Merkle roots, the sum Q of the mask polynomial, the masked round messages, three field elements (the masked evaluation y of the activation polynomial, the masked evaluation of the bit table, q(r)) and two hiding openings. The round messages and the three field elements are uniform or determined by the others; the roots and the openings are covered by the hiding argument of the commitment scheme. The docstring lists every item with its reason. A test runs the simulator for the sumcheck layer and shows that every simulated view is produced by the honest prover for two different activation tables with the same bits.
- **Not proven by this module.** (1) The 8-bit range of the activations: with out-of-range activations the accepted bit can be wrong (a test demonstrates it). In the full protocol the range comes from the proof of inference; a zero-knowledge range proof of a committed table is not built. (2) The binding of the activations: the caller must bind the masked activation polynomial [X | R] before the proof and discharge the returned claim. `MaskedActivations` is a stand-in that does both with a hiding commitment; its cost is given separately below.
- **Zero knowledge** is honest-verifier, in the random-oracle model, and relies on the hiding property of `pcs/ligero_zk.py`, which is the textbook argument and not proven for that code.

## Results for one activation vector

Times in ms: best of the repetitions, median in brackets.

| d | mode | prover, workstation CPU | prover, pod CPU | prover, pod GPU | verifier, workstation CPU | verifier, pod CPU | proof bytes |
|---|---|---|---|---|---|---|---|
| 4096 | score | 7.4 (7.5) | 18.0 (18.1) | 2.5 (2.5) | 4.2 (4.3) | 10.7 (10.7) | 592 |
| 4096 | bit, transparent | 15.8 (16.1) | 38.6 (39.1) | 23.3 (24.9) | 10.4 (10.5) | 26.4 (26.6) | 7,368 |
| 4096 | bit, zero-knowledge | 22.6 (24.1) | 48.8 (54.7) | 32.1 (32.4) | 13.9 (14.1) | 29.5 (29.6) | 230,688 |
| 3584 | score | 7.5 (7.6) | 18.0 (18.0) | 2.6 (2.8) | 4.2 (4.2) | 10.7 (10.8) | 592 |
| 3584 | bit, transparent | 15.9 (16.0) | 38.9 (39.5) | 23.4 (23.6) | 10.6 (10.7) | 26.4 (26.6) | 7,368 |
| 3584 | bit, zero-knowledge | 23.5 (23.8) | 49.0 (49.2) | 32.2 (32.5) | 14.1 (14.4) | 29.5 (29.6) | 230,688 |

**Setups.**

- *Workstation CPU*: AMD Ryzen 9 8945HX with Radeon Graphics, python 3.14.4, numpy 2.3.5, one process, numpy on one thread. Load average 2.93 to 3.74 on 32 threads (other jobs were running). 15 repetitions.
- *Pod CPU*: AMD EPYC 7742 64-Core Processor (the GPU machine), python 3.12.3, numpy 2.1.2, same code, one thread. Load average about 20 on 128 threads. 9 repetitions. One core of this machine is about 2.1 to 2.6 times slower than one core of the workstation on this code.
- *Pod GPU*: one A100 80 GB, shared with other jobs. The activation-side sumcheck runs on the CUDA kernels of `zkprobe/cuda`, with the tables already on the device; commitments, openings, hashing and the small bit-side sumcheck stay on the pod CPU. 80 repetitions after a warm-up call, CuPy memory pool capped at 4 GB. See "GPU runs" for how the shared GPU was handled.
- The verifier always runs on a CPU. Proofs of the score and transparent bit modes are byte-identical across the three setups (checked by digest); zero-knowledge proofs are randomised, so each was checked by the verifier instead.

**Reading.**

- Hiding the score costs Bob 6.9 ms and Alice 3.5 ms more than the transparent bit proof on the workstation, and multiplies the proof size by 31.
- Against the score proof, the zero-knowledge bit proof is 3.1 times slower for Bob, 3.3 times slower for Alice and 390 times larger.
- d = 3,584 (the Gemma 2 9B layer) costs the same as d = 4,096: both are padded to 4,096.
- On the pod, the GPU takes the zero-knowledge prover from 48.8 ms to 32.1 ms. That is still slower than the workstation CPU (22.6 ms), because 20.0 ms of the 32.1 ms are commitments and openings computed on the pod's slower CPU.

## Proof size by part (d = 4,096; identical at d = 3,584)

| mode | total | parts |
|---|---|---|
| score | 592 | sumcheck rounds 576; y 16 |
| bit, transparent | 7,368 | commitment 40; inner-product rounds 576; bit-check rounds 320; y, yb 32; opening of the bit table 6400 |
| bit, zero-knowledge | 230,688 | commitment roots 64; Q, y, yb, q(r) 64; sumcheck rounds 720; opening of the bit table 115,952; opening of q 113,888 |

- The zero-knowledge proof is two masked-Ligero openings. Each holds 241 opened columns with their salts and Merkle paths; the paths alone are 77,120 and 84,832 bytes.
- The committed bit table has 64 cells: 32 for the 27 bits and their padding, and 32 random cells that mask its one evaluation. The mask polynomial has 33 coefficients in the extension field.
- Not done: putting both tables in one commitment with one opening would save about half. A commitment scheme with shorter openings would save more.

## Where the zero-knowledge prover's time goes (d = 4,096)

Minimum of each phase over the repetitions, in ms.

| phase | workstation CPU | pod CPU | pod GPU |
|---|---|---|---|
| statement, scores, bit decomposition | 0.10 | 0.11 | 0.38 |
| hiding commitment to the bit table | 2.66 | 5.23 | 5.21 |
| hiding commitment to the mask polynomial q | 3.73 | 7.46 | 7.43 |
| tables, challenges and the 13 masked sumcheck rounds | 12.16 | 28.35 | 11.35 |
| opening of the bit table | 2.12 | 4.44 | 4.38 |
| opening of q(r) | 1.52 | 3.00 | 2.96 |
| sum of the minima | 22.3 | 48.6 | 31.7 |

- The sumcheck phase covers the activation part (two tables of 4,096 cells, plus the 4,096 mask cells folded alongside), the bit part (64 cells) and the mask polynomial. On the GPU only the activation part runs on the device.
- The two commitments and two openings are host work on tables of 64 and 128 cells, padded with 241 random coefficients per row; most of that time is Reed-Solomon encoding and SHA-256 in Python.

## GPU runs

The GPU was shared. Two of the three GPU runs overlapped with other jobs that held the GPU at 100 % utilisation; in those runs single proofs were delayed by tens of milliseconds while the best repetition was unaffected.

| file (in the JSON) | start, UTC | GPU utilisation by other jobs at the start of each section | load average | zk bit, d = 4096: best / median |
|---|---|---|---|---|
| gpu_modes2 | 21:09:06 | modes 100 % | 19.89 | modes 32.2 / 164.4 |
| gpu_all2 | 21:13:35 | modes 0 %; score 0 %; bit 0 %; tokens 0 % | 20.97 | modes 34.5 / 40.5; tokens, T = 1: 32.2 / 32.4 |
| gpu_all3 | 21:15:24 | modes 12 %; score 86 %; bit 100 %; tokens 100 % | 20.88 | modes 145.3 / 149.8; tokens, T = 1: 32.1 / 146.0 |

Rule used for the GPU columns of this file: best = the minimum over all repetitions of all runs listed; the bracketed figure = the lowest median among the runs. For the zero-knowledge mode at T = 1 the "tokens" section times the same statement size again, and both sections are pooled. All runs are in the JSON.

## The claim on the activations, and the stand-in that binds them

The zero-knowledge proof ends in a claim on the masked activation polynomial [X | R]: X is the activation table and R an equally large table of uniform field elements that masks the one evaluation Alice sees. In the full protocol a zero-knowledge proof of inference owns that polynomial. Here `MaskedActivations` stands in for it: a hiding commitment to [X | R], absorbed before the bit proof and opened once. It proves neither that X comes from a model nor that X is 8-bit.

Times in ms (best, median in brackets), host CPU only.

| d = 4096 | workstation CPU | pod CPU |
|---|---|---|
| commit to [x \| R] (8192 cells) | 22.9 (25.5) | 35.3 (42.9) |
| whole prover: commit, bind, bit proof, open | 48.2 (51.7) | 97.4 (100.1) |
| whole verifier: bit proof and opening | 22.9 (23.2) | 48.8 (51.5) |
| bytes: root + bit proof + opening | 32 + 230,688 + 235,472 = 466,192 | same |

`prove_bit_zk_committed` / `verify_bit_zk_committed` run the three steps in the only safe order. At d = 3,584 the workstation figures are 51.5 ms and 23.4 ms. The headline table above leaves the stand-in out, as the score and transparent bit modes do.

## Amortisation: T activation vectors in one proof (zero-knowledge mode)

One proof for T vectors gives T bits, one per vector. Times in ms.

| d | T | prover, workstation CPU | per token | prover, pod CPU | prover, pod GPU | per token | verifier, workstation CPU | per token | proof bytes | per token |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 1 | 23.1 (24.1) | 23.07 | 48.9 | 32.1 (32.4) | 32.13 | 14.2 | 14.16 | 230,688 | 230,688 |
| 4096 | 16 | 75.9 (79.9) | 4.74 | 141.9 | 57.2 (57.7) | 3.58 | 17.7 | 1.11 | 285,696 | 17,856 |
| 4096 | 256 | 1084.3 (1089.9) | 4.24 | 1315.3 | 137.2 (148.2) | 0.54 | 20.3 | 0.08 | 474,112 | 1,852 |
| 3584 | 1 | 23.3 (23.7) | 23.26 | 48.7 | 32.3 (32.6) | 32.29 | 14.3 | 14.31 | 230,688 | 230,688 |
| 3584 | 16 | 73.9 (76.7) | 4.62 | 133.0 | 57.4 (57.7) | 3.59 | 16.8 | 1.05 | 285,696 | 17,856 |
| 3584 | 256 | 1062.4 (1210.4) | 4.15 | 1235.6 | 133.5 (137.4) | 0.52 | 20.3 | 0.08 | 474,112 | 1,852 |

Prover phases at d = 4,096 (minimum over the repetitions, ms):

| T | where | commit bits | commit q | sumcheck | open bits | open q |
|---|---|---|---|---|---|---|
| 1 | workstation CPU | 2.8 | 3.8 | 12.3 | 2.2 | 1.5 |
| 1 | pod CPU | 5.2 | 7.5 | 28.4 | 4.4 | 3.0 |
| 1 | pod GPU | 5.2 | 7.5 | 11.4 | 4.4 | 3.0 |
| 16 | workstation CPU | 10.3 | 3.9 | 56.3 | 3.1 | 1.6 |
| 16 | pod CPU | 19.1 | 7.5 | 105.2 | 6.3 | 3.1 |
| 16 | pod GPU | 18.9 | 7.5 | 20.7 | 6.1 | 3.0 |
| 256 | workstation CPU | 60.3 | 3.9 | 1008.0 | 5.7 | 1.6 |
| 256 | pod CPU | 74.8 | 7.8 | 1210.3 | 11.7 | 3.2 |
| 256 | pod GPU | 63.3 | 7.8 | 48.1 | 11.2 | 3.1 |

Proof size at d = 4,096:

| T | bit table cells (with mask half) | rounds | opening of the bit table | opening of q | total bytes |
|---|---|---|---|---|---|
| 1 | 64 | 13 | 115,952 | 113,888 | 230,688 |
| 16 | 1024 | 17 | 170,704 | 113,888 | 285,696 |
| 256 | 16384 | 21 | 358,864 | 113,888 | 474,112 |

- **Prover.** The activation sumcheck is linear in T * d and dominates on a CPU: about 4.2 ms per vector at T = 256 on the workstation, against 23.1 ms for a single vector. On the GPU the same phase takes 48.1 ms for 256 vectors, and the host-side commitment to the bit table (63.3 ms) becomes the largest item: 137.2 ms in total, 0.54 ms per vector.
- **Verifier.** 14.2 ms for one vector, 20.3 ms for 256.
- **Size.** 230,688 bytes for one vector, 474,112 for 256 (1,852 per vector). Only the opening of the bit table grows, roughly with the square root of T.
- **Not the any-token rule.** Alice learns T separate bits here. Revealing only their OR, as the encrypted any-token design does, needs an extra argument that is not built. Sum pooling before the threshold is not built in this mode either; it would be a change of public weights in the same sumcheck.
- The GPU commitment kernel of `zkprobe/cuda/pcs_gpu.py` handles the plain Ligero layout, not the masked one, so the bit-table commitment was left on the host.

## Token pooling in the other two modes (re-measured)

Score mode, sum pooling over T tokens with the existing pooling layer. Times in ms, best; for the GPU, median in brackets.

| d | T | prove, workstation CPU | prove, pod CPU | prove, pod GPU | verify, workstation CPU | verify, pod CPU | proof bytes |
|---|---|---|---|---|---|---|---|
| 3584 | 1 | 7.5 | 17.9 | 2.6 (2.6) | 4.1 | 10.7 | 592 |
| 3584 | 64 | 47.6 | 75.2 | 5.9 (5.9) | 5.5 | 14.5 | 896 |
| 3584 | 512 | 259.8 | 399.6 | 18.0 (18.3) | 6.2 | 16.4 | 1040 |
| 4096 | 1 | 7.5 | 18.0 | 2.5 (2.6) | 4.1 | 10.7 | 592 |
| 4096 | 64 | 43.2 | 72.8 | 5.8 (5.9) | 5.5 | 14.6 | 896 |
| 4096 | 512 | 270.2 | 413.9 | 18.2 (18.7) | 6.3 | 16.5 | 1040 |
| 16384 | 1 | 13.5 | 28.7 | 2.9 (3.0) | 5.7 | 13.9 | 688 |
| 16384 | 64 | 134.7 | 212.6 | 6.6 (6.7) | 7.1 | 17.6 | 992 |
| 16384 | 512 | 960.0 | 1385.1 | 22.7 (23.0) | 7.7 | 19.6 | 1136 |

Transparent bit mode (30 committed bits), same pooling layer:

| d | T | prove, workstation CPU | prove, pod CPU | prove, pod GPU | verify, workstation CPU | verify, pod CPU | proof bytes |
|---|---|---|---|---|---|---|---|
| 3584 | 1 | 15.9 | 38.7 | 23.4 (23.6) | 10.5 | 26.2 | 7368 |
| 3584 | 64 | 51.2 | 98.4 | 26.6 (26.9) | 11.9 | 30.2 | 7672 |
| 4096 | 1 | 15.9 | 39.1 | 23.3 (23.4) | 10.6 | 26.5 | 7368 |
| 4096 | 64 | 52.1 | 98.3 | 26.5 (26.8) | 12.1 | 30.3 | 7672 |
| 16384 | 1 | 22.1 | 49.8 | 23.7 (23.9) | 12.0 | 29.9 | 7464 |
| 16384 | 64 | 142.8 | 232.8 | 27.7 (28.0) | 13.4 | 33.6 | 7768 |

For these two modes the GPU and CPU proofs are byte-identical in every row. In the transparent bit mode the GPU saves little at T = 1 because the commitment, the bit check and the opening stay on the host.

## Previous numbers (superseded: measured at about 15:40 UTC, before the review fixes)

Workstation CPU best of 3 on a busy machine, GPU best of 7; d = 4,096 unless stated.

- Score: prove 7.41 ms CPU and 2.57 ms GPU, verify 4.01 ms (workstation) and 10.77 ms (pod), 592 bytes. At d = 3,584: 11.21 ms CPU and 2.68 ms GPU.
- Bit, transparent: prove 17.33 ms, verify 10.39 ms, 7,368 bytes; at d = 3,584: 19.84 ms and 12.09 ms. No GPU measurement.
- Bit, zero-knowledge: not built. Estimate only: about 30 ms, 18 ms and 120 kB.
- The full old tables are in the JSON under `previous_before_review_fixes`.

## Against the FHE probe (d = 4,096, one vector)

The FHE figures below are copied from `bench/prover_gpu.md` (written at 15:28 UTC) and the version-1 measurement file, since removed (15:41 UTC, Table 2, 512 steps) as they stood at 21:20 UTC; they were not measured again here. The plain figures are the pod figures of this file, so each ratio compares two runs on the same machine, taken some hours apart under different load.

| | plain zk-probe (this file, pod) | FHE probe (copied) | ratio |
|---|---|---|---|
| Score, Bob, GPU | 2.5 ms | 11.3 ms (n = 1024, insecure demo); 12.0 ms (n = 2560) | 4.5; 4.8 |
| Score, Bob, CPU | 18.0 ms | 514.4 ms; 1099.8 ms | 29; 61 |
| Score, Alice, CPU | 10.7 ms | 475.0 ms; 992.9 ms | 45; 93 |
| Score, proof | 592 bytes | 592 bytes | 1 |
| One bit, Bob, GPU | 32.1 ms | 36.0 s (blind-rotation proof only) | about 1,120 |
| One bit, Bob, CPU | 48.8 ms | 281.4 s | about 5,800 |
| One bit, Alice, CPU | 29.5 ms | 4.1 s | about 140 |
| One bit, proof | 230,688 bytes | 46,256,624 bytes | about 200 |

- The one-bit rows are not like for like: the plain proof is zero-knowledge and complete except for what the proof of inference must supply (the binding and the 8-bit range of the activations); the FHE figure is the blind-rotation proof alone, at insecure demo parameters, and is not zero-knowledge.
- On the workstation the plain one-bit prover takes 22.6 ms; against the 129 s reported for the blind-rotation prover on the same workstation that is a ratio of about 5,700.
- Making the plain bit proof hide the score narrowed the size gap: the FHE proof was about 6,300 times the transparent bit proof and is about 200 times the zero-knowledge one.

## Limits of these measurements

- numpy on one thread is a slow CPU baseline (see `bench/cpu_native.md`); every mode pays the same overhead, so the ratios between modes are more reliable than the absolute times.
- All machines were shared while measuring. The repetitions are few (9 to 15 on CPU, 3 to 5 for the T = 16 and T = 256 rows on CPU).
- The commitment code (`zkprobe/pcs/ligero.py`, `ligero_zk.py`) was being hardened by another change during the evening; these runs used the files as they were between 21:09 and 21:13 UTC.
- The stand-in for the activation binding is measured at T = 1 only.
- After these runs the code received only input checks and documentation changes. A confirmation run of the final code at 21:37 UTC gave, for the zero-knowledge mode at d = 4,096: 48.8 ms to prove and 30.2 ms to verify on the pod CPU (29.5 ms above; `zkprobe/zkproof.py`, which verifies one of the two openings, was hardened by another change in between, the likely cause, not isolated), 32.4 ms best on the GPU, which was at 100 % utilisation by other jobs, and 21.1 ms and 13.5 ms on the workstation, which was running a full test suite at the time. These confirmation runs are in the JSON under `confirmation_runs_final_code`.
