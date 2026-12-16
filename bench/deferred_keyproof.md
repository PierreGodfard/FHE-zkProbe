# Proof that Alice's deferred-comparison public key is well formed: measurements

Code: `zkprobe/deferred/keyproof.py` (statement, protocol, what the proof reveals and what it does not prove
are in its docstring). Tests: `tests/test_deferred_keyproof.py`. Raw data: `bench/deferred_keyproof.json`.
All figures below were measured on 15 December 2026 with the commands at the end of this file. Both machines
were shared with other jobs while the measurements ran.

**Scope note (16 December).** Every figure below is Alice's one-time key proof alone (`keyproof.py`), at the stated d and n, per key. The review fixes added verifier-side refusals (the expected dimension is compared before allocation; parameters for which the proven weight range could overflow the comparison are refused); proof bytes and prover work are unchanged.

## What is measured

**Statement.** Alice proves once per key, in zero knowledge, that the published bodies are
`B = A S + E + DELTA * pay (mod p)` with `S` ternary, every error in `[-32, 31]`, the payload `G w_i`
(`w_i` in `[-128, 127]`) in slot 0 of the probe rows, `4 D_c` (`D_c` a 30-bit chunk, `D_0` odd) in slot
`1 + 4t + c` of authentication row `t`, and **0 everywhere else**. This is the proof that section 7.4 of
`docs/DEFERRED.md` asks for: the key of
`tests/test_deferred.py::test_malformed_key_that_reveals_the_score_is_refused_by_the_key_proof` (payload
`4 D_c + 2`; the test was called `test_KNOWN_LIMITATION_malformed_key_reveals_the_score` when these runs
were made) is rejected at the real sizes in every verifier run below, and so is a key with one body
changed by 1. When these runs were made `protocol.py` / `session.py` did not call the proof; they do now:
the constructors of `protocol.Bob` and `session.BobSession` take it as a required argument and call
`verify_key` (last section).

**Construction.** Every secret is written in bits (2 per key entry, 6 per error, 8 per weight, 119 for `D`);
one hiding commitment (`ligero_zk`) to the table of bits, one masked sumcheck of degree 3 over it (the
`rows x 129` equations batched with powers of two challenges, plus the bit check), one hiding opening.
`rows = d + m + 32`.

| | d = 4096, n = 3072 ("sec128") | d = 3584, n = 3072 | d = 4096, n = 2560 ("standard") | d = 4096, n = 3072, 5 error bits |
|---|---:|---:|---:|---:|
| m = 2n, rows | 6144, 10,272 | 6144, 9,760 | 5120, 9,248 | 6144, 10,272 |
| bits of S: 2 n 129 | 792,576 | 792,576 | 660,480 | 792,576 |
| bits of E: eb rows 129 | 7,950,528 | 7,554,240 | 7,157,952 | 6,625,440 |
| bits of w and D: 8 d + 119 | 32,887 | 28,791 | 32,887 | 32,887 |
| **witness bits** | 8,775,991 | 8,375,607 | 7,851,319 | 7,450,903 |
| lines of 128 under the bit check | 68,563 | 65,435 | 61,339 | 58,211 |
| committed table | **2^24** | 2^23 | 2^23 | 2^23 |
| commitment matrix (rows x codeword length) | 516 x 2^18 | 516 x 2^17 | 516 x 2^17 | 516 x 2^17 |
| public key (seed + bodies), bytes | 10,600,736 | 10,072,352 | 9,543,968 | 10,600,736 |

The errors are 91 % of the witness. At d = 4096 and n = 3072 the table is 4.6 % over 2^23, so it is padded
to 2^24; the three other columns fit in 2^23 and cost about half. The last column needs key generation to
clip the errors at 15 instead of 20 (`EncParams(tail=4.68)`); it is measured to show what one bit less
buys, it is not the present default.

**Parameters.** `ligero_zk` with blow-up 4 and 241 column queries (the repository defaults; `ligero.py`
states the bound they meet and its caveats). Because every committed row carries 241 extra random
coefficients, the codeword length is the next power of two, so the actual rate is about 1/8. The verifier
pins every size and parameter himself and is given the `EncParams` he agreed to.

**Key.** The real key generation (`keys.keygen`, presets "sec128" and "standard"; about 2 s). The cost of
the proof does not depend on the values of the secrets.

## Alice: proving time (once per key)

GPU pod: one A100 80 GB, 2 x EPYC 7742 (128 threads), CuPy 14.2, load average about 9 from other jobs.
Best of 2 runs, each in a fresh process. Seconds.

| key | backend | witness | commitment | rho^T A, V | sumcheck | 2 openings | **total** | peak RSS | GPU pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d 4096, n 3072 (2^24) | numpy, one process | 1.06 | 68.72 | 2.78 | 14.37 | 2.59 | **89.6** | 3.0 GB | |
| | C helpers + 16 encoding processes | 1.07 | 8.10 | 0.06 | 6.03 | 2.62 | **18.1** | 3.0 GB | |
| | GPU | 1.00 | 2.21 | 0.16 | 0.93 | 2.68 | **7.0** | 2.9 GB | 2.4 GB |
| d 3584, n 3072 (2^23) | numpy, one process | 0.86 | 32.53 | 1.64 | 12.75 | 1.25 | **49.1** | 2.3 GB | |
| | C helpers + 16 encoding processes | 0.99 | 3.88 | 0.06 | 5.45 | 1.39 | **11.9** | 2.3 GB | |
| | GPU | 0.96 | 1.10 | 0.14 | 0.73 | 1.26 | **4.2** | 2.4 GB | 1.2 GB |
| d 4096, n 2560 (2^23) | numpy, one process | 0.63 | 32.41 | 1.43 | 12.07 | 1.14 | **47.7** | 2.2 GB | |
| | C helpers + 16 encoding processes | 0.88 | 3.79 | 0.05 | 5.64 | 1.51 | **12.0** | 2.1 GB | |
| | GPU | 0.79 | 1.12 | 0.14 | 0.73 | 1.24 | **4.0** | 2.3 GB | 1.2 GB |
| d 4096, n 3072, 5 error bits (2^23) | numpy, one process | 0.89 | 32.15 | 1.73 | 10.62 | 0.92 | **46.3** | 2.2 GB | |
| | C helpers + 16 encoding processes | 1.07 | 3.74 | 0.05 | 4.57 | 1.31 | **10.9** | 2.2 GB | |
| | GPU | 0.99 | 1.09 | 0.15 | 0.73 | 1.26 | **4.3** | 2.4 GB | 1.2 GB |

Laptop (Ryzen 9 8945HX, 16 cores / 32 threads, no GPU), one run each:

| key | backend | witness | commitment | rho^T A, V | sumcheck | 2 openings | **total** | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| d 4096, n 3072 (2^24) | numpy, one process | 1.46 | 26.72 | 2.18 | 12.18 | 2.08 | **44.6** | 2.8 GB |
| | C helpers + 8 encoding processes | 1.44 | 16.05 | 0.04 | 5.26 | 2.70 | **25.7** | 2.8 GB |
| d 4096, n 2560 (2^23) | numpy, one process | 1.15 | 13.51 | 1.89 | 11.02 | 1.44 | **29.0** | 2.1 GB |
| | C helpers + 8 encoding processes | 1.17 | 4.26 | 0.04 | 3.71 | 1.05 | **10.3** | 2.0 GB |

Columns: *witness* = re-deriving the errors from the key (`E = B - A S - DELTA pay`, exact float64 BLAS) and
packing the bits; *commitment* = Reed-Solomon encoding of 516 rows, SHA-256 of the columns, Merkle tree,
and the small commitment to the mask polynomial; *sumcheck* includes the prover's run of the verifier's
final check on itself; *peak RSS* is the whole process, key generation included (1.0 to 1.2 GB of it).

**What dominates.**

- On the CPU, the commitment: the Reed-Solomon encoding is 516 number-theoretic transforms of length 2^18
  (2^17 for the 2^23 tables) in numpy, 52 ms each on the laptop, and numpy's transform does not speed up
  with threads. `keyproof._commit_host` therefore encodes one row at a time and, when asked, in forked
  worker processes that write into a shared anonymous mapping. 16 processes take the commitment from 68.7 s
  to 8.1 s on the pod; 32 or 64 processes were slower than 16 there (4.4 s for the encoding alone with 16,
  8.9 s with 32, 15.2 s with 64), and 8 processes on the laptop only gain a factor 1.7 on the 2^24 table.
  A transform in C in `zkprobe/native` would remove most of this; there is none today.
- Then the sumcheck, mostly its seven "position" rounds (68,563 lines x 128 entries): 11 to 14 s in numpy,
  4 to 6 s when the row products go through `native.row_combine`, under 1 s on the GPU.
- On the GPU the proof is 7.0 s, of which 2.7 s are the two openings (host numpy code of `ligero_zk.open`:
  two row combinations of the 512 x 33,009 matrix) and about 2.2 s the commitment (encoding on the device,
  then the transfer and SHA-256 of 1 GB of columns on the host). `rho^T A` (rows x n = 31.6 million
  base-by-extension products) is 0.16 s on the GPU, 0.06 s with the C helper, 2.8 s in numpy.

## Proof size

| key | **proof bytes** | opening of the table | opening of the mask polynomial | rounds, scalars, roots | share of the public key |
|---|---:|---:|---:|---:|---:|
| d 4096, n 3072 (2^24) | **2,315,284** | 2,197,680 | 115,936 | 1,668 | 22 % |
| d 3584, n 3072 (2^23) | **1,783,220** | 1,665,680 | 115,936 | 1,604 | 18 % |
| d 4096, n 2560 (2^23) | **1,783,220** | 1,665,680 | 115,936 | 1,604 | 19 % |
| d 4096, n 3072, 5 error bits (2^23) | **1,783,220** | 1,665,680 | 115,936 | 1,604 | 17 % |

The opening of the table at 2^24: two masked rows of 33,009 extension elements (1.06 MB), 241 columns of
516 field elements (0.99 MB), 241 salts and Merkle paths of depth 18 (0.15 MB). The row split (512 rows of
32,768) is the one that minimises this size; the verifier recomputes it.

## Bob: verification time

Best of 3, each configuration in a fresh process; the time includes the canonical copy of the key and the
expansion of the mask matrix from the seed. Seconds.

GPU pod:

| key | backend | SHAKE expansion of A | rho^T A, V | sumcheck checks | 2 openings | **total** | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| d 4096, n 3072 (2^24) | numpy | 0.87 | 3.01 | 0.04 | 0.37 | **4.31** | 0.98 GB |
| | C helpers, 1 thread | 0.86 | 0.10 | 0.04 | 0.38 | **1.40** | 0.98 GB |
| | C helpers, 8 threads | 0.88 | 0.05 | 0.04 | 0.38 | **1.37** | 0.98 GB |
| | GPU for rho^T A | 0.87 | 0.16 | 0.05 | 0.38 | **1.46** | 1.42 GB |
| d 3584, n 3072 (2^23) | numpy | 0.83 | 2.96 | 0.04 | 0.19 | **4.04** | 0.92 GB |
| | C helpers, 1 thread | 0.83 | 0.10 | 0.04 | 0.19 | **1.17** | 0.93 GB |
| | C helpers, 8 threads | 0.83 | 0.05 | 0.04 | 0.19 | **1.12** | 0.92 GB |
| d 4096, n 2560 (2^23) | numpy | 0.65 | 2.39 | 0.04 | 0.19 | **3.29** | 0.77 GB |
| | C helpers, 1 thread | 0.65 | 0.09 | 0.04 | 0.19 | **0.97** | 0.77 GB |
| | C helpers, 8 threads | 0.66 | 0.05 | 0.04 | 0.19 | **0.95** | 0.77 GB |
| d 4096, n 3072, 5 error bits (2^23) | numpy | 0.89 | 3.13 | 0.04 | 0.19 | **4.27** | 0.96 GB |
| | C helpers, 1 thread | 0.87 | 0.10 | 0.03 | 0.19 | **1.21** | 0.97 GB |
| | C helpers, 8 threads | 0.88 | 0.05 | 0.03 | 0.19 | **1.17** | 0.96 GB |

Laptop:

| key | backend | SHAKE expansion of A | rho^T A, V | sumcheck checks | 2 openings | **total** | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| d 4096, n 3072 (2^24) | numpy | 0.61 | 2.18 | 0.02 | 0.24 | **3.07** | 0.83 GB |
| | C helpers, 1 thread | 0.59 | 0.06 | 0.02 | 0.18 | **0.86** | 0.83 GB |
| | C helpers, 8 threads | 0.59 | 0.03 | 0.02 | 0.16 | **0.81** | 0.83 GB |
| d 4096, n 2560 (2^23) | numpy | 0.49 | 1.91 | 0.02 | 0.10 | **2.53** | 0.63 GB |
| | C helpers, 1 thread | 0.46 | 0.05 | 0.02 | 0.12 | **0.67** | 0.63 GB |
| | C helpers, 8 threads | 0.44 | 0.02 | 0.02 | 0.10 | **0.59** | 0.63 GB |

With the C helpers the verification is dominated by something Bob does anyway before he can use the key:
expanding the 252 MB mask matrix from the seed with SHAKE-256 (0.6 to 0.9 s; `keys.expand_masks` makes
three transient copies of it, which is the peak memory). The proof-specific work is `rho^T A` (rows x n
products), the evaluation of the coefficient table at the sumcheck point (O(lines), inside "sumcheck
checks") and the two opening checks: 0.2 to 0.55 s in total with the C helpers, 2.0 to 3.4 s in numpy.
A second run of the laptop's 2^24 verifiers, while other jobs were using the machine, gave 3.76 / 1.01 /
0.98 s: read the laptop figures as plus or minus 20 %.

## The proven ranges and the noise analysis

The proof establishes power-of-two ranges that contain what honest key generation produces: errors in
`[-32, 31]` (key generation clips at 20), weights in `[-128, 127]` (key generation allows 127 in absolute
value). Key generation needs **no change**. What changes is the bound to use against a malicious Alice:

| d = 4096, n = 3072 | honest key (`keys.bounds`) | any key that has a proof (`keyproof.proven_bounds`) |
|---|---:|---:|
| error bound | 20 | 32 |
| worst-case noise of a slot, (128 d + m + 32) x bound | 10,609,280 (2^23.3) | 16,974,848 (2^24.0) |
| condition noise + 3 < DELTA = 2^32 - 1 | holds | holds (the verifier checks it) |

The proof shows ranges, not distributions: a malicious Alice may put every error at the bound, with signs
of her choice. The low-order leak of `docs/DEFERRED.md` section 7.2 then has to be bounded with these
ranges. With the formula given there, `I(H_k; l_k | y_k) = (1/DELTA) * sum of H_b(F(e))`, and `H_b <= 1`
on a support of width at most `2 * noise_max`, the leak is at most `2 * 16,974,848 / DELTA = 0.0079` bit per
authentication slot given the payloads, about **1 bit per ciphertext** over the 128 slots, for any prior
on the activations and any key accepted under the default six-bit policy (0.5 bit with 5 error bits; four
times more with 8). This is a derived worst case for that one channel, not a measurement, and not a bound
on Alice's whole view: the mask vector, slot 0 and their joint dependence are outside it, and no joint
bound is proven (`docs/DEFERRED.md` 7.2.4). The `1.9e-4` bit of `bench/deferred.md` is a Gaussian
estimate for an honest key, not a measurement of mutual information. Without the proof the leak is the whole score (section 7.4).

## What was run, and what was not

- Run: the twelve prover configurations of the first table on the pod and four on the laptop, at the real
  sizes, with the real key generation. Every proof was then verified by three or four verifier
  configurations (numpy; C helpers with 1 and 8 threads; GPU for `rho^T A` after a GPU proof), and in each
  of them the guard-bit key (the malformed key of the test named at the top of this file) and a key with
  one body changed by 1 were rejected with the same proof.
- Run: `python3 tests/test_deferred_keyproof.py`, 41 tests on the pod (GPU tests included), 39 on the
  laptop (the GPU class is skipped there); toy sizes (n = 16, d = 12, 129 slots).
- Run, once, on the pod at d = 4096, n = 3072 (GPU prover, verifier with the C helpers), against the
  guard-bit key: the honest prover refuses it ("an error is outside [-32, 32)": 128 of its 1,325,088
  "errors" are 2 DELTA off); three cheating provers are rejected, each at the final sumcheck check:
  (A) the honest table of bits, for which the linear relation is false; (B) the table that makes the
  linear relation true over F_p, with 128 non-bit entries among 8,775,991; (C) the same with `D_c + 1/2`,
  4 non-bit entries. Controls: with the bit check switched off on both sides (lambda = 0), B and C are
  accepted and A is still rejected, so B and C are refused by the bit check alone and A by the linear
  relation. The honest key and proof are accepted in the same run.
- Not run: the rest of the cheating-prover tests at the real sizes (toy sizes only); the 5-bit variant with anything
  but a key generated with `tail = 4.68`; narrower error distributions (ternary errors would bring the
  table to 2^22, but that is a change of the LWE parameters that nobody has estimated); the verifier on
  anything smaller than a laptop.
- The GPU prover uses the device for `rho^T A`, the encoding and the position rounds only. The column
  hashes, the Merkle tree and both openings run on the host (`pcs_gpu` has a column-hashing kernel for the
  plain commitment; `proof._commit_tail`, which is reused here, hashes the salted columns with hashlib).
- Timings are wall-clock on shared machines. The laptop row "C helpers + 8 encoding processes" at 2^24 was
  measured in a second run (the first one overlapped with another of my runs: 26.7 s instead of 25.7 s).

## Integration (done after these runs, in `protocol.py` and `session.py`)

When the measurements above were made the two parties' code did not call the proof. It does now.
Alice, once after key generation: `key_proof = keyproof.prove_key(sk, pk, w)` (or
`AliceSession.prove_key(w)`), published with the key. Bob, before he builds anything from the key:

```python
pk = keyproof.verify_key(pk, key_proof, expected_params)   # raises VerificationError; returns the canonical copy
```

This call is made by the constructor of `protocol.Bob`, which takes `key_proof` and `expected_params` as
required arguments; `session.BobSession` passes them through, so there is no Bob without a verified key
proof (a variant without the proof exists for tests only, `Bob._without_key_proof`). `expected_params` is
required: a key with a tiny n or m would be well formed and hide nothing. The proof measured again through
`session.py` with the final code is in `bench/deferred_e2e.md`, section 6.

## Commands

```
# pod
python tests/test_deferred_keyproof.py --bench \
    --configs 4096:3072:6144:6,3584:3072:6144:6,4096:2560:5120:6,4096:3072:6144:5 \
    --backends numpy,native,gpu --threads 16 --reps 2 --scratch scratch --out bench/deferred_keyproof_pod
# laptop
python3 tests/test_deferred_keyproof.py --bench --configs 4096:3072:6144:6,4096:2560:5120:6 \
    --backends numpy,native --threads 8 --reps 1 --scratch <dir> --out <dir>/deferred_keyproof_laptop
# tests
python3 tests/test_deferred_keyproof.py
```

A configuration is `d:n:m:error_bits`; `--threads` is the number of encoding processes of the "native"
prover. Each prover and each verifier configuration runs in its own process (peak memory is per process);
the GPU memory pool is capped at 20 GiB.
