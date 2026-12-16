# Proof that a deferred-comparison ciphertext is well formed: measurements

Code: `zkprobe/deferred/proof.py` (the protocol, what it reveals and what it does not prove are in its
docstring). Tests: `tests/test_deferred_proof.py`. Raw data: `bench/deferred_proof.json`.
All figures below were measured on 15 December 2026 with the commands at the end of this file.

**Scope note (16 December).** Every figure below is Bob's ciphertext proof alone (`proof.py`), without the ciphertext computation, the garbling, or any proof of inference; per-score figures in batched rows are totals divided by the batch size Q (amortised). The review fixes did not change this proof's bytes: the new check that the activation masks of a batch are pairwise different is a prover-side refusal.

## What is measured

**Statement.** Bob proves, for each of Q queries, that the packed ciphertext `out` in F_p^K is
`M_x^T x + M_u^T u + M_R^T R + sparse bit terms` with every tail entry a bit, and hands over one
(masked) evaluation claim on the activation polynomial per query.

| | n = 1024 ("demo" key size, **not** a secure size) | n = 2560 ("standard") |
|---|---:|---:|
| d (activations) | 4096 | 4096 |
| m = 2n (re-randomiser bits) | 2048 | 5120 |
| C (authentication slots), K = n + 1 + C | 128, 1153 | 128, 2689 |
| tail bits per query: m + 32 + 32 + 62 C | 10,048 | 13,120 |
| tail row committed per query | 2^14 (6,336 uniform mask entries) | 2^14 (3,264 uniform mask entries) |
| the ciphertext itself, 8 K bytes | 9,224 | 21,512 |

**Key.** The real key generation and relation: `keys.keygen(preset "demo" / "standard")` and
`relation.build_relation`. The witness is random (8-bit activations, random tail bits); the cost of the proof
does not depend on the values.

**Parameters.** Both commitments use the hiding Ligero variant `ligero_zk` with blow-up 4 and 241 column
queries (the repository defaults; `ligero.py` states what bound they meet and its caveats). The activation
claim is masked (`mask_x=True`). The verifier pins all of this herself.

**Not included.** The proof of inference that discharges the activation claims (and proves the 8-bit range of
x). The column "ciphertext" is the evaluation of the relation by this module's reference routine: it is not
part of the proof and it is not how `protocol.py` computes ciphertexts (that module has its own faster exact
routine); it is shown only for scale.

**Machines.**

- *Laptop*: AMD Ryzen 9 8945HX, 32 threads, Python 3.14.4, NumPy 2.3.5. **Busy with other jobs during the
  runs** (load average 1 to 7), so NumPy figures move by tens of percent between runs.
- *Pod*: AMD EPYC 7742 (128 threads, load average 12 to 27 from other jobs), one NVIDIA A100 80 GB **shared
  with other jobs** (between 1 and 31 GB in use and up to 100 % utilisation by others while I measured),
  Python 3.12.3, NumPy 2.1.2, CuPy 14.2.0 with the memory pool capped at 8 GiB.

**Prover backends.** `numpy`: everything in NumPy, one thread. `native`: the same, with the two matrix
products (`row_combine`, `matvec_t`) done by the C/OpenMP helpers of `zkprobe/native` (32 threads on the
laptop, 16 on the pod); commitment, sumcheck and openings are still NumPy. `gpu`: matrix products with
`zkprobe/cuda` kernels, Reed-Solomon encoding of the tail commitment on the GPU, generic CuPy arithmetic for
the sumcheck rounds while the tables hold more than 2^17 entries; random rows, salted leaf hashes, the Merkle
tree, the small rounds and the openings stay on the host (NumPy).

**Verifier backends.** `numpy`, or the C `row_combine` for the batching vectors on 1 thread and on 8
threads. Everything else in the verifier is NumPy / Python in all three.

**Timing.** Wall clock around the prove / verify call. Prover: best of 3 for Q <= 16 (best of 10 in the
single-query table), **one run** for Q >= 64. Verifier: best of 3. Every benchmark run also checks that a
ciphertext with one coordinate changed is rejected at these sizes.

## 1. One query

Proof size: **301,956 bytes** for both key sizes (both tails pad to 2^14).

Times in milliseconds. Laptop rows: dedicated run, best of 10. Pod rows: best of 3.

| machine | n | prover backend | ciphertext (not proof) | commit | batching vectors | sumcheck | openings | **proof total** | verifier numpy | verifier C, 1 thread | verifier C, 8 threads |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| laptop | 1024 | numpy | 147.3 | 29.5 | 490.3 | 54.5 | 7.6 | **582.2** | 460.4 | 30.9 | 24.5 |
| laptop | 1024 | native | 15.3 | 29.8 | 13.8 | 54.4 | 7.3 | **105.8** | 457.2 | 30.5 | 25.7 |
| laptop | 2560 | numpy | 353.6 | 31.2 | 1461.8 | 54.1 | 7.7 | **1555.3** | 1502.5 | 51.7 | 29.9 |
| laptop | 2560 | native | 17.0 | 30.0 | 14.4 | 54.3 | 7.4 | **106.7** | 1476.9 | 52.4 | 31.7 |
| pod | 1024 | native (16 threads) | 2.4 | 61.5 | 8.8 | 125.5 | 16.7 | **213.1** | 726.2 | 64.8 | 55.5 |
| pod | 1024 | gpu | 9.0 | 31 | 15 | 131 | 17 | **194.5** | 694.5 | 65.3 | 55.9 |
| pod | 2560 | native (16 threads) | 6.8 | 61.2 | 17.3 | 125.5 | 17.2 | **221.5** | 1930.0 | 107.0 | 69.9 |
| pod | 2560 | gpu | 2.5 | 26 | 7 | 133 | 18 | **184.2** | 2215.0 | 102.9 | 69.3 |

- In pure NumPy the prover and the verifier are both dominated by the batching vectors
  `c_x = M_x gamma-powers`, `c_tau = M_u gamma-powers ...`: (d + m + 32) K base-by-extension products, 7.1
  million for n = 1024 and 24.9 million for n = 2560. With the C helper that step drops to 14 ms (prover,
  32 threads) and to 11 ms / 32 ms (verifier, **one** thread, n = 1024 / 2560).
- With the C helper a single-query proof takes about 0.11 s on the laptop, half of it in the 14 sumcheck
  rounds on small arrays (NumPy call overhead, not arithmetic).
- The GPU brings nothing for a single query: the tables are too small, what remains is host work, and the
  pod's CPU is slower than the laptop for single-threaded NumPy.
- Alice with the C helper on one thread: **31 ms (n = 1024), 52 ms (n = 2560)** per proof. Breakdown for
  n = 2560: batching vectors 31.6 ms, sumcheck checks 4.3 ms, the two openings 15.2 ms.
- One-off per public key (each side): `prepare()` validates the matrices and hashes them, 0.08 s (n = 1024)
  and 0.28 s (n = 2560) on the laptop.

## 2. Proof size

| Q | committed tail table | tail opening | mask-polynomial opening | sumcheck rounds | scalars + commitments | **total** | **per query** |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 2^14 (2^4 rows of 2^10) | 187,024 | 113,888 | 896 | 148 | **301,956** | **301,956** |
| 16 | 2^18 (2^6 rows of 2^12) | 393,296 | 113,888 | 1,152 | 388 | **508,724** | **31,795** |
| 64 | 2^20 (2^7 rows of 2^13) | 655,472 | 113,888 | 1,280 | 1,156 | **771,796** | **12,059** |
| 256 | 2^22 (2^8 rows of 2^14) | 1,172,112 | 115,936 | 1,408 | 4,228 | **1,293,684** | **5,053** |

The sizes are the same for n = 1024 and n = 2560. The sumcheck itself is negligible (16 bytes per value, 4
values per round, 14 to 22 rounds): **the proof is the two hiding openings**.

Anatomy of the single-query proof (bytes):

| part | tail opening | mask-polynomial opening | both |
|---|---:|---:|---:|
| 241 Merkle paths (13 resp. 11 hashes each) | 100,256 | 84,832 | 185,088 (61 %) |
| two masked rows u*, u_prox | 40,480 | 9,760 | 50,240 |
| 241 opened columns | 38,560 | 11,568 | 50,128 |
| 241 column salts | 7,712 | 7,712 | 15,424 |
| s | 16 | 16 | 32 |

The row split of the tail commitment is chosen (publicly, by a rule the verifier recomputes) to minimise the
opening; with the default "square" split the single-query tail opening would be larger.

At Q = 256 the proof costs 5.1 kB per query, less than the ciphertext it certifies (9.2 kB or 21.5 kB).

## 3. Amortised: Q queries, one tail commitment, one sumcheck

One proof for Q ciphertexts: a query index is added as extra variables, the batching vectors are computed
once, and each query keeps its own activation claim (Q claims at the same point, each masked by its own
mask). Prover time is the proof only (without the ciphertexts).

Laptop (CPU):

| n | prover backend | Q | proof bytes | **bytes / query** | prover s | **prover ms / query** | verifier numpy ms | **numpy ms / query** | verifier C 1 thread ms | **C 1 thread ms / query** | verifier C 8 threads ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | numpy | 1 | 301,956 | **301,956** | 0.68 | **676.1** | 637.7 | **637.74** | 31.1 | **31.10** | 26.5 |
| 1024 | numpy | 16 | 508,724 | **31,795** | 1.98 | **123.5** | 719.5 | **44.97** | 50.6 | **3.16** | 45.0 |
| 1024 | numpy | 64 | 771,796 | **12,059** | 7.57 | **118.3** | 579.1 | **9.05** | 65.5 | **1.02** | 59.6 |
| 1024 | numpy | 256 | 1,293,684 | **5,053** | 24.38 | **95.2** | 594.2 | **2.32** | 123.7 | **0.48** | 121.8 |
| 1024 | native | 1 | 301,956 | **301,956** | 0.11 | **108.6** | 436.4 | **436.39** | 31.8 | **31.77** | 26.9 |
| 1024 | native | 16 | 508,724 | **31,795** | 0.98 | **61.1** | 359.2 | **22.45** | 45.8 | **2.86** | 40.1 |
| 1024 | native | 64 | 771,796 | **12,059** | 5.48 | **85.6** | 617.3 | **9.65** | 69.9 | **1.09** | 65.6 |
| 1024 | native | 256 | 1,293,684 | **5,053** | 27.63 | **107.9** | 758.1 | **2.96** | 190.5 | **0.74** | 140.7 |
| 2560 | numpy | 1 | 301,956 | **301,956** | 1.34 | **1339.3** | 1297.0 | **1297.03** | 52.0 | **52.02** | 30.2 |
| 2560 | numpy | 16 | 508,724 | **31,795** | 2.61 | **163.0** | 1304.0 | **81.50** | 73.5 | **4.59** | 49.9 |
| 2560 | numpy | 64 | 771,796 | **12,059** | 8.34 | **130.4** | 1853.9 | **28.97** | 106.5 | **1.66** | 77.2 |
| 2560 | numpy | 256 | 1,293,684 | **5,053** | 24.73 | **96.6** | 2230.6 | **8.71** | 221.6 | **0.87** | 198.3 |
| 2560 | native | 1 | 301,956 | **301,956** | 0.12 | **120.8** | 2112.0 | **2111.98** | 57.8 | **57.78** | 35.4 |
| 2560 | native | 16 | 508,724 | **31,795** | 1.35 | **84.2** | 2072.1 | **129.51** | 74.4 | **4.65** | 50.6 |
| 2560 | native | 64 | 771,796 | **12,059** | 5.42 | **84.8** | 1335.3 | **20.86** | 94.9 | **1.48** | 75.0 |
| 2560 | native | 256 | 1,293,684 | **5,053** | 18.80 | **73.4** | 1328.3 | **5.19** | 158.3 | **0.62** | 135.9 |

The verifier columns of a `numpy` row and of the `native` row with the same (n, Q) measure the same
verification on two different proofs; their spread (for example 1297 ms and 2112 ms) is the noise of this
machine, not an effect of the prover backend.

Pod (CPU with the C helpers on 16 threads, then GPU), prover only:

| n | Q | **bytes / query** | CPU native: prover s | **CPU native ms / query** | GPU: prover s | **GPU ms / query** |
|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 301,956 | 0.21 | **213.1** | 0.19 | **194.5** |
| 1024 | 16 | 31,795 | 1.65 | **103.0** | 0.62 | **38.8** |
| 1024 | 64 | 12,059 | 8.17 | **127.6** | 1.27 | **19.8** |
| 1024 | 256 | 5,053 | 34.06 | **133.0** | 2.66 | **10.4** |
| 2560 | 1 | 301,956 | 0.22 | **221.5** | 0.18 | **184.2** |
| 2560 | 16 | 31,795 | 1.64 | **102.6** | 0.61 | **38.3** |
| 2560 | 64 | 12,059 | 8.22 | **128.4** | 1.22 | **19.1** |
| 2560 | 256 | 5,053 | 34.44 | **134.5** | 2.97 | **11.6** |

Where the prover's time goes (seconds; Q = 256):

| machine, backend | n | commit | batching vectors | sumcheck | openings | proof total |
|---|---|---:|---:|---:|---:|---:|
| laptop, numpy | 1024 | 16.42 | 0.57 | 6.68 | 0.71 | 24.38 |
| laptop, native | 1024 | 17.99 | 0.04 | 8.60 | 0.99 | 27.63 |
| laptop, numpy | 2560 | 14.98 | 1.61 | 7.20 | 0.94 | 24.73 |
| laptop, native | 2560 | 12.51 | 0.07 | 5.65 | 0.57 | 18.80 |
| pod, native | 1024 | 24.06 | 0.03 | 9.06 | 0.89 | 34.06 |
| pod, native | 2560 | 24.25 | 0.09 | 9.21 | 0.89 | 34.44 |
| pod, gpu | 1024 | 0.89 | 0.03 | 0.89 | 0.85 | 2.66 |
| pod, gpu | 2560 | 0.86 | 0.09 | 1.16 | 0.85 | 2.97 |

Where the verifier's time goes (laptop, milliseconds):

| n | Q | backend | batching vectors | sumcheck checks | openings | total |
|---|---:|---|---:|---:|---:|---:|
| 1024 | 1 | numpy | 617.1 | 4.3 | 15.3 | 637.7 |
| 1024 | 1 | C, 1 thread | 10.8 | 4.1 | 15.2 | 31.1 |
| 1024 | 256 | numpy | 489.6 | 5.7 | 94.8 | 594.2 |
| 1024 | 256 | C, 1 thread | 20.9 | 5.7 | 92.9 | 123.7 |
| 2560 | 1 | numpy | 1276.4 | 4.3 | 15.3 | 1297.0 |
| 2560 | 1 | C, 1 thread | 31.6 | 4.3 | 15.2 | 52.0 |
| 2560 | 256 | numpy | 2079.3 | 6.1 | 137.9 | 2230.6 |
| 2560 | 256 | C, 1 thread | 74.6 | 6.1 | 133.0 | 221.6 |

What the tables say:

1. **Size per query falls as expected** for a square-root opening: 302 kB, 31.8 kB, 12.1 kB, 5.1 kB for
   Q = 1, 16, 64, 256. From Q = 1 to Q = 256 the tail table grows 256 times and its opening 6.3 times; the
   mask-polynomial opening (114 kB) is paid once per proof.
2. **Alice's time per query falls almost like 1/Q.** Her batching vectors are computed once per proof
   whatever Q; only the opening check grows (re-encoding two rows of 2^14 coefficients and 241 columns of
   260 entries at Q = 256). With the C helper on one thread: 31 / 52 ms for one query, **0.5 to 0.9 ms per
   query at Q = 256**. In pure NumPy: 0.6 / 1.3 s for one query, 2 to 9 ms per query at Q = 256.
3. **The CPU prover does not amortise below about 60 to 160 ms per query.** The commitment (NumPy NTT and
   SHA-256 over the encoded table) and the sumcheck are linear in Q and are single-threaded NumPy; only the
   batching vectors and the openings amortise. One run each for Q >= 64 on busy machines: read these rows
   to within a few tens of percent (the laptop `native` rows at Q = 256 differ by 47 % between the two key
   sizes although the two proofs do the same work apart from the batching vectors).
4. **GPU.** On the pod at Q = 256 the proof takes 2.7 to 3.0 s (**10 to 12 ms per query**) against 34 s for
   the C-assisted CPU prover on the same machine, and 19 to 28 s on the laptop. What is left is about one
   third each of: host-side work of the commitment (random rows, 131,072 salted leaf hashes of 2,080 bytes,
   Merkle tree), the sumcheck (generic CuPy: hundreds of small kernel launches per round; a dedicated
   degree-3 round kernel would remove most of it), and the two openings (NumPy). For Q <= 16 the GPU hardly
   matters. A GPU kernel for salted leaves and a round kernel are the obvious next steps; neither is done.
5. A detail found on the way: on the pod (NumPy 2.1.2) the host-side transposition of the encoded matrix
   (260 x 131,072 words) took 6.3 s, against 0.14 s on the laptop (NumPy 2.3.5) and 0.06 s when done on the
   GPU before the download. `ligero.commit` and `ligero_zk.commit` do this transposition on the host, so on
   the pod's CPU path about a quarter of the 24 s commit at Q = 256 is probably this one line (not measured
   separately on the CPU path).

## 4. What would make the proof smaller (not implemented; estimates)

- **Merkle multiproofs.** 61 % of a single-query proof is 482 separate Merkle paths. Sending each needed
  sibling once would save about 67 kB per opening (counted on 200 random query sets for each tree depth
  used here), i.e. about 302 kB -> 168 kB for one query and 5.05 -> 4.5 kB per query at Q = 256.
- **One commitment for the tail and the mask polynomial.** The mask polynomial g (43 to 67 coefficients in
  the extension field) has its own commitment because its opening uses other column weights (1, r, r^2, r^3)
  than the tail's multilinear opening. Putting g in two extra rows of the tail matrix and sending a second
  masked evaluation row would remove the second tree. For one query that is about 86 kB less (114 kB saved,
  one more row of 1,265 extension elements and four more entries per opened column added), at the price of a
  custom two-row variant of the hiding Ligero opening (new code in the commitment scheme, new simulation
  argument). It does not help large batches: at Q = 256 the extra row alone (266 kB) is longer than the
  opening it replaces.
- **A hiding FRI-based opening.** `zkprobe/pcs/basefold.py` is available but is **not hiding** (its sumcheck
  messages, its final message and every opened leaf are linear functions of the table), so it is not used
  here. Its own size function gives, for one non-hiding opening at 100 bits (121 queries, rate 1/8):

  | tail table | hiding Ligero opening used here | basefold, not hiding (`expected_proof_size`, mean) |
  |---|---:|---:|
  | 2^14 (Q = 1) | 187,024 | 64,361 |
  | 2^18 (Q = 16) | 393,296 | 131,434 |
  | 2^20 (Q = 64) | 655,472 | 178,538 |
  | 2^22 (Q = 256) | 1,172,112 | 221,991 |

  (No basefold opening was run for this table; the right column is that module's size formula averaged over
  64 random query sets.) A hiding version would need at least a masking polynomial committed alongside the
  table and opened at the same positions, and a salt per opened leaf. Counting one more initial oracle
  opened at the same 121 positions and 32 bytes of salt per opened leaf, I estimate about **110 kB at 2^14
  and 310 kB at 2^22**; this is arithmetic on the proof layout, not a design that has been analysed.
  Because basefold proves an inner product with an arbitrary public weight table, the value g(r) could be
  opened from the same commitment, which would also remove the 114 kB second opening. On these estimates a
  hiding FRI-based version would be around 0.11 MB for one query (against 0.30 MB) and around 0.31 MB for
  256 queries (against 1.29 MB), i.e. about 1.2 kB per query. Prover and verifier times were not estimated.

## 5. Limits of these measurements

- The machines were shared and busy; single runs for Q >= 64; NumPy figures vary by tens of percent.
- Pod CPU `native` rows use 16 OpenMP threads (in a first run with the default 128 threads on that loaded
  machine the C-assisted prover was no faster than the NumPy one); laptop `native` prover rows use 32.
- Only the laptop was used for the verifier tables. The pod's verifier figures are in the JSON file.
- The witness is random; a real batch of queries would be proven by the same code path with the same sizes.
- Soundness and zero-knowledge are not measured here: see the module docstring for what is argued and what
  is only tested.

## Commands

```sh
python3 tests/test_deferred_proof.py                                   # 39 tests in about 8 s (42 with a CUDA device)
sh zkprobe/native/build.sh                                             # C helpers (optional)
python3 tests/test_deferred_proof.py --bench --out PREFIX              # laptop: numpy and native rows
python3 tests/test_deferred_proof.py --bench --qs 1 --reps 10 --out PREFIX          # single-query table
python  tests/test_deferred_proof.py --bench --gpu --backends native,gpu --threads 16 --out PREFIX   # pod
python  tests/test_deferred_proof.py --bench --gpu --backends gpu --threads 16 --out PREFIX          # pod, GPU rows
```

`bench/deferred_proof.json` holds the four runs (`local_cpu`, `local_cpu_single_query_best_of_10`,
`pod_cpu_native_16_threads`, `pod_gpu`) with every phase of every row, and the size comparison of section 4.
The GPU rows are from the last command; the GPU rows of the run before it are not kept, because they were
taken before the transposition of item 5 was moved to the GPU (commit 7.1 s instead of 0.9 s at Q = 256).
