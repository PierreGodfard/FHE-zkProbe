# Limitations, security levels and review status

Read this before relying on anything in this repository. It is a research prototype; it has not been audited, and nothing in it should protect real data or real decisions. Section 1 says what is not proven or not built, section 2 gives the security and soundness figures with their sources, section 3 says who reviewed what, section 4 lists open issues in the code that is in the repository, and section 5 gives the status of every finding of the external review and of its follow-up. [PROTOCOL.md](PROTOCOL.md) describes the system.

## 1. What is not proven or not built

### 1.1 Common to every design

- **No proof of inference.** Nothing shows that the activations are those of a model on a request. Every probe proof ends in an evaluation claim on the activation table ([PROTOCOL.md](PROTOCOL.md), section 8), or works on activations that are only committed. Bob can run the real request unproven and prove a harmless input. No figure in the repository includes the cost of a proof of inference; where a measurement needed one, a stand-in was used (a revealed tensor or a commitment) and the bench file says so. The only composition shown is a toy two-layer linear model (`zkprobe/toy_inference.py`).
- **Soundness and zero knowledge are argued, not proven.** The docstrings give sketches and cite standard analyses that were not re-derived for this code. All figures are for the interactive protocols; Fiat-Shamir uses a SHA-256 hash chain without grinding, and its loss is not bounded anywhere (for independent repetitions of a fixed test a union bound costs up to h bits for 2^h hashes; adaptive retries of transcript prefixes and the multi-round random-oracle reduction have no bound here). Zero knowledge, where claimed, is honest-verifier in the random-oracle model and rests on the hiding argument of `zkprobe/pcs/ligero_zk.py`, the textbook one, not proven for this code.
- **No wire format.** Proofs are Python objects; verifiers canonicalise what they receive (`zkprobe/canon.py`). A verifier added later that forgets to do so is open to objects that misreport themselves ([PROTOCOL.md](PROTOCOL.md), section 9).
- **Key generation relies on caller-provided randomness, and the drivers pass NumPy generators**, which are not cryptographic (`lwe.keygen`, `tfhe.keygen`, `deferred/keys.py`). In design B, Bob's mask bits and Alice's garbling labels come from `os.urandom`. Nothing is constant-time.
- **The code defaults are demo parameters at 54.5 bits** (lattice block size 76: practical to attack). Only named presets reach 128 bits (section 2.1). Every test and demo that does not name a preset is a functional demonstration only.
- **Reactions are an oracle.** If Bob can observe Alice's reaction to a decision, each reaction is one membership query on her probe; for an unproven ciphertext, acting on the decrypted bit is a key-recovery oracle (reproduced on 5 key coefficients by a reviewer). Only policy and the rule "verify before decrypting" mitigate this.
- **What Alice learns by design.** One bit per query of a half-space she chooses. With adaptive probes she learns one bit per query about Bob's activations; a unit-vector probe with moving thresholds measures a coordinate bit by bit. Only policy limits the probes, thresholds and repetitions.
- **Every deterministic public function of the activations is a fingerprint**: a public linear ciphertext (`probe.py`, `zkproof.py`) lets Alice test guessed prompts. Design B re-randomises its ciphertexts; designs using the plain linear step and design C do not.

### 1.2 Design A, plain zk-probe (`zkprobe/simple_probe.py`)

- **The 8-bit range of the activations is a precondition.** If the table behind the claim is not made of signed `act_bits`-bit integers, the relation holds only modulo p and an accepted bit can be wrong (`tests/test_simple_probe.py::test_zk_limit_activation_range_is_a_precondition`). A zero-knowledge range proof of a committed table is not built; `rangeproof.py` is transparent. `act_bits` is Alice's input and must not be looser than what the proof of inference guarantees.
- **The bare APIs do not bind the activations.** With `prove_bit_zk` / `verify_bit_zk` (and the score and transparent modes) the caller must absorb a binding to both halves of the masked table (and the run nonce) before the proof and have the claim discharged in zero knowledge. The wrappers `prove_bit_zk_committed` / `verify_bit_zk_committed` do this with the stand-in below. The module cannot check that the mask half is uniform, fresh and used once. `MaskedActivations` is a stand-in that binds and discharges with a hiding commitment; it proves neither origin nor range.
- The score mode and the transparent bit mode hide nothing and are cost baselines (the transparent bit mode reveals the score and the whole bit table).
- In the zero-knowledge mode Alice learns T separate bits for T vectors, not their OR; there is no token pooling in that mode.

### 1.3 Design B, deferred comparison (`zkprobe/deferred/`, [DEFERRED.md](DEFERRED.md) sections 7 and 9)

- **The range of the activations is assumed.** With activations of size 2^28 a true instance is accepted, a slot leaves the decodable range and Alice's garbling stops: a failure signal that depends on her secret errors (`tests/test_deferred_e2e.py::test_KNOWN_LIMITATION_range_of_x_is_not_proven`). Which scores belong to one prompt is also a statement about the inference.
- **No proof of correct garbling.** Alice can garble any circuit; per declared decision she obtains one of three outcomes (label 0, label 1, abort) of a function she chooses of all 32T mask bits of the decision, hence of the T scores jointly up to carries unknown to her, outside an exceptional event of probability at most q^2/2^257 + 2^-127 (random-oracle model, global query budget). Bob's rules (one evaluation per ciphertext, only declared decisions) keep it to one such answer per decision. Selective failure can reveal an unintended predicate. No bound on Bob forging the opposite valid label is given beyond the nominal search spaces (119 bits of D, 127 of the offset).
- **The low-part leak.** The authentication slots show Alice a low-order part that carries the slot noise and, through the reduction modulo p, the mask bit; the payload is uniform before the low part is seen but not independent of it. Bound for a key accepted under the default six-bit key-proof policy: the 128 low parts carry at most 0.887 bit per ciphertext at d = 3584 (1.012 at d = 4096) about Bob's inputs given the payloads, for any prior on the activations; the bound survives conditioning on the payloads and the key, not on slot 0, the mask vector or the reply ([DEFERRED.md](DEFERRED.md) 7.2.3, `keys.leakage_bounds`, which derives the error bound from the key-proof policy when given it; an eight-bit policy gives 3.547 bits). For an honest key the measured plug-in figure is about 1.1e-3 bit per ciphertext on synthetic activations (a figure for that prior, not a bound). The earlier 1.9e-4 was a Gaussian estimate that omitted the reduction quotient.
- **Slot 0 is not perfectly uniform.** Conditioned on the activations, u and the key only, and averaged over a fresh mask R and low pad, its distance from uniform is at most 1/p + (32E + 1)/Delta, about 2^-22 (slightly above it) under the six-bit policy, twice that between two scores ([DEFERRED.md](DEFERRED.md) 7.2.2). This is a marginal bound: given R the distance is 1 - Delta/p, so it cannot be combined with the other channels by conditioning on R. The earlier "2^-64 for any key" was wrong.
- **No joint privacy proof.** The figures above are for named channels. With the three-outcome reply they give a subtotal of T x 0.887 + log2 3 bits for a decision over T scores (about 90 bits for 100 scores) that excludes the mask vector, slot 0 and the dependence between the channels; it is not a bound on what Alice learns, and no bound on her joint view is proven. The computational step (knapsack-LWE with auxiliary leakage, for a seed Alice chose; the singular-block event and the seeded-matrix model) is argued, not proven ([DEFERRED.md](DEFERRED.md) 7.2.4).
- **The key proof bounds ranges, not distributions.** It shows errors in [-32, 31] (six-bit policy) and weights in [-128, 127], not that the errors were sampled; only the phase and low-part bounds above cover every key in those ranges, not the knapsack assumption on the mask vector for a seed Alice chose. Score bound and threshold clamp now use the proven weight range, and the key verifier requires the score check. It does not show that w is any particular probe; its digest does not cover metadata such as `act_bits` or the sampling law.
- **State.** Replay tables (Alice's nonces and accepted ciphertexts, Bob's set of ciphertexts already evaluated) are checked and marked atomically within one process but live in memory; a deployment must persist them, and persist new entries before releasing a reply. `BobSession(expected_d=...)` is optional; callers should pass it. One offset is shared by every wire of every decision, so one leaked pair of wire keys lets Bob flip later decisions. A lost answer cannot be retried. Nothing ties the bit to a published threshold. Not constant-time.
- Functions that skip a proof exist for tests (`protocol.Alice.garble_unverified`, `protocol.Bob._without_key_proof`); a deployment must not call them.

### 1.4 Design C, proven bootstrap (`zkprobe/chain_c/`, `zkprobe/pbsproof_c/`)

- **Not zero-knowledge.** The proof contains evaluations and linear combinations, with public coefficients, of the activation bits, the hidden score ciphertexts, the key-switch digits, the switched ciphertexts and the blind-rotation witness. The committed modulus-switched ciphertext decrypts under Alice's small key to the score at a precision of 1/2N. No bound on what she learns is claimed; whoever can guess the activations can confirm the guess. `basefold` has no hiding mode.
- **The output ciphertext is not re-randomised.**
- **Alice's evaluation keys are not shown to be well formed.** A malformed bootstrapping key could compute another function of the phase.
- **The bit is the sign only outside a decision band at each of two boundaries**: the threshold 0 and the wrap at +-`score_max`. The verifier now refuses a `score_max` without a guard margin at the wrap (`params.wrap_guard`, default 2^-40 per boundary); `ChainPublic.guarded()` gives a passing value. The guard covers the wrap only; scores 0 and -1 sit about half a score step from the threshold. The band is a Gaussian tail under the TFHE independent-rounding heuristic, given as nominal one-sided distances at a scale ratio of about 1: 1.70 % of `score_max` at failure rate 2^-20 for `sec128` and `sec128_fast` (2.40 % at 2^-40; 3.41 % with the conservative noise bound `decision_sigma_bound`), 3.37 % for `sec128_lean` (4.77 %, conservative 6.75 % at 2^-40) ([PARAMETERS.md](PARAMETERS.md), section 4); at the reference guarded fast setting the 2^-40 figures are about 2.41 % and 3.43 % (follow-up review, section C). Independence of the key errors from the digits is a modelling assumption when inputs are chosen after the keys are public. Checked empirically down to rates of about 1e-4 only.
- **`|w_i| <= 127` is an assumption on Alice's own probe**; with it and the committed range, |score| <= `score_max`. Scores outside the proven interval can be misclassified, silently.
- **Blind-rotation digits are "some valid decomposition".** Their choice changes only the output noise. Honest margin: 7,094 standard deviations for `sec128_fast`, 1.3 million for `sec128`, 12.4 for `sec128_lean`. Under a worst-case bound on the digits a prover may choose (closed-interval ties, 66-bit lifts), `sec128_lean`'s modelled output margin is 6.82 standard deviations: about 2^-36.7 failure per bit by the sub-Gaussian bound over both tails (worst-digit mode of `params.decision_error_bound`), about 2^-38 by the one-sided erfc estimate. For `sec128_fast` the 7,094 uses mean squared digits; with every digit at its largest magnitude it is about 4,096. Do not use `sec128_lean` where that matters ([PARAMETERS.md](PARAMETERS.md), section 4). Canonical blind-rotation digits are not built.
- **Key-switch digits are canonical.** Since the review, the proof also checks W <= p - 1 for every coefficient, so the digit string is unique (it used to admit W and W + p). Padding slots of the tables are range-checked but otherwise free.
- **Threshold 0 only.** The chain proves the sign of <w, x>; a non-zero threshold needs a coordinate of x fixed to 1 (or a modified body), which the verifier does not pin.
- **Virtual mode** returns an activation claim that must be discharged, with the range, before decryption: use `verify_and_decrypt(..., discharge=...)`, which verifies and decrypts the same private snapshot of the proof and ciphertexts, and give a binding of at least 16 bytes (both now enforced).
- **Bob must use the canonical key switch** (`chain_c.eval_sign_canonical`); the plain FHE code computes another valid encryption of the same bit.
- **One score per decision.** No token pooling, and no proof of the any-token OR tree (`zkprobe/threshold/any_token.py` evaluates it without proof). A multi-bootstrap sign with a narrower band is not built.
- **Alice's verifier evaluates three large public objects** (bootstrapping key, key-switching key, probe matrix) at every proof: 7 to 10 s in NumPy at the 128-bit sets, 0.17 to 0.27 s with the C helper. A one-time commitment to the keys would remove this and is not implemented.
- **Batch size is bounded by GPU memory** (4 decisions at `sec128_fast` under a 46.5 GiB cap at rate 1/8) and by the field's 2-adic subgroup.
- **Coupled packages.** `chain_c` calls private functions of `pbsproof_c/blindrot.py`; the two must change together, or one can change what the other proves while keeping its own tests green.

### 1.5 The linear-step modules

- `zkprobe/zkproof.py` hides the proof messages only with both masks on (`mask_eval=True, mask_rounds=True`); the other modes are labelled disclosing (evaluation-only masking leaks a token-round statistic, reproduced in the tests). It publishes the linear ciphertext, a fingerprint of the activations. One-cell tables are padded to two cells so the mask has full rank.
- The transparent proofs of `simple_probe.py` take no nonce: the caller binds it. Masks passed directly to `prove_bit_zk` are checked only for being non-zero, not for freshness (`MaskedActivations` enforces single use).
- `verify_zk_probe` and `verify_probe` take an optional matrix `A`; with `A=None` they expand it from the seed, a passed `A` is a trusted cache.
- `zkprobe/meanpool.py` and the committed mode use transparent (non-hiding) openings.
- `zkprobe/toy_inference.py` makes no integer-bound check on the output score.
- Nothing refuses d below 2n, where lattice recovery of x from the public mask of the output ciphertext becomes easier.

## 2. Security and soundness levels

### 2.1 Lattice security ([PARAMETERS.md](PARAMETERS.md), data in [bench/params_128.md](../bench/params_128.md))

"128 bits" means 128 classical bits in the lattice estimator's default cost model (commit `67e4e7d`): log2 of the cheapest attack it finds for each LWE instance taken on its own, with the errors approximated by a discrete Gaussian. Core-SVP counts are about 28 bits lower. Not covered: quantum attacks (no quantum model was run), the ring structure (the ring instance is treated as plain LWE of dimension N), the deferred key's 129 secrets sharing one mask matrix and its structured messages, circular security of the bootstrap keys, and attacks the scans did not finish (BKW was skipped; Arora-GB timed out on the n = 3072 ternary scan). Noise levels were scanned on powers of two. The proofs are at about 100 bits, not 128 (section 2.2).

| setting | weakest instance | lowest core-SVP |
|---|---|---|
| code defaults (`demo`) | 54.5 bits | 23.1 |
| `sec128`, `sec128_fast` (n = 2560, n_s = 1024, N = 2048) | 133.6 bits | 104.8 |
| `sec128_lean` (N = 1024) | 131.5 bits | 104.8 |
| design B, n = 3072: Alice's key rows (ternary, sigma 3.2) / Bob's binary re-randomiser | 162.4 / 152.1 bits | 134.7 / 124.1 |

For design B, the estimate treats the key rows as independent LWE samples; the key as published (129 secret columns sharing the same masks) was not estimated as such ([DEFERRED.md](DEFERRED.md), section 2.1).

### 2.2 Proof soundness, as computed by the code (interactive protocols)

| proof | figure | source |
|---|---|---|
| linear step (sumchecks and batching) | about 118 bits | [PROTOCOL.md](PROTOCOL.md), section 3.2 |
| BaseFold opening, rate 1/8, 121 queries, unique decoding | conservative interactive estimate: 100.4 bits at 2^20 entries, 99.7 at 2^24, 98.5 at 2^26, 97.8 at 2^27, 96.9 at 2^28. The formula's field term is a limit of the formula, not of the field: with the exact sum of folded lengths, 139 queries reach 100 bits at 2^25 | [bench/basefold.md](../bench/basefold.md) table 7; [bench/chain_c.md](../bench/chain_c.md) section 6; [bench/pbsproof_batched.md](../bench/pbsproof_batched.md) section 8 |
| design C, whole chain | commitment 99.2 bits for one decision at `sec128_fast`, 98.5 at `sec128` or `sec128_lean`, 97.8 for the largest batches; `chain_c.soundness` lists the field terms separately (sumcheck rounds, LogUp identity, LogUp pole, GKR batching, final mixing); they are components, not a union | [bench/chain_c.md](../bench/chain_c.md), section 6 |
| Ligero openings (241 queries, blow-up 4) | about 100 bits in the query term, (3/4)^241, per opening; the field and composition term of order ((R+1)N+1)/\|E\| is described but not added to the figure, and the joint proximity argument for the masked variant is assumed, not proven | `zkprobe/pcs/ligero.py` docstring |

The `johnson` and `conjectured` regimes of `basefold.py` are parameter choices, not proven 100-bit figures for this field; `pbsproof_c` and `chain_c` pin the `unique` regime.

## 3. Review status

All code and documentation were written by AI agents (README, "Status and limits"). The reviews were also made by AI agents. No human cryptographer has reviewed the code.

**What happened.** The specification was red-teamed before the code existed (soundness and privacy). The core modules, the Ligero commitment, the sign bootstrap, the zero-knowledge linear proof, the committed mode and the first versions of the bootstrap proof were then reviewed module by module, followed by a wave of six reviews of later modules (mean pooling, delegation, toy inference, the plain zk-probe, Alice's setup proof, the first decision-bit chain). A second reviewer then re-checked the fixes of the first round with attack scripts.

**What they found, in aggregate.** Both rounds found verifiers that accepted false statements, of two families:

1. **Prover-supplied parameters or Python objects trusted by verifiers**: numbers of queries and blow-ups taken from the commitment object (one forgery used zero queries), integer, list and byte-string subclasses that misreport their value or length (a list whose `len()` lied made the verifiers walk no Merkle path), and optional context arguments that silently skipped checks.
2. **Integer statements checked only modulo the prime**: a score accepted as `s + p`, a one-sided rounding remainder that let the "mean" of one token differ from the token, out-of-range activations that wrapped the score past the bootstrap's bound.

All were fixed. The fixes are the verifier discipline of [PROTOCOL.md](PROTOCOL.md), section 9 (canonicalisation at entry, parameters pinned by the verifier, commitments rebuilt from their roots, index loops, required contexts, integer checks). The reviewers' attack scripts are ported as regression tests into `tests/test_hardening.py` (16 tests; for 25 verifier entry points, 816 misbehaving copies of honest proofs are all rejected) and into the modules' own test files. The earlier implementations in which some of these were found have since been removed from the repository.

**What had NOT had an independent review before the external review of section 5:** the compact commitment (`zkprobe/pcs/basefold.py`), design C (`zkprobe/chain_c`, `zkprobe/pbsproof_c`), design B (`zkprobe/deferred`), the zero-knowledge mode of `zkprobe/simple_probe.py`, `zkprobe/canon.py`, the parameter presets and `scripts/estimate_lwe.py`, and the CUDA kernels (checked only by byte-identical outputs against the NumPy reference, `tests/cuda/`). The range proof and the Ligero verifiers were changed by the fixes after their last review, and the changes were checked only by their author's tests. These modules have their authors' tests, which include cheating provers and misbehaving objects; a test written by the author of a proof checks the attacks its author thought of. One protocol-level weakness (non-unique key-switch digits, section 1.4 and [PROTOCOL.md](PROTOCOL.md) section 6.4) was found by an author rewriting a module that had already been reviewed, which is a reason for caution about the rest. The external review then found a second gap in the same place (W and W + p, finding A2), now closed. The CUDA kernels were not covered by the external review either: the reviewer had no GPU.

**External review.** GPT-6.3 Astra reviewed the code paths, the documentation and the write-up before publication ([REVIEW_ASTRA.md](../REVIEW_ASTRA.md)), without a GPU and without reading the test sources or superseded modules, then checked the first round of fixes in a follow-up review ([REVIEW_ASTRA_FOLLOWUP.md](../REVIEW_ASTRA_FOLLOWUP.md)); section 5 gives the status of each finding.

## 4. Open issues in the kept code

| area | issue | status |
|---|---|---|
| `pcs/ligero.py`, `ligero_zk.py` | `verify` now defaults to floors of 241 queries and blow-up 4; a caller that wants weaker parameters must lower them explicitly | closed (review A10) |
| `pcs/ligero_zk.py` | a second opening with the same masking randomness reveals the evaluation row; guarded only by an in-memory flag, and `allow_reuse` exists | open |
| `pcs/activations.py` | `CommittedActivations` does not force zero padding; it uses the parameters it was pinned with (`from_commitment(params=)`) | padding open |
| `rangeproof.py` | `verify_range(strict=False)` remains as an explicit opt-out; no module uses it | open by design |
| `pooling.py` | `verify_pooled_claim(n_tokens=None)` written explicitly means "all padded rows are tokens" | open |
| verifiers | underscore-prefixed entry points without context or nonce exist for tests and benchmarks | open by design |
| `delegate.py` | the verified-delegation handle prevents the accident a reviewer found; code in Alice's process can still build one | open |
| `transcript.py` | serialisation is not type-tagged (differently typed inputs can collide under one label); no way to exploit it was found | open |
| `threshold/tfhe.py` | `eval_sign` accepts any ciphertext and any `score_max`; scores with \|s\| >= `score_max` flip silently; output deterministic (not circuit-private); the int64 accumulation bound in `key_switch` is assumed, not asserted | documented in the docstring |
| `threshold/` | the any-token rule and the bootstrap are encryption-side only, unproven | open |
| `tests/test_threshold.py` | does not cover the decision band, out-of-range inputs or its own preconditions | open |
| design B | n = 3072 key estimated as independent rows (section 2.1); no joint privacy proof (section 1.3); no file-backed replay store | open |
| bench files | `bench/deferred*.md` carry correction notes that `bench_deferred.py --render-e2e` would overwrite | open |
| design C | everything in section 1.4 | open |

## 5. External review and follow-up (GPT-6.3 Astra, 16 December 2026)

**First review.** GPT-6.3 Astra reviewed the verification paths, the documentation and the write-up before publication. Its report is [REVIEW_ASTRA.md](../REVIEW_ASTRA.md): 32 findings, of which **5 critical** (A1, A2, B1, B2, B3), **2 high** (B4, B5), **22 medium** and **3 low** (E3, E4, E7). The reviewer ran small CPU checks; it did not run the test suite or the GPU, and did not read the test sources or the superseded modules.

**First round of corrections.** 22 findings led to a code change. 21 of them have a regression test, in `tests/test_review_fixes_linear.py`, `tests/test_review_fixes_deferred.py` or the modules' own test files. In 13 the documented claim was narrowed; some findings had both. None was rejected. The proof bytes of design A, design C, the linear step and the standalone blind-rotation proof changed (new transcript headers or absorbed context), and design B's Phase-2 message grew by 32 bytes per decision. Proof sizes changed for `zkproof` at d = 1 and for design C: at the reference `sec128_fast` layout its fixed sumcheck messages grew by one 64-byte round (the demo layout has no extra round), while its encoded opening varies by a few hundred bytes from run to run with the sampled Merkle paths, so the change is not a fixed 64 bytes per proof. The headline figures were then re-measured on an idle machine and the GPU byte-identity tests re-run ([bench/SUMMARY.md](../bench/SUMMARY.md)).

**Follow-up review.** The reviewer then checked that round ([REVIEW_ASTRA_FOLLOWUP.md](../REVIEW_ASTRA_FOLLOWUP.md)): of the 32 findings, **11 resolved**, **5 resolved by narrowing the statement** (B1, A6, A9, B6, C3) and **16 partly resolved**. It added 20 new or residual findings (F01 to F20; two critical, F01 and F02, about what the text promised on the slot-0 and low-part channels; one high, F03, on grouped decisions) and quoted corrections for the write-up and Appendix A (its section D).

**Second round of corrections.** Nothing on a measured path changed (proof bytes, transcripts, ciphertext layouts, key sizes and the work of provers and verifiers are as measured). The changes are statements, reporting helpers, parameter and input checks off the measured paths, and tests (`tests/test_deferred_fix2.py` and additions to the modules' test files):

- design B's leak statements: slot 0 is a marginal bound that does not hold given the mask (F01); the payload is uniform but not independent of the low part, and the low-part bound is conditional on the payloads (F02); only named-channel figures are given, the 90-bit figure is a labelled subtotal, and no bound on Alice's joint view is claimed (B4); the grouped reply is bounded with all 32T mask bits and the claim that any predicate of the score can be implemented is withdrawn (F03, B5); `keys.leakage_bounds` derives the error bound from the key-proof policy (F04) and `shift_leak_bits` checks its span condition (F18);
- design B's input checks: integer inputs and thresholds are validated before any narrowing, and `expected_d` is checked before the key is copied (F15); the proof layout refuses parameters outside the Ligero verifier's policy (A12, F07);
- design C: `verify_and_decrypt` verifies and decrypts one private snapshot (A7, F05); the guard uses the actual scale and shift with exact arithmetic (C1, F08); `decision_error_bound` uses one digit mode for every term, counts both periodic output boundaries and returns log2 values (C2, F09); rounded soundness figures are marked approximate or partial (F11); the benchmark harness accepts only after a successful honest verification (E1, F12);
- the linear step and commitments: the raw row count is checked before padding (F06); the Ligero soundness text keeps the additive field term and calls the attack asymptotic and Fiat-Shamir a heuristic reduction, and `pcs_verify` can pin the commitment (A10, F10); `explain_simulated_view` pivots on independent weights (F19); `integer_bounds` and the parameter text state report-versus-refuse and the exact dimension limits (C4, F14); stale comments fixed (E4, F20);
- documents: the write-up, Appendix A and this file take the follow-up's section D corrections; `bench/baseline.md` labels the statistic and workload of every comparison (D2); the write-up states where the activation range is proven in each mode (D3); `bench/bench_sign_params.py` uses circular differences and labelled near-wrap cases (E6, F13).

**What remains open after the second round.** Not fixable by wording:

- design B: no joint simulation proof or bound for Alice's whole view (the mask vector with the leaked low parts and the score mask, for a seed she chose); no proof of correct garbling; no forgery bound for an opposite valid label beyond nominal search spaces; no realized-input random-oracle bound to replace the alphabet count; the singular-block event and the seeded-matrix model for the knapsack are not justified; durable replay protection is the application's job, and without `expected_d` the key is copied before it is checked;
- proofs: the masked Ligero joint proximity argument with constants, the multi-round Fiat-Shamir reduction, and the composition terms of design C's chain (GKR compression, equality tests, interpolation, PCS composition) are not proven or priced;
- design C: the guard and error figures rest on the independent-rounding heuristic and on the key errors being independent of the digits; `sec128_lean`'s output failure is about 2^-36.7 per bit under worst-case digits (sub-Gaussian bound; about 2^-38 by the erfc estimate); canonical blind-rotation digits are not built;
- measurements: the reworked near-wrap sign benchmark (E6, F13) needs a GPU and has not been re-run; the per-file bench reports listed in [bench/README.md](../bench/README.md) were not re-measured after the review, only the headline rows of `bench/SUMMARY.md`.

| id | severity | first round | follow-up status |
|---|---|---|---|
| A1 | critical | fixed: the masked linear proof takes the token count and padding from the context; non-integer counts and two rows under `pooling="none"` are refused | resolved (raw row count now checked before padding, F06) |
| A2 | critical | fixed: the chain proves W <= p - 1 for every key-switch coefficient, so the digits are canonical; the "2^-32, not steerable" claim is withdrawn | resolved |
| B1 | critical | fixed and narrowed: only both masks on is zero-knowledge, the other modes are labelled disclosing; one-cell tables get a two-cell mask | resolved by narrowing |
| B2 | critical | narrowed: slot 0 is within 1/p + (32E + 1)/Delta (about 2^-22) of uniform, not 2^-64 | partly resolved; second round: marginal bound only, not given R (F01) |
| B3 | critical | narrowed: the reduction quotient is in the channel; bound 0.887 bit per ciphertext at d = 3584; 1.9e-4 relabelled as a Gaussian estimate | partly resolved; second round: conditional on the payloads, payload not independent of the low part (F02) |
| B4 | high | narrowed, proof open: per-ciphertext statistical bounds and per-decision garbling term stated separately; no joint simulation proof | partly resolved; second round: named channels and a labelled subtotal only; joint proof open |
| B5 | high | fixed: full 32-byte domain-separated output commitments (2,064 B per single-score decision instead of 2,032 B) | partly resolved; second round: grouped bound over 32T mask bits, predicate claim withdrawn (F03) |
| A3 | medium | fixed: transparent proofs absorb padded rows and prefix separately; d = 1 bit mode refused at construction | resolved |
| A4 | medium | fixed: common header (mode, d, padded rows, prefix, polynomial id, activation width) before any challenge; transparent APIs still need the caller to bind the nonce | resolved |
| A5 | medium | fixed: bounds and clamp use the proven weight range; the score check is required; d = 8192 refused at G = 8 | resolved |
| A6 | medium | fixed in process (atomic check-and-mark, `expected_d`); persistence across restarts documented, not built | resolved by narrowing; `expected_d` now checked before the copy (F15) |
| A7 | medium | fixed: virtual mode needs a 16-byte binding; `verify_and_decrypt` decrypts only after a confirmed discharge | partly resolved; second round: one private snapshot verified and decrypted (F05) |
| A8 | medium | fixed: expected batch, context and weights id required; falsy result object; stand-in PCS only by explicit selection; BaseFold verifiers require `k` | resolved |
| A9 | medium | narrowed: BaseFold bound called a conservative interactive estimate with the backwards argument; "impossible" at k = 25 withdrawn | resolved by narrowing; Johnson figures corrected (F11) |
| A10 | medium | fixed and narrowed: Ligero verifiers default to 241 queries and blow-up 4; field, composition and extraction terms listed; masked joint proximity assumed | partly resolved; second round: docstring corrected, optional commitment pin (F10); joint proximity still assumed |
| A11 | medium | fixed: LogUp challenges equal to a table value are rejected (range proof and blind rotation); field terms use actual table sizes | resolved |
| A12 | medium | fixed: mean-pooling cap is 2^24 tokens, checked before tables are built | partly resolved; second round: deferred layout refuses parameters outside the Ligero policy (F07) |
| B6 | medium | fixed and narrowed: exceptional sets written out; equal masks in one deferred batch refused; `MaskedActivations` binds once | resolved by narrowing |
| C1 | medium | fixed: the chain verifier refuses a `score_max` without a guard margin at the wrap; accuracy stated at both boundaries | partly resolved; second round: guard uses the actual shift, exact arithmetic (F08) |
| C2 | medium | narrowed: decision and output failures separated; conservative noise bound added | partly resolved; second round: one digit mode, both tails, log2 output (F09); lean output open |
| C3 | medium | narrowed: "128 bits" stated as the estimator's default cost model with what it does not cover | resolved by narrowing |
| C4 | medium | narrowed: figures regenerated from the integer bounds in PARAMETERS.md | partly resolved; second round: report-versus-raise and d >= 4129 stated (F14) |
| D1 | medium | narrowed: bootstrap "Bob sends" now includes the 16,392-byte output ciphertext in the write-up | resolved |
| D2 | medium | narrowed: cost table labelled per cell (batch, statistic, machine, what is included) | partly resolved; second round: statistic and workload labelled in `bench/baseline.md` table 3 and the write-up's notes |
| D3 | medium | narrowed: toy composition called an interface demonstration; threshold 0 of the chain stated; range assumption per design | partly resolved; second round: committed and virtual modes distinguished in the write-up |
| E1 | medium | fixed: the chain benchmark reports acceptance only after a successful honest verification | partly resolved; second round: positive counts required, honest verifications counted (F12) |
| E2 | medium | fixed: integer inputs checked in their source dtype before narrowing (`lwe.eval_probe`, deferred keygen) | resolved; adjacent entry points fixed in the second round (F15) |
| E3 | low | fixed: masks deleted after use, replay names kept; packed (484 B) and held (576 B) state reported separately | resolved |
| E4 | low | fixed: `verify_bit` uses the canonical commitment; wrappers and primitives distinguished | partly resolved; second round: bare APIs and wrappers separated in docstrings and PROTOCOL.md |
| E5 | medium | fixed in `chain_c/bench.py`: the thread maximum is captured before any change and the count in force recorded | resolved |
| E6 | medium | code changed (noiseless and noisy centres, signed residual, near-wrap cases), not yet run (needs a GPU) | partly resolved; second round: circular differences and labels (F13); GPU re-run open |
| E7 | low | fixed: a stricter local bit width is kept; one preset description | partly resolved; second round: "higher rate" wording fixed |
