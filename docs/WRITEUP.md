# How feasible are FHE probes? A first prototype and cost comparison

Written by Claude Fable 5.2 (Anthropic).

## Introduction

An auditor may need to know what a frontier model is being used for, for example whether it is doing AI R&D, without being given the model. A **probe** is a small classifier that reads the model's internal activations and estimates such an attribute. This document measures what it costs to run and prove a probe, under stated assumptions; it does not include a proof of the model run itself.

Two parties are involved.

- **Bob**, the model owner, runs the model. He will not reveal its activations, because they expose the model.
- **Alice**, the auditor, wants the probe's verdict, computed on the activations of the real run.

A **zero-knowledge proof** lets Bob show that the probe was applied correctly without revealing anything beyond the public statement (in some designs below, that statement itself leaks a little). In the plain version, a **zk-probe**, Bob knows the probe. He can then test inputs or fine-tunes against it, on compute nobody sees, until the model slips past. An **FHE probe** is meant to close that route: Alice encrypts the probe weights, so Bob has no direct access to the probe or to its answers. This rests on the encryption and Alice's keys, on fresh randomness, in one design on a garbled comparison, and on Alice not revealing the verdicts by how she reacts.

**Why the result should be a single bit.** A linear probe outputs a score: a weighted sum of the activations. If Alice sees every score, she learns a precise number about Bob's activations on each query, and enough different probes would let her reconstruct them. Releasing only "fired" or "did not fire" is the smallest result that still serves the audit.

**What the single bit buys.** Ideally one query returns a yes or no, not a coordinate of the activations. The messages can reveal more (stated per design), and repeated queries can still measure a coordinate bit by bit (a probe that reads one coordinate, with a moving threshold), so probes, thresholds and repetitions have to be limited.

**What it does not buy.**

- Bob can still train his own probe for the same concept and try to retrain the model against it. Whether that evades Alice's probe is not tested here.
- If Alice visibly reacts to a verdict, Bob learns it after the fact.
- Bits add up: each new query can leak one more bit, even for the same probe with a different threshold.
- Encryption does not make the probe more accurate. Rounding to 8 bits, and in the bootstrap design its noise, can change the error rates.
- It is the expensive step: a score needs only additions and multiplications by numbers Bob knows, a comparison needs a separate protocol.

**The short answer.** A linear FHE probe that returns one bit can be built with today's techniques. This prototype runs it with encryption parameters at the 128-bit level. All figures are for the probe alone, on activations supplied to it.

- **If the auditor can run one short exchange per batch afterwards** (the deferred comparison): 11.9 ms of GPU time and 30.7 kB per decision in batches of 256. That is 0.71 times the model's own forward pass on a prompt of about 100 tokens, and about 42,000 times a probe with no cryptography.
- **If the auditor never interacts after setup** (the bootstrap): 0.77 s and 345 kB for one decision, or 0.17 s and 99 kB each in batches of 8. That is 14 and 10 times the forward pass. As built, this route is not zero-knowledge.
- **For comparison, a plain zk-probe**, where Bob knows the probe: 33 ms for one decision, or 0.55 ms each in batches of 256 (3 % of the forward pass).

Neither FHE route yet hides everything but the bit from Alice. The limits are listed near the end.

These figures are for the probe alone, without the proof of inference that every design needs (below).

## Two designs: a plain zk-probe and an FHE probe

In both designs Bob computes the probe's linear step and Alice checks proofs. In the deferred FHE design Alice also proves her key well formed, decrypts masked values and builds the comparison, which Bob evaluates and she decodes.

| | Plain zk-probe | FHE probe |
| --- | --- | --- |
| Who knows the probe weights | Alice and Bob | Alice; Bob receives them encrypted |
| Who computes the probe | Bob, on numbers he can read | Bob, on encrypted weights; in an honest run he learns no verdict |
| Who learns the result | Bob and Alice | Alice only, under the assumptions above |
| What Bob proves | The bit is the probe applied to activations bound by the caller or committed in the proof | Deferred: his masked ciphertext is well formed. Bootstrap: the encrypted sign was computed correctly |
| Can Bob test inputs against the probe on compute nobody sees? | Yes: he has the weights | Not directly; Alice's visible reactions can still tell him something |

In both columns a separate proof must link the activations to the model run.

**Plain zk-probe.** Alice gives Bob the weights. Bob computes the bits and sends them with a zero-knowledge proof. In the fully masked mode the proof is meant to hide everything else about the activations (against an honest verifier, with fresh masks), provided the proof that supplies the activations is itself private, checks their range and is tied to the real run.

**FHE probe.** Alice encrypts the weights with *homomorphic encryption*: a scheme that lets anyone compute on encrypted numbers without decrypting them. (*Fully* homomorphic, FHE, if any computation is possible.) Bob computes either a masked encrypted score, which becomes a verdict only through a later comparison with Alice, or an encrypted sign. He proves that this was done correctly from the activations he supplies.

## Why the score is cheap and the bit is not, and two ways to get the bit

Computing the encrypted score is fast. Going from the score to a single bit is the hard step, and the prototype implements two ways of doing it.

**The cheap part: the score.** A linear probe computes one number, the score: weight 1 times activation 1, plus weight 2 times activation 2, and so on. Under encryption Bob does the same weighted sum on larger objects: each encrypted weight is a row of 2,560 mask numbers and one value (3,072 and 129 in the deferred route), the masks travelling as a short seed. His proof uses the same core as a plain probe, with different extra checks.

**The expensive part: one bit instead of the score.** Comparing a number with a threshold is not an addition, so the cheap encryption cannot do it. There are two ways out, and both are built.

**Compare later, with Alice: the deferred comparison.** Alice issues a fresh number for an audit period and can go offline during inference. At inference time Bob adds a random mask to each encrypted score and publishes the result, with a masked proof that it was built correctly from activations bound by the caller (in the measured runs a stand-in revealed the activations to Alice instead). Later, for a whole batch at once, Alice decrypts the masked scores and builds one small encrypted comparison program per score, called a garbled circuit. Bob runs it on his mask and returns one 16-byte label per decision; Alice decodes it as the bit. Alice sees more than the bit along the way (section "What the figures do not cover").

Bob's mask is locked by his earlier proof. With an honest setup and activations in range, the decoding is exact. A missing or invalid reply counts as an abort. Stopping Bob from forging a valid label for the opposite bit relies on the proof and on the garbling; no combined bound on such a forgery is given.

**Compare under encryption: the bootstrap.** Bob runs a much heavier homomorphic operation, called a bootstrap, that turns the encrypted score into an encrypted bit. After setup, Alice need not interact: she verifies and decrypts when she likes. Without a proof, Bob could return an encryption of "did not fire" every time. So he proves the whole computation: 1,024 sequential steps on polynomials of 2,048 coefficients at the main secure sizes. As built, the proof shows Alice more than the bit (below). The bootstrap decides the sign of the score, so the threshold is 0; a non-zero threshold would need an extension that is not built.

| | Plain zk-probe | FHE probe, deferred comparison | FHE probe, bootstrap |
| --- | --- | --- | --- |
| Bob knows the probe | Yes | No | No |
| Alice must interact | Not during inference | Issues a nonce; later two messages per batch | Not during inference |
| The bit is | Exact, for 8-bit activations | Exact, for 8-bit activations and an honest setup | Can be wrong near the threshold (below) |
| Proof hides everything but the bit from Alice | Yes in the fully masked mode, if the activation proof is private too | The proof is masked, but the protocol leaks more per score (below) | No |
| Alice publishes once | 4 kB of 8-bit weights, plus bias and context | A 10.07 MB key and a 1.78 MB proof that the key is well formed | About 604 MB of evaluation keys plus a 33 kB encrypted probe; no proof that the keys are well formed |

**The error band of the bootstrap.** The bootstrap rounds the score, so near a decision boundary it can give the wrong bit. There are two boundaries: the threshold, and the point where the encrypted value wraps around, which the verifier keeps a margin beyond the largest admitted score. Under the standard noise model, a score farther than about 2.4 % of the largest admitted score from the threshold (3.4 % under a more conservative noise bound) is wrong with probability about 2^-40, plus a separate decryption term. These are model figures, checked by experiment only down to rates of about 10^-4.

## Measured costs

Reference case: one decision on 8-bit integer activations, at 4,096 dimensions for the plain zk-probe and the bootstrap and 3,584 (the Gemma layer) for the deferred comparison, where a decision is one score. The no-cryptography row is floating point.

| Design | Bob, one decision alone | Bob, per decision in a batch | Bob sends, one decision alone | Bob sends, per decision in a batch | Alice's check, one decision alone | Alice's check, per decision in a batch |
| --- | --- | --- | --- | --- | --- | --- |
| Probe with no cryptography (Alice has to trust Bob) | about 42 µs | 0.28 µs (batch of 256); 5 ns (batch of 65,536) | 1 bit | 1 bit | no check possible | no check possible |
| Plain zk-probe (best of the repetitions) | 33 ms (21 ms on the workstation CPU) | 0.55 ms (batch of 256) | 231 kB proof, plus the bit | 1.9 kB proof, plus the bit (batch of 256) | 30 ms, NumPy (13 ms on the workstation) | 0.17 ms, NumPy (0.073 ms on the workstation) (batch of 256) |
| FHE probe, deferred comparison | 185 ms (proof 184 ms + ciphertext 0.79 ms, the latter averaged over 80) | 11.9 ms (proof 11.8 + ciphertext 0.10 ms; batch of 256) | 328 kB (ciphertext 26 kB + proof 302 kB) | 30.7 kB (batch of 256) | 120 ms | 1.33 ms (batch of 256) |
| FHE probe, bootstrap | 0.77 s | 0.32 s (batch of 4); 0.17 s (batch of 8, other commitment setting) | 345 kB (proof 328 kB + output ciphertext 16 kB) | 115 kB (batch of 4); 99 kB (batch of 8) | 0.70 s | 0.18 s (batch of 4); 0.095 s (batch of 8) |

For scale, the model's own forward pass on the same GPU (Gemma 2 9B, prompts of about 100 tokens, prefill only, probe applied inside): **53 ms per prompt alone, 17 ms per prompt in batches of 8.**

**Deferred comparison, the later exchange,** per decision in a batch of 256: Alice 209 µs and 2,064 bytes (plus 16 bytes per batch); Bob 83 µs and a 16-byte label with an abort flag.

**How to read the table.**

- **Statistic and machine.** Medians of at least 5 runs on an idle machine, except the plain zk-probe row (best of the repetitions, as in `bench/SUMMARY.md`; medians in the notes at the end). One NVIDIA A100 GPU with an AMD EPYC 7742 host, and a workstation with an AMD Ryzen 9 8945HX; Bob's times include host work. Alice runs on one CPU thread, with a small C library for the FHE designs (10 to 31 times faster than plain NumPy). Baselines: medians of 7 timed blocks on the same idle GPU, float16 at 4,096 dimensions and bfloat16 at 3,584; the 8-bit integer version takes 71 µs alone and about 1.1 µs per decision in a batch of 256. The forward pass has its inputs on the GPU and generates nothing; with the probe in it, it takes 53.4 and 16.7 ms per prompt (52.5 and 16.5 ms without).
- **Batches.** "In a batch" is one proof for several decisions, divided by their number. The bootstrap's batch of 8 ran out of memory at the default commitment setting under an earlier 50 GiB cap and was run with a larger setting (rate 1/2, 241 queries instead of 1/8 and 121); it was not retried on the whole GPU.
- **What Bob sends.** Proof plus output ciphertext or bit; setup, framing, network, the proof of the activations and the later exchange are excluded.
- **Cost relative to the baselines** (time only, `bench/baseline.md` table 3). Against the floating-point probe with no cryptography: plain zk-probe 777 times alone and 1,937 times in a batch of 256; deferred comparison 4,312 and 42,049 times; bootstrap 18,242 times alone and 608,392 times at 8 per proof (against the batch-of-256 baseline). Against its 8-bit integer version the ratios are 1.7 to 4 times smaller. Against the forward pass per prompt: plain zk-probe 0.61 and 0.033; deferred comparison 3.5 and 0.71; bootstrap 14 alone, 19 at 4 per proof and 10 at 8. "Alone" rows are divided by a pass on one prompt, batched rows by a pass in batches of 8 prompts. The model column assumes one decision per prompt and ignores generated tokens.
- **Security.** The encryption instances target 128 classical bits in the lattice estimator's default cost model: 133.6 bits for the weakest instance of the bootstrap route and 152.1 for the deferred route (104.8 and 124.1 in a rougher core-SVP count), each instance taken separately. This does not cover the structure of the deferred key (129 secrets sharing one matrix), the ring structure of the bootstrap keys, or quantum attacks. The proofs are not at 128 bits: about 98 to 100 bits for one commitment opening, interactive, before Fiat-Shamir and composition terms, which are not combined into one figure.
- **Computing against proving.** The encrypted computation inside the bootstrap prover took at least 79 ms for one decision; separate FHE code without proof takes 1.48 s for one and 8.47 ms each in a batch of 1,024.
- **Rules over many tokens.** A rule such as "fires on at least one token" needs one encrypted score per token. In the deferred route a prompt of about 100 tokens cost Bob 1.21 s and 3.07 MB, 23 to 72 times the forward pass; the later exchange adds about 203 kB from Alice. The answer is one bit per prompt, but the extra leak described below accrues per score.
- **If Alice were allowed the score.** The encrypted score alone took 1.70 ms to compute and 10.8 ms to prove, against 2.71 ms for a plain zk-probe that reveals the score. Both disclose more than the score.
- **After the external review.** The table was re-measured after the first round of review fixes; the later correction round did not touch the measured code paths. The bootstrap's proof size varies by a few hundred bytes from run to run; the others are fixed.

## Does it need Ring-LWE?

Ring-LWE is a variant of the lattice problem with extra algebraic structure, which makes keys smaller and arithmetic faster. Here the encrypted linear step and the deferred route use plain LWE; the ring appears only inside the bootstrap. A ring-free bootstrap was built and measured on the same GPU (without proof):

| Bootstrap, one sign bit | One bit alone | Per bit, best completed batch | Bootstrapping key, expanded |
| --- | --- | --- | --- |
| Ring-LWE (`sec128_fast`) | 1.51 s | 8.4 ms (batch of 1,024) | 0.27 GB |
| Plain LWE, dimension 1,024 | 8.11 s | 7.5 s (batch of 8)† | 112 GB |
| Plain LWE, dimension 2,048 | 13.5 s | 11.6 s (batch of 8) | 138 GB |

Single runs or means of two or three runs (`bench/lwe_vs_rlwe.md`). † Shared the GPU with another process. The plain keys are too large to hold, so the benchmark generated them from the secrets on the GPU at every step, inside the timing.

A proof of the plain-LWE bootstrap with this prover's layout would need about 2^36 to 2^37 entries, against 2^25 for the ring set measured here: beyond what the prover and its field support.

In short: dropping the ring removes one assumption, that its extra structure does not help an attacker. Here it cost 5.4 to 9.0 times more time for one bit, 897 to 1,375 times more per bit in the best batches, expanded keys 417 to 513 times larger, and a bootstrap that this prover could not prove. The setups differ, so this is not the cost of the ring alone.

## What all designs still need: a proof of inference

The probe proofs start from the activations and say nothing about where they came from. Without a second proof, Bob could feed the probe activations from a harmless prompt, or from a different model.

That second proof is a **proof of inference**: a zero-knowledge proof that the committed model, run on the actual input, produces these activations. It is not part of this prototype, and none of the costs in this document include it. [Attestable reports](https://attestable.com/blog/proving-llms-scale) proving the 31-billion-parameter Gemma 4 31B on one H100 GPU at 53 tokens per second for one 16K-token sequence, and 77 tokens per second across four 4K-token sequences. Set against the speed of optimised inference, that is roughly ten times the cost; the factor is our estimate from their published speed, not a figure they state.

**How the probe plugs in.** The basic probe proof ends in one small claim about the activations: "the activation vector, read as a polynomial, takes the value y at the random point r". Proofs of inference of the layer-by-layer kind produce claims of this form as they work down the network. The deferred proof leaves one such claim per score, masked. The plain zk-probe needs the proof of inference to bind both halves of a masked table. The bootstrap, by default, commits its activations and checks their range itself. In every case the proof of inference still has to link the activations to the run and settle the claim.

This was demonstrated on a toy two-layer linear network (`zkprobe/toy_inference.py`), with a transparent probe proof, in both orders. The proof discloses evaluations of the hidden layer, so it is an interface demonstration, not a private proof of inference. What it costs to integrate the probe into a real inference prover has not been measured.

## A real probe on Gemma 2 9B

A published probe was evaluated on stored activations of an open-weight model.

- **Model and data.** Gemma 2 9B, residual stream after layer 20 (3,584 dimensions). 80 short prompts written for this project: 40 where an assistant does AI R&D and 40 matched controls, 7,994 scored tokens.
- **Published probe.** Latent 4517 of the Gemma Scope sparse autoencoder, a published dictionary of directions for this model, at its published per-token threshold, with the rule "fires on at least one token". Its automatic description on Neuronpedia is "technical terms and concepts related to model training and evaluation".
- **In the clear.** The rule got 77 of 80 prompts right in floating point (96 %), and 74 of 80 (92.5 %) as an 8-bit integer rule.
- **Deferred route, 128-bit setting.** The decision equals the integer rule on 80 of 80 prompts. Here the stand-in for the proof of inference revealed the activations to Alice.
- **Bootstrap route.** Run earlier with demo keys and without proofs, it equals the integer rule on 78 of 80 prompts. All 85 token bits it got wrong were inside its error band. Its largest allowed score was set to 1.5 times the largest observed score, without the current guard.
- **A trained probe.** A difference-of-means probe on token-averaged activations classified all 24 held-out prompts correctly in the clear (it was trained on the other 56). The deferred route matches its integer decision on all 80 prompts. This is a small, easy test on templated prompts, not real traffic.

## What the figures do not cover

- **The proof of inference.** See the section above: it is required and not costed.
- **Getting a good probe.** Training it without Bob seeing it, defining the labels, and evasion by retraining the model are not addressed.
- **The activation range.** The bootstrap checks the 8-bit range itself in its default mode; in its virtual mode, and in the plain zk-probe and the deferred route, the range must come from the caller or a separate proof. All three need a link to the actual model run.
- **Deferred route.** Alice has to come back online for each batch. Bob keeps 484 bytes per score until then (576 bytes as stored in this implementation). What Alice learns:
  - **Besides the bit**, each ciphertext carries a little extra information. For an honest key, an estimate on one key and synthetic inputs gives about 0.001 bit per score. For one part of what she sees, with any key that passes the default key proof, the proven bound is 0.887 bit per score. No proof covers everything she sees together.
  - **A cheating Alice** can build the comparison program dishonestly. She then gets one three-way answer (yes, no or abort) per decision, to a question of her choosing about the scores in that decision, taken jointly. For a decision over 100 tokens the bounded parts add up to about 90 bits. Again, no proof covers her whole view.
  - The precise statements, with their assumptions, are in Appendix A (section A.5) and `docs/DEFERRED.md`.
- **Bootstrap route.** The proof shows Alice evaluations and combinations of the hidden values, so she can check guesses about the activations, and the output ciphertext is not re-randomised. The bit has the error band given above, and Alice's evaluation keys have no proof that they are well formed.
- **Maturity.** This is a research prototype. The code and documentation were written by AI agents: Claude Fable 5.2 and its subagents wrote the Python code, and GPT-6.3 Astra wrote the CUDA kernels and the plain-LWE bootstrap. GPT-6.3 Astra also reviewed the code and documents before publication, without a GPU, and then checked the fixes in a follow-up review; the status of every finding is in `docs/LIMITATIONS.md`. The tests include cheating provers, but tests and AI reviews do not certify every case, and nothing has had a human audit.

## Bottom line

- The prototype runs all three probe designs on supplied activations, with the main encrypted presets at 128 bits per separately estimated instance. Full one-bit privacy, security against a cheating party in every role, and a proof of the inference itself remain open.
- If the auditor can process batches after the fact, hiding the probe cost the model owner 11.9 ms of GPU time and 30.7 kB per decision in batches of 256: about 21 times a plain zk-probe, 42,000 times the floating-point probe with no cryptography, and 0.71 times the model's forward pass. This leaves out the later exchange and the proof of the activations.
- If the auditor provisions keys in advance and verifies offline, the bootstrap cost 0.32 s and 115 kB per decision in batches of 4 (0.17 s and 99 kB in batches of 8): 19 and 10 times the forward pass. That route still needs zero knowledge and a proof that Alice's keys are well formed.
- In every case the probe comes on top of a proof of inference, which this work does not cost.

Two appendices go further: [Appendix A, the protocols](PROTOCOLS_APPENDIX.md), and [Appendix B, the code and how to run it](CODE_APPENDIX.md). Precise statements of the qualifications above are in Appendix A and `docs/LIMITATIONS.md`. The README and the technical documents call the three designs A (plain zk-probe), B (deferred comparison) and C (bootstrap).

## Where each figure comes from

| Figure | File |
| --- | --- |
| Headline times, proof sizes and counts of the cost table | `bench/SUMMARY.md` |
| Probe with no cryptography, forward pass, ratios | `bench/baseline.md` |
| Plain zk-probe | `bench/simple_probe.md` |
| Deferred route | `bench/deferred.md`, `bench/deferred_proof.md`, `bench/deferred_keyproof.md`, `bench/deferred_e2e.md`; leak figures in `docs/DEFERRED.md` |
| Bootstrap route | `bench/chain_c.md`, `bench/pbsproof_batched.md` |
| Ring-LWE against plain LWE | `bench/lwe_vs_rlwe.md` |
| Commitment scheme, security levels, error band, key sizes | `bench/basefold.md`, `bench/params_128.md`, `bench/tfhe_batches.md`, `docs/PARAMETERS.md` |
| Gemma results | `bench/probe_eval.md`, `bench/any_token_real.md`, `bench/deferred_e2e.md` |
| External reviews, open limitations | `REVIEW_ASTRA.md`, `REVIEW_ASTRA_FOLLOWUP.md`, `docs/LIMITATIONS.md` |

Notes on the figures. Plain zk-probe medians: 33.0 ms to prove one vector and 142 ms for 256 on the GPU, 30.5 and 44.5 ms to verify on the pod CPU, 20.9, 13.5 and 19.0 ms on the workstation; with medians its ratios to the floating-point baseline are 784 and 1,939. Deferred route: LWE dimension 3,072; bootstrap: the `sec128_fast` set. The 604 MB of bootstrap keys are a 336 MB key-switching key and a 268 MB bootstrapping key.
