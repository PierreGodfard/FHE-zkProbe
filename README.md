# FHE-zkProbes

**Write-up:** [How feasible are FHE probes? A first prototype and cost comparison](https://docs.google.com/document/d/1GZU4ilgVwQG9lmSN9sGMwpAHmdAJ6pC-r0LlkzNo044/edit?usp=drivesdk) (Google Doc). Comments on it are welcome.

**This repository was made by Claude and GPT.** Claude Fable 5.2 (Anthropic) and its subagents wrote the Python code and the documentation; GPT-6.3 Astra (OpenAI) wrote the CUDA kernels and the plain-LWE bootstrap, and reviewed the project. No human has audited it.

**This is not a finished project and is not intended to be one.** It is a preliminary exploration, made to find out whether FHE-zkProbes can be efficient enough to make sense as a research direction.

FHE-zkProbes is a research prototype for running a linear probe on the internal activations of a language model and proving the result. Bob runs the model privately; Alice, an auditor, holds a linear probe (a direction, a bias and a threshold) and wants one decision bit per query: does the probe fire on the activations of this request? Every proof is a sumcheck argument over the Goldilocks field (p = 2^64 - 2^32 + 1) that ends in one evaluation claim on the activation table, the claim a proof of inference would have to discharge. When the probe is confidential it is published as LWE ciphertexts whose modulus is that same prime, so Bob's homomorphic evaluation is native arithmetic of the proof system. The repository contains three designs, measured at 128-bit lattice parameters on one A100 GPU, and **no proof of inference**: nothing here shows that the activations came from a model on a request.

For a non-technical introduction, read the write-up as a [Google Doc](https://docs.google.com/document/d/1GZU4ilgVwQG9lmSN9sGMwpAHmdAJ6pC-r0LlkzNo044/edit?usp=drivesdk) (Markdown copy: [docs/WRITEUP.md](docs/WRITEUP.md)), with its two appendices: [Appendix A, the protocols](docs/PROTOCOLS_APPENDIX.md), and [Appendix B, the code and how to run it](docs/CODE_APPENDIX.md). For what is and is not proven, read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before relying on anything; an external review, its follow-up and the status of every finding are in [REVIEW_ASTRA.md](REVIEW_ASTRA.md), [REVIEW_ASTRA_FOLLOWUP.md](REVIEW_ASTRA_FOLLOWUP.md) and [LIMITATIONS.md](docs/LIMITATIONS.md) section 5.

## The three designs

| | A. Plain zk-probe | B. FHE probe, deferred comparison | C. FHE probe, bootstrap (proven) |
|---|---|---|---|
| idea | Bob knows the weights and proves the bit in zero knowledge | Bob publishes one ciphertext per score with a zero-knowledge proof; later, in a batch, a garbled comparison gives Alice the bit | Bob turns the encrypted score into an encrypted bit with a TFHE sign bootstrap and proves the whole computation |
| probe hidden from Bob | no | yes | yes |
| score and activations hidden from Alice | yes, in the fully masked mode, if the activations are discharged privately | the proof is masked, but the protocol leaks more per score: figures exist only for named channels (the authentication low parts carry at most 0.887 bit per ciphertext given the payloads, for a key proven under the six-bit policy), and no bound on Alice's joint view is proven | **no: this proof is not zero-knowledge** |
| Alice online after setup | never | once per batch, two messages | never |
| code | `zkprobe/simple_probe.py` | `zkprobe/deferred/` (entry points in `session.py`) | `zkprobe/chain_c/`, `zkprobe/pbsproof_c/`, `zkprobe/pcs/basefold.py` |
| specification | module docstring; [PROTOCOL.md](docs/PROTOCOL.md) section 4 | [DEFERRED.md](docs/DEFERRED.md) | package docstrings; [PROTOCOL.md](docs/PROTOCOL.md) section 6 |
| demo | `tests/test_simple_probe.py` (no separate demo; 17 s) | `examples/demo_deferred.py` | `examples/demo_chain_c.py` |
| tests | `tests/test_simple_probe.py` | `tests/test_deferred*.py` (4 files) | `tests/test_chain_c.py`, `test_pbsproof_c.py`, `test_basefold.py` |
| measurements | [bench/simple_probe.md](bench/simple_probe.md) | [bench/deferred_e2e.md](bench/deferred_e2e.md) | [bench/chain_c.md](bench/chain_c.md) |

## Headline figures

One decision on one activation vector, copied from section 0 of [bench/SUMMARY.md](bench/SUMMARY.md) (idle machine: one NVIDIA A100-SXM4-80GB with an AMD EPYC 7742 limited to 27.2 cores, called "pod"; re-measured on 16 December 2026 after the external review's fixes; an AMD Ryzen 9 8945HX laptop, called "workstation"). Medians unless marked. No figure includes a proof of inference. Lattice-estimator figures are from [bench/params_128.md](bench/params_128.md) and [bench/deferred_e2e.md](bench/deferred_e2e.md).

| | A. Plain zk-probe | B. Deferred comparison | C. Proven bootstrap |
|---|---|---|---|
| parameters | d = 4096, no encryption | d = 3584, LWE dimension n = 3072 | d = 4096, set `sec128_fast` |
| LWE security (lattice estimator, default cost model, weakest instance taken on its own) | not applicable | 152.1 bits | 133.6 bits |
| Bob, one decision, GPU | 32.7 ms (best) | 185 ms | 0.77 s (0.712 s best) |
| Bob, per decision in a batch, GPU | 0.554 ms (best; 256 per proof) | 11.9 ms (256 per proof) | 0.32 s (4 per proof) |
| bytes sent, one decision | 230,688 (proof; plus the bit) | 327,564 (ciphertext and proof) | 328,376 proof + 16,392 output ciphertext* |
| bytes sent per decision in a batch | 1,852 (proof) | 30,661 | 98,856 proof + 16,392 output ciphertext* (4 per proof) |
| Alice verifies one decision | 13.4 ms (workstation, NumPy, best) | 120 ms (C helper, 1 thread); 3.76 s NumPy | 0.703 s (C helper, 1 thread); 8.99 s NumPy |
| later step per decision | none | Alice 209 us and 2,064 B; Bob 83.4 us and 16.1 B (batch of 256) | none |
| published once by Alice | nothing | key 10.07 MB and its proof 1.78 MB | key-switching key 336 MB, bootstrapping key 268 MB |
| the bit | exact (8-bit activations) | exact (8-bit activations, proven key) | sign of the score outside a band at the threshold (0) and at the wrap: nominally 1.70 % of the largest score at failure rate 2^-20, 2.40 % at 2^-40 per boundary (noise model; the verifier enforces the wrap margin, not the threshold one) |

The key sizes and the band of design C are from [docs/PARAMETERS.md](docs/PARAMETERS.md), section 1 and section 4. \* Design C's proof size varies by a few hundred bytes from run to run (the opening sends the union of the Merkle paths of random queries); the figure is that of the timed run. Proof sizes of designs A and B are fixed. The same probe with no cryptography takes about 42 µs alone and 0.28 µs per decision in a batch of 256 on the same GPU, and the model's forward pass 52.5 ms per prompt, 53.4 ms with the probe applied inside it ([bench/baseline.md](bench/baseline.md)). [bench/README.md](bench/README.md) lists every measurement file.

## Quick start on a laptop (NumPy only)

Requirements: Python 3.10 or later and NumPy. A C compiler is optional (it builds small helpers that speed up the verifiers). No GPU is needed.

```sh
git clone https://github.com/PierreGodfard/FHE-zkProbe.git zkProbes && cd zkProbes
python3 -m venv .venv && . .venv/bin/activate   # recent Debian/Ubuntu refuse a system-wide pip install
python3 -m pip install -e .            # or: pip install numpy, then export PYTHONPATH=$PWD
sh zkprobe/native/build.sh             # optional: C helpers (gcc with OpenMP)
scripts/run_all_tests.sh --fast        # every test file in parallel except tests/test_threshold.py
scripts/run_all_tests.sh               # all of them
python3 tests/test_chain_c.py          # any test file runs on its own as a script (no pytest)
```

The runner prints one PASS or FAIL line per file and exits non-zero on any failure. On a 32-thread laptop the fast suite takes about 3.5 minutes; files with GPU paths skip them without CuPy.

Demos (toy or demo-size parameters, **not secure**; times measured on the 32-thread laptop above, one process each):

| command | what it shows | time |
|---|---|---|
| `python3 examples/demo_linear.py` | the encrypted linear step and its transparent proof | 1.4 s |
| `python3 examples/demo_zk.py` | the zero-knowledge proof of the linear step | 2.7 s |
| `python3 examples/demo_committed.py` | committed activations with a range proof | 1.0 s |
| `python3 examples/demo_composition.py` | the probe claim discharged by a toy two-layer inference proof | 2.9 s |
| `python3 examples/demo_deferred.py` | design B end to end on synthetic data | 6.5 s |
| `python3 examples/demo_chain_c.py` | design C: one proof for a batch of decisions | 4.0 s |
| `python3 examples/demo_end_to_end.py` | a published probe on real activations if `data/activations/acts.npz` exists, synthetic otherwise | 20 s with `acts.npz` |
| `python3 examples/demo_any_token.py` | the any-token rule under encryption, unproven; needs `acts.npz` | 98 s (encrypts 2 prompts, 16 tokens each) |

`data/activations/acts.npz` (117 MB, Gemma 2 9B activations) is not in the repository; [docs/REPRODUCE.md](docs/REPRODUCE.md) says how to regenerate it. Everything else in `data/` is included ([data/README.md](data/README.md)).

## GPU

Install CuPy for CUDA 12 (`pip install -e ".[gpu]"`, which pulls `cupy-cuda12x`). The GPU paths are opt-in flags of the bench drivers and tests (`--gpu`, `--mode gpu-fused`); without CuPy they skip. Every published GPU figure was taken on one NVIDIA A100-SXM4-80GB (CuPy 14.2.0, Python 3.12.3); the headline runs of design C cap the CuPy pool at 72 GB, and 46.5 GiB is enough for one to four decisions at `sec128_fast`. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the exact commands, run times and memory. `scripts/pod_sync.sh` copies the repository to a remote GPU machine over ssh and runs commands there.

## Repository layout

| path | content |
|---|---|
| `zkprobe/field.py`, `transcript.py`, `mle.py`, `sumcheck.py` | Goldilocks and its quadratic extension, Fiat-Shamir transcript, multilinear extensions, sumcheck |
| `zkprobe/canon.py`, `errors.py`, `claims.py` | canonicalisation of everything a verifier receives; exception and claim types |
| `zkprobe/lwe.py`, `probe.py`, `pooling.py`, `quant.py` | LWE encryption of the probe, the linear-step proof and its `ProbeContext`, token pooling, quantisation |
| `zkprobe/zkproof.py`, `committed.py`, `rangeproof.py`, `meanpool.py`, `delegate.py` | zero-knowledge linear proof; committed activations; LogUp range proof; mean pooling; delegated verifier |
| `zkprobe/inference_stub.py`, `toy_inference.py` | stand-ins for the proof of inference: a revealed tensor; a toy two-layer linear model |
| `zkprobe/simple_probe.py` | design A |
| `zkprobe/deferred/` | design B: keys, key proof, ciphertext relation and proof, garbled comparison, protocol, session |
| `zkprobe/chain_c/`, `zkprobe/pbsproof_c/` | design C: the whole chain; its blind-rotation proof |
| `zkprobe/pcs/` | Ligero-style commitment (`ligero.py`, hiding `ligero_zk.py`), BaseFold-style compact commitment (`basefold.py`) |
| `zkprobe/threshold/` | TFHE sign bootstrap on CPU and GPU, parameter presets, any-token rule (encryption side, unproven) |
| `zkprobe/cuda/`, `zkprobe/gpu.py`, `zkprobe/native/` | CUDA kernels with a NumPy reference ([zkprobe/cuda/README.md](zkprobe/cuda/README.md)); GPU entry points; C helpers |
| `tests/` | one script per module; `test_hardening.py` (misbehaving prover objects); `tests/cuda/` kernel and host checks |
| `examples/`, `scripts/`, `bench/`, `data/`, `docs/` | demos; test runner, bench runner, data and estimator scripts; measurements; data; documentation |

Documentation: [PROTOCOL.md](docs/PROTOCOL.md) (the system), [DEFERRED.md](docs/DEFERRED.md) (design B), [PARAMETERS.md](docs/PARAMETERS.md) (lattice estimator and parameter sets), [LIMITATIONS.md](docs/LIMITATIONS.md), [REPRODUCE.md](docs/REPRODUCE.md), [WRITEUP.md](docs/WRITEUP.md) with [Appendix A](docs/PROTOCOLS_APPENDIX.md) and [Appendix B](docs/CODE_APPENDIX.md), and the external review [REVIEW_ASTRA.md](REVIEW_ASTRA.md) with its follow-up [REVIEW_ASTRA_FOLLOWUP.md](REVIEW_ASTRA_FOLLOWUP.md).

## Status and limits

- **Research prototype, not audited. Do not use it in production or to protect anything.**
- **Written by AI agents.** Claude Fable 5.2 and its subagents wrote the Python code and the documentation; GPT-6.3 Astra wrote the CUDA kernels under `zkprobe/cuda/` and the plain-LWE bootstrap (`zkprobe/threshold/lwe_boot*.py`). A person directed the work and chose the questions.
- **Reviewed:** the specification, the core modules and the first versions of the commitment, range-proof, zero-knowledge and bootstrap modules had reviews by separate AI agents, then a second review of the fixes. Both rounds found accepted forgeries; all were fixed with regression tests. GPT-6.3 Astra then reviewed the code and the write-up ([REVIEW_ASTRA.md](REVIEW_ASTRA.md): 32 findings, 5 critical) and checked the fixes in a follow-up review ([REVIEW_ASTRA_FOLLOWUP.md](REVIEW_ASTRA_FOLLOWUP.md): 11 resolved, 5 resolved by narrowing, 16 partly resolved, 20 new or residual findings); the corrections and what remains open are listed per finding in [docs/LIMITATIONS.md](docs/LIMITATIONS.md), section 5. No human cryptographer has reviewed the code.
- **Not proven:** that the activations come from the model (no proof of inference); their 8-bit range in designs A and B (a precondition); zero knowledge of design C; that Alice's bootstrapping keys are well formed (design C); that Alice garbles the right circuit, and any bound on Alice's joint view (design B). Soundness and zero knowledge are argued in docstrings, not proven as theorems; the commitment openings are estimated at about 98 to 100 bits (interactive), and Fiat-Shamir and composition terms are not accounted for.
- **The code defaults are demo parameters at 54.5 bits**, which are broken. Only the named presets (`sec128`, `sec128_fast`, `sec128_lean`; n = 3072 for design B) reach 128 bits, in the lattice estimator's default cost model for each instance on its own ([docs/LIMITATIONS.md](docs/LIMITATIONS.md), section 2.1).
- Proofs are Python objects, not a wire format; verifiers canonicalise what they receive.

## Licence

To be added by the owner. The data files have their own terms ([data/README.md](data/README.md)).
