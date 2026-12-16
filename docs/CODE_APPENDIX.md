# Appendix B. The code and how to run it

Repository: https://github.com/PierreGodfard/FHE-zkProbe

The code is a research prototype in Python. It needs only NumPy on a laptop; a GPU (with CuPy) is used for the measured prover times. It is not audited and must not protect anything real.

## What is in it

| Design (write-up name) | Main modules | Demo |
| --- | --- | --- |
| Plain zk-probe | `zkprobe/simple_probe.py` | `tests/test_simple_probe.py` (no separate demo) |
| FHE probe, deferred comparison | `zkprobe/deferred/` (entry points in `session.py`) | `examples/demo_deferred.py` |
| FHE probe, bootstrap | `zkprobe/chain_c/`, `zkprobe/pbsproof_c/`, `zkprobe/pcs/basefold.py` | `examples/demo_chain_c.py` |

Shared pieces: the field and its extension, the Fiat-Shamir transcript and the sumcheck (`zkprobe/field.py`, `transcript.py`, `mle.py`, `sumcheck.py`); LWE encryption of the probe and the linear-step proof (`lwe.py`, `probe.py`, `zkproof.py`); the commitment schemes (`zkprobe/pcs/`); the TFHE sign bootstrap without proof (`zkprobe/threshold/`); CUDA kernels with a NumPy reference (`zkprobe/cuda/`) and C helpers for the verifiers (`zkprobe/native/`). The full layout is in `README.md`.

## Requirements

Python 3.10 or later and NumPy. A C compiler (gcc with OpenMP) is optional and speeds up the verifiers. For the GPU paths: CuPy for CUDA 12. The published GPU figures were taken on one NVIDIA A100-SXM4-80GB with Python 3.12.3, NumPy 2.1.2 and CuPy 14.2.0.

## Install and test

```sh
git clone https://github.com/PierreGodfard/FHE-zkProbe.git zkProbes && cd zkProbes
python3 -m venv .venv && . .venv/bin/activate   # recent Debian/Ubuntu refuse a system-wide pip install
python3 -m pip install -e .            # or: pip install numpy, then export PYTHONPATH=$PWD
python3 -m pip install -e ".[gpu]"     # optional: adds cupy-cuda12x (CUDA 12 driver needed)
sh zkprobe/native/build.sh             # optional: C helpers; rebuild on every new machine
scripts/run_all_tests.sh --fast        # every test file in parallel except tests/test_threshold.py
scripts/run_all_tests.sh               # all of them; TEST_TIMEOUT=1500 raises the per-file limit
python3 tests/test_chain_c.py          # any test file runs on its own as a script (no pytest)
```

The runner prints one PASS or FAIL line per file and exits non-zero on any failure. On a 32-thread laptop the fast suite takes about 3.5 minutes. Files with a GPU path skip it without CuPy. On a GPU machine the GPU-only checks are run by hand, for example `python3 tests/test_chain_c.py --gpu TestGpu`; `bench/final_runs/run_pod_tests.sh` runs them all and then the fast suite (16 to 19 minutes).

## Demos

Toy or demo-size parameters, **not secure**. Times on the 32-thread laptop, one process each.

| Command | What it shows | Time |
| --- | --- | --- |
| `python3 examples/demo_linear.py` | the encrypted linear step and its transparent proof | 1.4 s |
| `python3 examples/demo_zk.py` | the zero-knowledge proof of the linear step | 2.7 s |
| `python3 examples/demo_committed.py` | committed activations with a range proof | 1.0 s |
| `python3 examples/demo_composition.py` | the probe claim discharged by a toy two-layer inference proof | 2.9 s |
| `python3 examples/demo_deferred.py` | the deferred comparison end to end on synthetic data | 6.5 s |
| `python3 examples/demo_chain_c.py` | the proven bootstrap: one proof for a batch of decisions | 4.0 s |
| `python3 examples/demo_end_to_end.py` | a published probe on real activations if `data/activations/acts.npz` exists, synthetic otherwise | 20 s with `acts.npz` |
| `python3 examples/demo_any_token.py` | the any-token rule under encryption, unproven; needs `acts.npz` | 98 s |

## Reproduce the headline figures

On an otherwise idle GPU machine:

```sh
scripts/run_headline_bench.sh final_logs/bench                 # all steps, one after the other (23 to 33 minutes on the pod)
scripts/run_headline_bench.sh final_logs/bench simple_local    # the workstation rows of the plain zk-probe (no GPU)
python3 bench/final_runs/make_summary.py                       # rebuilds bench/SUMMARY.md and SUMMARY.json from bench/final_runs/
```

Copy the new `final_logs/bench/*.json*` and `steps.log` into `bench/final_runs/pod/` before running `make_summary.py`. The deferred steps need `data/activations/acts.npz`; the bootstrap keys are generated in `cache/` on first use (about a minute per parameter set). The table of `docs/REPRODUCE.md` gives each step's module driver and GPU memory.

**Tolerance.** Proof and message sizes are deterministic and should match to the byte, except the bootstrap chain's proof, whose size varies by a few hundred bytes with the random queries. Times depend on the machine. **The NumPy version matters for the deferred comparison on the GPU:** the published figures used NumPy 2.1.2 (256 scores per proof: 11.9 ms per score), and a fresh install with NumPy 2.5.5 ran those GPU rows about twice as slowly (19.7 ms per score). Install `numpy==2.1.2` to compare with the published rows. The verifiers never need a GPU; the bootstrap prover's NumPy path is practical only at toy sizes.

## Regenerate the data

```sh
python3 scripts/fetch_probe.py                                  # the published Gemma Scope probe (downloads 470 MB)
python3 scripts/extract_activations.py --max-tokens 256 --batch-size 8   # Gemma 2 9B activations; needs torch, transformers and a large GPU
python3 scripts/extract_activations.py --reuse                  # the plaintext probe evaluation, from an existing acts.npz
```

`data/activations/acts.npz` (117 MB) is not in the repository; the extraction took under a minute of loading and forward passes on an A100 80 GB, after an 18.5 GB model download. The lattice-estimator scans need SageMath; `docs/REPRODUCE.md` section 6 gives the commands (about 6 core-hours for the scan, 1.5 for the parameter sets).

## Where to look next

- What is and is not proven, and open issues: `docs/LIMITATIONS.md`.
- The external review by GPT-6.3 Astra, `REVIEW_ASTRA.md`, and its follow-up, `REVIEW_ASTRA_FOLLOWUP.md`; the status of each finding after both rounds of corrections is in `docs/LIMITATIONS.md`, section 5.
- The protocols: `docs/PROTOCOL.md`, `docs/DEFERRED.md` and Appendix A (`docs/PROTOCOLS_APPENDIX.md`).
- Every measurement file and its driver: `bench/README.md`; all commands and run times: `docs/REPRODUCE.md`.
