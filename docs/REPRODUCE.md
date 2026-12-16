# Reproducing the results

This file gives the commands behind every headline figure of [bench/SUMMARY.md](../bench/SUMMARY.md) and behind the probe evaluation on Gemma 2 9B ([bench/probe_eval.md](../bench/probe_eval.md)), and says how to regenerate the data and re-run the lattice estimator. Every command below exists in the repository; the run times are those observed on the machines named.

## 1. Environment

| | used for the published figures |
|---|---|
| GPU machine ("pod") | one NVIDIA A100-SXM4-80GB, AMD EPYC 7742 with a container quota of 27.2 cores (13.6 in the 15 December pass, another host), Python 3.12.3, NumPy 2.1.2 (OpenBLAS), CuPy 14.2.0, gcc 13.3.0 |
| laptop ("workstation") | AMD Ryzen 9 8945HX (32 threads), Python 3.14.4, NumPy 2.3.5, gcc 15.2.0, no GPU |
| data extraction | an A100 80 GB with torch 2.8.0+cu128 and transformers 5.27.1 |
| lattice estimator | SageMath 10.7 from conda-forge, lattice-estimator commit `67e4e7d` |

Setup, from the repository root:

```sh
python3 -m venv .venv && . .venv/bin/activate   # optional; recent Debian/Ubuntu refuse a system-wide pip install
python3 -m pip install -e .          # NumPy only
python3 -m pip install -e ".[gpu]"   # adds cupy-cuda12x (CUDA 12 driver needed)
sh zkprobe/native/build.sh           # C helpers used by the verifiers (gcc with OpenMP); rebuild on every new machine
```

Without installing, `export PYTHONPATH=$PWD` works as well; all scripts below assume either.

To work on a remote GPU machine over ssh: `scripts/pod_sync.sh HOST PORT push` copies the repository (without `*.so` and `acts.npz`), `scripts/pod_sync.sh HOST PORT run "<command>"` runs a command there with `PYTHONPATH` set, `scripts/pod_sync.sh HOST PORT pull <path>` copies a result back. Settings: `REMOTE_USER` (default `root`), `REMOTE_DIR` (default `zkprobe`, relative to the remote home), `SSH_OPTS`. Run `sh zkprobe/native/build.sh` on the remote machine after the first push.

## 2. Tests

```sh
scripts/run_all_tests.sh --fast     # all test files except tests/test_threshold.py, plus 5 GPU-free host checks of the CUDA code (g++)
scripts/run_all_tests.sh            # everything; TEST_TIMEOUT=1500 raises the per-file limit
```

Expected: one `PASS` line per file and exit status 0. On the 32-thread laptop the fast suite and the full suite each take about 3.5 minutes (the files run in parallel; the longest file sets the time). Files with a GPU path print that they skipped it when CuPy or a device is missing; the runner still counts them as PASS. On a GPU machine, the GPU-only checks are run by hand:

```sh
python3 tests/test_chain_c.py --gpu TestGpu        # numpy, generic CuPy and fused kernels give byte-identical proofs
python3 tests/test_pbsproof_c.py --gpu TestGpu
python3 tests/test_basefold.py                     # runs its GPU checks when CuPy is present
python3 tests/test_tfhe_gpu.py
python3 tests/cuda/test_kernels_gpu.py
python3 tests/cuda/test_pcs_gpu.py
python3 tests/cuda/test_fri_kernels_gpu.py
python3 tests/cuda/test_sc_kernels_gpu.py
```

`bench/final_runs/run_pod_tests.sh` runs all of these in sequence and then the fast suite (16 to 19 minutes on the pod; 17 in the 16 December pass). Results of the published pass: [bench/SUMMARY.md](../bench/SUMMARY.md), section 2.

## 3. Headline figures

All of sections 3 to 7 and 9 of `bench/SUMMARY.md` come from one script, run on an otherwise idle GPU machine:

```sh
scripts/run_headline_bench.sh final_logs/bench                 # all steps, one after the other (23 to 33 minutes on the pod)
scripts/run_headline_bench.sh final_logs/bench chain sanity    # or a subset of: sanity chain deferred_gpu deferred_cpu simple_gpu simple_cpu linear sign
scripts/run_headline_bench.sh final_logs/bench simple_local    # the workstation rows of design A (no GPU)
python3 bench/final_runs/make_summary.py                       # rebuilds bench/SUMMARY.md and SUMMARY.json from bench/final_runs/
```

`make_summary.py` reads the raw files from `bench/final_runs/pod/`; copy the new `final_logs/bench/*.json*` and `steps.log` there first to regenerate the tables from your run. The script needs `data/activations/acts.npz` for the `deferred_*` steps (section 5) and generates the keys of design C in `cache/` on first use (about a minute per parameter set).

What each step runs, with the module's own driver if you prefer it:

| step | wrapper (in `bench/final_runs/`) | module driver | GPU memory |
|---|---|---|---|
| `chain` (design C) | `chain_c_headline.py --d 4096 --mode gpu-fused --mem-gb 72 --cache cache --warmup --reps 7 --numpy-verify --native-threads 1 --preset sec128_fast --batches 1,4` | `python3 -m zkprobe.chain_c.bench` (same options, 3 verifier repetitions) | CuPy pool capped by `--mem-gb`; 4 decisions at `sec128_fast` fit in 46.5 GiB at rate 1/8; 8 decisions need rate 1/2 (`--log-blowup 1`) |
| `deferred_gpu`, `deferred_cpu` (design B) | `deferred_headline.py [--gpu] --n 3072 --threads 12 --reps 5` | `python3 bench/bench_deferred.py --e2e --gpu --n 3072 --threads 12` | `--gpu-mem-gb` |
| `simple_gpu`, `simple_cpu`, `simple_local` (design A) | `simple_probe_headline.py gpu\|numpy --reps 21 --reps-tokens 50` | `python3 bench/bench_simple_probe.py` | small |
| `linear` (encrypted score alone) | `linear_headline.py --d 4096 --n 2560 --reps 15 --reps-numpy 5 --out FILE` | `python3 bench/bench_sign_params.py linear --n 2560 --d 4096 --batches 1,16 --reps 7` | `--mem-gib 12` |
| `sign` (bootstrap without proof) | none | `python3 bench/bench_sign_params.py sign --preset sec128_fast --far 1024 --near-sigmas '' --ks-samples 0 --numpy-check 0 --batches 1,64,256,1024 --reps 5 --mem-gib 40` | 3.2 GiB used at batch 1024 |
| `sanity` | `sanity_claims.py both --cache cache` | none | as `chain` |

**Tolerance.** Proof and message sizes are deterministic and should match to the byte, except the proof of design C, whose size varies by a few hundred bytes with the random queries (the opening sends the union of their Merkle paths). Times depend on the machine. The 16 December pass of `bench/SUMMARY.md`, on another host with the same GPU and CPU model, reproduced the 15 December GPU-bound figures within 10 %, while CPU-bound figures were 10 to 33 % slower (its section 8); differences of a few per cent are noise, and the host's other tenants can slow a step down (one step was repeated for that reason, section 4 there). **NumPy version matters for design B on the GPU.** The published figures used NumPy 2.1.2; `pip install` picks the newest NumPy. In a re-run from a fresh clone with NumPy 2.5.5 (CuPy 14.2.0, same pod), the GPU rows of design B were about twice as slow (256 scores per proof: 19.7 ms per score; key proof 7.49 s; any-token prompt 2.30 s), while the same step with NumPy 2.1.2 gave 11.6 ms, 4.31 s and 1.22 s (one run each), close to the published 11.9 ms, 4.35 s and 1.21 s. Install `numpy==2.1.2` to compare with the published rows. Every timed run also checks that the honest proof is accepted and that a proof with one public output changed is rejected; a run that fails these checks aborts.

**What needs a GPU.** The GPU rows of every design. The verifiers never need one. Design C's prover has a NumPy path (`--mode cpu`) that is practical only at toy sizes (`--toy`); the deferred prover runs on CPUs with the C helpers (the `deferred_cpu` step, about 7 minutes).

Other measurement files and their drivers are listed in [bench/README.md](../bench/README.md).

## 4. The Gemma result

[bench/probe_eval.md](../bench/probe_eval.md) evaluates published sparse-autoencoder latents and two trained probes on 80 prompts of `data/prompts.jsonl` (40 AI R&D transcripts, 40 matched controls), at layer 20 of Gemma 2 9B. Its numbers come from `data/activations/summary.json`, which is in the repository, and can be recomputed from the activations:

```sh
python3 scripts/extract_activations.py --selftest     # numpy-only check of the analysis code, no data needed
python3 scripts/extract_activations.py --reuse        # analysis only, from an existing data/activations/acts.npz
```

`--reuse` rewrites `data/activations/summary.json`, `pooled.npz` and `data/probe/trained_probes.npz`; with the same `acts.npz` and the default seed the result is identical.

## 5. Regenerating the data

### 5.1 The published probe

```sh
python3 scripts/fetch_probe.py          # defaults: layer 20, width 16k, average L0 68, latents 651,4517,7686,1421,8687
```

It downloads `layer_20/width_16k/average_l0_68/params.npz` (469,908,696 bytes) from the Hugging Face repository `google/gemma-scope-9b-pt-res`, keeps the encoder rows of the chosen latents, re-reads their explanations from Neuronpedia (optional; the script continues without network access to Neuronpedia), and writes `data/probe/probe.npz` and `probe_meta.json`. Standard library and NumPy only. `--keep` keeps the downloaded file.

### 5.2 The activations

On a machine with `torch`, `transformers` and a CUDA GPU that holds the 18.5 GB of bfloat16 weights with room to spare (an A100 80 GB was used; smaller cards were not tried):

```sh
python3 scripts/extract_activations.py --max-tokens 256 --batch-size 8
```

The model is `unsloth/gemma-2-9b` by default (an ungated copy of `google/gemma-2-9b`, read from `probe_meta.json`; `--model google/gemma-2-9b` works after accepting the Gemma terms on Hugging Face). It loads the model in bfloat16, runs the 80 prompts, keeps the output of block 20 (`model.model.layers[20]`, the residual stream that the Gemma Scope SAE reads), and writes `data/activations/acts.npz` (117 MB: float16 activations of shape [80, T, 3584], masks, token ids, labels), `pooled.npz`, `summary.json` and `data/probe/trained_probes.npz`. Observed on an A100 80 GB: model download 18.5 GB in about a minute; loading and the 80 forward passes under a minute. With the default `--max-tokens 160` three prompts are truncated; the published files used 256.

## 6. The lattice estimator

`scripts/estimate_lwe.py` runs every LWE instance of the repository through the lattice estimator. It needs SageMath, which is easiest to get from conda-forge:

```sh
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
export MAMBA_ROOT_PREFIX=$PWD/mamba
./bin/micromamba create -y -n sage -c conda-forge sage python=3.11        # about 30 s with a fast network
git clone https://github.com/malb/lattice-estimator && git -C lattice-estimator checkout 67e4e7d
RUN="./bin/micromamba run -n sage python scripts/estimate_lwe.py batch --estimator $PWD/lattice-estimator"
$RUN --groups demo,a,b,c,d --skip bkw --workers 8 --out scan.json        # about 6 core-hours
$RUN --groups sets --workers 3 --out sets.json                           # every attack, about 1.5 core-hours
python3 scripts/estimate_lwe.py table scan.json                          # print a table; no Sage needed
```

`batch` resumes: instances already in the output file are skipped. One instance takes 1 to 20 minutes on one core. The merged output of the published run is `bench/params_128.json`; `bench/params_128.md` lists the instances and [PARAMETERS.md](PARAMETERS.md) explains the figures. Expect the same costs to the first decimal with the same estimator commit; another commit can move them.
