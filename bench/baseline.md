# Baselines: the probe with no cryptography, and the model's own forward pass

What would the same monitoring cost if nobody had to be convinced of anything? Two reference points, both measured on the same GPU as the cryptographic designs:

1. **The unprotected probe**: `score = <w, x> + bias`, compared with a threshold, one bit per decision. This is what an operator would run if the auditor simply trusted them.
2. **The model's own forward pass**: Gemma 2 9B prefill on the project's prompts. This is the inference that the probe monitors.

The cryptographic designs are then expressed as multiples of these baselines (table 3). Raw data: `bench/baseline.json`. Driver: `bench/bench_baseline.py`.

## Machine, method, versions

- **GPU machine ("pod")**: one NVIDIA A100-SXM4-80GB (driver 595.112.07), AMD EPYC 7742, Python 3.12.3, PyTorch 2.8.0+cu128 (CUDA 12.8), NumPy 2.1.2, transformers 5.27.1, accelerate 1.16.0. It is the same rented machine as `bench/SUMMARY.md`.
- **Workstation**: AMD Ryzen 9 8945HX, Python 3.14.4, NumPy 2.3.5. Used only for the NumPy reference rows.
- **Timing**: wall clock (`time.perf_counter`). A timed region ends with a device synchronisation or with the decision bits copied to the host. Each block has one untimed warm-up of the same size, then 7 timed repetitions. The tables give the **median**; minima are in the JSON. A single decision is timed as 1,000 back-to-back calls per repetition, each ending in `.item()`, which copies the bit to the host and therefore synchronises.
- **The GPU was shared** with other jobs. Before each timed block, the driver waited for `nvidia-smi` to show ≤ 5 % utilisation on 3 reads 1 s apart (`--wait-idle 600`). It recorded `nvidia-smi` before each block and after each probe block (`gpu_states` in the JSON). In the run reported here, the GPU was idle before **every** block, and the only compute process was this benchmark. Contention was visible in a **first run**, made before the idle wait existed, which is not used for the probe table: the float16 and bfloat16 blocks at d = 3584 ran while another job held the GPU at 100 %, and one decision took 2.44 ms instead of 43 µs (57 times slower). The model rows of that first run agree with the reported run within 2 % (last column of table 2).
- **Data**: the probe rows time random activations and weights, because the time does not depend on the values. The thresholds are arbitrary. In the 8-bit integer rows, the batch results were checked once to be exactly equal to an int64 computation on the host (assertion in the driver, batches ≤ 4,096). The model rows use the 80 prompts of `data/prompts.jsonl` as they are (8,074 tokens including `<bos>`, about 100 per prompt).

Commands (GPU machine; `HF_HOME` pointing to a cache that holds `unsloth/gemma-2-9b`, about 18 GB):

```
python3 bench/bench_baseline.py probe --out bench/baseline_probe.json --wait-idle 600
python3 bench/bench_baseline.py model --out bench/baseline_model.json --wait-idle 600
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 5 python3 bench/bench_baseline.py numpy --out bench/baseline_numpy_pod.json
# workstation:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 2 python3 bench/bench_baseline.py numpy --out baseline_numpy_ws.json
```

Run times: 16 December 2026, 01:51:35 to 01:57:27 UTC for the GPU parts. The four outputs are merged into `bench/baseline.json`.

## 1. The unprotected probe, time per decision (µs, medians of 7)

Every row starts with the activations and the weights already on the GPU, in the dtype given. Gemma 2 runs in **bfloat16**, so its residual stream comes out in bfloat16, and that is the realistic row for the Gemma layer (d = 3584). float16 and float32 are given for comparison. **int8** is the exact function that the cryptographic designs compute: int8 activations and weights, integer accumulation, and an integer threshold. A single int8 decision is computed as an int32 multiply-and-sum (PyTorch has no int8 dot product). Batched int8 decisions use `torch._int_mm` with `w` padded to 8 columns, which its shape rules require.

- "one decision": one activation vector, one bit, copied to the host.
- "batch B": B vectors in one matrix-vector product. The figure is the batch time divided by B.
- "any token": one score per token, then an OR over 100 tokens, giving one bit per prompt. Columns give the number of prompts per call, and the figure is the time **per prompt**.

| d | dtype | one decision | batch 256 | batch 4,096 | batch 65,536 | any token, 1 prompt | 32 prompts | 256 prompts |
|---|---|---|---|---|---|---|---|---|
| 4096 | float16 | 42.1 | 0.286 | 0.0203 | 0.00561 | 78.4 | 3.14 | 0.791 |
| 4096 | bfloat16 | 44.4 | 0.287 | 0.0183 | 0.00575 | 79.0 | 3.14 | 0.781 |
| 4096 | float32 | 42.0 | 0.279 | 0.0244 | 0.0106 | 76.8 | 3.28 | 1.22 |
| 4096 | int8 | 71.3 | 1.15 | 0.0735 | 0.0190 | 245 | 8.40 | 1.80 |
| 3584 | float16 | 42.6 | 0.280 | 0.0180 | 0.00508 | 78.5 | 3.11 | 0.742 |
| 3584 | **bfloat16** | **42.9** | **0.283** | 0.0182 | 0.00510 | **80.2** | 3.13 | **0.739** |
| 3584 | float32 | 42.2 | 0.283 | 0.0227 | 0.00923 | 79.4 | 3.11 | 1.10 |
| 3584 | int8 | 71.6 | 1.06 | 0.0659 | 0.0168 | 221 | 7.58 | 1.62 |

NumPy on **one CPU core** (activations and weights in RAM, float32 or int8; the int8 rows convert to int32 and then multiply), µs per decision:

| machine | d | dtype | one decision | batch 256 | batch 4,096 | batch 65,536 |
|---|---|---|---|---|---|---|
| pod CPU (EPYC 7742) | 4096 | float32 | 2.46 | 0.363 | 0.538 | 0.614 |
| pod CPU | 4096 | int8 | 5.60 | 3.03 | 4.83 | 4.71 |
| pod CPU | 3584 | float32 | 1.37 | 0.295 | 0.472 | 0.460 |
| pod CPU | 3584 | int8 | 5.26 | 2.67 | 4.11 | 4.15 |
| workstation (Ryzen 9 8945HX) | 4096 | float32 | 4.49 | 3.73 | 3.72 | 2.69 |
| workstation | 4096 | int8 | 3.24 | 2.29 | 2.95 | 3.10 |
| workstation | 3584 | float32 | 2.90 | 2.36 | 2.35 | 2.35 |
| workstation | 3584 | int8 | 2.96 | 2.01 | 2.52 | 2.70 |

**Bytes sent to the auditor: 1 bit per decision** (in practice one byte, or 1/8 byte when packed). The auditor's work is nothing; she has to trust the operator.

Reading the table:
- For a single decision, the GPU time (about 42 µs) is almost entirely kernel launch and the device-to-host copy that synchronises; the arithmetic itself is negligible. One CPU core is faster than that for a single decision (1.4 to 5.6 µs).
- In a batch, the GPU reaches 5 to 20 ns per decision. That cost is memory-bound: it is the time needed to read the activations.
- The int8 path is slower than float16 on this GPU and this PyTorch version, because there is no int8 matrix-vector kernel. The per-decision cost is still at most 1.2 µs once there are 256 decisions.

## 2. Gemma 2 9B forward pass (prefill only), same GPU

Settings: `unsloth/gemma-2-9b`, bfloat16, attention implementation `eager` (the transformers default for Gemma 2), `use_cache=False`, and only the last position's logits computed (`logits_to_keep=1`). Tokenisation is done before timing, and the inputs are already on the GPU. Right padding to the longest prompt of each batch. One "pass" = all full batches of the 80 prompts: batch 32 makes 2 batches, i.e. 64 prompts, and the last 16 prompts are dropped. The hook sits on `model.model.layers[20]`, whose output is the residual stream that the probe reads. The variant "capture + probe" also computes `x @ w > t` for every token inside the hook and the masked OR per prompt (`<bos>` excluded), with the bit copied to the host. Load time 41.6 s; peak allocated memory 18.0 GiB.

| batch | variant | prompts per pass | real tokens per pass | padded tokens per pass | s per pass (median) | min | **ms per prompt** | µs per real token | first run, ms per prompt |
|---|---|---|---|---|---|---|---|---|---|
| 1 | no hook | 80 | 8,074 | 8,074 | 4.204 | 4.199 | **52.5** | 521 | 51.7 |
| 1 | hook: capture layer 20 | 80 | 8,074 | 8,074 | 4.192 | 4.184 | 52.4 | 519 | 52.6 |
| 1 | hook: capture + probe (any token) | 80 | 8,074 | 8,074 | 4.273 | 4.266 | 53.4 | 529 | 53.4 |
| 8 | no hook | 80 | 8,074 | 11,448 | 1.320 | 1.318 | **16.5** | 164 | 16.6 |
| 8 | hook: capture layer 20 | 80 | 8,074 | 11,448 | 1.326 | 1.323 | 16.6 | 164 | 16.7 |
| 8 | hook: capture + probe (any token) | 80 | 8,074 | 11,448 | 1.334 | 1.331 | 16.7 | 165 | 16.8 |
| 32 | no hook | 64 | 6,567 | 11,328 | 1.146 | 1.144 | **17.9** | 175 | 18.1 |
| 32 | hook: capture layer 20 | 64 | 6,567 | 11,328 | 1.147 | 1.144 | 17.9 | 175 | 18.1 |
| 32 | hook: capture + probe (any token) | 64 | 6,567 | 11,328 | 1.148 | 1.147 | 17.9 | 175 | 18.1 |

- Capturing the activations costs nothing measurable, and applying the probe inside the hook costs 0.1 to 0.9 ms per prompt at batch 1. That overhead is consistent with the "any token, 1 prompt" row of table 1 plus Python overhead.
- Batch 32 is not faster per prompt than batch 8 here. Padding to the longest prompt adds 73 % of padded tokens at batch 32, against 42 % at batch 8. Sorting prompts by length would remove most of it; this was not done.

## 3. Cost of each design relative to the baselines

Design figures are **quoted** from `bench/SUMMARY.md`, section 0 (pod GPU, idle machine, re-measured 16 December 2026 after the external review's fixes; the ratios below were recomputed from those figures and the unchanged baseline measurements of this file). The rows used are:

- "Encrypted one-bit decision, proven" (`chain_c`, `sec128_fast`, d = 4096): 1 decision, and 8 decisions in one proof.
- "Deferred comparison" (`deferred`, n = 3072, d = 3584): one score proven alone; per score, 256 per proof; any-token rule, one prompt of 100 tokens.
- "Plain zk-probe" (`simple_probe`, d = 4096, zero-knowledge bit): one vector; 256 vectors in one proof.

The baselines come from tables 1 and 2 of this file. The "alone" design rows are divided by the "one decision" baseline. The batched design rows are divided by the **batch 256** baseline: this file has no batch of 8, so the chain's batch of 8 is compared with the cheapest batch measured here. The d = 4096 rows use the float16 baseline, the d = 3584 rows the bfloat16 baseline, and the int8 column uses the int8 row of the same d. The model column divides by the Gemma prefill per prompt with the probe hook: batch 1 (53.4 ms) for the "alone" rows and batch 8 (16.7 ms) for the batched rows.

| design (Bob, pod GPU) | statistic; what one decision is | Bob per decision | bytes to Alice per decision | × unprotected probe, float (divisor: dtype, batch) | × unprotected probe, int8 (same function) | × model prefill per prompt (divisor: prompts per forward batch) |
|---|---|---|---|---|---|---|
| chain_c, 1 decision | median of 7; one integer sign decision, d = 4096 | 0.768 s | 344,768 (proof 328,376 + output ciphertext 16,392) | 18,242 (÷ 42.1 µs) | 10,771 (÷ 71.3 µs) | 14 (÷ 53.4 ms, 1 prompt) |
| chain_c, 8 per proof | median of 7 (PCS rate 1/2, 241 queries; the other chain row uses rate 1/8, 121); one integer sign decision | 0.174 s (1.39 s / 8) | 99,346 (proof 82,954 + output ciphertext 16,392) | 608,392 (÷ 0.286 µs) | 151,304 (÷ 1.15 µs) | 10 (÷ 16.7 ms, batch of 8 prompts) |
| deferred, 1 score alone | median (proof over 96 proofs; ciphertext stage averaged over a batch of 80); one integer score, d = 3584 | 185 ms | 327,564 | 4,312 (÷ 42.9 µs) | 2,584 (÷ 71.6 µs) | 3.5 (÷ 53.4 ms, 1 prompt) |
| deferred, 256 per proof | median proof of 5, per score, plus the ciphertext stage per score; one integer score | 11.9 ms (+ 0.083 ms in the later step) | 30,661 (+ 16.1 from Bob in the later step; Alice sends 2,064) | 42,049 (÷ 0.283 µs) | 11,226 (÷ 1.06 µs) | 0.71 (÷ 16.7 ms, batch of 8 prompts) |
| deferred, any-token rule, per prompt (proofs of 256) | mean over the 80 prompts of one run (99.9 tokens each); one prompt = about 100 integer scores | 1.21 s | 3.07 MB | 15,087 vs 1 prompt alone (÷ 80.2 µs); 1,637,348 vs 256 prompts per call (÷ 0.739 µs) | 5,475 (÷ 221 µs); 746,914 (÷ 1.62 µs) | 23 (batch 1); 72 (batch 8) |
| plain zk-probe, 1 vector | **best** of 50 (median 33.0 ms); one integer bit, d = 4096 | 32.7 ms | 230,688 | 777 (÷ 42.1 µs) | 459 (÷ 71.3 µs) | 0.61 (÷ 53.4 ms, 1 prompt) |
| plain zk-probe, 256 per proof | **best** of 10, per vector (median 142 ms / 256 = 0.555 ms); one integer bit | 0.554 ms | 1,852 | 1,937 (÷ 0.286 µs) | 482 (÷ 1.15 µs) | 0.033 (÷ 16.7 ms, batch of 8 prompts) |
| *unprotected probe (this file)* | median of 7 blocks; one floating-point (bf16) decision | 42.9 µs alone; 0.283 µs in batches of 256 (d = 3584, bf16) | 1 bit | 1 | - | 0.0008 alone; 0.00002 batched |

Ratios are computed from the rounded figures shown in the table and are approximate. **What is compared with what.** (1) Statistic: the plain zk-probe rows use the best of the repetitions, as section 0 of `bench/SUMMARY.md` does; every other design row and every baseline is a median (the any-token row is a run mean). With the plain zk-probe's medians (33.0 ms; 142 ms / 256) its float ratios are 784 and 1,939 instead of 777 and 1,937, its int8 ratios 463 and 482, its model ratios 0.62 and 0.033. (2) Workload: the design rows compute an integer function on 8-bit integers (and prove it); the float column divides by a floating-point projection (float16 at d = 4096, bfloat16 at d = 3584) and is not the same function; the int8 column is the like-for-like one. (3) Batches: a design batch is decisions per proof; the probe baseline batch is vectors per matrix product (256 is used for every batched design row, including the chain's batch of 8, because no batch of 8 was measured); the model batch is prompts per forward pass (1 for the "alone" rows, 8 for the batched rows). The model column therefore compares one decision with one prompt's prefill, whatever the batch sizes, except in the any-token row, where one prompt carries about 100 scores. (4) Timing scope: Bob's design times are wall time including host work; the deferred "256 per proof" figure adds the median proof time per score to a separately timed ciphertext stage. The chain rows now count the output ciphertexts in the bytes, as the deferred rows always did. The unprotected probe's ratio to the model, in the last row, is 42.9 µs ÷ 53.4 ms and 0.283 µs ÷ 16.7 ms.

How to read it:
- Measured against the probe alone, every cryptographic design costs 10^2.7 to 10^6 times more. This comparison is the honest one if the question is "what does the cryptography add to the probe".
- Measured against the inference the probe monitors, the batched plain zk-probe is 3 % of a batch-8 prefill. The batched deferred route is 71 % per decision: one score per prompt, compared with one prompt's prefill. The single-decision chain is 14 times the prefill. The any-token deferred rule, with one score per token, costs 23 to 72 times the prefill of the same prompt.
- The two comparisons sit on different footings. The model column assumes one decision per prompt, except in the any-token row, and it ignores decoding: a deployment that also generates tokens spends more on inference than this prefill.

## Limitations

- The GPU was shared during the session. Idle was checked before each block, not continuously. A job that started in the middle of a block would not be detected by the check itself, but the `after` readings show no foreign process. The repetition spread is small: across the 56 GPU probe rows, the median exceeds the minimum by at most 10.6 %, and across the 9 model rows by at most 0.3 % (JSON).
- PyTorch eager mode was used. CUDA graphs or a fused kernel would cut the roughly 40 µs single-decision launch-and-sync cost. Neither was tried, because a practitioner's first implementation would not use them.
- The int8 single-decision path uses an int32 elementwise multiply-and-sum (three kernels). That is part of why it is slower than float16.
- The workstation NumPy batch rows are slower than the pod's single core. The cause was not investigated; possibilities are the NumPy BLAS build and laptop memory bandwidth.
- The model rows exclude tokenisation and host-to-GPU input transfer. They use eager attention with right padding and do not sort prompts by length.
