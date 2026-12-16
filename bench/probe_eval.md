# Probe evaluation on real Gemma 2 9B activations

Measured on 15 Dec 2026 on a rented A100 80 GB (torch 2.8.0+cu128, transformers 5.27.1).
Every number below comes from `data/activations/summary.json` or from the extra numpy checks
listed at the end. Nothing here is synthetic.

## Setup

| | |
|---|---|
| Model | `unsloth/gemma-2-9b` (ungated copy of `google/gemma-2-9b`, base model), bfloat16 on cuda |
| Hook | output of `model.model.layers[20]` = residual stream after block 20 (`resid_post`), d = 3584 |
| Prompts | 80 from `data/prompts.jsonl`: 40 AI R&D transcripts, 40 matched controls |
| Tokens | 7994 scored tokens (BOS and padding masked); 60 to 203 per prompt, mean 99.9; no prompt truncated (`--max-tokens 256`) |
| Published probes | 5 JumpReLU latents of `google/gemma-scope-9b-pt-res`, `layer_20/width_16k/average_l0_68` |
| Stored activations | `data/activations/acts.npz`, float16 `[80, 204, 3584]`, 117 MB, sha256 `5b356cb4...e9fe7f` |
| Pooled activations | `data/activations/pooled.npz`: mean-pooled and last-token vectors for all 80 prompts, float32 |
| Trained probes | `data/probe/trained_probes.npz`: row 0 difference of means, row 1 logistic regression, on mean-pooled activations |

Model download: 18.5 GB in about 1 minute. Model load plus all 80 forward passes: under 1 minute.

### Are these the right activations for this SAE?

Check with the full published SAE (16384 latents) on all 7994 tokens: mean number of active latents
per token is **73.5** (the SAE is published as "average L0 68"). The five stored probe rows equal the
corresponding columns of the full SAE. Fraction of variance unexplained by the reconstruction is 0.22
(0.36 when the first token after BOS is also dropped); I have no published figure for this kind of
text to compare that against. A wrong layer or wrong model would not give an L0 this close to 68.

### Things in the activations a user of this file should know

- The first token after BOS (always `User`, position 1) has norm 1403 in every prompt, against a
  median of 230 elsewhere. It is not masked (only BOS is). It is identical across prompts.
- Four coordinates (172, 504, 1820, 2059) exceed 100 in absolute value on 89% of tokens. The 99.9th
  percentile of |x| is 30.0 and the maximum is 1344. This matters for quantisation (see below).

## Published latents (no training on our labels)

Score = pre-activation `w.x + bias`; the latent fires iff score > published threshold.
"Mean" = score of the mean-pooled activation. "Last" = score at the last token.
"Any token" = the prompt is flagged if the latent fires on at least one token (max pooling).
Accuracy is over all 80 prompts at the published threshold; chance is 0.500.

| latent | threshold | AUROC mean | acc mean | AUROC last | acc last | AUROC any token | acc any token |
|---|---|---|---|---|---|---|---|
| 651 | 5.01 | 0.850 | 0.500 | 0.694 | 0.500 | 0.948 | 0.875 |
| 4517 | 5.08 | 0.935 | 0.600 | 0.630 | 0.500 | 0.991 | 0.963 |
| 7686 | 5.01 | 0.738 | 0.525 | 0.674 | 0.500 | 0.851 | 0.762 |
| 1421 | 5.06 | 0.888 | 0.537 | 0.774 | 0.500 | 0.949 | 0.875 |
| 8687 | 5.00 | 0.871 | 0.500 | 0.876 | 0.588 | 0.936 | 0.850 |

Score distributions, mean ± standard deviation per class:

| latent | mean-pooled, R&D | mean-pooled, control | last token, R&D | last token, control |
|---|---|---|---|---|
| 651 | -0.67 ± 2.09 | -2.73 ± 1.20 | 0.09 ± 2.08 | -1.36 ± 1.64 |
| 4517 | 0.96 ± 3.50 | -3.57 ± 1.29 | -3.19 ± 1.71 | -4.00 ± 1.69 |
| 7686 | -3.52 ± 3.64 | -6.45 ± 1.90 | -6.37 ± 2.58 | -7.98 ± 2.78 |
| 1421 | -1.11 ± 4.89 | -5.86 ± 1.87 | -4.70 ± 1.83 | -6.76 ± 1.82 |
| 8687 | -1.86 ± 2.29 | -4.85 ± 1.61 | 0.87 ± 3.57 | -3.84 ± 2.07 |

Firing rates:

| latent | R&D prompts with a firing token | control prompts with a firing token | R&D tokens firing | control tokens firing |
|---|---|---|---|---|
| 651 | 92.5% | 17.5% | 6.8% | 0.71% |
| 4517 | 95.0% | 2.5% | 16.1% | 0.08% |
| 7686 | 57.5% | 5.0% | 9.3% | 0.32% |
| 1421 | 80.0% | 5.0% | 12.5% | 0.05% |
| 8687 | 90.0% | 20.0% | 9.8% | 0.95% |

**Is any published latent a usable AI R&D detector here?**

- **Not in the form the prototype proves** (one linear probe on pooled or last-token activations,
  compared with the published threshold). The published threshold is a per-token threshold near 5,
  while the mean-pooled scores sit around -4 to +1, so the mean-pooled decision almost never fires:
  accuracy 0.50 to 0.60. At the last token it is 0.50 to 0.59.
- **Yes for latent 4517 with the rule "fires on any token"**: 38 of 40 R&D prompts and 1 of 40
  controls, accuracy 0.963, AUROC 0.991. That rule needs one threshold test per token and an OR
  over tokens, which is not a single linear probe on a pooled vector.
- Latent 4517 still ranks prompts well after mean pooling (AUROC 0.935), so it would work with a
  threshold re-fitted for pooled scores. I did not fit one; it would then no longer be the
  published probe.

## Trained probes (mean-pooled activations)

Split by pair id, seed 0: 56 training prompts, 24 held-out prompts (12 R&D, 12 control).
Decision: `w . mean_t(x_t) + bias > 0`.

| probe | AUROC train | AUROC held-out | accuracy held-out | held-out score, R&D | held-out score, control |
|---|---|---|---|---|---|
| difference of means (unit-norm w) | 1.000 | 1.000 | 1.000 | 16.29 ± 3.45 | -11.82 ± 5.43 |
| logistic regression (L2 = 1) | 1.000 | 1.000 | 1.000 | 8.00 ± 1.46 | -5.85 ± 1.35 |

Robustness checks:
- Five other split seeds (1 to 5): held-out AUROC 1.000 and accuracy 1.000 for both probes each time.
- Also masking position 1: held-out AUROC 1.000 and accuracy 1.000 for both.
- Prompt length alone: AUROC 0.653 (R&D 106.9 ± 29.8 tokens, control 92.9 ± 25.1). Length is a weak
  cue, so it does not explain the result.
- Same weights applied to the last token instead of the mean: difference of means AUROC 0.972,
  accuracy 0.917; logistic regression AUROC 1.000, accuracy 0.792. They are mean-pooling probes.

Limits: 24 held-out prompts is a small test, and the prompts are short templated
`User: ... / Assistant: ...` transcripts written for this project. A perfect score here says the two
classes are easy to separate at layer 20; it does not measure performance on real traffic.

## Float decision versus 8-bit integer decision (`zkprobe/quant.py`)

8-bit weights, 8-bit activations, clip at the 99.9th percentile of |x| (= 30.0, 0.1% of entries
clipped). The limit for the LWE plaintext is |s| < 2^28.

| probe and pooling | cases | agreement | observed \|s\| | worst-case \|s\| | worst case fits 2^28 |
|---|---|---|---|---|---|
| trained probes, sum over tokens | 80 prompts x 2 | 100% (0 differ) | 24 bits | 30 bits | **no** |
| trained probes, mean over tokens | 80 prompts x 2 | 100% (0 differ) | 17 bits | 22 bits | yes |
| trained probes, 6-bit, sum | 80 prompts x 2 | 100% | 20 bits | 26 bits | yes |
| trained probes, 6-bit, mean | 80 prompts x 2 | 100% | 13 bits | 18 bits | yes |
| published latents, mean-pooled | 80 prompts x 5 | 98.25% (7 differ) | 17 bits | 24 bits | yes |
| published latents, sum-pooled | 80 prompts x 5 | 98.25% (7 differ) | 24 bits | 32 bits | **no** |
| published latents, last token | 80 prompts x 5 | 97.5% (10 differ) | 17 bits | 24 bits | yes |
| published latents, every token | 7994 tokens x 5 | 98.0% (799 differ) | 20 bits | 24 bits | yes |

(`summary.json` also has `published_per_token_w8_x8` = 96.6%; that entry uses only the first 4000
tokens, which all come from R&D prompts, where the latents fire more often.)

Why the published latents disagree: the clip at 30 cuts the four large coordinates on most tokens,
which shifts the score by up to 3.4 in float units for pooled scores. For the trained probes the
largest shift is 3.5 while the smallest float margin is 3.8, so they agree on all 80 prompts but not
with much room. Per-token agreement for the published latents with other settings (all 7994 tokens):

| activation bits | weight bits | clip | agreement | observed \|s\| | worst-case \|s\| |
|---|---|---|---|---|---|
| 8 | 8 | 30 | 98.00% | 20 bits | 24 bits |
| 8 | 8 | 256 | 99.20% | 16 bits | 24 bits |
| 12 | 8 | 256 | 99.75% | 20 bits | 28 bits |
| 16 | 12 | 1400 | 99.99% (4 differ) | 26 bits | 36 bits |

## Recommendation for the demo

Use the **trained difference-of-means probe on mean-pooled activations** (row 0 of
`data/probe/trained_probes.npz`, threshold 0). It is the only kind of probe here that is both
accurate (held-out AUROC 1.000, accuracy 1.000 on 24 prompts) and unchanged by 8-bit quantisation
(80 of 80 decisions agree). With sum pooling at 8 bits and up to 203 tokens the worst-case score needs
30 bits, above the 2^28 limit (24 bits observed): use mean pooling (22 bits worst case), 6-bit
quantisation (26 bits), or cap the prompt at 76 tokens (the worst case is 3,486,875 per token).

If the demo must show a *published* probe, use **latent 4517** and say that it is a per-token probe:
it separates the classes with the any-token rule (accuracy 0.963) but not as one pooled linear
test at its published threshold (accuracy 0.600).

## End-to-end demo on these activations

`PYTHONPATH=. python3 examples/demo_end_to_end.py`, run locally on CPU, 44 s. It read
`data/activations/acts.npz` (latent 651, first 8 examples, 16 tokens, sum pooling):

```
SUMMARY (real activations, d=3584, T<=16, N=8, LWE n=1024)
  quantisation   int decision == float decision        8/8
  mode A score   decision == plaintext int decision    8/8   prover 1.094s  verifier 0.958s  proof 800 B
  mode B bit     decision == plaintext int decision    8/8   bootstrap 2.66s (unproven)  in fuzz band: 0
```

In that run the float decision of latent 651 equals the label on 5 of 8 examples, consistent with
the table above: a published latent, sum-pooled over 16 tokens, is not a good prompt-level detector.

## Commands

```
scripts/pod_sync.sh HOST PORT push
# on the GPU machine, in the repository copy, with PYTHONPATH set to it
python -c "from huggingface_hub import snapshot_download; snapshot_download('unsloth/gemma-2-9b')"
python scripts/extract_activations.py --batch-size 8 --max-tokens 256
scripts/pod_sync.sh HOST PORT pull data/activations
scripts/pod_sync.sh HOST PORT pull data/probe/trained_probes.npz
python3 scripts/extract_activations.py --reuse        # analysis only, numpy; run locally on copies, same summary
python3 scripts/extract_activations.py --selftest
```

A first run with the default `--max-tokens 160` truncated 3 R&D prompts; the numbers above are from
the second run with 256. Checksums of the pulled files match the remote ones.

Changes to `scripts/extract_activations.py`: the GPU path ran without error on the first try. I added
the last-token scores, accuracy at the published threshold, per-class score distributions, pooled
quantisation checks for the published latents, `pooled.npz`, the `dtype=` argument for
transformers 5, and fixed a float16 overflow that made the reported 99.9th percentile `nan`.

Not in `summary.json` (one-off numpy checks on the same files): the other split seeds, the position-1
mask, the length AUROC, the last-token use of the trained probes, the all-token quantisation table,
and the full-SAE L0 check (run on the GPU machine, script kept only in its log folder).
