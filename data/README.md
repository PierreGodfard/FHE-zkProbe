# Data

| file | content | origin |
|---|---|---|
| `prompts.jsonl` | 80 short chat transcripts: 40 about AI research and development (`label` 1, category `ai_rd`) and 40 matched controls (`label` 0), paired by the `pair` field | written for this project |
| `probe/probe.npz` | five Gemma Scope sparse-autoencoder latents (651, 4517, 7686, 1421, 8687) of layer 20 of Gemma 2 9B, each a linear probe with a threshold: encoder column `w` [5, 3584], `bias`, `threshold`, and the decoder rows | extracted by `scripts/fetch_probe.py` from `layer_20/width_16k/average_l0_68/params.npz` of [google/gemma-scope-9b-pt-res](https://huggingface.co/google/gemma-scope-9b-pt-res) |
| `probe/probe_meta.json` | model and hook point, SAE path and shapes, chosen latents and their published explanations | written by `scripts/fetch_probe.py`; explanations from [Neuronpedia](https://www.neuronpedia.org/gemma-2-9b/20-gemmascope-res-16k) |
| `probe/trained_probes.npz` | two probes trained on the mean-pooled activations of 56 training prompts (difference of means and logistic regression), with the train and test split | written by `scripts/extract_activations.py` |
| `activations/summary.json` | AUROCs, fire rates and quantisation checks of all probes on the 80 prompts (the numbers of [bench/probe_eval.md](../bench/probe_eval.md)) | written by `scripts/extract_activations.py` |
| `activations/pooled.npz` | mean-pooled and last-token activations, float32 [80, 3584], with labels | written by `scripts/extract_activations.py` from the output of Gemma 2 9B |
| `activations/acts.npz` | **not in the repository** (117 MB): per-token activations, float16 [80, T, 3584], masks, token ids | regenerate with `scripts/extract_activations.py` ([docs/REPRODUCE.md](../docs/REPRODUCE.md), section 5) |

Activations are the output of block 20 of Gemma 2 9B (`model.model.layers[20]`, the residual stream that the Gemma Scope layer-20 SAE reads), computed in bfloat16 with the beginning-of-sequence token masked. The model used was `unsloth/gemma-2-9b`, an ungated copy of [google/gemma-2-9b](https://huggingface.co/google/gemma-2-9b).

## Terms of use

What we could establish from the upstream pages on 16 December 2026; this is not legal advice.

- **Gemma Scope SAE weights** (`probe/probe.npz`, `probe_meta.json`): the Hugging Face repository `google/gemma-scope-9b-pt-res` declares the licence **CC BY 4.0** (attribution required). Source: the repository's model card metadata.
- **Gemma 2 9B** (the activations in `activations/` and the probes trained on them): `google/gemma-2-9b` and the mirror `unsloth/gemma-2-9b` are under the **Gemma Terms of Use** (licence tag `gemma` on both repositories; access to the Google repository is gated behind accepting them). We did not establish whether, or how, those terms apply to intermediate activations and to probes trained on them; anyone redistributing these files should check.
- **Neuronpedia explanations** (the text strings in `probe_meta.json` and in `scripts/fetch_probe.py`): we could not find or verify a licence for them.
- **Prompts** (`prompts.jsonl`): written for this project; they fall under the repository's licence, which the owner has yet to add.
