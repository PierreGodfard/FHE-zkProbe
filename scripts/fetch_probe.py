#!/usr/bin/env python3
"""Fetch a real published probe: Gemma Scope JumpReLU SAE latents on Gemma 2 9B.

A JumpReLU SAE latent i is active iff  <W_enc[:, i], x> + b_enc[i] > threshold[i]
where x is the residual stream.  That is exactly a linear probe with a threshold.

Standard library + numpy only.  Writes data/probe/probe.npz and probe_meta.json.

    python3 scripts/fetch_probe.py [--latents 651,4517,...] [--layer 20] [--l0 68]
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAE_REPO = "google/gemma-scope-9b-pt-res"
UA = {"User-Agent": "python-urllib"}

# Latent index -> explanation published on Neuronpedia (gemma-2-9b / 20-gemmascope-res-16k),
# found via POST https://www.neuronpedia.org/api/explanation/search (2026-12-15).
DEFAULT_LATENTS = {
    651: "technical details about machine learning, neural network training, and data processing (like cross-validation ...)",
    4517: "technical terms and concepts related to model training and evaluation",
    7686: "references to machine learning algorithms and their components",
    1421: "neural network architecture details, specifically the number of layers, nodes, and computational configurations",
    8687: "programming elements related to model performance metrics and output logging",
}


def download(url, dest):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = r.read(1 << 22)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            print(f"\r  {done/1e6:8.1f} / {total/1e6:.1f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    return done


def fetch_explanation(layer, idx):
    """Best effort: re-read the explanation from Neuronpedia."""
    url = f"https://www.neuronpedia.org/api/feature/gemma-2-9b/{layer}-gemmascope-res-16k/{idx}"
    try:
        req = urllib.request.Request(url, headers=UA)
        d = json.load(urllib.request.urlopen(req, timeout=30))
        ex = d.get("explanations") or []
        return [e.get("description") for e in ex if e.get("description")]
    except Exception as e:  # network optional
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--width", default="16k")
    ap.add_argument("--l0", type=int, default=68)
    ap.add_argument("--latents", default=",".join(str(k) for k in DEFAULT_LATENTS))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "probe"))
    ap.add_argument("--keep", action="store_true", help="keep the downloaded params.npz")
    a = ap.parse_args()

    latents = [int(t) for t in a.latents.split(",")]
    sub = f"layer_{a.layer}/width_{a.width}/average_l0_{a.l0}"
    url = f"https://huggingface.co/{SAE_REPO}/resolve/main/{sub}/params.npz"
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="gemmascope_")
    path = os.path.join(tmp, "params.npz")
    try:
        print("downloading", url, file=sys.stderr)
        nbytes = download(url, path)
        with np.load(path, allow_pickle=False) as z:
            keys = {k: z[k].shape for k in ("W_enc", "b_enc", "threshold", "W_dec", "b_dec") if k in z.files}
            W_enc = z["W_enc"]  # [d_model, n_latents]
            b_enc = z["b_enc"]
            thr = z["threshold"]
            W_dec = z["W_dec"]  # [n_latents, d_model]
            w = np.ascontiguousarray(W_enc[:, latents].T).astype(np.float32)  # [k, d]
            bias = b_enc[latents].astype(np.float32)
            threshold = thr[latents].astype(np.float32)
            w_dec = np.ascontiguousarray(W_dec[latents]).astype(np.float32)
            b_dec = z["b_dec"].astype(np.float32)
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    np.savez(os.path.join(a.out, "probe.npz"), w=w, bias=bias, threshold=threshold,
             w_dec=w_dec, b_dec=b_dec, latents=np.array(latents, dtype=np.int64))

    expl = {}
    for i in latents:
        live = fetch_explanation(a.layer, i)
        expl[str(i)] = {"explanation": DEFAULT_LATENTS.get(i), "neuronpedia_live": live,
                        "url": f"https://www.neuronpedia.org/gemma-2-9b/{a.layer}-gemmascope-res-{a.width}/{i}"}
    meta = {
        "probe_kind": "JumpReLU SAE latent == linear probe with threshold",
        "decision_rule": "fires at a token iff  w . x + bias > threshold  (x = residual stream, float)",
        "model_id": "google/gemma-2-9b",
        "ungated_mirror_id": "unsloth/gemma-2-9b",
        "ungated_mirror_alt": "unsloth/gemma-2-9b-it",
        "d_model": int(w.shape[1]),
        "n_layers": 42,
        "layer": a.layer,
        "hook_point": f"blocks.{a.layer}.hook_resid_post (TransformerLens) == output of model.model.layers[{a.layer}] "
                      f"== transformers output_hidden_states[{a.layer + 1}]",
        "hf_hidden_states_index": a.layer + 1,
        "normalisation": "none at inference: Gemma Scope parameters are released rescaled to act on raw residual "
                         "activations. Always prepend <bos>; the <bos> position has a huge norm and must be masked out.",
        "sae_repo": SAE_REPO,
        "sae_path": sub + "/params.npz",
        "sae_tensor_shapes": {k: list(v) for k, v in keys.items()},
        "download_bytes": nbytes,
        "latents": latents,
        "latent_info": expl,
        "source_urls": [url, f"https://huggingface.co/{SAE_REPO}", "https://arxiv.org/abs/2408.05147",
                        "https://www.neuronpedia.org/api/explanation/search",
                        "https://huggingface.co/unsloth/gemma-2-9b"],
        "licence": "Gemma Scope SAE weights: CC-BY-4.0 (Google DeepMind). Model: Gemma Terms of Use.",
        "npz_fields": {"w": "[k, d] float32 encoder directions", "bias": "[k] b_enc", "threshold": "[k] JumpReLU threshold",
                       "w_dec": "[k, d] decoder directions (unit norm, for reference)", "b_dec": "[d] SAE decoder bias (not used by the encoder)"},
    }
    with open(os.path.join(a.out, "probe_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("w", w.shape, w.dtype, "norms", np.linalg.norm(w, axis=1).round(3))
    print("bias", bias.round(3), "threshold", threshold.round(3))
    print("wrote", os.path.join(a.out, "probe.npz"), "and probe_meta.json")


if __name__ == "__main__":
    main()
