#!/usr/bin/env python3
"""Extract residual-stream activations for the probe and evaluate probes on AI R&D labels.

Run on a GPU machine with torch + transformers (single command, defaults come from
data/probe/probe_meta.json written by scripts/fetch_probe.py):

    python3 scripts/extract_activations.py
    python3 scripts/extract_activations.py --model unsloth/gemma-2-9b --max-tokens 192 --batch-size 8

Outputs
    data/activations/acts.npz      acts float16 [N, T, d], mask uint8 [N, T] (BOS and padding = 0),
                                   input_ids, labels, ids, published per-token scores
    data/probe/trained_probes.npz  w [2, d], bias [2], threshold [2]  (row 0 diff-of-means, row 1 logistic)
                                   acting on MEAN-pooled activations: fires iff w . mean_t(x_t) + bias > threshold
    data/activations/summary.json  AUROCs, fire rates, quantisation agreement

    python3 scripts/extract_activations.py --selftest    # numpy-only check of the analysis code (no GPU)
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ----------------------------------------------------------------------------- numpy analysis
def auroc(scores, labels):
    """Rank-based AUROC with tie handling."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def split_indices(labels, pairs, test_frac, seed):
    """Held-out split by pair id (a matched R&D/control pair never straddles the split)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(pairs)
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * test_frac)))
    test_pairs = set(uniq[:n_test].tolist())
    test = np.array([p in test_pairs for p in pairs])
    return np.where(~test)[0], np.where(test)[0]


def train_diff_of_means(X, y):
    """w = mu1 - mu0 (unit norm); bias puts the boundary at the midpoint of the projected class means."""
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    w = mu1 - mu0
    w = w / (np.linalg.norm(w) + 1e-12)
    b = -0.5 * (mu1 @ w + mu0 @ w)
    return w.astype(np.float32), float(b)


def train_logreg(X, y, l2=1.0, steps=2000, lr=0.1):
    """L2-regularised logistic regression on standardised features (full-batch gradient descent with
    momentum, numpy only). The standardisation is folded back so (w, b) act on raw activations."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    n, d = Z.shape
    w, b = np.zeros(d), 0.0
    vw, vb = np.zeros(d), 0.0
    yf = y.astype(np.float64)
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        gw = Z.T @ (p - yf) / n + l2 * w / n
        gb = float((p - yf).mean())
        vw = 0.9 * vw - lr * gw
        vb = 0.9 * vb - lr * gb
        w += vw
        b += vb
    w_raw = w / sd
    b_raw = b - float(mu @ w_raw)
    return w_raw.astype(np.float32), float(b_raw)


def masked_mean(acts, mask):
    m = mask.astype(np.float64)
    out = np.zeros((acts.shape[0], acts.shape[2]), dtype=np.float64)
    for i in range(acts.shape[0]):  # row by row to bound memory
        out[i] = (acts[i].astype(np.float64) * m[i][:, None]).sum(0) / max(m[i].sum(), 1.0)
    return out


def analyse(acts, mask, labels, pairs, probe, latents, args):
    """acts [N, T, d] float16/32, mask [N, T]. Returns (summary dict, trained probes dict, token_scores)."""
    N, T, d = acts.shape
    labels = np.asarray(labels).astype(np.int64)
    w, bias, thr = probe["w"].astype(np.float64), probe["bias"].astype(np.float64), probe["threshold"].astype(np.float64)
    k = w.shape[0]
    mb = mask.astype(bool)
    summary = {"n_prompts": int(N), "max_tokens": int(T), "d_model": int(d), "n_tokens": int(mb.sum()),
               "n_pos": int(labels.sum()), "n_neg": int((1 - labels).sum())}

    # --- published latents: per-token pre-activation  w . x_t + b  (fires iff > threshold)
    tok = np.zeros((N, T, k), dtype=np.float32)
    for i in range(N):
        tok[i] = (acts[i].astype(np.float64) @ w.T + bias).astype(np.float32)
    neg = np.where(mb[..., None], tok, -np.inf)
    s_max = neg.max(axis=1)                                    # [N, k]
    s_mean = np.where(mb[..., None], tok, 0).sum(1) / np.maximum(mb.sum(1), 1)[:, None]
    fire = (neg > thr).sum(1) / np.maximum(mb.sum(1), 1)[:, None]  # fraction of tokens firing
    last_idx = np.array([np.where(mb[i])[0][-1] if mb[i].any() else 0 for i in range(N)])
    s_last = tok[np.arange(N), last_idx].astype(np.float64)    # [N, k] score at the last real token
    lab1 = labels == 1

    def dist(v):
        return {"pos_mean": float(v[lab1].mean()), "pos_std": float(v[lab1].std()),
                "neg_mean": float(v[~lab1].mean()), "neg_std": float(v[~lab1].std())}

    pub = []
    for j in range(k):
        pub.append({
            "latent": int(latents[j]) if latents is not None else j,
            "threshold": float(thr[j]),
            "auroc_last_token": auroc(s_last[:, j], labels),
            "acc_mean_pool_at_threshold": float(((s_mean[:, j] > thr[j]) == lab1).mean()),
            "acc_last_token_at_threshold": float(((s_last[:, j] > thr[j]) == lab1).mean()),
            "acc_max_pool_at_threshold": float(((s_max[:, j] > thr[j]) == lab1).mean()),
            "last_token_fires_pos": float((s_last[lab1, j] > thr[j]).mean()),
            "last_token_fires_neg": float((s_last[~lab1, j] > thr[j]).mean()),
            "dist_mean_pool": dist(s_mean[:, j]), "dist_last_token": dist(s_last[:, j]),
            "auroc_max_pool": auroc(s_max[:, j], labels),
            "auroc_mean_pool": auroc(s_mean[:, j], labels),
            "auroc_fire_fraction": auroc(fire[:, j], labels),
            "prompts_firing_pos": float((s_max[labels == 1, j] > thr[j]).mean()),
            "prompts_firing_neg": float((s_max[labels == 0, j] > thr[j]).mean()),
            "tokens_firing_pos": float(fire[labels == 1, j].mean()),
            "tokens_firing_neg": float(fire[labels == 0, j].mean()),
            "mean_pooled_fires_pos": float((s_mean[labels == 1, j] > thr[j]).mean()),
            "mean_pooled_fires_neg": float((s_mean[labels == 0, j] > thr[j]).mean()),
        })
    summary["published_latents"] = pub

    # --- trained probes on mean-pooled activations, held-out split
    Xm = masked_mean(acts, mask)
    tr, te = split_indices(labels, pairs, args.test_frac, args.seed)
    w_dm, b_dm = train_diff_of_means(Xm[tr], labels[tr])
    w_lr, b_lr = train_logreg(Xm[tr], labels[tr], l2=args.l2)
    trained = {"w": np.stack([w_dm, w_lr]).astype(np.float32),
               "bias": np.array([b_dm, b_lr], dtype=np.float32),
               "threshold": np.zeros(2, dtype=np.float32),
               "names": np.array(["diff_of_means", "logistic_regression"]),
               "train_idx": tr, "test_idx": te}
    summary["split"] = {"n_train": int(len(tr)), "n_test": int(len(te)), "test_frac": args.test_frac, "seed": args.seed}
    summary["trained_probes"] = []
    for name, ww, bb in (("diff_of_means", w_dm, b_dm), ("logistic_regression", w_lr, b_lr)):
        s = Xm @ ww.astype(np.float64) + bb
        summary["trained_probes"].append({
            "name": name, "auroc_train": auroc(s[tr], labels[tr]), "auroc_test": auroc(s[te], labels[te]),
            "acc_test": float(((s[te] > 0) == (labels[te] == 1)).mean()), "w_norm": float(np.linalg.norm(ww)), "bias": bb,
            "dist_test": {"pos_mean": float(s[te][labels[te] == 1].mean()), "pos_std": float(s[te][labels[te] == 1].std()),
                          "neg_mean": float(s[te][labels[te] == 0].mean()), "neg_std": float(s[te][labels[te] == 0].std())},
            "dist_all": dist(s)})

    # --- quantisation agreement (sizes the LWE plaintext space)
    try:
        from zkprobe.quant import score_agreement
        q = {}
        for wb, xb in ((6, 6), (8, 8)):
            for mode in ("sum", "mean"):
                r = score_agreement(trained["w"], trained["bias"], trained["threshold"], acts, mask,
                                    w_bits=wb, x_bits=xb, mode=mode)
                q[f"trained_w{wb}_x{xb}_{mode}"] = {kk: r[kk] for kk in (
                    "agreement", "n_disagree", "clip", "clipped_fraction", "max_abs_int_score_observed",
                    "observed_bits", "worst_case_bits", "observed_fits_limit", "worst_case_fits_limit")}
        # published latent, single-token use: every unmasked token is one query
        xt = acts[mb][: args.quant_tokens].astype(np.float32)
        r = score_agreement(w, bias, thr, xt, w_bits=8, x_bits=8)
        q["published_per_token_w8_x8"] = {kk: r[kk] for kk in (
            "n", "agreement", "agreement_per_probe", "n_disagree", "clip", "clipped_fraction", "float_fire_rate",
            "max_abs_int_score_observed", "observed_bits", "worst_case_bits", "observed_fits_limit",
            "worst_case_fits_limit")}
        keys = ("n", "agreement", "agreement_per_probe", "n_disagree", "clip", "clipped_fraction", "float_fire_rate",
                "max_abs_score_err", "min_abs_float_margin", "max_abs_int_score_observed", "observed_bits",
                "worst_case_bits", "observed_fits_limit", "worst_case_fits_limit")
        for mode in ("sum", "mean"):  # published latents, pooled over the tokens of each prompt
            r = score_agreement(w, bias, thr, acts, mask, w_bits=8, x_bits=8, mode=mode)
            q[f"published_pooled_w8_x8_{mode}"] = {kk: r[kk] for kk in keys}
        x_last = acts[np.arange(N), last_idx].astype(np.float32)  # published latents at the last token
        r = score_agreement(w, bias, thr, x_last, w_bits=8, x_bits=8)
        q["published_last_token_w8_x8"] = {kk: r[kk] for kk in keys}
        summary["quantisation"] = q
    except Exception as e:  # analysis must not lose the activations
        summary["quantisation"] = {"error": repr(e)}
    summary["activation_stats"] = {"abs_max": float(np.abs(acts[mb].astype(np.float32)).max()), "abs_p999": float(np.quantile(np.abs(acts[mb][:20000].astype(np.float32)), 0.999)),
                                   "mean_token_norm": float(np.linalg.norm(acts[mb][:20000].astype(np.float64), axis=1).mean())}
    summary["tokens_per_prompt"] = {"min": int(mb.sum(1).min()), "mean": float(mb.sum(1).mean()), "max": int(mb.sum(1).max())}
    analyse.pooled = {"pooled_mean": Xm.astype(np.float32), "last_token": acts[np.arange(N), last_idx].astype(np.float32),
                      "last_idx": last_idx.astype(np.int64)}
    return summary, trained, tok


def print_summary(s):
    print("=" * 78)
    print(f"prompts {s['n_prompts']} ({s['n_pos']} AI R&D / {s['n_neg']} control), tokens {s['n_tokens']}, d_model {s['d_model']}")
    print(f"activation |x| max {s['activation_stats']['abs_max']:.1f}  p99.9 {s['activation_stats']['abs_p999']:.1f}  "
          f"mean token norm {s['activation_stats']['mean_token_norm']:.1f}")
    print("\nPublished latents (all prompts; no training on our labels):")
    print(f"  {'latent':>7} {'AUROC max':>10} {'AUROC mean':>11} {'AUROC frac':>11} {'fires R&D':>10} {'fires ctrl':>11}")
    for p in s["published_latents"]:
        print(f"  {p['latent']:>7} {p['auroc_max_pool']:>10.3f} {p['auroc_mean_pool']:>11.3f} {p['auroc_fire_fraction']:>11.3f} "
              f"{p['prompts_firing_pos']:>10.2f} {p['prompts_firing_neg']:>11.2f}")
    print(f"\nTrained probes on mean-pooled activations (train {s['split']['n_train']}, held-out {s['split']['n_test']}):")
    for p in s["trained_probes"]:
        print(f"  {p['name']:<20} AUROC train {p['auroc_train']:.3f}  held-out {p['auroc_test']:.3f}  held-out acc {p['acc_test']:.3f}")
    print("\nQuantisation (float decision vs integer decision):")
    for name, r in s["quantisation"].items():
        if isinstance(r, dict):
            print(f"  {name:<28} agreement {r.get('agreement', float('nan')):.4f}  |s| observed {r.get('observed_bits')} bits, "
                  f"worst case {r.get('worst_case_bits')} bits, fits 2^28: obs={r.get('observed_fits_limit')} worst={r.get('worst_case_fits_limit')}")
        else:
            print(f"  {name}: {r}")
    print("=" * 78)


# ----------------------------------------------------------------------------- model part
def load_prompts(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows


def run_model(rows, meta, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    layer = args.layer if args.layer is not None else meta["layer"]
    print(f"loading {args.model} (bfloat16, cuda) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cuda"})
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda"})
    model.eval()
    layers = model.model.layers  # Gemma2ForCausalLM -> Gemma2Model.layers
    grabbed = {}

    def hook(_m, _inp, out):
        grabbed["x"] = (out[0] if isinstance(out, tuple) else out).detach()

    h = layers[layer].register_forward_hook(hook)  # output of block `layer` == resid_post[layer]
    texts = [r["text"] for r in rows]
    acts, masks, ids = [], [], []
    T = args.max_tokens
    try:
        with torch.no_grad():
            for i in range(0, len(texts), args.batch_size):
                enc = tok(texts[i:i + args.batch_size], return_tensors="pt", padding="max_length", truncation=True,
                          max_length=T, add_special_tokens=True).to("cuda")
                assert bool((enc["input_ids"][:, 0] == tok.bos_token_id).all()), "BOS must be prepended"
                model(**enc)
                x = grabbed.pop("x").float()
                m = enc["attention_mask"].clone()
                m[:, 0] = 0  # drop BOS: its residual norm is enormous and the SAE was not trained on it
                acts.append(x.cpu().numpy().astype(np.float16))
                masks.append(m.cpu().numpy().astype(np.uint8))
                ids.append(enc["input_ids"].cpu().numpy().astype(np.int32))
                print(f"  {min(i + args.batch_size, len(texts))}/{len(texts)}", flush=True)
    finally:
        h.remove()
    acts, masks, ids = np.concatenate(acts), np.concatenate(masks), np.concatenate(ids)
    used = int(masks.sum(1).max()) + 1
    return acts[:, :used], masks[:, :used], ids[:, :used], layer


def selftest(args):
    rng = np.random.default_rng(1)
    N, T, d, k = 80, 12, 256, 3
    labels = np.array([1] * 40 + [0] * 40)
    pairs = np.concatenate([np.arange(40), np.arange(40)])
    direction = rng.normal(size=d); direction /= np.linalg.norm(direction)
    acts = rng.normal(size=(N, T, d)) * 4 + (labels[:, None, None] * 2 - 1) * 3.0 * direction
    mask = np.ones((N, T), dtype=np.uint8); mask[:, 0] = 0; mask[::3, 9:] = 0
    probe = {"w": np.stack([direction, rng.normal(size=d) / 16, -direction]).astype(np.float32),
             "bias": np.zeros(k, dtype=np.float32), "threshold": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-12
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    s, trained, tok = analyse(acts.astype(np.float16), mask, labels, pairs, probe, [0, 1, 2], args)
    print_summary(s)
    assert s["published_latents"][0]["auroc_mean_pool"] > 0.95
    assert s["published_latents"][2]["auroc_mean_pool"] < 0.05
    assert all(p["auroc_test"] > 0.9 for p in s["trained_probes"]), s["trained_probes"]
    assert trained["w"].shape == (2, d) and tok.shape == (N, T, k)
    assert not set(pairs[trained["train_idx"]]) & set(pairs[trained["test_idx"]])
    assert "error" not in s["quantisation"], s["quantisation"]
    json.dumps(s)
    print("extract_activations self-test PASSED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF model id (default: ungated mirror from probe_meta.json)")
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data", "prompts.jsonl"))
    ap.add_argument("--probe-dir", default=os.path.join(ROOT, "data", "probe"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "activations"))
    ap.add_argument("--layer", type=int, default=None, help="residual block index (default from probe_meta.json)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--quant-tokens", type=int, default=4000, help="tokens used for the per-token quantisation check")
    ap.add_argument("--reuse", action="store_true", help="skip the model and re-analyse an existing acts.npz")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest(args)

    meta = json.load(open(os.path.join(args.probe_dir, "probe_meta.json")))
    pz = np.load(os.path.join(args.probe_dir, "probe.npz"))
    probe = {kk: pz[kk] for kk in ("w", "bias", "threshold")}
    latents = meta.get("latents")
    args.model = args.model or meta["ungated_mirror_id"]
    rows = load_prompts(args.prompts)
    labels = np.array([r["label"] for r in rows], dtype=np.int64)
    pairs = np.array([r.get("pair", i) for i, r in enumerate(rows)], dtype=np.int64)
    os.makedirs(args.out_dir, exist_ok=True)
    acts_path = os.path.join(args.out_dir, "acts.npz")

    if args.reuse:
        z = np.load(acts_path)
        acts, mask, ids, layer = z["acts"], z["mask"], z["input_ids"], int(z["layer"])
    else:
        acts, mask, ids, layer = run_model(rows, meta, args)
    assert acts.shape[2] == probe["w"].shape[1], (acts.shape, probe["w"].shape)

    summary, trained, tok = analyse(acts, mask, labels, pairs, probe, latents, args)
    summary.update({"model": args.model, "layer": layer, "hook": f"output of model.model.layers[{layer}] (resid_post)"})
    np.savez(acts_path, acts=acts.astype(np.float16), mask=mask.astype(np.uint8), input_ids=ids, labels=labels,
             pairs=pairs, ids=np.array([r["id"] for r in rows]), layer=np.int64(layer),
             published_token_scores=tok, published_latents=np.array(latents if latents else [], dtype=np.int64))
    np.savez(os.path.join(args.probe_dir, "trained_probes.npz"), **trained)
    np.savez(os.path.join(args.out_dir, "pooled.npz"), labels=labels, pairs=pairs, ids=np.array([r["id"] for r in rows]),
             layer=np.int64(layer), n_tokens=mask.sum(1).astype(np.int64), **analyse.pooled)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print_summary(summary)
    print("wrote", acts_path, f"{acts.shape} float16;", os.path.join(args.probe_dir, "trained_probes.npz") + ";",
          os.path.join(args.out_dir, "summary.json"))


if __name__ == "__main__":
    main()
