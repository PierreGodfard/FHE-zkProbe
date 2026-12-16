"""Encrypted "fires on at least one token" rule for a published probe, on the GPU.

Pipeline (nothing here is proven; this is the encryption side only):
  Alice: LWE key S_big, encrypted 8-bit probe weights (+ one encrypted constant that
         folds bias and threshold), sign-gadget keys (tfhe.keygen), and ONE extra
         key-switching key from the GLWE key Z (flat, dimension N) to the small key.
  Bob, per token : linear ciphertext of the integer score (matvec_t kernel), then one
         sign bootstrap -> LWE(+-p/8) under Z.
  Bob, per prompt: OR tree. For two bits under Z with phases in {-p/8, +p/8}, the sum
         plus p/8 on the body has phase -p/8 / +p/8 / +3p/8; one bootstrap (extra key
         switch, modulus switch, blind rotation, sample extraction, no scaling) gives
         the OR as +-p/8 under Z again.  An odd node at a level is carried up unchanged
         (= OR with the trivial ciphertext of -p/8, which needs no bootstrap).
  Alice: decrypts ONE bit per prompt.

Integer rule (zkprobe/quant.py): token fires iff s = <w_int, x_int> + c_int > 0.  The sign
gadget tests ">= 0", so the encrypted constant is c_int - 1 and the encrypted score is
s - 1.

Run on the GPU machine:  python -m zkprobe.threshold.any_token_gpu
"""
import json
import os
import sys
import time

import numpy as np

from . import _gl as gl
from . import tfhe, tfhe_gpu
from ._gl import P
from .params import SignParams

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LATENT = 4517
BATCH = 1024
SCORE_MAX_FACTOR = 1.5
BAND_FRACTION = 0.018          # 4 sigma of the modulus-switch rounding, relative to score_max


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- Alice

def keygen_ksk_from_Z(key: tfhe.AliceSignKey, params: SignParams, rng):
    """Extra key-switching key: row (i, j) = LWE_{s_small}( Z[i] * B_ks^j ), built
    exactly like the key-switching key of tfhe.keygen (source key Z instead of S_big)."""
    src = np.asarray(key.Z, dtype=np.int64)
    n_src, n_s = src.shape[0], params.n_s
    Lk, Bk = params.ks_levels, params.ks_base_log2
    rows = n_src * Lk
    A = gl.uniform(rng, (rows, n_s))
    body = gl.add(tfhe._dot_small(A, key.s_small), tfhe._gaussian(rng, params.sigma_ks, (rows,)))
    gad = np.array([pow(2, Bk * j, P) for j in range(Lk)], dtype=np.uint64)
    msg = gl.mul(gl.from_signed(src)[:, None], gad[None, :]).reshape(rows)
    body = gl.add(body, msg)
    ksk = np.concatenate([A, body[:, None]], axis=1)
    lo = (ksk & np.uint64(0xFFFFFFFF)).astype(np.int64)
    hi = (ksk >> np.uint64(32)).astype(np.int64)
    return lo, hi


def decrypt_bits(key, A, b):
    """Bits (centred phase under Z > 0) and phases/p for arrays A (B, N), b (B,)."""
    ph = gl.sub(np.asarray(b, dtype=np.uint64), tfhe._dot_small(np.asarray(A), key.Z))
    c = gl.to_signed(ph).astype(np.float64) / float(P)
    return (c > 0).astype(np.int64), c


# ----------------------------------------------------------------------------- Bob

def _extract(acc):
    """Vectorised tfhe.sample_extract for acc uint64[B, 2, N]."""
    A, Bp = acc[:, 0, :], acc[:, 1, :]
    a = np.empty_like(A)
    a[:, 0] = A[:, 0]
    a[:, 1:] = gl.neg(A[:, :0:-1])
    return a, Bp[:, 0].copy()


def sign_level(cts_a, cts_b, evk, params, score_max):
    """Sign bootstrap of linear ciphertexts under S_big. Returns (A (B, N), b (B,))."""
    outs_a, outs_b = [], []
    for lo in range(0, len(cts_b), BATCH):
        cts = [tfhe.LweCt(cts_a[k], np.uint64(int(cts_b[k]))) for k in range(lo, min(len(cts_b), lo + BATCH))]
        out = tfhe_gpu.eval_sign_batch_gpu(cts, evk, params, score_max)
        outs_a.append(np.stack([o.a for o in out]))
        outs_b.append(np.array([o.b for o in out], dtype=np.uint64))
    return np.concatenate(outs_a), np.concatenate(outs_b)


def or_bootstrap(A1, b1, A2, b2, ksk2, gk, params):
    """OR of bit ciphertexts under Z: bootstrap of (ct1 + ct2 + (0, p/8)), no scaling.
    ksk2 = (lo, hi) cupy int64 arrays of the extra key-switching key."""
    import cupy as cp
    N = params.N
    sa = gl.add(A1, A2)
    sb = gl.add(gl.add(b1, b2), np.uint64(params.out_value))
    outs_a, outs_b = [], []
    for lo in range(0, sa.shape[0], BATCH):
        A = sa[lo:lo + BATCH]
        bb = sb[lo:lo + BATCH]
        B = A.shape[0]
        d = tfhe.signed_decompose(A, params.ks_base_log2, params.ks_levels)   # (B, N, Lk)
        dg = cp.asarray(d.reshape(B, -1))
        l = cp.asnumpy(dg @ ksk2[0])
        h = cp.asnumpy(dg @ ksk2[1])
        acc = gl.signed_combo(l, h)                                           # (B, n_s + 1)
        a_t = np.empty((B, params.n_s), dtype=np.int64)
        b_t = []
        for k in range(B):
            sw = tfhe.LweCt(gl.neg(acc[k, :-1]), np.uint64((int(bb[k]) - int(acc[k, -1])) % P))
            a_t[k], bt = tfhe.mod_switch(sw, N)
            b_t.append(bt)
        out = cp.asnumpy(tfhe_gpu.blind_rotate_batch(a_t, b_t, gk))
        a, b = _extract(out)
        outs_a.append(a)
        outs_b.append(b)
    return np.concatenate(outs_a), np.concatenate(outs_b)


def or_tree(bits_a, bits_b, sizes, ksk2, gk, params):
    """bits: all tokens of all prompts, concatenated; sizes: tokens per prompt.
    Returns (A (n_prompts, N), b (n_prompts,), bootstraps per prompt, levels)."""
    off = np.concatenate([[0], np.cumsum(sizes)])
    cur = [(bits_a[off[i]:off[i + 1]], bits_b[off[i]:off[i + 1]]) for i in range(len(sizes))]
    n_boot = np.zeros(len(sizes), dtype=np.int64)
    levels = 0
    while any(c[1].shape[0] > 1 for c in cur):
        levels += 1
        L_a, L_b, R_a, R_b, cnt = [], [], [], [], []
        for a, b in cur:
            m = b.shape[0] // 2
            cnt.append(m)
            L_a.append(a[0:2 * m:2]); L_b.append(b[0:2 * m:2])
            R_a.append(a[1:2 * m:2]); R_b.append(b[1:2 * m:2])
        oa, ob = or_bootstrap(np.concatenate(L_a), np.concatenate(L_b),
                              np.concatenate(R_a), np.concatenate(R_b), ksk2, gk, params)
        nxt, pos = [], 0
        for (a, b), m in zip(cur, cnt):
            na, nb = oa[pos:pos + m], ob[pos:pos + m]
            pos += m
            if b.shape[0] % 2:                       # odd node: OR with trivial -p/8 = itself
                na = np.concatenate([na, a[-1:]])
                nb = np.concatenate([nb, b[-1:]])
            nxt.append((na, nb))
        n_boot += np.array(cnt)
        cur = nxt
        log(f"  OR level {levels}: {sum(cnt)} bootstraps")
    return np.stack([c[0][0] for c in cur]), np.array([c[1][0] for c in cur], dtype=np.uint64), n_boot, levels


# ----------------------------------------------------------------------------- main

def main(max_prompts=None):
    import cupy as cp
    from .. import lwe, quant
    from ..cuda import kernels
    from ..field import from_int, dot

    def eval_probe_gpu(A, b, x):
        # same as zkprobe.gpu.eval_probe_gpu (kernel path): x^T A with the matvec_t kernel
        xf = from_int(cp.asarray(x).astype(cp.int64))
        return kernels.matvec_t(A, xf), dot(xf, b)

    t_start = time.time()
    rng = np.random.default_rng(4517)
    res = {"latent": LATENT, "model": "google/gemma-2-9b", "layer": 20}

    # ---- data, quantisation (plaintext reference)
    z = np.load(os.path.join(ROOT, "data/activations/acts.npz"))
    acts, mask, labels = z["acts"], z["mask"].astype(bool), z["labels"].astype(np.int64)
    pr = np.load(os.path.join(ROOT, "data/probe/probe.npz"))
    li = int(np.where(pr["latents"] == LATENT)[0][0])
    w, bias, thr = pr["w"][li].astype(np.float64), float(pr["bias"][li]), float(pr["threshold"][li])
    n_prompts = acts.shape[0] if max_prompts is None else int(max_prompts)
    prompts = list(range(n_prompts))
    x_all = acts[mask].astype(np.float32)                                 # all unmasked tokens
    clip = float(np.quantile(np.abs(x_all), 0.999))                       # as in bench/probe_eval.md
    if os.environ.get("ANYTOK_CLIP"):                                     # supplementary runs only
        clip = float(os.environ["ANYTOK_CLIP"])
    x_int_all, x_scale = quant.quantise_activations(x_all, 8, clip)
    pq = quant.quantise_probe(w, bias, 8, threshold=thr, x_scale=x_scale)
    w_int, c_int = pq["w_int"][0], int(pq["c_int"][0])
    sizes_all = mask.sum(1).astype(np.int64)
    sizes = sizes_all[:n_prompts]
    T = int(sizes.sum())
    x_int = x_int_all[:T].astype(np.int64)        # acts[mask] is in prompt order
    s = x_int @ w_int + c_int                                             # token fires iff s > 0
    tok_plain = (s > 0).astype(np.int64)
    off = np.concatenate([[0], np.cumsum(sizes)])
    plain_any = np.array([int(tok_plain[off[i]:off[i + 1]].any()) for i in prompts])
    fs = z["published_token_scores"][:n_prompts, :, int(np.where(z["published_latents"] == LATENT)[0][0])]
    float_any = np.array([int((fs[i][mask[i]] > thr).any()) for i in prompts])
    lab = labels[:n_prompts]
    s_enc = s - 1                                                         # sign gadget tests >= 0
    obs_max = int(np.abs(s_enc).max())
    worst = int(np.abs(w_int).sum()) * 127 + abs(c_int - 1)
    score_max = int(np.ceil(SCORE_MAX_FACTOR * obs_max))
    band = BAND_FRACTION * score_max
    in_band = np.abs(s_enc + 0.5) < band
    near_wrap = np.abs(s_enc) > score_max - band
    log(f"tokens {T}, clip {clip:.3f}, threshold {thr:.3f}, c_int {c_int}, max|s| {obs_max}, "
        f"worst case {worst}, score_max {score_max}, band +-{band:.0f}: {int(in_band.sum())} tokens")
    res.update({
        "n_prompts": n_prompts, "prompts": "all 80" if n_prompts == 80 else f"first {n_prompts}",
        "n_tokens": T, "tokens_per_prompt": sizes.tolist(), "clip": clip, "threshold": thr,
        "w_bits": 8, "x_bits": 8, "c_int": c_int, "observed_max_abs_score": obs_max,
        "worst_case_abs_score": worst, "score_max": score_max, "score_max_factor": SCORE_MAX_FACTOR,
        "score_max_over_worst_case": score_max / worst,
        "band_fraction": BAND_FRACTION, "band_half_width": band,
        "tokens_in_band": int(in_band.sum()), "tokens_in_band_fraction": float(in_band.mean()),
        "tokens_near_wrap": int(near_wrap.sum()),
        "prompts_with_all_positive_tokens_in_band": int(sum(
            bool(plain_any[i]) and bool(in_band[off[i]:off[i + 1]][tok_plain[off[i]:off[i + 1]] == 1].all())
            for i in prompts)),
        "plain_token_fire_count": int(tok_plain.sum()),
    })

    # ---- Alice: keys and encrypted probe
    params = SignParams()
    lp = lwe.LweParams(n=params.n, sigma=3.2, delta_bits=params.delta_log2)
    S_big = lwe.keygen(rng, lp)
    t = time.time()
    key, evk = tfhe.keygen(S_big, params, rng)
    ksk2_np = keygen_ksk_from_Z(key, params, rng)
    res["keygen_s"] = time.time() - t
    w_ext = np.concatenate([w_int, [c_int - 1]]).astype(np.int64)        # last row: constant
    pc = lwe.encrypt_probe(w_ext, S_big, b"any-token-4517", lp, rng)
    A_gpu = cp.asarray(lwe.expand_matrix(pc.seed, pc.d, pc.n))
    b_gpu = cp.asarray(pc.b)
    gk = tfhe_gpu.prepare_keys(evk)
    ksk2 = (cp.asarray(ksk2_np[0]), cp.asarray(ksk2_np[1]))
    log(f"keygen {res['keygen_s']:.1f} s; keys on GPU ({gk.ordering})")

    # ---- self-test of the sign / OR conventions against plaintext
    tv = [score_max // 3, -(score_max // 3), 5 * int(band), -5 * int(band) - 1, 3 * int(band), -1 - 4 * int(band), score_max // 2, -(score_max // 2)]
    tc = [tfhe_gpu.encrypt_score(S_big, v, params, rng) for v in tv]
    ta, tb = sign_level(np.stack([c.a for c in tc]), [c.b for c in tc], evk, params, score_max)
    tbits, tph = decrypt_bits(key, ta, tb)
    want = np.array([int(v >= 0) for v in tv])
    assert (tbits == want).all(), (tbits, want, tph)
    i1 = [0, 0, 1, 1, 3, 4, 5, 7]
    i2 = [2, 1, 0, 3, 5, 5, 7, 6]
    oa, ob = or_bootstrap(ta[i1], tb[i1], ta[i2], tb[i2], ksk2, gk, params)
    obits, oph = decrypt_bits(key, oa, ob)
    owant = want[i1] | want[i2]
    assert (obits == owant).all(), (obits, owant, oph)
    # second level (OR of ORs) and an odd tree of 5 leaves, all-zero and one-hot
    oa2, ob2 = or_bootstrap(oa[[3, 3, 0]], ob[[3, 3, 0]], oa[[6, 2, 3]], ob[[6, 2, 3]], ksk2, gk, params)
    o2, _ = decrypt_bits(key, oa2, ob2)
    assert (o2 == np.array([0, 1, 1])).all(), o2
    neg = [1, 3, 5, 7, 1]
    hot = [1, 3, 5, 7, 4]
    ra, rb, nb, _ = or_tree(np.concatenate([ta[neg], ta[hot]]), np.concatenate([tb[neg], tb[hot]]),
                            np.array([5, 5]), ksk2, gk, params)
    r, rph = decrypt_bits(key, ra, rb)
    assert (r == np.array([0, 1])).all() and (nb == 4).all(), (r, nb)
    res["selftest"] = {"sign_cases": len(tv), "or_cases": len(i1) + 3, "tree_cases": 2, "passed": True,
                       "or_phases_over_p": [float(v) for v in oph]}
    log("self-test passed: sign", tbits.tolist(), "OR", obits.tolist(), "tree", r.tolist())

    # ---- Bob step 1: linear ciphertext per token (GPU kernel)
    x_ext = np.concatenate([x_int, np.ones((T, 1), dtype=np.int64)], axis=1)
    eval_probe_gpu(A_gpu, b_gpu, x_ext[0])                           # warm-up / compile
    cp.cuda.get_current_stream().synchronize()
    t = time.perf_counter()
    lin_a = cp.empty((T, params.n), dtype=cp.uint64)
    lin_b = cp.empty((T,), dtype=cp.uint64)
    for k in range(T):
        a_out, b_out = eval_probe_gpu(A_gpu, b_gpu, x_ext[k])
        lin_a[k] = a_out
        lin_b[k] = b_out
    cp.cuda.get_current_stream().synchronize()
    res["linear_s"] = time.perf_counter() - t
    lin_a, lin_b = cp.asnumpy(lin_a), cp.asnumpy(lin_b)
    ph = gl.to_signed(gl.sub(lin_b, tfhe._dot_small(lin_a, S_big))).astype(np.int64)   # test key use
    dec_scores = (ph + (params.delta // 2)) // params.delta
    res["linear_scores_match_plaintext"] = int((dec_scores == s_enc).sum())
    res["linear_max_abs_noise"] = int(np.abs(ph - dec_scores * params.delta).max())
    log(f"linear step {res['linear_s']:.2f} s for {T} tokens; decrypted scores equal plaintext: "
        f"{res['linear_scores_match_plaintext']}/{T}")

    # ---- Bob step 2: sign bootstrap per token
    t = time.perf_counter()
    bit_a, bit_b = sign_level(lin_a, lin_b, evk, params, score_max)
    res["sign_s"] = time.perf_counter() - t
    tok_enc, tok_ph = decrypt_bits(key, bit_a, bit_b)                     # diagnostic only
    wrong = tok_enc != tok_plain
    res.update({
        "sign_bootstraps": T,
        "token_bits_equal_plaintext": int((~wrong).sum()), "token_bits_wrong": int(wrong.sum()),
        "token_bits_wrong_inside_band": int((wrong & in_band).sum()),
        "token_bits_wrong_outside_band": int((wrong & ~in_band).sum()),
        "token_bits_wrong_scores": s[wrong].tolist()[:50],
        "token_phase_abs_over_p_min_max": [float(np.abs(tok_ph).min()), float(np.abs(tok_ph).max())],
    })
    log(f"sign level {res['sign_s']:.1f} s; token bits wrong {int(wrong.sum())} "
        f"(inside band {int((wrong & in_band).sum())})")

    # ---- Bob step 3: OR tree per prompt
    t = time.perf_counter()
    fa, fb, n_or, levels = or_tree(bit_a, bit_b, sizes, ksk2, gk, params)
    res["or_s"] = time.perf_counter() - t

    # ---- Alice: one bit per prompt
    enc_any, fin_ph = decrypt_bits(key, fa, fb)
    enc_tok_any = np.array([int(tok_enc[off[i]:off[i + 1]].any()) for i in prompts])
    padded = [int(1 << int(np.ceil(np.log2(max(1, n))))) - 1 for n in sizes]

    def conf(pred):
        return {"tp": int(((pred == 1) & (lab == 1)).sum()), "fn": int(((pred == 0) & (lab == 1)).sum()),
                "fp": int(((pred == 1) & (lab == 0)).sum()), "tn": int(((pred == 0) & (lab == 0)).sum()),
                "accuracy": float((pred == lab).mean())}
    res.update({
        "or_bootstraps": int(n_or.sum()), "or_levels": levels,
        "or_bootstraps_if_fully_padded": int(sum(padded)),
        "bootstraps_total": T + int(n_or.sum()),
        "bootstraps_per_prompt": (sizes + n_or).tolist(),
        "bootstraps_per_prompt_mean_min_max": [float((sizes + n_or).mean()), int((sizes + n_or).min()),
                                               int((sizes + n_or).max())],
        "ms_per_bootstrap_sign": 1e3 * res["sign_s"] / T,
        "ms_per_bootstrap_or": 1e3 * res["or_s"] / max(1, int(n_or.sum())),
        "encrypted_decision": enc_any.tolist(), "plaintext_integer_decision": plain_any.tolist(),
        "float_decision": float_any.tolist(), "labels": lab.tolist(),
        "final_phase_over_p": [float(v) for v in fin_ph],
        "final_phase_abs_over_p_min_max": [float(np.abs(fin_ph).min()), float(np.abs(fin_ph).max())],
        "agree_encrypted_vs_plain_integer": int((enc_any == plain_any).sum()),
        "agree_encrypted_vs_or_of_decrypted_token_bits": int((enc_any == enc_tok_any).sum()),
        "agree_encrypted_vs_float_rule": int((enc_any == float_any).sum()),
        "agree_plain_integer_vs_float_rule": int((plain_any == float_any).sum()),
        "agree_encrypted_vs_labels": int((enc_any == lab).sum()),
        "confusion_encrypted": conf(enc_any), "confusion_plain_integer": conf(plain_any),
        "confusion_float": conf(float_any),
        "disagree_prompts_encrypted_vs_plain": [str(z["ids"][i]) for i in prompts if enc_any[i] != plain_any[i]],
        "wall_s_total": time.time() - t_start,
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "params": {"n": params.n, "n_s": params.n_s, "N": params.N, "delta_log2": params.delta_log2,
                   "kappa": params.kappa(score_max)},
        "proven": "nothing: encryption-side pipeline only; no proof of any bootstrap or linear step is produced",
    })
    log(f"OR tree {res['or_s']:.1f} s; encrypted vs plain integer {res['agree_encrypted_vs_plain_integer']}/{n_prompts}; "
        f"encrypted {res['confusion_encrypted']}")

    if os.environ.get("ANYTOK_OUT"):                                      # supplementary run: JSON only
        with open(os.environ["ANYTOK_OUT"], "w") as f:
            json.dump(res, f, indent=1)
        log("written", os.environ["ANYTOK_OUT"])
        return res
    os.makedirs(os.path.join(ROOT, "bench"), exist_ok=True)
    with open(os.path.join(ROOT, "bench/any_token_real.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(ROOT, "bench/any_token_real.md"), "w") as f:
        f.write(render(res))
    log("written bench/any_token_real.json and .md")
    return res


def render(r):
    ce, cp_, cf = r["confusion_encrypted"], r["confusion_plain_integer"], r["confusion_float"]
    n = r["n_prompts"]
    L = []
    L.append("# Any-token rule under encryption, real activations (latent 4517, Gemma 2 9B layer 20)\n")
    L.append("Generated by `python -m zkprobe.threshold.any_token_gpu` on one " + r["gpu"] + ". "
             f"Prompts evaluated: **{r['prompts']}** ({r['n_tokens']} unmasked tokens).\n")
    L.append("**Nothing in this run is proven.** It is the encryption-side pipeline only: Bob's linear "
             "ciphertexts, sign bootstraps and OR bootstraps are computed honestly and Alice decrypts one bit "
             "per prompt. The proof that each bootstrap (and the linear step) was computed correctly is a "
             "separate module and was not run here. Parameters are the demo parameters (not 128-bit secure).\n")
    L.append("## Setting\n")
    L.append(f"- Published Gemma Scope latent {r['latent']}, published threshold {r['threshold']:.3f}; rule: the prompt "
             "is flagged iff the latent fires on at least one token.")
    L.append(f"- 8-bit weights, 8-bit activations, clip {r['clip']:.2f} (99.9th percentile of |x|, as in "
             f"`bench/probe_eval.md`); bias and threshold fold into the encrypted integer constant c = {r['c_int']} "
             "(encrypted as c - 1 so that the gadget's `>= 0` test is the integer rule `s > 0`).")
    L.append(f"- LWE n = {r['params']['n']}, Delta = 2^{r['params']['delta_log2']}; sign gadget n_s = {r['params']['n_s']}, "
             f"N = {r['params']['N']}; kappa = {r['params']['kappa']}.")
    L.append("- OR node: sum of the two bit ciphertexts plus p/8, key switch with the extra key-switching key "
             "(Z to the small key), modulus switch, blind rotation, sample extraction. An odd node is carried up "
             "unchanged (identical to OR with the trivial ciphertext of -p/8, without spending a bootstrap).\n")
    L.append("## Decisions\n")
    L.append("| comparison | agreement |")
    L.append("|---|---|")
    L.append(f"| encrypted decision vs plaintext integer any-token rule | {r['agree_encrypted_vs_plain_integer']} / {n} |")
    L.append(f"| encrypted decision vs OR of the (diagnostically decrypted) token bits | {r['agree_encrypted_vs_or_of_decrypted_token_bits']} / {n} |")
    L.append(f"| encrypted decision vs labels | {r['agree_encrypted_vs_labels']} / {n} (accuracy {ce['accuracy']:.3f}) |")
    L.append(f"| encrypted decision vs float any-token rule | {r['agree_encrypted_vs_float_rule']} / {n} |")
    L.append(f"| plaintext integer rule vs float rule | {r['agree_plain_integer_vs_float_rule']} / {n} |\n")
    L.append("Confusion matrices against the labels (positive = AI R&D prompt):\n")
    L.append("| rule | TP | FN | FP | TN | accuracy |")
    L.append("|---|---|---|---|---|---|")
    for name, c in (("encrypted", ce), ("plaintext integer (8-bit)", cp_), ("plaintext float", cf)):
        L.append(f"| {name} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | {c['accuracy']:.3f} |")
    L.append("")
    if r["disagree_prompts_encrypted_vs_plain"]:
        L.append("Prompts where the encrypted decision differs from the plaintext integer rule: "
                 + ", ".join(r["disagree_prompts_encrypted_vs_plain"]) + ".\n")
    L.append("Reading. The reference in the clear (`bench/probe_eval.md`, float scores) is 38 of 40 R&D prompts and "
             "1 of 40 controls, accuracy 0.963. Two separate effects move the encrypted result away from it: "
             f"(1) the 8-bit quantisation with clip {r['clip']:.0f} changes the plaintext rule itself (row 2 of the table; "
             f"it agrees with the float rule on {r['agree_plain_integer_vs_float_rule']} of {n} prompts); "
             f"(2) the fuzz band of the sign bootstrap flips {r['token_bits_wrong']} token bits, and because the rule is an OR, "
             "one negative token flipped to positive is enough to flag a prompt "
             f"({n - r['agree_encrypted_vs_plain_integer']} prompts differ from the plaintext integer rule). "
             "The OR tree itself made no error: the encrypted decision equals the OR of the token bits on "
             f"{r['agree_encrypted_vs_or_of_decrypted_token_bits']} of {n} prompts.\n")
    L.append(f"Final ciphertext phases: |phase|/p between {r['final_phase_abs_over_p_min_max'][0]:.4f} and "
             f"{r['final_phase_abs_over_p_min_max'][1]:.4f} (ideal 0.125).\n")
    L.append("## score_max and the fuzz band\n")
    L.append(f"- Observed max |s| over the {r['n_tokens']} tokens: {r['observed_max_abs_score']}. Worst case allowed by the "
             f"8-bit clipping (sum |w_int| x 127 + |c|): {r['worst_case_abs_score']}.")
    L.append(f"- Chosen score_max = ceil({r['score_max_factor']} x observed max) = **{r['score_max']}** "
             f"({100 * r['score_max_over_worst_case']:.1f}% of the worst case). **This calibrated bound is an assumption**: "
             "an input whose integer score exceeds it would wrap and could be misclassified; only the worst-case "
             "bound is guaranteed by the clipping, and with it the band would be proportionally wider.")
    L.append(f"- Band (4 sigma of the modulus-switch rounding, {100 * r['band_fraction']:.1f}% of score_max): "
             f"|s| < {r['band_half_width']:.0f}. Tokens inside the band: **{r['tokens_in_band']} of {r['n_tokens']}** "
             f"({100 * r['tokens_in_band_fraction']:.2f}%). Tokens within one band of +-score_max: {r['tokens_near_wrap']}.")
    L.append(f"- Token bits (decrypted with the test key for diagnosis only; the protocol reveals one bit per prompt): "
             f"{r['token_bits_equal_plaintext']} of {r['n_tokens']} equal the plaintext integer bit; "
             f"{r['token_bits_wrong']} wrong, of which {r['token_bits_wrong_inside_band']} inside the band and "
             f"{r['token_bits_wrong_outside_band']} outside.")
    L.append(f"- Prompts whose plaintext positive tokens all lie inside the band: {r['prompts_with_all_positive_tokens_in_band']}.")
    L.append(f"- Linear ciphertexts: decrypted scores equal the plaintext integer score on "
             f"{r['linear_scores_match_plaintext']} of {r['n_tokens']} tokens (max noise {r['linear_max_abs_noise']}, Delta = 2^30).\n")
    L.append("## Cost\n")
    m = r["bootstraps_per_prompt_mean_min_max"]
    L.append("| step | count | time (s) | per item |")
    L.append("|---|---|---|---|")
    L.append(f"| linear ciphertext per token (matvec_t kernel) | {r['n_tokens']} | {r['linear_s']:.2f} | {1e3 * r['linear_s'] / r['n_tokens']:.3f} ms |")
    L.append(f"| sign bootstrap per token (batch {BATCH}) | {r['sign_bootstraps']} | {r['sign_s']:.1f} | {r['ms_per_bootstrap_sign']:.2f} ms |")
    L.append(f"| OR tree ({r['or_levels']} levels, batched over all prompts) | {r['or_bootstraps']} | {r['or_s']:.1f} | {r['ms_per_bootstrap_or']:.2f} ms |")
    L.append("")
    L.append(f"Bootstraps: {r['bootstraps_total']} in total ({r['sign_bootstraps']} sign + {r['or_bootstraps']} OR); per prompt "
             f"2T - 1 for T tokens: mean {m[0]:.1f}, min {m[1]}, max {m[2]}. With literal padding to a power of two the OR "
             f"tree would use {r['or_bootstraps_if_fully_padded']} bootstraps instead of {r['or_bootstraps']}. "
             "Times are wall-clock and include the CPU parts of each bootstrap (scaling, digit decomposition, modulus "
             "switch, downloads). Key generation (numpy, Alice): "
             f"{r['keygen_s']:.1f} s. Whole script: {r['wall_s_total']:.0f} s.\n")
    L.append("The linear step time is per-token wall-clock including the host-to-GPU upload of each activation vector and "
             "Python overhead (one kernel call per token); the kernel alone was not timed separately in this run.\n")
    q = r.get("supplementary_clip256")
    if q:
        c2, p2, f2 = q["confusion_encrypted"], q["confusion_plain_integer"], q["confusion_float"]
        L.append("## Supplementary run: same pipeline, activation clip 256 instead of 30\n")
        L.append("Not the setting asked for (the main result above uses the clip of `bench/probe_eval.md`); run once, "
                 "same keys seed, same code, all 80 prompts, to separate the quantisation loss from the encryption loss.\n")
        L.append("| rule | TP | FN | FP | TN | accuracy |")
        L.append("|---|---|---|---|---|---|")
        for name, c in (("encrypted", c2), ("plaintext integer (8-bit, clip 256)", p2), ("plaintext float", f2)):
            L.append(f"| {name} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | {c['accuracy']:.3f} |")
        L.append("")
        L.append(f"Encrypted vs plaintext integer rule: {q['agree_encrypted_vs_plain_integer']} / {q['n_prompts']}; "
                 f"plaintext integer vs float rule: {q['agree_plain_integer_vs_float_rule']} / {q['n_prompts']}. "
                 f"score_max = {q['score_max']} (1.5 x observed max {q['observed_max_abs_score']}; worst case "
                 f"{q['worst_case_abs_score']}), band |s| < {q['band_half_width']:.0f}, tokens in band {q['tokens_in_band']} of "
                 f"{q['n_tokens']}, token bits wrong {q['token_bits_wrong']} (inside band {q['token_bits_wrong_inside_band']}, "
                 f"outside {q['token_bits_wrong_outside_band']}). Times: linear {q['linear_s']:.1f} s, sign {q['sign_s']:.1f} s, "
                 f"OR tree {q['or_s']:.1f} s.\n")
    L.append("## What is and is not shown\n")
    L.append("- Shown (measured): the encrypted pipeline returns the decisions above on real activations; a self-test of "
             "the sign and OR conventions against plaintext passed before the run "
             f"({r['selftest']['sign_cases']} sign cases, {r['selftest']['or_cases']} OR cases, {r['selftest']['tree_cases']} small trees).")
    L.append("- Not shown: any proof. No zero-knowledge or soundness claim follows from this run; a cheating Bob is not "
             "detected here. Security of the demo parameters is not claimed. The token count per prompt is visible to both parties.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
