"""Any-token rule for the published latent 4517 on the real Gemma 2 9B activations.

Run:  PYTHONPATH=. python3 examples/demo_any_token.py [--prompts 2] [--tokens 16] [--clip 256]
                                                      [--plain-only]

Part 1 (plaintext, all 80 prompts, all tokens): quantise the latent and the activations with
zkprobe/quant.py, compute the per-token integer scores  s_t = <w_int, x_int_t> + c_int  (bias and
published threshold folded into c_int), flag the prompt iff s_t > 0 for at least one token, and
compare with the float rule and with the labels.

Part 2 (encrypted, TRUNCATED): Alice encrypts [w_int, c_int] (zkprobe/lwe.py); Bob computes one
LWE ciphertext per token, runs zkprobe/threshold/any_token.py (2T-1 bootstraps) and returns one
ciphertext; Alice decrypts one bit.  In numpy one bootstrap takes ~2 s, so only --prompts prompts
are run, each truncated to a window of --tokens consecutive tokens (for a firing prompt the window
contains its highest-scoring token).  Full prompts (60 to 203 tokens, 119 to 405 bootstraps each)
need the GPU port zkprobe/threshold/tfhe_gpu.py (written separately; not used here).
None of the bootstraps is proven; the demo parameters are not secure (see params.py, lwe.py).
"""
import argparse
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from zkprobe import lwe, quant
from zkprobe.threshold import any_token as at
from zkprobe.threshold import tfhe
from zkprobe.threshold.params import SignParams

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LATENT = 4517
W_BITS = X_BITS = 8
P = quant.P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--clip", type=float, default=256.0)
    ap.add_argument("--plain-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    pz = np.load(os.path.join(ROOT, "data/probe/probe.npz"))
    j = int(np.where(pz["latents"] == LATENT)[0][0])
    w, bias, thr = pz["w"][j].astype(np.float64), float(pz["bias"][j]), float(pz["threshold"][j])
    path = os.path.join(ROOT, "data/activations/acts.npz")
    if not os.path.exists(path):
        sys.exit("%s not found: it is not in the repository (117 MB). Regenerate it on a GPU machine with "
                 "python3 scripts/extract_activations.py (needs torch and transformers)." % path)
    z = np.load(path)
    acts, mask, labels = z["acts"], z["mask"].astype(bool), z["labels"].astype(int)
    n_prompts, t_max, d = acts.shape
    lab_file = [json.loads(l)["label"] for l in open(os.path.join(ROOT, "data/prompts.jsonl"))]
    assert list(labels) == lab_file[:n_prompts], "labels in acts.npz differ from data/prompts.jsonl"
    print("probe   published latent %d: d=%d, bias=%.4f, threshold=%.4f; rule: fires at a token iff w.x + bias > threshold"
          % (LATENT, d, bias, thr))
    print("data    %d prompts (%d R&D, %d control), %d scored tokens (BOS and padding masked)"
          % (n_prompts, labels.sum(), (1 - labels).sum(), mask.sum()))

    # ---- Part 1: plaintext, all prompts, all tokens ------------------------------------------
    t0 = time.time()
    x_scale = ((1 << (X_BITS - 1)) - 1) / args.clip
    pq = quant.quantise_probe(w, bias, W_BITS, threshold=thr, x_scale=x_scale)
    w_int, c_int = pq["w_int"][0], int(pq["c_int"][0])
    s_int = np.zeros((n_prompts, t_max), dtype=np.int64)
    s_flt = np.zeros((n_prompts, t_max), dtype=np.float64)
    x_ints = {}
    for i in range(n_prompts):
        x = acts[i].astype(np.float32)
        s_flt[i] = x.astype(np.float64) @ w + bias - thr
        xi, _ = quant.quantise_activations(x, X_BITS, args.clip)
        s_int[i] = xi.astype(np.int64) @ w_int + c_int
        x_ints[i] = xi
    fire_int = (s_int > 0) & mask
    fire_flt = (s_flt > 0) & mask
    any_int, any_flt = fire_int.any(axis=1), fire_flt.any(axis=1)
    worst = quant.score_bound(pq, X_BITS, 1, "mean")[0]
    max_obs = int(np.abs(s_int[mask]).max())
    print("part 1  plaintext, %d-bit weights, %d-bit activations, clip %.0f, all tokens (%.1fs)"
          % (W_BITS, X_BITS, args.clip, time.time() - t0))
    print("        per-token: integer decision == float decision on %d/%d tokens; max |s| = %d (%d bits), worst case %d bits"
          % ((fire_int == fire_flt)[mask].sum(), mask.sum(), max_obs, max_obs.bit_length(), worst.bit_length()))
    def acc(dec):
        tp = int((dec & (labels == 1)).sum()); fp = int((dec & (labels == 0)).sum())
        return "accuracy %.3f (%d/%d; flags %d/%d R&D, %d/%d controls)" % (
            (dec == (labels == 1)).mean(), (dec == (labels == 1)).sum(), n_prompts, tp, labels.sum(), fp, (1 - labels).sum())
    print("        any-token rule, float   vs labels: " + acc(any_flt))
    print("        any-token rule, integer vs labels: " + acc(any_int))
    print("        integer any-token == float any-token on %d/%d prompts" % ((any_int == any_flt).sum(), n_prompts))

    # sign-bootstrap view of the same scores: s' = s - 1 (so s > 0 <=> s' >= 0), public bound score_max
    sp = SignParams()
    score_max = int(1.25 * max_obs) + 2
    sprime = s_int - 1
    amb = np.vectorize(lambda v: at.in_fuzz_band(int(v), sp, score_max))(sprime) & mask
    sure_pos = (fire_int & ~amb).any(axis=1)
    guaranteed = sure_pos | ~amb.any(axis=1)
    band = at.fuzz_band(sp, score_max)
    print("        encrypted rule (n_s=%d, N=%d): score_max=%d (1.25 x max |s| over this data set: a calibrated, unproven bound);"
          % (sp.n_s, sp.N, score_max))
    print("        4-sigma fuzz band |s - 1/2| < %.0f: %d/%d tokens are inside it; the any-token bit is guaranteed equal to the"
          % (band, amb.sum(), mask.sum()))
    print("        integer rule on %d/%d prompts (the other %d have only in-band tokens deciding; of those %d are flagged in the clear)"
          % (guaranteed.sum(), n_prompts, (~guaranteed).sum(), (any_int & ~guaranteed).sum()))
    if args.plain_only:
        return

    # ---- Part 2: encrypted pipeline, truncated ------------------------------------------------
    T = args.tokens
    rd = [i for i in range(n_prompts) if labels[i] == 1 and any_int[i]]
    ctl = [i for i in range(n_prompts) if labels[i] == 0 and not any_int[i]]
    chosen = []
    for k in range(args.prompts):
        chosen.append(rd[k // 2] if k % 2 == 0 else ctl[k // 2])
    print("part 2  encrypted, TRUNCATED: %d of %d prompts, a window of %d consecutive tokens each (prompts have %d to %d tokens)"
          % (len(chosen), n_prompts, T, mask.sum(axis=1).min(), mask.sum(axis=1).max()))
    db = lwe.choose_delta_bits(d + 1, w_bound=(1 << (W_BITS - 1)) - 1, x_bound=(1 << (X_BITS - 1)) - 1, n=1024)
    prm = lwe.LweParams(n=1024, delta_bits=db)
    assert prm.delta * (score_max + 1) < P // 4
    sp = dataclasses.replace(sp, n=prm.n, delta_log2=db)
    t0 = time.time()
    S = lwe.keygen(rng, prm)
    seed = b"zkprobe-any-token-%d" % args.seed
    A = lwe.expand_matrix(seed, d + 1, prm.n)
    w_ext = np.concatenate([w_int, [c_int]]).astype(np.int64)        # last coordinate multiplies x = 1
    pc = lwe.encrypt_probe(w_ext, S, seed, prm, rng, A=A)
    t_lwe = time.time() - t0
    t0 = time.time()
    akey, evk = at.keygen_any(np.asarray(S), sp, rng)
    t_kg = time.time() - t0
    print("alice   LWE n=%d, Delta=2^%d, encrypts [w_int, c_int] (%d values) %.1fs; bootstrap keys (BSK + 2 KSK) %.1fs"
          % (prm.n, db, d + 1, t_lwe, t_kg))
    ok = 0
    t_tot = 0.0
    n_boot = 0
    for i in chosen:
        idx = np.where(mask[i])[0]
        best = int(idx[np.argmax(s_int[i, idx])])
        start = int(min(max(best - T // 2, idx[0]), max(idx[-1] - T + 1, idx[0])))
        win = [t for t in range(start, start + T) if mask[i, t]]
        sc = [int(s_int[i, t]) for t in win]
        t0 = time.time()
        cts = []
        for t in win:                                                 # Bob: one ciphertext per token
            xe = np.concatenate([x_ints[i][t].astype(np.int64), [1]])
            a, b = lwe.eval_probe(A, pc.b, xe)
            cts.append(tfhe.LweCt(np.asarray(a, dtype=np.uint64), np.uint64((int(b) - prm.delta) % P)))  # s - 1
        t_lin = time.time() - t0
        t0 = time.time()
        ct, st = at.eval_any_token(cts, evk, sp, score_max, return_stats=True)   # Bob (NOT proven)
        t_any = time.time() - t0
        bit = at.decrypt_any(akey, ct)                                # Alice: one bit
        want, sure = at.plain_any_token([s - 1 for s in sc], sp, score_max)
        ok += int(bit == want)
        t_tot += t_any
        n_boot += st.bootstraps
        print("  prompt %s (label %d, %d tokens, full-prompt integer rule %d): window tokens %d..%d, integer scores min %d max %d,"
              % (z["ids"][i], labels[i], mask[i].sum(), any_int[i], win[0], win[-1], min(sc), max(sc)))
        print("     plaintext any-token on the window %d (%s) | encrypted bit %d | %s | linear step %.2fs, %d bootstraps %.1fs"
              % (want, "outside fuzz band" if sure else "IN FUZZ BAND", bit, "MATCH" if bit == want else "MISMATCH",
                 t_lin, st.bootstraps, t_any))
    print("SUMMARY encrypted any-token bit == plaintext integer rule on the truncated window: %d/%d prompts; "
          "%d bootstraps, %.1fs (%.2fs each, numpy CPU)" % (ok, len(chosen), n_boot, t_tot, t_tot / max(n_boot, 1)))
    mean_T = float(mask.sum(axis=1).mean())
    print("        NOT run: the other %d prompts and tokens outside the windows. A full prompt needs 2T-1 bootstraps "
          "(mean T = %.1f -> ~%.0f s per prompt in numpy at this rate)."
          % (n_prompts - len(chosen), mean_T, (2 * mean_T - 1) * t_tot / max(n_boot, 1)))
    gpu = os.path.exists(os.path.join(ROOT, "zkprobe/threshold/tfhe_gpu.py"))
    print("        zkprobe/threshold/tfhe_gpu.py %s: the GPU port is the way to run full prompts; this demo does not depend on it."
          % ("exists" if gpu else "does not exist yet"))


if __name__ == "__main__":
    main()
