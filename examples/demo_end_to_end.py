"""End-to-end demo on a real published probe (numpy only, CPU).

    PYTHONPATH=. python3 examples/demo_end_to_end.py [--n 8] [--tokens 16] [--latent 0] [--no-sign]

Flow
  0. Load data/probe/probe.npz (+ probe_meta.json): Gemma Scope JumpReLU SAE latents of
     google/gemma-2-9b, residual stream after block 20.  One latent = one linear probe
     "fires iff w.x + bias > threshold".
  1. Activations: data/activations/acts.npz if present (scripts/extract_activations.py, GPU
     machine), otherwise SYNTHETIC per-token activations (clearly labelled in the output).
  2. Quantise (zkprobe/quant.py): 8-bit weights, 8-bit activations, sum pooling over tokens,
     threshold folded into an integer constant:  s = <w_int, sum_t x_t> + T*c_int, fires iff s > 0.
  3. Mode A "score": Alice encrypts w_int under LWE; Bob evaluates homomorphically, proves the
     evaluation (probe sumcheck + pooling sumcheck), discharges the final claim with the
     transparent placeholder; Alice verifies, decrypts the score, compares with the threshold.
  4. Mode B "decision bit": Bob adds T * Enc(c_int) - Delta to the proven ciphertext (decision
     = sign), runs the TFHE-style sign bootstrap; Alice decrypts ONE bit.

The script ends with a summary table and an explicit list of what is / is not proven.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from zkprobe import lwe, pooling, quant
from zkprobe.errors import VerificationError
from zkprobe.inference_stub import TransparentActivations
from zkprobe.probe import prove_probe, verify_probe, ProbeContext, prove_run, verify_run
from zkprobe.transcript import Transcript

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = quant.P
W_BITS = 8
X_BITS = 8
FUZZ_SIGMAS = 4.0


# ------------------------------------------------------------------------------- data

def load_probe(latent_index=0, probe_dir=None, trained=None):
    probe_dir = probe_dir or os.path.join(ROOT, "data", "probe")
    z = np.load(os.path.join(probe_dir, "probe.npz"))
    with open(os.path.join(probe_dir, "probe_meta.json")) as f:
        meta = json.load(f)
    if trained is not None:
        # probes trained by scripts/extract_activations.py on mean-pooled activations of
        # data/prompts.jsonl (row 0 diff-of-means, row 1 logistic); NOT a published probe
        t = np.load(os.path.join(probe_dir, "trained_probes.npz"))
        k = int(trained)
        return {"w": t["w"][k].astype(np.float64), "bias": float(t["bias"][k]),
                "threshold": float(t["threshold"][k]), "latent": -1 - k,
                "model": meta.get("model_id"), "layer": meta.get("layer"),
                "sae": "data/probe/trained_probes.npz row %d (trained locally, not published)" % k,
                "explanation": "AI R&D vs other prompts (%s)" % ("diff-of-means" if k == 0 else "logistic regression"),
                "b_dec_norm": float(np.linalg.norm(z["b_dec"]))}
    j = int(latent_index)
    latent = int(z["latents"][j])
    info = meta.get("latent_info", {}).get(str(latent), {})
    return {"w": z["w"][j].astype(np.float64), "bias": float(z["bias"][j]),
            "threshold": float(z["threshold"][j]), "latent": latent,
            "model": meta.get("model_id"), "layer": meta.get("layer"),
            "sae": "%s/%s" % (meta.get("sae_repo"), meta.get("sae_path")),
            "explanation": info.get("explanation", ""),
            "b_dec_norm": float(np.linalg.norm(z["b_dec"]))}


def synthetic_activations(rng, w, bias, threshold, n_examples, T, sigma=2.5, near_threshold=True):
    """SYNTHETIC stand-in for residual-stream activations.

    Per token: isotropic Gaussian noise of std ``sigma`` per coordinate (token norm
    ~ sigma*sqrt(d); 2.5 gives ~150 at d = 3584, the order of ||b_dec|| of the SAE), then
    every unmasked token of an example is shifted along w so that the mean-pooled
    pre-activation  mean_t(w.x_t) + bias  sits at  threshold + m,  m in [0.15, 6] for the
    positive class and in [-6, -0.15] for the negative class; the last example is placed at
    |m| = 0.03 on purpose (borderline case for the fuzz band).  Variable lengths via a mask.
    """
    d = w.shape[0]
    labels = (np.arange(n_examples) % 2 == 0).astype(np.int64)
    lengths = rng.integers(max(1, T // 2), T + 1, size=n_examples)
    mask = (np.arange(T)[None, :] < lengths[:, None]).astype(np.uint8)
    x = (rng.normal(size=(n_examples, T, d)) * sigma).astype(np.float32)
    margins = rng.uniform(0.15, 6.0, size=n_examples) * (2 * labels - 1)
    if near_threshold and n_examples >= 4:
        margins[-1] = 0.03 * (2 * labels[-1] - 1)      # one borderline example (fuzz-band illustration)
    unit = (w / float(w @ w)).astype(np.float32)          # w . unit = 1
    for i in range(n_examples):
        m = mask[i].astype(bool)
        u = float((x[i][m].astype(np.float64) @ w).mean()) + bias
        x[i][m] += np.float32(threshold + margins[i] - u) * unit[None, :]
        x[i][~m] = 0.0
    return x, mask, labels, margins


def load_activations(path, n_examples, T, d):
    z = np.load(path)
    acts, mask, labels = z["acts"], z["mask"], np.asarray(z["labels"]).astype(np.int64)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    half = (n_examples + 1) // 2
    idx = np.sort(np.concatenate([pos[:half], neg[:n_examples - half]]))
    x = acts[idx, :T, :d].astype(np.float32)
    m = mask[idx, :T].astype(np.uint8)
    x = x * m[..., None]
    return x, m, labels[idx], int(acts.shape[1]), int(acts.shape[0])


# ------------------------------------------------------------------------------- helpers

def _next_pow2(v):
    return 1 << max(0, int(v - 1).bit_length())


def encrypt_constant(c_int, S, prm, rng):
    """Alice: fresh LWE encryption (a_c, <a_c, S> + e + Delta * c_int) of the folded constant."""
    a = rng.integers(0, P, size=prm.n, dtype=np.uint64, endpoint=False)
    e = int(np.clip(np.rint(rng.normal(0.0, prm.sigma)), -prm.error_bound, prm.error_bound))
    dot = sum(int(v) * int(s) for v, s in zip(a, S))
    return a, (dot + e + prm.delta * int(c_int)) % P


def fold_threshold(ct, ct_c, T, delta):
    """Public affine map: ct + T * ct_c - (0, Delta).  Phase becomes Delta * (s - 1) + noise with
    s = <w_int, X> + T * c_int, so  s > 0  <=>  (s - 1) >= 0  <=>  sign bit of the bootstrap."""
    a, b = ct
    a_c, b_c = ct_c
    T = int(T)
    a_f = np.array([(int(u) + T * int(v)) % P for u, v in zip(np.asarray(a), a_c)], dtype=np.uint64)
    b_f = (int(b) + T * int(b_c) - delta) % P
    return a_f, np.uint64(b_f)


# ------------------------------------------------------------------------------- main flow

def run(n_examples=8, T=16, d=None, n=1024, latent_index=0, sign=True, sign_params=None,
        acts_path=None, seed=2026, verbose=True, force_synthetic=False, trained=None):
    say = print if verbose else (lambda *a, **k: None)
    rng = np.random.default_rng(seed)
    probe = load_probe(latent_index, trained=trained)
    d_full = probe["w"].shape[0]
    d = d_full if d is None else int(d)
    w, bias, thr = probe["w"][:d], probe["bias"], probe["threshold"]
    say("probe   %s of %s (model %s, residual stream after block %s)"
        % ("latent %d" % probe["latent"] if probe["latent"] >= 0 else "probe", probe["sae"], probe["model"], probe["layer"]))
    say("        \"%s\"" % probe["explanation"])
    say("        rule: fires iff w.x + bias > threshold; ||w||=%.3f bias=%.4f threshold=%.4f%s"
        % (np.linalg.norm(w), bias, thr, "" if d == d_full else "  [TRUNCATED to the first %d of %d coordinates]" % (d, d_full)))

    # ---- activations -------------------------------------------------------------
    acts_path = acts_path or os.path.join(ROOT, "data", "activations", "acts.npz")
    synthetic = force_synthetic or not os.path.exists(acts_path)
    if synthetic:
        x, mask, labels, _ = synthetic_activations(rng, w, bias, thr, n_examples, T)
        say("data    *** SYNTHETIC ACTIVATIONS *** (%s not found): Gaussian tokens shifted along w; "
            "NOT model activations" % os.path.relpath(acts_path, ROOT))
    else:
        x, mask, labels, T_file, N_file = load_activations(acts_path, n_examples, T, d)
        say("data    REAL activations from %s (%d of %d examples, balanced by label)"
            % (os.path.relpath(acts_path, ROOT), x.shape[0], N_file))
        if x.shape[1] < T_file:
            say("        NOTE: only the first %d of %d token positions are used (--tokens); BOS/padding masked out"
                % (x.shape[1], T_file))
    N, T, _ = x.shape
    say("        %d examples (%d positive), up to %d tokens, d=%d" % (N, int(labels.sum()), T, d))

    # ---- quantisation ------------------------------------------------------------
    qa = quant.score_agreement(w, bias, thr, x, mask, w_bits=W_BITS, x_bits=X_BITS, mode="sum")
    pq = qa["probe_q"]
    w_int, c_int = pq["w_int"][0], int(pq["c_int"][0])
    x_int, _ = quant.quantise_activations(x, X_BITS, qa["clip"])
    x_int = (x_int * mask[..., None].astype(np.int32)).astype(np.int32)     # masked tokens = 0
    Tn = mask.sum(axis=1).astype(np.int64)
    s_plain = [int(v) for v in qa["int_score"][:, 0]]
    dec_float = [bool(v) for v in qa["float_decision"][:, 0]]
    dec_int = [v > 0 for v in s_plain]
    say("quant   %d-bit weights, %d-bit activations (clip %.3f = 99.9th pct of |x|, %.3f%% clipped), sum pooling"
        % (W_BITS, X_BITS, qa["clip"], 100 * qa["clipped_fraction"]))
    say("        integer decision == float decision on %d/%d examples; max |s| = %d (%d bits); "
        "worst case %d bits" % (N - qa["n_disagree"], N, qa["max_abs_int_score_observed"],
                                qa["observed_bits"], qa["worst_case_bits"]))
    if not synthetic:
        say("        float decision == label on %d/%d examples" % (sum(a == bool(b) for a, b in zip(dec_float, labels)), N))

    # ---- Alice: keys and encrypted probe -----------------------------------------
    x_bound = int(T) * ((1 << (X_BITS - 1)) - 1)
    try:
        db = lwe.choose_delta_bits(d + 1, w_bound=(1 << (W_BITS - 1)) - 1, x_bound=x_bound, n=n)
    except ValueError:
        raise SystemExit("LIMITATION: the worst-case noise/range budget of zkprobe/lwe.py cannot be met for T=%d tokens "
                         "with %d-bit activations, d=%d at the 64-bit modulus (pooled |x| <= %d).  Use fewer tokens "
                         "(--tokens 64 works at d=3584); a statistical noise bound would lift this, not implemented."
                         % (T, X_BITS, d, x_bound))
    prm = lwe.LweParams(n=n, delta_bits=db)
    worst = quant.score_bound(pq, X_BITS, int(T), "sum")[0]
    assert prm.delta * (worst + 1) < P // 4, "score range does not fit the plaintext space"
    t0 = time.time()
    S = lwe.keygen(rng, prm)
    lwe_seed = b"zkprobe-e2e-seed-%d" % seed
    A = lwe.expand_matrix(lwe_seed, d, n)
    pc = lwe.encrypt_probe(w_int, S, lwe_seed, prm, rng, A=A)
    ct_c = encrypt_constant(c_int, S, prm, rng)
    t_alice = time.time() - t0
    say("alice   LWE n=%d ternary secret, Delta=2^%d; keygen+expand+encrypt %.2fs; public: seed + b (%d bytes) + Enc(c_int)"
        % (n, db, t_alice, 8 * d))

    res = {"synthetic": synthetic, "N": N, "T": int(T), "d": d, "n": n, "delta_bits": db,
           "quant_agree": N - qa["n_disagree"], "s_plain": s_plain, "dec_int": dec_int,
           "dec_float": dec_float, "labels": [int(v) for v in labels]}

    # ---- Mode A: proven linear step, Alice decrypts the score ---------------------
    Tp, dp = _next_pow2(T), _next_pow2(d)
    A_digest = lwe.matrix_digest(lwe.expand_matrix(lwe_seed, d, n))   # Alice, once, from the seed
    rows, cts = [], []
    tot_p = tot_v = 0.0
    proof_bytes = 0
    for i in range(N):
        # [Tp, d] small ints; masked tokens and the rows padding T to a power of two are 0, so the
        # prover and the verifier agree on the tensor shape whatever the pooling defaults are
        Xi = np.zeros((Tp, d), dtype=np.int32)
        Xi[:T] = x_int[i]
        # Bob
        t0 = time.time()
        xs = pooling.pool_sum(Xi, int(T))
        ct = lwe.eval_probe(A, pc.b, xs)
        t_eval = time.time() - t0
        t0 = time.time()
        stub = TransparentActivations(Xi)
        # The public statement of this run (Alice picks the nonce; a real run uses a random one).
        # prove_run / verify_run are the safe entry points: context + integer bounds, the
        # activation range and shape, the token count T and the matrix all come from ctx / the seed.
        nonce = (b"zkprobe-e2e-nonce-%d-%d" % (seed, i)).ljust(32, b"\0")
        ctx = ProbeContext.build(pc, prm, nonce, T=int(T), T_max=int(T), pooling="sum",
                                 quant_bits=int(X_BITS), w_bound=int(np.abs(w_int).max()),
                                 layer_id="demo_end_to_end")
        commitment = stub.commitment
        proof, pproof, opening, _ = prove_run(ctx, pc, Xi, ct, stub, Transcript(b"zkprobe-e2e"),
                                              A=A)                    # PLACEHOLDER opening: reveals X
        t_prove = time.time() - t0
        # Alice
        t0 = time.time()
        vstub = TransparentActivations.for_verifier(commitment, context=ctx)
        verify_run(ctx, pc, ct, proof, pproof, vstub, opening, Transcript(b"zkprobe-e2e"),
                   A=A, expected_matrix_digest=A_digest)
        t_ver = time.time() - t0
        s_lin = lwe.decrypt_score(S, ct, prm)
        s_dec = s_lin + int(Tn[i]) * c_int                 # Alice knows c_int and the public T
        size = proof.size_bytes + pproof.size_bytes
        rows.append({"i": i, "label": int(labels[i]), "tokens": int(Tn[i]), "s_plain": s_plain[i],
                     "s_dec": s_dec, "dec_A": s_dec > 0, "t_eval": t_eval, "t_prove": t_prove,
                     "t_verify": t_ver, "proof_bytes": size,
                     "noise": lwe.decrypt_noise(S, ct, prm)})
        cts.append(ct)
        tot_p += t_eval + t_prove
        tot_v += t_ver
        proof_bytes = size
    agree_A = sum(r["dec_A"] == dec_int[r["i"]] for r in rows)
    exact_A = sum(r["s_dec"] == r["s_plain"] for r in rows)
    say("mode A  %d/%d proofs verified; decrypted score == plaintext integer score on %d/%d; decision agrees on %d/%d"
        % (N, N, exact_A, N, agree_A, N))
    say("        per example: Bob eval+prove %.3fs, Alice verify (incl. placeholder check) %.3fs, "
        "proof %d bytes + ciphertext %d bytes (+ placeholder opening: the whole tensor)"
        % (tot_p / N, tot_v / N, proof_bytes, 8 * (n + 1)))

    # a cheating Bob: tampered output ciphertext must be rejected
    bad = (np.array(cts[-1][0], copy=True), cts[-1][1])
    bad[0][0] = np.uint64((int(bad[0][0]) + 1) % P)
    try:
        verify_run(ctx, pc, bad, proof, pproof, vstub, opening, Transcript(b"zkprobe-e2e"),
                   A=A, expected_matrix_digest=A_digest)
        tamper_rejected = False
    except VerificationError as e:
        tamper_rejected = True
        say("        tampered ciphertext rejected (%s)" % e)
    res.update({"rows": rows, "agree_A": agree_A, "exact_A": exact_A, "tamper_rejected": tamper_rejected,
                "t_prove_avg": tot_p / N, "t_verify_avg": tot_v / N, "proof_bytes": proof_bytes})

    # ---- Mode B: decision bit via the sign bootstrap ------------------------------
    if sign:
        from zkprobe.threshold import tfhe
        from zkprobe.threshold.params import SignParams
        sp = sign_params or SignParams()
        say("mode B  linear-step secret: n=%d ternary, Delta=2^%d; sign gadget default expects n=%d, Delta=2^%d"
            % (n, db, sp.n, sp.delta_log2))
        if sp.n != n or sp.delta_log2 != db:
            import dataclasses
            sp = dataclasses.replace(sp, n=n, delta_log2=db)
            say("        -> gadget parameters adapted to n=%d, Delta=2^%d (key-switching key built from the same S)" % (n, db))
        # public score bound: the fuzz band is relative to it, so use a calibrated bound, not the
        # worst case.  ASSUMPTION (not proven): |s - 1/2| < score_max for every honest input.
        score_max = int(1.25 * max(abs(v) for v in s_plain)) + 2
        t0 = time.time()
        akey, evk = tfhe.keygen(S, sp, rng)
        t_kg = time.time() - t0
        sigma_rel = 2.0 * sp.expected_fuzz_sigma()          # fraction of score_max, one sigma
        band = FUZZ_SIGMAS * sigma_rel * score_max
        say("        n_s=%d N=%d; sign keygen %.1fs; score_max=%d (1.25 x max |s| of this batch; worst case would be %d)"
            % (sp.n_s, sp.N, t_kg, score_max, worst))
        say("        fuzz band: |s| < %.0f (%.0f sigma, %.2f%% of score_max) or within that distance of +-score_max"
            % (band, FUZZ_SIGMAS, 100 * FUZZ_SIGMAS * sigma_rel))
        t_bs = 0.0
        for r in rows:
            i = r["i"]
            ct_f = fold_threshold(cts[i], ct_c, r["tokens"], prm.delta)   # public; Alice can redo it
            t0 = time.time()
            ct_bit = tfhe.eval_sign(ct_f, evk, sp, score_max)             # Bob (NOT proven)
            t_bs += time.time() - t0
            r["dec_B"] = bool(tfhe.decrypt_bit(akey, ct_bit))             # Alice: one bit
            sm = abs(r["s_plain"] - 0.5)
            r["in_band"] = bool(sm < band or sm > score_max - band)
        agree_B = sum(r["dec_B"] == dec_int[r["i"]] for r in rows)
        in_band = [r["i"] for r in rows if r["in_band"]]
        wrong = [r["i"] for r in rows if r["dec_B"] != dec_int[r["i"]]]
        say("        decision bit agrees with the plaintext integer decision on %d/%d; %.2fs per bootstrap"
            % (agree_B, N, t_bs / N))
        say("        examples inside the fuzz band: %s; disagreeing examples: %s" % (in_band or "none", wrong or "none"))
        res.update({"agree_B": agree_B, "in_band": in_band, "wrong_B": wrong, "t_bootstrap": t_bs / N,
                    "score_max": score_max, "band": band, "sign_params": sp, "t_sign_keygen": t_kg})

    # ---- summary -----------------------------------------------------------------
    say("")
    say("  ex label tok   plaintext s   float  int   A:score(dec)  A:dec" + ("  B:bit  band" if sign else ""))
    for r in rows:
        i = r["i"]
        line = "  %2d   %d   %3d  %12d   %-5s  %-5s %12d  %-5s" % (
            i, r["label"], r["tokens"], r["s_plain"], dec_float[i], dec_int[i], r["s_dec"], r["dec_A"])
        if sign:
            line += "  %-5s  %s" % (r["dec_B"], "IN" if r["in_band"] else "-")
        say(line)
    say("")
    say("SUMMARY (%s activations, d=%d, T<=%d, N=%d, LWE n=%d)" % ("SYNTHETIC" if synthetic else "real", d, T, N, n))
    say("  quantisation   int decision == float decision        %d/%d" % (res["quant_agree"], N))
    say("  mode A score   decision == plaintext int decision    %d/%d   prover %.3fs  verifier %.3fs  proof %d B"
        % (agree_A, N, res["t_prove_avg"], res["t_verify_avg"], proof_bytes))
    if sign:
        say("  mode B bit     decision == plaintext int decision    %d/%d   bootstrap %.2fs (unproven)  in fuzz band: %d"
            % (res["agree_B"], N, res["t_bootstrap"], len(res["in_band"])))
    say("")
    say("WHAT IS PROVEN")
    say("  mode A: PROVEN (sumcheck, Fiat-Shamir): the returned ciphertext is the homomorphic inner product of")
    say("          Alice's encrypted probe with the token-sum of the tensor X that Bob hash-committed before the")
    say("          challenges.  NOT PROVEN / NOT PRIVATE: the final claim on X is discharged by the transparent")
    say("          placeholder, i.e. Bob REVEALS X to Alice (no privacy for Bob, not succinct); nothing links X to")
    say("          an actual LLM forward pass (no proof of inference); Alice learns the whole score, not one bit;")
    say("          the output ciphertext is not re-randomised.")
    if sign:
        say("  mode B: the linear step is proven exactly as in mode A; adding T*Enc(c_int) - Delta is a public map")
        say("          Alice can recompute.  NOT PROVEN: the sign bootstrap itself (Bob could return any bit), the")
        say("          bound |s| < score_max (calibrated, no range proof), well-formedness of Alice's keys.  The bit")
        say("          is only guaranteed outside the fuzz band.  Sign-gadget parameters are demo-sized, below 128-bit")
        say("          security (see zkprobe/threshold/params.py).")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=8, help="number of examples")
    ap.add_argument("--tokens", type=int, default=16, help="max tokens per example")
    ap.add_argument("--latent", type=int, default=0, help="row of data/probe/probe.npz")
    ap.add_argument("--lwe-n", type=int, default=1024)
    ap.add_argument("--no-sign", action="store_true", help="skip the decision-bit mode")
    ap.add_argument("--synthetic", action="store_true", help="ignore data/activations/acts.npz")
    ap.add_argument("--trained", type=int, default=None,
                    help="use row K of data/probe/trained_probes.npz (locally trained, not published) instead of a latent")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    res = run(n_examples=a.n, T=a.tokens, n=a.lwe_n, latent_index=a.latent, sign=not a.no_sign,
              seed=a.seed, force_synthetic=a.synthetic, trained=a.trained)
    ok = res["agree_A"] == res["N"] and res["exact_A"] == res["N"] and res["tamper_rejected"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
