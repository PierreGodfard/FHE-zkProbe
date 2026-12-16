"""Measurements for the deferred-comparison protocol (zkprobe/deferred).

Encryption and garbled-circuit layer alone (no proof), -> bench/deferred.md:
    python3 bench/bench_deferred.py --n 1024 2560 --out bench/deferred_local.json
    python3 bench/bench_deferred.py --n 1024 2560 --gpu --out bench/deferred_pod.json   (GPU pod)
    python3 bench/bench_deferred.py --render bench/deferred_local.json bench/deferred_pod.json

The whole route through session.py (ciphertexts + Bob's proof, Alice's
verification, garbling, evaluation, decoding), -> bench/deferred_e2e.md:
    python3 bench/bench_deferred.py --e2e --n 3072 2560 1024 [--gpu] --threads 12 --out RUN.json
    python3 bench/bench_deferred.py --render-e2e POD.json [LOCAL.json ...] [--key-proof-check CHECK.json]

Real data: Gemma 2 9B layer-20 activations (data/activations/acts.npz).
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from zkprobe import quant                                     # noqa: E402
from zkprobe.deferred import gc                               # noqa: E402
from zkprobe.deferred import keys as K                        # noqa: E402
from zkprobe.deferred import protocol as PR                   # noqa: E402

LATENT = 4517
DELTA = K.DELTA


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ real data
def load_real():
    path = os.path.join(ROOT, "data/activations/acts.npz")
    if not os.path.exists(path):
        sys.exit("%s not found: it is not in the repository (117 MB). Regenerate it on a GPU machine with "
                 "python3 scripts/extract_activations.py (needs torch and transformers)." % path)
    z = np.load(path)
    acts, mask, labels = z["acts"], z["mask"].astype(bool), z["labels"].astype(np.int64)
    sizes = mask.sum(1).astype(np.int64)
    x_all = acts[mask].astype(np.float32)                    # (7994, 3584), prompt order
    clip = float(np.quantile(np.abs(x_all), 0.999))          # as in bench/probe_eval.md
    # (i) published latent 4517, any-token rule (same quantisation as bench/any_token_real.md)
    pr = np.load(os.path.join(ROOT, "data/probe/probe.npz"))
    li = int(np.where(pr["latents"] == LATENT)[0][0])
    w, bias, thr = pr["w"][li].astype(np.float64), float(pr["bias"][li]), float(pr["threshold"][li])
    x_int, x_scale = quant.quantise_activations(x_all, 8, clip)
    pq = quant.quantise_probe(w, bias, 8, threshold=thr, x_scale=x_scale)
    w_int, c_int = pq["w_int"][0], int(pq["c_int"][0])
    s = x_int.astype(np.int64) @ w_int
    fs = z["published_token_scores"][:, :, int(np.where(z["published_latents"] == LATENT)[0][0])]
    float_any = np.array([int((fs[i][mask[i]] > thr).any()) for i in range(acts.shape[0])])
    any_tok = {"X": x_int.astype(np.int64), "w": w_int, "t": 1 - c_int, "c_int": c_int, "s": s,
               "sizes": sizes, "labels": labels, "float_any": float_any, "clip": clip,
               "threshold": thr}
    # (ii) trained difference-of-means probe on token-averaged activations (integer mean, round half up)
    tp = np.load(os.path.join(ROOT, "data/probe/trained_probes.npz"))
    ag = quant.score_agreement(tp["w"][0:1], tp["bias"][0:1], tp["threshold"][0:1],
                               acts.astype(np.float32), mask, mode="mean", clip=clip)
    xq, _ = quant.quantise_activations(acts.astype(np.float32), 8, clip)
    Xbar, _ = quant.pool_tokens(xq, mask, "mean")
    pq2 = ag["probe_q"]
    w2, c2 = pq2["w_int"][0], int(pq2["c_int"][0])
    s2 = Xbar @ w2
    assert ((s2 + c2 > 0) == ag["int_decision"][:, 0]).all()
    mean = {"X": Xbar.astype(np.int64), "w": w2, "t": 1 - c2, "c_int": c2, "s": s2, "labels": labels,
            "float_dec": ag["float_decision"][:, 0].astype(np.int64), "name": str(tp["names"][0])}
    return any_tok, mean


# -------------------------------------------------------------------- helpers
def bin_entropy_integral():
    """c_H = integral over t of H_b(Phi(t)) dt in bits (Phi = normal CDF)."""
    t = np.linspace(-12, 12, 240001)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(t / math.sqrt(2.0)))
    Phi = np.clip(Phi, 1e-300, 1 - 1e-16)
    H = -(Phi * np.log2(Phi) + (1 - Phi) * np.log2(1 - Phi))
    return float(np.trapezoid(H, t))


def time_single(bob, X, reps=15):
    """Median wall time of Phase 1 for ONE score (ms)."""
    bob.phase1(X[:1], keep_witness=False)
    ts = []
    for i in range(reps):
        t = time.perf_counter()
        bob.phase1(X[i % len(X):i % len(X) + 1], keep_witness=False)
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def phase2(alice, bob, cts, thr, sizes=None):
    h0 = gc.HASH_CALLS[0]
    msg, st = alice.garble_unverified(cts, thr, sizes)       # this file's first mode runs no proof
    h1 = gc.HASH_CALLS[0]
    t = time.perf_counter()
    reply = bob.phase2(msg)
    tb = time.perf_counter() - t
    h2 = gc.HASH_CALLS[0]
    dec = alice.decode(st, reply)
    out = dict(st.stats)
    out.update({"bob_s": tb, "alice_hashes": h1 - h0, "bob_hashes": h2 - h1,
                "msg1_payload_bytes": msg.payload_bytes(), "msg1_reference_bytes": msg.reference_bytes(),
                "msg2_bytes": reply.payload_bytes(), "comparisons": len(cts),
                "decisions": int(np.asarray(reply.ok).size), "bob_aborts": int((~reply.ok).sum())})
    return dec, out


def run_n(n, data_any, data_mean, args, cp=None):
    res = {"n": n}
    rng = np.random.default_rng(1000 + n)
    prm = K.EncParams(n=n, name="n=%d" % n)
    d = data_any["X"].shape[1]
    res["params"] = {"n": n, "m": prm.m_rows, "sigma": prm.sigma, "error_bound": prm.error_bound,
                     "guard": prm.guard, "d": d, "slots": K.SLOTS, "bounds": K.bounds(d, prm)}
    # ---------------- Phase 0
    t = time.perf_counter()
    A = K.expand_masks(os.urandom(32), d, prm.m_rows, n)
    res["expand_masks_s"] = time.perf_counter() - t
    del A
    t = time.perf_counter()
    sk, pk = K.keygen(data_any["w"], prm, rng, keep_errors=True)
    res["keygen_s"] = time.perf_counter() - t
    res["pk_bytes"] = pk.size_bytes()
    res["expanded_masks_bytes"] = 8 * int(pk.masks().size)
    log("n=%d keygen %.2f s, public key %.2f MB (masks expand to %.0f MB)"
        % (n, res["keygen_s"], res["pk_bytes"] / 1e6, res["expanded_masks_bytes"] / 1e6))
    alice = PR.Alice(sk, pk)
    bob = PR.Bob._without_key_proof(pk)          # this mode measures the layer alone: no proofs
    t = time.perf_counter()
    bob._matrices()
    res["bob_prepare_s"] = time.perf_counter() - t
    # ---------------- Phase 1, CPU
    X = data_any["X"]
    p1 = {"ct_bytes": 8 * (n + K.SLOTS), "bob_stored_bytes": bob.stored_bytes_each(),
          "bob_held_bytes": bob.held_bytes_each(),
          "cpu_single_ms": time_single(bob, X)}
    t = time.perf_counter()
    cts, wit = bob.phase1(X, data_any["sizes"])
    p1["cpu_batch_s"] = time.perf_counter() - t
    p1["cpu_batch_scores"] = len(cts)
    p1["cpu_batch_ms_per_score"] = 1e3 * p1["cpu_batch_s"] / len(cts)
    log("n=%d phase 1: single %.2f ms, batch %.2f ms/score (%d scores, %.1f s)"
        % (n, p1["cpu_single_ms"], p1["cpu_batch_ms_per_score"], len(cts), p1["cpu_batch_s"]))
    res["phase1"] = p1
    # ---------------- noise of the real ciphertexts (needs both secrets: diagnosis only)
    noise = PR.slot_noise(sk, pk, wit)
    eta = noise[:, 1:]
    xnorm = np.sqrt((X.astype(np.float64) ** 2).sum(axis=1))
    cH = bin_entropy_integral()
    sig_eta = float(eta.std())
    res["noise"] = {
        "x_norm_mean": float(xnorm.mean()), "x_norm_max": float(xnorm.max()),
        "slot0_abs_max": int(np.abs(noise[:, 0]).max()), "auth_abs_max": int(np.abs(eta).max()),
        "auth_abs_mean": float(np.abs(eta).mean()), "auth_std": sig_eta,
        "worst_case_bound": res["params"]["bounds"]["noise_max"],
        "auth_slots": int(eta.size),
        "expected_carries": float(np.abs(eta).sum() / DELTA),
        "carry_probability_per_slot": float(np.abs(eta).mean() / DELTA),
        "c_H": cH,
        "info_bits_per_slot_bound": float(cH * np.sqrt((eta.astype(np.float64) ** 2).mean(axis=1)).mean() / DELTA),
    }
    res["noise"]["info_bits_per_score_bound"] = K.C * res["noise"]["info_bits_per_slot_bound"]
    # ---------------- (i) any-token rule on all prompts
    sizes = data_any["sizes"]
    dec, st = phase2(alice, bob, cts, data_any["t"], sizes)
    plain = PR.plain_decisions(data_any["s"], data_any["t"], sizes)
    lab = data_any["labels"]
    st.update({
        "prompts": int(sizes.size), "tokens": int(sizes.sum()),
        "agree_plain_integer_rule": int((dec == plain).sum()),
        "agree_labels": int((dec == lab).sum()), "agree_float_rule": int((dec == data_any["float_any"]).sum()),
        "plain_integer_vs_labels": int((plain == lab).sum()),
        "confusion": {"TP": int(((dec == 1) & (lab == 1)).sum()), "FN": int(((dec == 0) & (lab == 1)).sum()),
                      "FP": int(((dec == 1) & (lab == 0)).sum()), "TN": int(((dec == 0) & (lab == 0)).sum())},
        "invalid": int((dec < 0).sum()),
        "observed_max_abs_score": int(np.abs(data_any["s"]).max()), "threshold_int": int(data_any["t"]),
    })
    res["noise"]["observed_carries"] = st["auth_carries"]
    res["any_token"] = st
    log("n=%d any-token: %d/%d agree with the plaintext integer rule; alice %.2f+%.2f+%.2f s, bob %.2f s; "
        "carries %d (expected %.2f)" % (n, st["agree_plain_integer_rule"], sizes.size, st["ids_s"],
                                        st["decrypt_s"], st["garble_s"], st["bob_s"], st["auth_carries"],
                                        res["noise"]["expected_carries"]))
    # also: every token as its own decision (fresh ciphertexts) -- exactness of the comparison itself
    cts_t, _ = bob.phase1(X[:args.token_check], keep_witness=False)
    dec_t, st_t = phase2(alice, bob, cts_t, data_any["t"])
    res["per_token_check"] = {"tokens": len(cts_t),
                              "agree": int((dec_t == PR.plain_decisions(data_any["s"][:len(cts_t)],
                                                                         data_any["t"])).sum())}
    # ---------------- Phase 2 batches (one comparison per decision)
    batches = []
    need = sum(args.batches)
    idx = np.arange(need) % X.shape[0]
    t = time.perf_counter()
    cts_b, _ = bob.phase1(X[idx], keep_witness=False)
    log("n=%d phase 1 for the batch tests: %d scores in %.1f s" % (n, need, time.perf_counter() - t))
    pos = 0
    for N in args.batches:
        sub = cts_b.take(np.arange(pos, pos + N))
        ref = PR.plain_decisions(data_any["s"][idx[pos:pos + N]], data_any["t"])
        pos += N
        dec_b, stb = phase2(alice, bob, sub, data_any["t"])
        stb["agree"] = int((dec_b == ref).sum())
        batches.append(stb)
        log("n=%d batch %5d: alice canon %.4f ids %.4f decrypt %.4f garble %.4f s, bob %.4f s, agree %d"
            % (n, N, stb["canon_s"], stb["ids_s"], stb["decrypt_s"], stb["garble_s"], stb["bob_s"],
               stb["agree"]))
    res["batches"] = batches
    # ---------------- Phase 1 on the GPU
    if cp is not None:
        from zkprobe.cuda import kernels
        from zkprobe.field import from_int
        g = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}
        seed_rng = lambda: np.random.default_rng(77)                         # noqa: E731
        bob_c = PR.Bob._without_key_proof(pk, rng=seed_rng())
        bob_g = PR.Bob._without_key_proof(pk, rng=seed_rng(), xp=cp)
        t = time.perf_counter()
        bob_g._matrices()
        cp.cuda.Stream.null.synchronize()
        g["upload_s"] = time.perf_counter() - t
        nchk = 64
        c1, _ = bob_c.phase1(X[:nchk], keep_witness=False)
        c2, _ = bob_g.phase1(X[:nchk], keep_witness=False)
        g["identical_to_cpu"] = bool((c1.a == c2.a).all() and (c1.b == c2.b).all())
        c1, _ = bob_c.phase1(X[:1], keep_witness=False)        # one score: the kernel path
        c2, _ = bob_g.phase1(X[:1], keep_witness=False)
        g["single_identical_to_cpu"] = bool((c1.a == c2.a).all() and (c1.b == c2.b).all())
        g["single_ms"] = time_single(bob_g, X, reps=30)
        bob_g.kernel_rows = 0                                   # one score through the limb path
        g["single_limb_path_ms"] = time_single(bob_g, X, reps=30)
        bob_g.kernel_rows = 4
        nb = min(args.gpu_batch, X.shape[0])
        bob_g.phase1(X[:256], keep_witness=False)
        tb = []
        for _ in range(3):
            t = time.perf_counter()
            bob_g.phase1(X[:nb], keep_witness=False)
            cp.cuda.Stream.null.synchronize()
            tb.append(time.perf_counter() - t)
        g["batch_scores"] = nb
        g["batch_ms_per_score"] = 1e3 * min(tb) / nb
        g["batch_ms_per_score_runs"] = [1e3 * v / nb for v in tb]
        # the repository's exact field kernel, one score: x^T [masks | bodies]
        Ag = cp.asarray(pk.masks())
        Bg = cp.asarray(np.asarray(pk.bodies))
        wv = np.concatenate([X[0], np.ones(pk.m, dtype=np.int64), np.ones(K.WIRES, dtype=np.int64)])
        xf = from_int(cp.asarray(wv))
        ref_a = kernels.matvec_t(Ag, xf)
        ref_b = kernels.matvec_t(Bg, xf)
        cp.cuda.Stream.null.synchronize()
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            kernels.matvec_t(Ag, xf)
            kernels.matvec_t(Bg, xf)
            cp.cuda.Stream.null.synchronize()
            ts.append(time.perf_counter() - t)
        g["kernel_matvec_ms"] = 1e3 * float(np.median(ts))
        g["kernel_equals_limb_path"] = bool(
            (cp.asnumpy(ref_a) == K.small_dot(wv, pk.masks())).all()
            and (cp.asnumpy(ref_b) == K.small_dot(wv, np.asarray(pk.bodies))).all())
        res["gpu"] = g
        log("n=%d GPU: single %.2f ms (limb path %.2f), batch %.3f ms/score, kernel matvec %.2f ms, "
            "identical %s / %s / %s"
            % (n, g["single_ms"], g["single_limb_path_ms"], g["batch_ms_per_score"], g["kernel_matvec_ms"],
               g["identical_to_cpu"], g["single_identical_to_cpu"], g["kernel_equals_limb_path"]))
        del bob_g, Ag, Bg
        cp.get_default_memory_pool().free_all_blocks()
    del bob, alice, cts, wit, cts_b
    # ---------------- (ii) trained probe on token-averaged activations
    t = time.perf_counter()
    sk2, pk2 = K.keygen(data_mean["w"], prm, rng, keep_errors=True)
    alice2, bob2 = PR.Alice(sk2, pk2), PR.Bob._without_key_proof(pk2)
    cts2, wit2 = bob2.phase1(data_mean["X"])
    dec2, st2 = phase2(alice2, bob2, cts2, data_mean["t"])
    plain2 = PR.plain_decisions(data_mean["s"], data_mean["t"])
    lab = data_mean["labels"]
    st2.update({"probe": data_mean["name"], "prompts": len(cts2),
                "agree_plain_integer_rule": int((dec2 == plain2).sum()),
                "agree_labels": int((dec2 == lab).sum()),
                "agree_float_rule": int((dec2 == data_mean["float_dec"]).sum()),
                "invalid": int((dec2 < 0).sum()),
                "observed_max_abs_score": int(np.abs(data_mean["s"]).max()),
                "threshold_int": int(data_mean["t"]),
                "total_s": time.perf_counter() - t})
    res["mean_pooled"] = st2
    log("n=%d mean-pooled probe: %d/%d agree with the plaintext integer rule, %d/%d with the labels"
        % (n, st2["agree_plain_integer_rule"], len(cts2), st2["agree_labels"], len(cts2)))
    return res


# ---------------------------------------------------------------------- report
def _us(seconds, count):
    return "%.0f" % (1e6 * seconds / count)


def render(data):
    """bench/deferred.md from the merged results {"local": run, "pod": run}."""
    loc, pod = data["local"], data["pod"]
    ns = sorted(loc["runs"], key=int)
    L = []
    A = L.append
    A("# Deferred comparison: measurements\n")
    A("Generated by `python3 bench/bench_deferred.py` (raw numbers: `bench/deferred.json`); protocol and "
      "threat model: `docs/DEFERRED.md`. Runs: local %s; pod %s.\n" % (loc["date"], pod["date"]))
    A("**What these numbers cover.** The encryption and garbled-circuit side only: Alice's key, Bob's "
      "ciphertext per score (Phase 1), and the two-message comparison (Phase 2). **Bob's zero-knowledge "
      "proof of the ciphertext relation is not included in any time or size below** (it is "
      "`zkprobe/deferred/proof.py`, measured separately by its author), and the proof of inference is "
      "not included either. In these runs Bob is honest and Alice garbles without checking any proof "
      "(the whole route with the proof is measured in `bench/deferred_e2e.md`). "
      "n = 1024 is the insecure demo size; for n = 2560 the estimate of `bench/params_128.md` was still "
      "pending when this was written.\n")
    A("**Machines.**\n")
    A("- local: %s; one SHA-256 call through hashlib (40-byte input) takes %.2f microseconds; load average "
      "%s at the start." % (loc["machine"], loc["hash_us"], "/".join(loc["loadavg"])))
    A("- pod: %s; one SHA-256 call takes %.2f microseconds; load average %s at the start. **The GPU and the "
      "CPUs were shared with other jobs during the run**, so the pod timings are upper bounds with "
      "noise.\n" % (pod["machine"], pod["hash_us"], "/".join(pod["loadavg"])))
    A("Everything is numpy (plus CuPy for the GPU rows). The linear step uses float64 BLAS on 32-bit limbs "
      "(exact: all partial sums stay below 2^53); the local numpy is linked to the single-threaded "
      "reference BLAS, the pod's to OpenBLAS. Phase 2 is one Python process and one hashlib call per "
      "hash; no AES-NI, no threads.\n")

    # ---- summary
    A("## Summary\n")
    A("| | n = %s (demo, not secure) | n = %s |" % (ns[0], ns[-1]))
    A("|---|---|---|")
    rr = [loc["runs"][ns[0]], loc["runs"][ns[-1]]]
    pp = [pod["runs"][ns[0]], pod["runs"][ns[-1]]]
    bb = [r["batches"][-1] for r in rr]
    alice_us = [1e6 * (b["canon_s"] + b["ids_s"] + b["decrypt_s"] + b["garble_s"]) / b["decisions"] for b in bb]
    bob_us = [1e6 * b["bob_s"] / b["decisions"] for b in bb]
    A("| Alice's public key (once) | %.2f MB, %.1f s | %.2f MB, %.1f s |"
      % (rr[0]["pk_bytes"] / 1e6, rr[0]["keygen_s"], rr[1]["pk_bytes"] / 1e6, rr[1]["keygen_s"]))
    A("| Phase 1, Bob, per score: ciphertext | %d B | %d B |"
      % (rr[0]["phase1"]["ct_bytes"], rr[1]["phase1"]["ct_bytes"]))
    A("| Phase 1 compute, CPU, one score (local / pod) | %.1f / %.1f ms | %.1f / %.1f ms |"
      % (rr[0]["phase1"]["cpu_single_ms"], pp[0]["phase1"]["cpu_single_ms"],
         rr[1]["phase1"]["cpu_single_ms"], pp[1]["phase1"]["cpu_single_ms"]))
    A("| Phase 1 compute, per score in a batch (local CPU / pod CPU / GPU) | %.2f / %.2f / %.3f ms | "
      "%.2f / %.2f / %.3f ms |"
      % (rr[0]["phase1"]["cpu_batch_ms_per_score"], pp[0]["phase1"]["cpu_batch_ms_per_score"],
         pp[0]["gpu"]["batch_ms_per_score"], rr[1]["phase1"]["cpu_batch_ms_per_score"],
         pp[1]["phase1"]["cpu_batch_ms_per_score"], pp[1]["gpu"]["batch_ms_per_score"]))
    A("| Phase 2, Alice, per decision (batch of 10,000, local) | %.0f us, 2,032 B sent | %.0f us, 2,032 B sent |"
      % (alice_us[0], alice_us[1]))
    A("| Phase 2, Bob, per decision (batch of 10,000, local) | %.0f us, 16 B sent | %.0f us, 16 B sent |"
      % (bob_us[0], bob_us[1]))
    A("| Messages in Phase 2 | 2 per batch | 2 per batch |")
    A("| Any-token rule, 80 prompts, 7,994 tokens: equal to the plaintext integer rule | %d / 80 | %d / 80 |"
      % (rr[0]["any_token"]["agree_plain_integer_rule"], rr[1]["any_token"]["agree_plain_integer_rule"]))
    A("| Token-averaged trained probe, 80 prompts: equal to the plaintext integer rule | %d / 80 | %d / 80 |"
      % (rr[0]["mean_pooled"]["agree_plain_integer_rule"], rr[1]["mean_pooled"]["agree_plain_integer_rule"]))
    A("")
    A("Not in this table: Bob's proof of the ciphertext relation and Alice's verification of it.\n")

    # ---- real data
    A("## 1. Real data: Gemma 2 9B, layer 20, 80 prompts\n")
    A("Same quantisation as `bench/any_token_real.md` (8-bit weights, 8-bit activations, clip 30.0). "
      "The threshold and the bias are Alice's private integer threshold; nothing is encrypted for them.\n")
    A("| run | n | machine | decisions | comparisons | = plaintext integer rule | = labels | = float rule | "
      "invalid / aborted |")
    A("|---|---|---|---|---|---|---|---|---|")
    for tag, run in (("local", loc), ("pod", pod)):
        for n in ns:
            r = run["runs"][n]
            a, mp = r["any_token"], r["mean_pooled"]
            A("| latent 4517, any-token rule | %s | %s | %d | %d | **%d / %d** | %d / %d | %d / %d | %d / %d |"
              % (n, tag, a["prompts"], a["tokens"], a["agree_plain_integer_rule"], a["prompts"],
                 a["agree_labels"], a["prompts"], a["agree_float_rule"], a["prompts"], a["invalid"],
                 a["bob_aborts"]))
            A("| trained %s probe, token-averaged | %s | %s | %d | %d | **%d / %d** | %d / %d | %d / %d | %d / %d |"
              % (mp["probe"].replace("_", "-"), n, tag, mp["prompts"], mp["comparisons"],
                 mp["agree_plain_integer_rule"], mp["prompts"], mp["agree_labels"], mp["prompts"],
                 mp["agree_float_rule"], mp["prompts"], mp["invalid"], mp["bob_aborts"]))
    a = loc["runs"][ns[0]]["any_token"]
    cf = a["confusion"]
    A("")
    A("- Any-token rule: the protocol returns the plaintext integer rule on every prompt, in all four runs "
      "(fresh keys and fresh randomness each time). The comparison is exact, so the two prompts that the "
      "sign bootstrap lost to its fuzz band in `bench/any_token_real.md` (78 / 80) are not lost here. "
      "Against the labels: TP %d, FN %d, FP %d, TN %d, which is the confusion matrix of the 8-bit integer "
      "rule itself (the quantisation with clip 30 costs accuracy, not the encryption)."
      % (cf["TP"], cf["FN"], cf["FP"], cf["TN"]))
    A("- One garbled circuit per prompt: T comparisons and T - 1 AND gates, one 16-byte label back. "
      "Alice sees one bit per prompt. Observed max |score| %d, integer threshold %d."
      % (a["observed_max_abs_score"], a["threshold_int"]))
    A("- Token-averaged probe: the integer mean of `zkprobe/quant.py` (round half up), one comparison per "
      "prompt.")
    pc = [(tag, run["runs"][n]["per_token_check"]) for tag, run in (("local", loc), ("pod", pod)) for n in ns]
    A("- Each token as its own decision (fresh ciphertexts, same key): "
      + "; ".join("%s n=%s %d / %d" % (tag, n, c["agree"], c["tokens"])
                  for (tag, c), n in zip(pc, ns * 2)) + " equal to the plaintext bit.")
    bs = [b for run in (loc, pod) for n in ns for b in run["runs"][n]["batches"]]
    A("- Batches of section 3 (%d batches, %d decisions in total): %d decisions equal the plaintext bit.\n"
      % (len(bs), sum(b["decisions"] for b in bs), sum(b["agree"] for b in bs)))

    # ---- noise
    A("## 2. Noise and the carry Alice can see\n")
    A("Computed with both parties' secrets on the 7,994 real token ciphertexts (diagnosis only). "
      "eta = noise of an authentication slot. Worst case = bound for any 8-bit activations and clipped "
      "errors. Expected carries = sum of |eta| / DELTA over all slots.\n")
    A("| n | machine | mean / max norm of x | mean abs(eta) | max abs(eta) | worst case | slots | "
      "carry probability per slot | expected carries | observed | bound on leaked bits per score |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, run in (("local", loc), ("pod", pod)):
        for n in ns:
            z = run["runs"][n]["noise"]
            A("| %s | %s | %.0f / %.0f | %.0f | %d | %d | %d | %.2e (2^%.1f) | %.2f | %d | %.1e |"
              % (n, tag, z["x_norm_mean"], z["x_norm_max"], z["auth_abs_mean"], z["auth_abs_max"],
                 z["worst_case_bound"], z["auth_slots"], z["carry_probability_per_slot"],
                 math.log2(z["carry_probability_per_slot"]), z["expected_carries"], z["observed_carries"],
                 z["info_bits_per_score_bound"]))
    z = loc["runs"][ns[0]]["noise"]
    tot_obs = sum(run["runs"][n]["noise"]["observed_carries"] for run in (loc, pod) for n in ns)
    tot_exp = sum(run["runs"][n]["noise"]["expected_carries"] for run in (loc, pod) for n in ns)
    tot_slots = sum(run["runs"][n]["noise"]["auth_slots"] for run in (loc, pod) for n in ns)
    A("")
    A("- Over the four runs: %d carries observed in %d slots, %.2f expected. In `tests/test_deferred.py` "
      "(sigma raised to 20,000 so that carries are frequent) the observed count matches sum |eta| / DELTA "
      "and every carry has the sign of eta." % (tot_obs, tot_slots, tot_exp))
    A("- The last column is 128 x %.2f x rms(eta) / DELTA: the mutual information between eta and what "
      "Alice sees of the low-order part of one slot, for a Gaussian eta, summed over the 128 slots "
      "(`docs/DEFERRED.md` section 7.2). It is a model-based bound, not a measurement. For a prompt of "
      "100 tokens it is about %.3f bit in total." % (z["c_H"], 100 * z["info_bits_per_score_bound"]))
    d = loc["runs"][ns[0]]["params"]["d"]
    worst_norm = 127.0 * math.sqrt(d)
    A("- The rate scales with the norm of x. For activations at the 8-bit maximum on every coordinate "
      "(norm %.0f instead of %.0f) it would be about %.1f times higher, about 2^%.1f per slot "
      "(computed from the measured rate, not measured)."
      % (worst_norm, z["x_norm_mean"], worst_norm / z["x_norm_mean"],
         math.log2(z["carry_probability_per_slot"] * worst_norm / z["x_norm_mean"])))
    A("- Slot 0 (the masked score): max |noise| %d; its low-order part is covered by the pad and is not "
      "visible.\n" % z["slot0_abs_max"])

    # ---- costs
    A("## 3. Costs\n")
    A("### 3.1 One-time material (Phase 0)\n")
    A("| n | m | public key | key generation, local | key generation, pod | mask vectors when expanded | "
      "seed expansion (SHAKE-256), local | Bob's preparation (limbs), local |")
    A("|---|---|---|---|---|---|---|---|")
    for n in ns:
        r, q = loc["runs"][n], pod["runs"][n]
        A("| %s | %d | %.2f MB | %.2f s | %.2f s | %.0f MB | %.2f s | %.2f s |"
          % (n, r["params"]["m"], r["pk_bytes"] / 1e6, r["keygen_s"], q["keygen_s"],
             r["expanded_masks_bytes"] / 1e6, r["expand_masks_s"], r["bob_prepare_s"]))
    A("")
    A("The public key is a 32-byte seed plus 129 bodies for each of the d + m + 32 rows. Key generation "
      "includes the seed expansion. The bodies of the 128 authentication slots are 99 % of the key.\n")
    A("### 3.2 Phase 1, per score (Bob, no proof)\n")
    A("| n | ciphertext | Bob keeps | CPU local, one score | CPU local, batch | CPU pod, one score | "
      "CPU pod, batch | GPU, batch of %d | GPU, one score (kernel `matvec_t`) | the two kernel launches alone |"
      % pod["runs"][ns[0]]["gpu"]["batch_scores"])
    A("|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        r, q = loc["runs"][n]["phase1"], pod["runs"][n]["phase1"]
        g = pod["runs"][n]["gpu"]
        A("| %s | %d B | %d B | %.1f ms | %.2f ms | %.1f ms | %.2f ms | %.3f ms | %.1f ms | %.1f ms |"
          % (n, r["ct_bytes"], r["bob_stored_bytes"], r["cpu_single_ms"], r["cpu_batch_ms_per_score"],
             q["cpu_single_ms"], q["cpu_batch_ms_per_score"], g["batch_ms_per_score"], g["single_ms"],
             g["kernel_matvec_ms"]))
    g = pod["runs"][ns[0]]["gpu"]
    A("")
    A("- Batch = all 7,994 token vectors in chunks of 512 (per-score time). One score = median of single "
      "calls. Times include drawing the pads, the two products (mask vectors and bodies), adding the "
      "pads, and hashing the ciphertext into its 32-byte name.")
    A("- GPU (%s, shared): the batch path is the same float64 limb product on CuPy; the single-score path "
      "uses the exact field kernel `zkprobe/cuda` `matvec_t`. GPU and CPU ciphertexts are identical for "
      "the same randomness (checked in the run: %s)."
      % (g["device"], all(pod["runs"][n]["gpu"]["identical_to_cpu"]
                          and pod["runs"][n]["gpu"]["single_identical_to_cpu"]
                          and pod["runs"][n]["gpu"]["kernel_equals_limb_path"] for n in ns)))
    A("- The local batch figure is bounded by the single-threaded reference BLAS, and other jobs were "
      "running on both machines.\n")
    A("### 3.3 Phase 2, one comparison per decision\n")
    A("Times in microseconds **per decision**. Alice = rebuild the batch from plain types + name the "
      "ciphertexts (SHA-256) + decrypt 129 slots + garble. Bytes are exact and do not depend on n: "
      "Alice to Bob 2,032 per decision plus 16 per batch (64 translation rows, 61 gate rows, 2 output "
      "hashes, 16 bytes each); Bob to Alice 16 per decision plus one abort bit. Two messages.\n")
    A("| n | machine | batch | Alice: copy + names | Alice: decrypt | Alice: garble | Alice total | Bob | "
      "Alice to Bob | Bob to Alice |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for tag, run in (("local", loc), ("pod", pod)):
            for b in run["runs"][n]["batches"]:
                N = b["decisions"]
                tot = b["canon_s"] + b["ids_s"] + b["decrypt_s"] + b["garble_s"]
                A("| %s | %s | %d | %s | %s | %s | %s | %s | %d B | %d B |"
                  % (n, tag, N, _us(b["canon_s"] + b["ids_s"], N), _us(b["decrypt_s"], N),
                     _us(b["garble_s"], N), _us(tot, N), _us(b["bob_s"], N), b["msg1_payload_bytes"],
                     b["msg2_bytes"]))
    b = loc["runs"][ns[0]]["batches"][-1]
    A("")
    A("- Hash calls per decision: Alice %d (64 translation, 122 gates, 2 output), Bob %d. At the measured "
      "%.2f microseconds per call (local) that is %.0f and %.0f microseconds: the garbling time is the "
      "hashing time. A batch of 1 is dominated by fixed Python overhead and first-call effects."
      % (b["alice_hashes"] // b["decisions"], b["bob_hashes"] // b["decisions"], loc["hash_us"],
         loc["hash_us"] * b["alice_hashes"] / b["decisions"], loc["hash_us"] * b["bob_hashes"] / b["decisions"]))
    A("- Naming the ciphertexts for Bob costs 32 more bytes per ciphertext in this implementation "
      "(an index into a shared log would do).\n")
    A("### 3.4 Phase 2 for the any-token run (80 prompts, 7,994 tokens, one circuit per prompt)\n")
    A("| n | machine | Alice: copy + names | Alice: decrypt | Alice: garble | Bob | Alice per token | "
      "Bob per token | Alice to Bob | per prompt | per token | Bob to Alice |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for tag, run in (("local", loc), ("pod", pod)):
            a = run["runs"][n]["any_token"]
            tot = a["canon_s"] + a["ids_s"] + a["decrypt_s"] + a["garble_s"]
            A("| %s | %s | %.2f s | %.2f s | %.2f s | %.2f s | %s us | %s us | %.2f MB | %.0f kB | %d B | %d B |"
              % (n, tag, a["canon_s"] + a["ids_s"], a["decrypt_s"], a["garble_s"], a["bob_s"],
                 _us(tot, a["tokens"]), _us(a["bob_s"], a["tokens"]), a["msg1_payload_bytes"] / 1e6,
                 a["msg1_payload_bytes"] / a["prompts"] / 1e3, a["msg1_payload_bytes"] // a["tokens"],
                 a["msg2_bytes"]))
    A("")
    A("Phase-1 ciphertexts of this run (one per token): "
      + "; ".join("n = %s: %.1f MB in total, %.2f MB per prompt on average"
                  % (n, loc["runs"][n]["phase1"]["ct_bytes"] * loc["runs"][n]["any_token"]["tokens"] / 1e6,
                     loc["runs"][n]["phase1"]["ct_bytes"] * loc["runs"][n]["any_token"]["tokens"]
                     / loc["runs"][n]["any_token"]["prompts"] / 1e6) for n in ns)
      + ". With the any-token rule the ciphertext per token is the dominant size; the token-averaged "
      "probe needs one ciphertext per prompt.\n")

    # ---- comparison
    r1, r2 = loc["runs"][ns[0]], loc["runs"][ns[-1]]
    g1, g2 = pod["runs"][ns[0]]["gpu"], pod["runs"][ns[-1]]["gpu"]
    b1, b2 = r1["batches"][-1], r2["batches"][-1]
    al = lambda b: 1e6 * (b["canon_s"] + b["ids_s"] + b["decrypt_s"] + b["garble_s"]) / b["decisions"]  # noqa: E731
    A("## 4. Next to the other two routes\n")
    A("One decision on one activation vector, d = 3584 or 4096 as stated. The first column is measured "
      "here; the other two are copied from the files named in the cells and were measured at other times "
      "on other loads. **No column includes the proof of inference. The first column does not include "
      "Bob's proof of the ciphertext relation** (`zkprobe/deferred/proof.py`).\n")
    A("| | deferred comparison (this file) | proven bootstrap | plain zk-probe (Bob knows the weights) |")
    A("|---|---|---|---|")
    A("| Alice publishes once | %.1f MB (n = %s) / %.1f MB (n = %s) | LWE probe 29 kB + evaluation keys: "
      "134 MB bootstrapping key (`bench/tfhe_gpu.md`); about 170 MB with the key-switching keys (figure "
      "given to me, not re-measured), demo sign parameters | the weights in the clear: d bytes |"
      % (r1["pk_bytes"] / 1e6, ns[0], r2["pk_bytes"] / 1e6, ns[-1]))
    A("| Bob at inference time, per decision | one ciphertext: %.1f / %.1f ms CPU local, %.2f / %.2f ms "
      "GPU in a batch (n = %s / %s), **plus the relation proof, not measured here** | linear step 1.65 ms "
      "+ sign bootstrap 3.62 ms per token on the GPU (`bench/any_token_real.md`) + **blind-rotation proof "
      "36.0 s on the GPU** (`bench/pbsproof_gpu.md`, 512 steps, demo parameters), plus the prefix and "
      "glue proofs | "
      "score mode 11.2 ms CPU / 2.7 ms GPU; bit mode 19.8 ms CPU, transparent (`bench/simple_probe.md`, "
      "d = 3584) |"
      % (r1["phase1"]["cpu_single_ms"], r2["phase1"]["cpu_single_ms"], g1["batch_ms_per_score"],
         g2["batch_ms_per_score"], ns[0], ns[-1]))
    A("| Bob sends at inference time | %.1f kB / %.1f kB ciphertext (n = %s / %s) plus the relation proof "
      "| bit ciphertext + **46.3 MB proof** (`bench/pbsproof_gpu.md`) | 592 B (score) / 7,368 B (bit) |"
      % (r1["phase1"]["ct_bytes"] / 1e3, r2["phase1"]["ct_bytes"] / 1e3, ns[0], ns[-1]))
    A("| Later interaction | **2 messages per batch**: Alice to Bob 2,032 B per decision, Bob to Alice "
      "16 B | none | none |")
    A("| Alice's work per decision | verify the relation proof (not measured here) + %.0f / %.0f us "
      "(decrypt, garble; batch of 10,000, local, n = %s / %s) | verify the proofs: 6.8 s for the "
      "blind rotation alone (`bench/pbsproof_gpu.md`) | 5.8 ms (score) / 12.1 ms (bit) |"
      % (al(b1), al(b2), ns[0], ns[-1]))
    A("| Bob's later work per decision | %.0f / %.0f us (batch of 10,000, local) | none | none |"
      % (1e6 * b1["bob_s"] / b1["decisions"], 1e6 * b2["bob_s"] / b2["decisions"]))
    A("| Bob keeps until then | 484 B per ciphertext (or a seed) | nothing | nothing |")
    A("| Decision | exact: equal to the integer rule (80 / 80) | sign bootstrap with a fuzz band: 78 / 80 "
      "on the same data (`bench/any_token_real.md`, unproven run) | exact |")
    A("| Alice learns | the bit; plus what her view of the ciphertexts reveals, with no joint bound proven: "
      "the authentication low parts carry about %.0e bit per score for an honest key (a Gaussian estimate, "
      "section 2, not a bound) and at most 0.887 bit per ciphertext given the payloads for a key accepted "
      "under the six-bit key-proof policy at d = 3584 (`docs/DEFERRED.md` 7.2); slot 0 and the mask vector "
      "are separate; more if she cheats as garbler (one of three outcomes of a function she chose of the "
      "decision's mask bits, per decision) or publishes a malformed key "
      "| the bit (as designed) | the score in the modes that were built |"
      % r1["noise"]["info_bits_per_score_bound"])
    A("| Weights hidden from Bob | yes (LWE) | yes (LWE) | **no** |")
    A("| Alice online | once, later, for the batch | never | never |")
    A("")
    A("Reading. The deferred route replaces a 36-second, 46-MB proof per decision by a ciphertext of "
      "9 to 22 kB (plus its relation proof) at inference time and about 2 kB and a few hundred "
      "microseconds per decision later. It costs an interactive step and state on Bob's side, and a "
      "cheating Alice gets one three-valued answer of her choice per decision instead of the threshold "
      "bit. Both FHE routes need Alice's key material to be well formed, and neither has a complete "
      "zero-knowledge proof of that (`docs/LIMITATIONS.md`, section 1.3; `docs/DEFERRED.md` section 7.4).\n")
    A("## 5. Not measured, not shown\n")
    A("- Bob's relation proof and Alice's verification of it; the proof of inference.")
    A("- n recommended for 128 bits: `bench/params_128.md` had no figure for the probe LWE at n = 2560 or "
      "for the binary re-randomiser when these runs were made. Phase 2 does not depend on n except for "
      "the decryption (%.0f us at n = %s, %.0f us at n = %s per decision, local)."
      % (1e6 * b1["decrypt_s"] / b1["decisions"], ns[0], 1e6 * b2["decrypt_s"] / b2["decisions"], ns[-1]))
    A("- A faster Phase 2: one process, one hashlib call per hash. A native implementation with a "
      "fixed-key AES hash would be much faster; no such number is claimed here.")
    A("- A cheating party in the timed runs. Cheating is covered by `tests/test_deferred.py` (34 tests) "
      "at toy size.")
    return "\n".join(L) + "\n"


# ============================================================ end-to-end runs
MODEL_ID = "gemma-2-9b"                  # public identifiers bound into every proof
LAYER_ID = "layer-20-resid-post"
PROVER_PHASES = ("ciphertext", "commit", "batch_coeffs", "sumcheck", "openings")
VERIFIER_PHASES = ("transcript", "batch_coeffs", "sumcheck_checks", "openings")


def _gpu_state():
    """Memory in use and utilisation of GPU 0 as nvidia-smi reports them (all processes)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10).stdout.strip().splitlines()[0].split(",")
        return {"memory_used_mib": int(out[0]), "utilisation_pct": int(out[1])}
    except Exception:
        return None


def _loadavg():
    return open("/proc/loadavg").read().split()[:3]


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def e2e_run(alice, bob, X, sizes, thr, s_plain, labels, Q, verifiers, tag, fast_backend=None):
    """One complete run through session.py: Bob's submission (one ciphertext per
    score, one proof per Q scores), Alice's verification with every backend of
    ``verifiers`` (without accepting), a tampered copy that must be refused,
    acceptance, garbling, Bob's evaluation, decoding.  Returns a dict."""
    from zkprobe import native
    from zkprobe.errors import VerificationError
    from zkprobe.field import P
    alice.proof_batch = bob.proof_batch = Q            # both parties agree on the public cut
    nonce = alice.new_nonce()
    T = int(X.shape[0])
    pst = {}
    t = time.perf_counter()
    sub = bob.phase1(X, nonce, sizes, stats=pst)
    wall = time.perf_counter() - t
    ch = pst["chunks"]
    full = [c for c in ch if c["Q"] == min(Q, T)] or ch
    row = {"tag": tag, "scores": T, "decisions": T if sizes is None else int(len(sizes)), "Q": Q,
           "proofs": len(ch), "full_proofs": len(full), "loadavg": _loadavg(),
           "prover": {"backend": bob.backend or "numpy", "linear_on": "cpu" if bob.bob.xp is np else "gpu",
                      "wall_s": wall, "ciphertext_s": pst["ciphertext_s"],
                      "proof_s": sum(c["proof_s"] + c["pack_s"] for c in ch),
                      "standin_s": sum(c["standin_s"] for c in ch),
                      "proof_s_full_chunks": [c["proof_s"] + c["pack_s"] for c in full],
                      "phases": {k: sum(c["proof_phases"].get(k, 0.0) for c in ch) for k in PROVER_PHASES}},
           "bytes": {"ciphertext_each": pst["ciphertext_bytes_each"], "proof_total": sub.proof_bytes(),
                     "proof_per_score": sub.proof_bytes() / T, "proof_full_chunk": full[0]["proof_bytes"],
                     "bob_stored_each": pst["bob_stored_bytes_each"], "header": sub.header_bytes(),
                     "standin_total": sum(c["standin_bytes"] for c in ch)}}
    row["verifier"] = {}
    for name, backend, threads in verifiers:
        if threads:
            native.set_threads(threads)
        vst = {}
        t = time.perf_counter()
        alice.verify_only(sub, backend=backend, stats=vst)
        wall = time.perf_counter() - t
        vc = vst["chunks"]
        vfull = [c for c in vc if c["Q"] == min(Q, T)] or vc
        row["verifier"][name] = {
            "wall_s": wall, "receive_s": vst["receive_s"], "verify_s": sum(c["verify_s"] for c in vc),
            "standin_s": sum(c["standin_s"] for c in vc),
            "verify_s_full_chunks": [c["verify_s"] for c in vfull],
            "phases": {k: sum(c["verify_phases"].get(k, 0.0) for c in vc) for k in VERIFIER_PHASES}}
    # a wrong ciphertext must be refused at these sizes too (one coordinate, changed in place)
    alice.verify_backend = fast_backend
    if fast_backend == "native":
        native.set_threads(1)
    keep = int(sub.a[0, 0])
    sub.a[0, 0] = np.uint64((keep + 1) % P)
    try:
        alice.verify_only(sub)
        raise SystemExit("BENCH: a tampered ciphertext was accepted")
    except VerificationError:
        row["tampered_ciphertext_refused"] = True
    sub.a[0, 0] = np.uint64(keep)
    t = time.perf_counter()
    h = alice.accept(sub)
    row["accept_wall_s"] = time.perf_counter() - t
    del sub
    h0 = gc.HASH_CALLS[0]
    t = time.perf_counter()
    msg = alice.garble(h, thr)
    garble_wall = time.perf_counter() - t
    gst = alice.garble_stats(msg)
    h1 = gc.HASH_CALLS[0]
    t = time.perf_counter()
    reply = bob.evaluate(msg)
    bob_s = time.perf_counter() - t
    h2 = gc.HASH_CALLS[0]
    dec = alice.decode(msg, reply)
    plain = PR.plain_decisions(s_plain, thr, sizes)
    nd = int(dec.size)
    row["phase2"] = {"alice_decrypt_s": gst["decrypt_s"], "alice_garble_s": gst["garble_s"],
                     "alice_wall_s": garble_wall, "bob_s": bob_s, "alice_hashes": h1 - h0,
                     "bob_hashes": h2 - h1, "msg1_payload_bytes": msg.payload_bytes(),
                     "msg1_reference_bytes": msg.reference_bytes(), "msg2_bytes": reply.payload_bytes(),
                     "bob_aborts": int((~reply.ok).sum()), "auth_slots": gst["auth_slots"],
                     "auth_carries": gst["auth_carries"]}
    row["correct"] = {"decisions": nd, "agree_plain_integer_rule": int((dec == plain).sum()),
                      "invalid": int((dec < 0).sum()),
                      "agree_labels": None if labels is None else int((dec == labels).sum()),
                      "plain_integer_vs_labels": None if labels is None else int((plain == labels).sum()),
                      "fired": int((dec == 1).sum())}
    pv = row["prover"]
    log("  %-9s %-6s Q=%-3d T=%-4d proofs=%-3d | Bob ct %.3f ms + proof %.2f ms per score (%.0f B/score) | "
        "verify %s ms/score | phase 2: Alice %.0f us, Bob %.0f us per decision | %d/%d = plain rule%s"
        % (tag, pv["backend"] if pv["linear_on"] == "cpu" else "gpu", Q, T, len(ch),
           1e3 * pv["ciphertext_s"] / T, 1e3 * pv["proof_s"] / T, row["bytes"]["proof_per_score"],
           " / ".join("%s %.2f" % (k, 1e3 * (v["verify_s"] + v["receive_s"]) / T)
                      for k, v in row["verifier"].items()),
           1e6 * (gst["decrypt_s"] + gst["garble_s"]) / nd, 1e6 * bob_s / nd,
           row["correct"]["agree_plain_integer_rule"], nd,
           "" if labels is None else ", %d/%d = labels" % (row["correct"]["agree_labels"], nd)))
    return row


def _keyproof_bounds(d, prm):
    from zkprobe.deferred import keyproof
    return keyproof.proven_bounds(d, prm)


def e2e_n(n, data_any, data_mean, args, cp=None):
    """All end-to-end runs for one LWE dimension n (m = 2 n)."""
    from zkprobe import native
    from zkprobe.deferred import session as S
    res = {"n": n, "loadavg_start": _loadavg(), "gpu_start": _gpu_state(), "runs": [], "keys": {}}
    prm = K.EncParams(n=n, name="n=%d" % n)
    d = data_any["X"].shape[1]
    res["params"] = {"n": n, "m": prm.m_rows, "sigma": prm.sigma, "error_bound": prm.error_bound,
                     "guard": prm.guard, "d": d, "slots": K.SLOTS, "K": n + K.SLOTS,
                     "tail_bits": prm.m_rows + 64 + 62 * K.C, "bounds": K.bounds(d, prm)}
    have_native = native.available()
    fast = "native" if have_native else None
    verifiers_full = [("numpy", None, 0)] + ([("native_1_thread", "native", 1)] if have_native else [])
    verifiers_fast = [("native_1_thread", "native", 1)] if have_native else [("numpy", None, 0)]
    configs = ([("gpu", cp, "gpu")] if cp is not None else []) \
        + ([("native", np, "native")] if have_native else []) + [("numpy", np, None)]
    if args.configs:
        configs = [c for c in configs if c[0] in args.configs]
    sizes_any = data_any["sizes"]
    off = np.r_[0, np.cumsum(sizes_any)]
    for key_tag, data in (("mean", data_mean), ("any", data_any)):
        rng = np.random.default_rng(3000 + n + (0 if key_tag == "mean" else 1))
        t = time.perf_counter()
        sk, pk = K.keygen(data["w"], prm, rng)
        keygen_s = time.perf_counter() - t
        standin = S.RevealedTableStandIn()
        t = time.perf_counter()
        alice = S.AliceSession(sk, pk, MODEL_ID, LAYER_ID, standin=standin, verify_backend=fast)
        kinfo = {"keygen_s": keygen_s, "pk_bytes": pk.size_bytes(), "alice_setup_s": time.perf_counter() - t,
                 "alice_prepare_relation_s": alice.prepare_s, "bob_setup_s": {}}
        res["keys"][key_tag] = kinfo
        # Alice's one-time proof that the key is well formed (keyproof.py); Bob's sessions verify it
        kp_backend = "gpu" if cp is not None else fast
        if have_native:
            native.set_threads(args.threads)
        tk = {}
        t = time.perf_counter()
        key_proof = alice.prove_key(data["w"], backend=kp_backend, threads=args.threads, timings=tk)
        kinfo["key_proof"] = {"prove_s": time.perf_counter() - t, "prove_backend": kp_backend or "numpy",
                              "encoding_processes": args.threads, "prove_phases": tk,
                              "bytes": key_proof.size_bytes(), "bob_check_s": {},
                              "proven_bounds": _keyproof_bounds(d, prm)}
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
        log("n=%d key %r: keygen %.2f s, public key %.2f MB, Alice's relation %.2f s; key proof %.2f MB in "
            "%.1f s (%s)" % (n, key_tag, keygen_s, pk.size_bytes() / 1e6, alice.prepare_s,
                             key_proof.size_bytes() / 1e6, kinfo["key_proof"]["prove_s"], kp_backend or "numpy"))
        for ci, (cname, xp, backend) in enumerate(configs):
            verifiers = verifiers_full if ci == 0 else verifiers_fast
            if have_native:
                native.set_threads(args.threads)
            t = time.perf_counter()
            bob = S.BobSession(pk, key_proof, prm, MODEL_ID, LAYER_ID, standin=standin, xp=xp, backend=backend,
                               key_proof_backend=backend if backend == "native" else None, expected_d=pk.d)
            bob.bob._matrices()
            setup = {"total_s": time.perf_counter() - t, "prepare_relation_s": bob.prepare_s,
                     "key_check_s": bob.key_check_s}
            # receive the key + expand the seed + verify Alice's key proof (NumPy, or the C helper)
            kinfo["key_proof"]["bob_check_s"]["native" if backend == "native" else "numpy"] = bob.key_check_s
            if cname == "gpu":                              # compile kernels, upload the matrices
                t = time.perf_counter()
                for q in (1, 16):
                    bob.proof_batch = q
                    bob.phase1(data["X"][:q], os.urandom(16))
                cp.cuda.Stream.null.synchronize()
                setup["gpu_warmup_s"] = time.perf_counter() - t
            kinfo["bob_setup_s"][cname] = setup

            def run(tag, X, sizes, s_plain, labels, Q, reps=1):
                for rep in range(reps):
                    if have_native:
                        native.set_threads(args.threads)
                    row = e2e_run(alice, bob, X, sizes, data["t"], s_plain, labels, Q,
                                  verifiers if rep == 0 else verifiers_fast, tag, fast)
                    row.update({"n": n, "config": cname, "key": key_tag, "rep": rep})
                    res["runs"].append(row)
                    with open(args.out + ".partial", "w") as f:
                        json.dump(res, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            if key_tag == "mean":
                # (a) trained mean-pooled probe: one decision per prompt, 80 prompts
                for Q in args.e2e_qs:
                    if cname == "numpy" and Q == 1 and args.numpy_single < len(data["X"]):
                        k = args.numpy_single             # the numpy prover alone: fewer single proofs
                        run("mean", data["X"][:k], None, data["s"][:k], data["labels"][:k], Q)
                    else:
                        run("mean", data["X"], None, data["s"], data["labels"], Q)
            else:
                # (c) 256 token scores, each its own decision, one proof
                nb = args.e2e_batch
                run("token", data["X"][:nb], None, data["s"][:nb], None, nb, reps=3 if cname == "gpu" else 1)
                # (b) latent 4517, any-token rule: one decision per prompt
                k = len(sizes_any) if cname == "gpu" or args.any_cpu_prompts <= 0 else args.any_cpu_prompts
                k = min(k, len(sizes_any), args.any_prompts if args.any_prompts > 0 else len(sizes_any))
                run("any", data["X"][:off[k]], sizes_any[:k], data["s"][:off[k]], data["labels"][:k], nb)
            del bob
            if cp is not None:
                cp.get_default_memory_pool().free_all_blocks()
        if key_tag == "mean" and args.committed_sample > 0:
            # cost of the default stand-in (hiding commitment to [x | mask], one opening per score):
            # it replaces the proof of inference in the tests and is NOT part of the route
            k = args.committed_sample
            st2 = S.CommittedStandIn()
            a2 = S.AliceSession(sk, pk, MODEL_ID, LAYER_ID, standin=st2, verify_backend=fast, proof_batch=k)
            b2 = S.BobSession(pk, key_proof, prm, MODEL_ID, LAYER_ID, standin=st2, backend=fast, proof_batch=k,
                              key_proof_backend=fast, expected_d=pk.d)
            pst, vst = {}, {}
            sub = b2.phase1(data["X"][:k], a2.new_nonce(), stats=pst)
            h = a2.accept(sub, stats=vst)
            msg = a2.garble(h, data["t"])
            dec = a2.decode(msg, b2.evaluate(msg))
            res["committed_standin_sample"] = {
                "scores": k, "prover_s_per_score": sum(c["standin_s"] for c in pst["chunks"]) / k,
                "verifier_s_per_score": sum(c["standin_s"] for c in vst["chunks"]) / k,
                "bytes_per_score": S.standin_bytes(st2, sub) / k,
                "agree": int((dec == PR.plain_decisions(data["s"][:k], data["t"])).sum())}
            log("n=%d committed stand-in sample (%d scores): Bob %.1f ms, Alice %.1f ms, %.0f bytes per score"
                % (n, k, 1e3 * res["committed_standin_sample"]["prover_s_per_score"],
                   1e3 * res["committed_standin_sample"]["verifier_s_per_score"],
                   res["committed_standin_sample"]["bytes_per_score"]))
            del a2, b2, sub
        del alice, sk, pk
    res["loadavg_end"] = _loadavg()
    res["gpu_end"] = _gpu_state()
    return res


def e2e_main(args):
    from zkprobe import native
    cp = None
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "machine": args.machine or platform.node(),
           "cpu": _cpu_name(), "cpu_count": os.cpu_count(), "numpy": np.__version__,
           "python": platform.python_version(), "native_available": native.available(),
           "prover_native_threads": args.threads if native.available() else 0,
           "blas_threads_env": os.environ.get("OPENBLAS_NUM_THREADS", ""),
           "model_id": MODEL_ID, "layer_id": LAYER_ID, "standin": "revealed-table", "ns": {}}
    try:
        out["cpu_quota"] = open("/sys/fs/cgroup/cpu.max").read().split()
    except OSError:
        out["cpu_quota"] = None
    if args.gpu:
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=int(args.gpu_mem_gb * (1 << 30)))
        out["gpu"] = {"device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                      "cupy": cp.__version__, "memory_pool_limit_gib": args.gpu_mem_gb}
    log("loading the real activations")
    data_any, data_mean = load_real()
    lab = gc.random_labels(os.urandom, (200000,))
    t = time.perf_counter()
    gc.hash_labels(os.urandom(16), np.arange(200000, dtype=np.uint64), lab)
    out["hash_us"] = 1e6 * (time.perf_counter() - t) / 200000
    out["data"] = {"prompts": int(len(data_any["sizes"])), "tokens": int(data_any["sizes"].sum()),
                   "d": int(data_any["X"].shape[1]), "mean_probe": data_mean["name"],
                   "tokens_per_prompt_min": int(data_any["sizes"].min()),
                   "tokens_per_prompt_max": int(data_any["sizes"].max())}
    for n in args.n:
        out["ns"][str(n)] = e2e_n(n, data_any, data_mean, args, cp)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if os.path.exists(args.out + ".partial"):
        os.remove(args.out + ".partial")
    log("wrote", args.out)


# ------------------------------------------------------- end-to-end: report
# lattice-estimator figures of bench/params_128.md (bits, default model): key rows (ternary
# secret, sigma = 3.2, table 2.a) and the binary re-randomiser with m = 2 n (table 2.d)
ESTIMATES = {1024: ("54.5", "51.9"), 2560: ("133.6", "125.6"),
             3072: ("162.4", "152.1")}


# Alice's key proof, figures COPIED from bench/deferred_keyproof.md (pod unless "laptop_"; seconds,
# bytes), keyed by (d, n).  Used when a run did not make the key proof itself.
KEYPROOF_COPIED = {
    (3584, 3072): {"bytes": 1783220, "gpu": 4.2, "native": 11.9, "numpy": 49.1, "bob_native": 1.17,
                   "bob_numpy": 4.04},
    (4096, 3072): {"bytes": 2315284, "gpu": 7.0, "native": 18.1, "numpy": 89.6, "bob_native": 1.40,
                   "bob_numpy": 4.31, "laptop_native": 25.7, "laptop_numpy": 44.6, "laptop_bob_native": 0.86,
                   "laptop_bob_numpy": 3.07},
    (4096, 2560): {"bytes": 1783220, "gpu": 4.0, "native": 12.0, "numpy": 47.7, "bob_native": 0.97,
                   "bob_numpy": 3.29},
}


def _key_proof_measured(run, n):
    """The key-proof record of an --e2e run made with the key proof wired in, or None."""
    if not run or str(n) not in run["ns"]:
        return None
    return run["ns"][str(n)]["keys"].get("mean", {}).get("key_proof")


def _sel(run, n, tag, config, Q=None):
    """Rows of one machine for (n, tag, config[, Q]), in the order they were run."""
    rows = [r for r in run["ns"][str(n)]["runs"] if r["tag"] == tag and r["config"] == config]
    return [r for r in rows if Q is None or r["Q"] == Q]


def _best(rows):
    """The repetition with the shortest proof time (GPU rows are repeated 3 times)."""
    return min(rows, key=lambda r: r["prover"]["proof_s"]) if rows else None


def _ms(v, digits=None):
    if v is None:
        return "not run"
    if digits is None:
        digits = 0 if v >= 100 else (1 if v >= 10 else (2 if v >= 1 else 3))
    return "%.*f" % (digits, v)


def _kb(v):
    if v >= 1e6:
        return "%.2f MB" % (v / 1e6)
    return "%.1f kB" % (v / 1e3) if v >= 1e4 else "%d B" % round(v)


def _with_verifier(rows, name):
    """The first of ``rows`` whose submission was verified with backend ``name``."""
    for r in rows:
        if name in r["verifier"]:
            return r
    return None


def _bob_ms(r, per):
    """(ciphertext ms, proof ms) of a run, per ``per`` (scores or decisions)."""
    return 1e3 * r["prover"]["ciphertext_s"] / per, 1e3 * r["prover"]["proof_s"] / per


def _ver_ms(r, name, per):
    v = r["verifier"].get(name)
    return None if v is None else 1e3 * (v["verify_s"] + v["receive_s"]) / per


def _median(v):
    return float(np.median(v))


def _laptop_alice(loc):
    """' (laptop: X and Y ms)' for Alice's C-helper verification of one score / per score in 256."""
    if not loc:
        return ""
    n = str(max(int(k) for k in loc["ns"]))
    out = []
    for tag, Q in (("mean", 1), ("token", None)):
        rows = [r for r in loc["ns"][n]["runs"] if r["tag"] == tag and (Q is None or r["Q"] == Q)
                and "native_1_thread" in r["verifier"]]
        if not rows:
            return ""
        out.append(min(_ver_ms(r, "native_1_thread", r["scores"]) for r in rows))
    return " (%s and %s ms on the laptop, section 7)" % (_ms(out[0]), _ms(out[1]))


def merge_best(runs):
    """Several --e2e runs of ONE machine -> one: for every (n, run, prover, scores per proof) the
    row of the run in which Bob was fastest (ciphertext + proof); repetitions inside a run are
    kept only from that run.  Everything else comes from the last run.  For a shared machine."""
    out = json.loads(json.dumps(runs[-1]))
    out["merged_runs"] = len(runs)
    out["merged_dates"] = [r["date"] for r in runs]
    for n in out["ns"]:
        groups = {}
        for i, run in enumerate(runs):
            if n not in run["ns"]:
                continue
            for r in run["ns"][n]["runs"]:
                key = (r["tag"], r["config"], r["Q"])
                groups.setdefault(key, {}).setdefault(i, []).append(r)
        rows = []
        for key, per_run in groups.items():
            t = {i: min(r["prover"]["ciphertext_s"] + r["prover"]["proof_s"] for r in per_run[i])
                 for i in per_run}
            best = min(t, key=t.get)
            rows += per_run[best]
            out["merged_max_ratio"] = max(out.get("merged_max_ratio", 1.0), max(t.values()) / t[best])
        out["ns"][n]["runs"] = rows
    return out


def render_e2e(data):
    """bench/deferred_e2e.md from {"pod": run, "local": run or None}."""
    pod, loc = data["pod"], data.get("local")
    ns = sorted((int(k) for k in pod["ns"]), reverse=True)
    N0 = ns[0]
    confs = [c for c in ("gpu", "native", "numpy") if any(r["config"] == c for r in pod["ns"][str(N0)]["runs"])]
    cname = {"gpu": "GPU", "native": "CPU, C helpers", "numpy": "CPU, NumPy"}
    L = []
    A = L.append
    dt = pod["data"]
    A("# Deferred comparison, the whole route: measurements\n")
    A("Generated by `python3 bench/bench_deferred.py --render-e2e` from the runs listed at the end (raw "
      "numbers: `bench/deferred_e2e.json`). Protocol and threat model: `docs/DEFERRED.md`. Run on the pod: "
      "%s%s.\n" % (pod["date"], "; on the laptop: %s" % " and ".join(loc.get("merged_dates", [loc["date"]]))
                    if loc else ""))
    A("**What is measured.** One complete run through `zkprobe/deferred/session.py`, with both parties in "
      "one process: Bob computes one packed ciphertext per score and the zero-knowledge proof that the "
      "ciphertexts are well formed (`proof.py`, masked activation claims, 241 PCS queries, blow-up 4); "
      "Alice verifies the proofs on what she received and only then garbles one comparison circuit per "
      "decision; Bob evaluates; Alice decodes. Every timed run also checks that a submission with one "
      "ciphertext coordinate changed is refused.\n")
    A("**What is not in any figure below.**\n")
    A("- **The proof of inference.** It does not exist in this repository. Each proof ends in one "
      "evaluation claim per score on the activation polynomial; a stand-in binds the activations and "
      "discharges the claims. Here the stand-in reveals the table [x | mask] to Alice, who checks the 8-bit "
      "range (`session.RevealedTableStandIn`): it is **not zero-knowledge**, it only lets the "
      "zero-knowledge proof mode run on thousands of scores at a known small cost, and its time and bytes "
      "are excluded (section 6 gives them, and those of the hiding commitment that the tests use).")
    A("- **Alice's proof that her public key is well formed** (`zkprobe/deferred/keyproof.py`). `BobSession` "
      "now refuses a key without it, but the timed runs below were made just before that was wired in: "
      "in them Bob took the (honest) key as it was. The proof is a one-time cost per key and changes no "
      "per-decision figure; its cost is given in the summary and in section 6%s."
      % (" from a short separate run with the final code and from `bench/deferred_keyproof.md`"
         if data.get("keyproof_check") else ", copied from `bench/deferred_keyproof.md`"))
    A("- Network time. Sizes are those of the objects (`size_bytes()` of the proofs, 8 bytes per field "
      "element); there is no serialisation code.\n")
    A("**Data.** Gemma 2 9B, layer 20, %d prompts, %d tokens (%d to %d per prompt, %.1f on average), "
      "d = %d, 8-bit activations and weights, exactly as `bench/deferred.md`: (a) the trained "
      "%s probe on token-averaged activations, one decision per prompt; (b) latent 4517 with the "
      "any-token rule, one decision per prompt, one score per token; (c) the first 256 token scores of (b), "
      "each as its own decision, in one proof.\n"
      % (dt["prompts"], dt["tokens"], dt["tokens_per_prompt_min"], dt["tokens_per_prompt_max"],
         dt["tokens"] / dt["prompts"], dt["d"], dt["mean_probe"].replace("_", "-")))

    A("**Parameters.** m = 2n re-randomisation rows, sigma = 3.2, 129 slots.\n")
    A("| n | m | key rows: bits | Bob's re-randomiser: bits | ciphertext | tail bits per score | public key |")
    A("|---|---|---|---|---|---|---|")
    for n in ns:
        pr = pod["ns"][str(n)]["params"]
        A("| %d%s | %d | %s | %s | %d B | %d | %.2f MB |"
          % (n, " (**the 128-bit setting**)" if n == 3072 else (" (demo, **not secure**)" if n == 1024 else ""),
             pr["m"], ESTIMATES[n][0], ESTIMATES[n][1], 8 * pr["K"], pr["tail_bits"],
             pod["ns"][str(n)]["keys"]["mean"]["pk_bytes"] / 1e6))
    A("")
    A("Bits are log2 of the cheapest attack found by the lattice estimator, default cost model "
      "(`bench/params_128.md`, tables 2.a and 2.d; core-SVP figures are about 28 bits lower). The key rows "
      "hide Alice's weights; the re-randomiser hides Bob's activations and mask bits from Alice. At "
      "n = 2560 the re-randomiser is at 125.6 bits, so **n = 3072 is the setting to read**; the key rows "
      "at n = 3072 are at 162.4 bits.\n")

    A("**Machines.**\n")
    g0, g1 = pod["ns"][str(ns[0])]["gpu_start"], pod["ns"][str(ns[-1])]["gpu_end"]
    quota = pod.get("cpu_quota")
    A("- *Pod*: %s, %d threads%s; one %s **shared with other jobs**%s; Python %s, NumPy %s (OpenBLAS, "
      "limited to %s threads), CuPy %s with the memory pool capped at %.0f GiB. Load average between "
      "%s and %s during the runs: other jobs were running on the CPUs and on the GPU the whole time, so "
      "every pod timing is an upper bound with noise."
      % (pod["cpu"], pod["cpu_count"],
         " (the container may use %.1f of them)" % (int(quota[0]) / int(quota[1]))
         if quota and quota[0] != "max" else "",
         pod["gpu"]["device"] if "gpu" in pod else "GPU",
         " (other processes held %d MiB at the start and %d MiB at the end)"
         % (g0["memory_used_mib"], g1["memory_used_mib"]) if g0 and g1 else "",
         pod["python"], pod["numpy"], pod["blas_threads_env"] or "all", pod["gpu"]["cupy"] if "gpu" in pod else "-",
         pod["gpu"]["memory_pool_limit_gib"] if "gpu" in pod else 0,
         min(float(r["loadavg"][0]) for n in ns for r in pod["ns"][str(n)]["runs"]),
         max(float(r["loadavg"][0]) for n in ns for r in pod["ns"][str(n)]["runs"])))
    if loc:
        lv = [float(loc["ns"][k][e][0]) for k in loc["ns"] for e in ("loadavg_start", "loadavg_end")] \
            + [float(r["loadavg"][0]) for k in loc["ns"] for r in loc["ns"][k]["runs"]]
        A("- *Laptop*: %s, %d threads, Python %s, NumPy %s (reference BLAS, one thread); load average "
          "between %.1f and %.1f (other jobs were running). No GPU."
          % (loc["cpu"], loc["cpu_count"], loc["python"], loc["numpy"], min(lv), max(lv)))
    A("")
    A("**Backends.** Bob, `GPU`: the linear step on the GPU (for one score the exact field kernel "
      "`matvec_t` of `zkprobe/cuda`, for a batch float64 products on 32-bit limbs with CuPy) and the proof "
      "with backend `gpu` (matrix products and Reed-Solomon encoding on the GPU, CuPy for the large "
      "sumcheck rounds; hashing, Merkle trees and openings on the host). Bob, `CPU, C helpers`: the linear "
      "step with NumPy/BLAS limb products, the proof with the C/OpenMP helpers of `zkprobe/native` for its "
      "two matrix products (%d threads), the rest NumPy. Bob, `CPU, NumPy`: no C helper. Alice: NumPy, or "
      "NumPy with the C helper `row_combine` on **one** thread. Phase 2 is NumPy and one `hashlib` call per "
      "hash on both sides (one SHA-256 call: %.2f microseconds on the pod).\n"
      % (pod["prover_native_threads"], pod["hash_us"]))
    A("**Repetitions.** Proofs of one score: 80 proofs, one per prompt (mean and median given). 16 scores "
      "per proof: 5 proofs. 64: one proof of 64 and one of 16. 80: one proof. 256: three runs on the GPU "
      "(best shown), one on the CPU; the any-token run has 31 proofs of 256 scores and one of 58 on the GPU. "
      "Alice's verification: each proof once per backend. Nothing was averaged over days or machines: "
      "read differences below about 20 % as noise.\n")

    # ------------------------------------------------------------ summary
    def col_single(run, n, conf, ver=None):
        rows = _sel(run, n, "mean", conf, 1)
        return _with_verifier(rows, ver) if ver else _best(rows)

    def col_batch(run, n, conf, ver=None):
        rows = _sel(run, n, "token", conf)
        return _with_verifier(rows, ver) if ver else _best(rows)

    def col_any(run, n, conf, ver=None):
        rows = _sel(run, n, "any", conf)
        return _with_verifier(rows, ver) if ver else _best(rows)

    A("## Summary: the cost of one decision at n = %d\n" % N0)
    cols = [("one score proven alone", col_single, lambda r: r["scores"], lambda r: r["decisions"]),
            ("one score in a proof of 256", col_batch, lambda r: r["scores"], lambda r: r["decisions"]),
            ("one any-token prompt (%.0f tokens on average)" % (dt["tokens"] / dt["prompts"]), col_any,
             lambda r: r["decisions"], lambda r: r["decisions"])]
    A("| | " + " | ".join(c[0] for c in cols) + " |")
    A("|---|" + "---|" * len(cols))
    notes = []
    for conf in confs:
        cells = []
        for title, pick, per, _ in cols:
            r = pick(pod, N0, conf)
            if r is None:
                cells.append("not run")
                continue
            scale = 1.0
            if pick is col_any and r["decisions"] != dt["prompts"]:
                # CPU provers ran the first prompts only: scale the per-token cost to the average prompt
                scale = (dt["tokens"] / dt["prompts"]) / (r["scores"] / r["decisions"])
                notes.append("%s: %d prompts (%d tokens)" % (cname[conf], r["decisions"], r["scores"]))
            ct, pf = _bob_ms(r, per(r))
            tot = (ct + pf) * scale
            cells.append("**%s**%s (ciphertext %s + proof %s)"
                         % ("%.2f s" % (tot / 1e3) if tot >= 1000 else "%s ms" % _ms(tot),
                            " *" if scale != 1.0 else "", _ms(ct * scale), _ms(pf * scale)))
        A("| Bob at inference time, %s | %s |" % (cname[conf], " | ".join(cells)))
    ref = confs[0]
    cells_ct, cells_pf, cells_tot, cells_keep = [], [], [], []
    for title, pick, per, _ in cols:
        r = pick(pod, N0, ref)
        k = r["scores"] / per(r)
        ctb, pfb = r["bytes"]["ciphertext_each"] * k, r["bytes"]["proof_total"] / per(r)
        cells_ct.append(_kb(ctb))
        cells_pf.append(_kb(pfb))
        cells_tot.append("**%s**" % _kb(ctb + pfb))
        cells_keep.append(_kb(r["bytes"]["bob_stored_each"] * k))
    A("| Bob sends at inference time: ciphertext | %s |" % " | ".join(cells_ct))
    A("| ... proof | %s |" % " | ".join(cells_pf))
    A("| ... together | %s |" % " | ".join(cells_tot))
    A("| Bob keeps until Phase 2 | %s |" % " | ".join(cells_keep))
    for vname, vlabel in (("numpy", "NumPy"), ("native_1_thread", "C helper, 1 thread")):
        cells = []
        for title, pick, per, _ in cols:
            r = pick(pod, N0, ref, vname)
            v = _ver_ms(r, vname, per(r)) if r else None
            cells.append("not run" if v is None else
                         ("**%.2f s**" % (v / 1e3) if v >= 1000 else "**%s ms**" % _ms(v)))
        A("| Alice verifies the proof, %s | %s |" % (vlabel, " | ".join(cells)))
    c2a, c2b, c2ab, c2bb = [], [], [], []
    for title, pick, per, dec in cols:
        r = pick(pod, N0, ref)
        p2 = r["phase2"]
        c2a.append("%.0f us" % (1e6 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / dec(r))
                   if (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / dec(r) < 1e-3
                   else "%.1f ms" % (1e3 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / dec(r)))
        c2ab.append(_kb(p2["msg1_payload_bytes"] / dec(r)))
        c2b.append("%.0f us" % (1e6 * p2["bob_s"] / dec(r)) if p2["bob_s"] / dec(r) < 1e-3
                   else "%.1f ms" % (1e3 * p2["bob_s"] / dec(r)))
        c2bb.append("%d B" % 16)
    A("| Later, Alice: decrypt and garble | %s |" % " | ".join(c2a))
    A("| Later, Alice sends | %s |" % " | ".join(c2ab))
    A("| Later, Bob: evaluate | %s |" % " | ".join(c2b))
    A("| Later, Bob sends | %s |" % " | ".join(c2bb))
    k0 = pod["ns"][str(N0)]["keys"]["mean"]
    kpm = _key_proof_measured(pod, N0) or _key_proof_measured(data.get("keyproof_check"), N0)
    kpc = KEYPROOF_COPIED.get((dt["d"], N0))
    same = " | ".join(["(the same key)"] * (len(cols) - 1))
    A("| **Once per key:** Alice's public key | %.2f MB, generated in %.1f s | %s |"
      % (k0["pk_bytes"] / 1e6, k0["keygen_s"], same))
    if kpc:
        A("| **Once per key:** Alice's proof that the key is well formed &dagger; | %.2f MB; Alice %.1f s on "
          "the GPU, %.1f s on the CPUs with the C helpers, %.0f s in NumPy; Bob verifies it in %.1f s with "
          "the C helper, %.1f s in NumPy | %s |"
          % (kpc["bytes"] / 1e6, kpc["gpu"], kpc["native"], kpc["numpy"], kpc["bob_native"], kpc["bob_numpy"],
             same))
    A("")
    A("Pod, n = %d. Times per decision; a decision is one score in the first two columns and one prompt "
      "in the third. Columns 1 and 2 use different probes and different runs (column 1: run (a), 80 proofs "
      "of one score; column 2: run (c), one proof of 256 scores). Phase 2 times in column 1 are per "
      "decision in a batch of 80, in column 2 in a batch of 256, in column 3 in a batch of %d prompts."
      % (N0, dt["prompts"]))
    if notes:
        A("\\* measured on the first prompts only and scaled to the average prompt length (%s); the "
          "ciphertext and proof work per token does not depend on the data." % "; ".join(sorted(set(notes))))
    if kpc:
        c4 = KEYPROOF_COPIED.get((4096, N0), {})
        A("")
        A("&dagger; **not measured in these runs**: copied from `bench/deferred_keyproof.md` (same pod, "
          "d = %d, n = %d; prover with 16 encoding processes for the C-helper figure).%s%s"
          % (dt["d"], N0,
             " At d = 4096 the table of the proof doubles: %.1f MB; Alice %.1f s on the GPU, %.0f s (pod) "
             "to %.0f s (laptop) with the C helpers, %.0f s (laptop) to %.0f s (pod) in NumPy; Bob %.1f to "
             "%.1f s with the C helper, %.1f to %.1f s in NumPy."
             % (c4["bytes"] / 1e6, c4["gpu"], c4["native"], c4["laptop_native"], c4["laptop_numpy"],
                c4["numpy"], c4["laptop_bob_native"], c4["bob_native"], c4["laptop_bob_numpy"],
                c4["bob_numpy"]) if "laptop_native" in c4 else "",
             " Measured again through `session.py` in a short separate run with the final code (d = %d): "
             "%.2f MB, Alice %.1f s (%s), Bob's whole key check (receive the key, expand the seed, verify "
             "the proof) %s."
             % (dt["d"], kpm["bytes"] / 1e6, kpm["prove_s"],
                {"gpu": "GPU", "native": "C helpers", "numpy": "NumPy"}[kpm["prove_backend"]],
                ", ".join("%.1f s (%s)" % (v, {"native": "C helper", "numpy": "NumPy"}[k_])
                          for k_, v in sorted(kpm["bob_check_s"].items()))) if kpm else ""))
    A("")

    # ------------------------------------------------------------ reading
    A("Reading:\n")
    g1, gb = col_single(pod, N0, "gpu"), col_batch(pod, N0, "gpu")
    c1 = col_single(pod, N0, "native") or col_single(pod, N0, "numpy")
    cb = col_batch(pod, N0, "native") or col_batch(pod, N0, "numpy")
    if g1 and gb:
        A("- **At inference time Bob's cost is the proof.** On the GPU the ciphertext takes %s ms alone and "
          "%s ms in a batch; the proof %s ms alone and %s ms per score in a proof of 256."
          % (_ms(_bob_ms(g1, g1["scores"])[0]), _ms(_bob_ms(gb, gb["scores"])[0]),
             _ms(_bob_ms(g1, g1["scores"])[1]), _ms(_bob_ms(gb, gb["scores"])[1])))
    if gb and cb:
        ph = cb["prover"]["phases"]
        A("- **The GPU pays off in batches only**: %s times faster than the CPU prover with the C helpers for "
          "a proof of 256 scores, %.1f times for a proof of one. The CPU prover amortises little (%s ms per "
          "score alone, %s ms per score in a proof of 256): %.0f of its %.0f seconds for 256 scores are the "
          "commitment to the tail table, which is NumPy on one thread."
          % (_ms(sum(_bob_ms(cb, cb["scores"])) / sum(_bob_ms(gb, gb["scores"]))),
             sum(_bob_ms(c1, c1["scores"])) / sum(_bob_ms(g1, g1["scores"])),
             _ms(sum(_bob_ms(c1, c1["scores"]))), _ms(sum(_bob_ms(cb, cb["scores"]))),
             ph["commit"], cb["prover"]["proof_s"]))
    v1, vb = col_single(pod, N0, ref, "native_1_thread"), col_batch(pod, N0, ref, "native_1_thread")
    if v1 and vb:
        A("- **Alice is light with the C helper**: %s ms for a proof of one score and %s ms per score in a "
          "proof of 256, on one thread of the pod%s. In pure NumPy the same checks take %s."
          % (_ms(_ver_ms(v1, "native_1_thread", v1["scores"])), _ms(_ver_ms(vb, "native_1_thread", vb["scores"])),
             _laptop_alice(loc),
             " and ".join("%.2f s" % (x / 1e3) if x >= 1000 else "%s ms" % _ms(x) for x in
                          [_ver_ms(col_single(pod, N0, ref, "numpy"), "numpy", v1["scores"]),
                           _ver_ms(col_batch(pod, N0, ref, "numpy"), "numpy", vb["scores"])])
             if col_single(pod, N0, ref, "numpy") and col_batch(pod, N0, ref, "numpy") else "longer"))
    if len(ns) > 1 and gb:
        n1 = ns[1]
        ob = col_batch(pod, n1, "gpu")
        ov = col_batch(pod, n1, ref, "native_1_thread")
        if ob and ov and vb:
            A("- **n = %d against n = %d** (the 128-bit setting against the one just below it): %s against "
              "%s per ciphertext, the same proof size, %s against %s ms per score for Bob on the GPU and "
              "%s against %s ms for Alice, in proofs of 256."
              % (N0, n1, _kb(gb["bytes"]["ciphertext_each"]), _kb(ob["bytes"]["ciphertext_each"]),
                 _ms(sum(_bob_ms(gb, gb["scores"]))), _ms(sum(_bob_ms(ob, ob["scores"]))),
                 _ms(_ver_ms(vb, "native_1_thread", vb["scores"])),
                 _ms(_ver_ms(ov, "native_1_thread", ov["scores"]))))
    A("- **The later step is small**: about 0.2 ms and 2 kB per comparison for Alice, 0.1 ms and 16 bytes "
      "per decision for Bob, in two messages for the whole batch (section 5).")
    A("")

    # ------------------------------------------------------------ correctness
    A("## 1. Correctness\n")
    A("| n | run | prover | scores per proof | decisions | scores | = plaintext integer rule | = labels | "
      "invalid / aborted | tampered submission refused |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    tagname = {"mean": "(a) trained probe, token-averaged", "token": "(c) token scores, one decision each",
               "any": "(b) latent 4517, any-token rule"}
    tot_dec = tot_ok = 0
    for n in ns:
        for tag in ("mean", "any", "token"):
            for conf in confs:
                for r in _sel(pod, n, tag, conf):
                    c = r["correct"]
                    tot_dec += c["decisions"]
                    tot_ok += c["agree_plain_integer_rule"]
                    if r["rep"]:
                        continue
                    A("| %d | %s | %s | %d | %d | %d | **%d / %d** | %s | %d / %d | %s |"
                      % (n, tagname[tag], cname[conf], r["Q"], c["decisions"], r["scores"],
                         c["agree_plain_integer_rule"], c["decisions"],
                         "-" if c["agree_labels"] is None else "%d / %d" % (c["agree_labels"], c["decisions"]),
                         c["invalid"], r["phase2"]["bob_aborts"],
                         "yes" if r.get("tampered_ciphertext_refused") else "NO"))
    A("")
    A("- Over all runs on the pod (repetitions included): %d of %d decisions equal the plaintext integer "
      "rule. Fresh keys per n and per probe, fresh randomness in every run." % (tot_ok, tot_dec))
    ra = _best(_sel(pod, N0, "any", ref))
    if ra and ra["correct"]["agree_labels"] is not None:
        A("- Run (b) against the labels: %d / %d, which is the accuracy of the 8-bit integer rule itself "
          "(%d / %d; the quantisation with clip 30 costs accuracy, not the protocol). The comparison is "
          "exact: there is no fuzz band."
          % (ra["correct"]["agree_labels"], ra["correct"]["decisions"],
             ra["correct"]["plain_integer_vs_labels"], ra["correct"]["decisions"]))
    A("- \"Tampered submission refused\": after the timed verification, one coordinate of the first "
      "ciphertext is changed in place and `AliceSession.verify_only` must raise.\n")

    # ------------------------------------------------------------ Bob, inference time
    A("## 2. Bob at inference time: ciphertext and proof\n")
    A("Milliseconds **per score** (run total divided by the number of scores); \"median proof\" is the "
      "median over the full-size proofs of the run, in milliseconds per proof. The stand-in for the proof "
      "of inference is excluded.\n")
    A("| n | run | scores per proof | scores | proofs | prover | ciphertext | proof | **together** | "
      "median proof (ms) | run total (s) | proof bytes per score |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for tag in ("mean", "token", "any"):
            for Q in sorted({r["Q"] for r in pod["ns"][str(n)]["runs"] if r["tag"] == tag}):
                for conf in confs:
                    r = _best(_sel(pod, n, tag, conf, Q))
                    if r is None:
                        continue
                    ct, pf = _bob_ms(r, r["scores"])
                    A("| %d | %s | %d | %d | %d | %s | %s | %s | **%s** | %s | %.1f | %s |"
                      % (n, tag if tag != "mean" else "(a)", Q, r["scores"], r["proofs"], cname[conf], _ms(ct), _ms(pf),
                         _ms(ct + pf), _ms(1e3 * _median(r["prover"]["proof_s_full_chunks"])),
                         r["prover"]["ciphertext_s"] + r["prover"]["proof_s"],
                         _kb(r["bytes"]["proof_per_score"])))
    A("")
    A("Runs: (a) = 80 token-averaged scores; token = run (c), 256 token scores in one proof; any = run (b), "
      "one submission for all tokens of the prompts (GPU: all %d prompts, %d tokens; CPU provers: the "
      "first prompts only, see the number of proofs)." % (dt["prompts"], dt["tokens"]))
    A("")
    rg = _best(_sel(pod, N0, "token", "gpu")) if "gpu" in confs else None
    if rg:
        A("Where the time goes, one proof of 256 scores at n = %d (seconds):\n" % N0)
        A("| prover | ciphertexts | tail commitment | batching vectors | sumcheck | openings | witness check and packing | proof total |")
        A("|---|---|---|---|---|---|---|---|")
        for conf in confs:
            r = _best(_sel(pod, N0, "token", conf))
            if r is None:
                continue
            ph = r["prover"]["phases"]
            known = ph["commit"] + ph["batch_coeffs"] + ph["sumcheck"] + ph["openings"]
            A("| %s | %.3f | %.2f | %.3f | %.2f | %.2f | %.2f | %.2f |"
              % (cname[conf], r["prover"]["ciphertext_s"], ph["commit"], ph["batch_coeffs"], ph["sumcheck"],
                 ph["openings"], r["prover"]["proof_s"] - known, r["prover"]["proof_s"]))
        A("")

    # ------------------------------------------------------------ sizes
    A("## 3. Bytes per score at inference time\n")
    A("| n | ciphertext | proof share, 1 score per proof | 16 | 64 | 80 | 256 | Bob keeps |")
    A("|---|---|---|---|---|---|---|---|")
    for n in ns:
        cells = []
        for tag, Q in (("mean", 1), ("mean", 16), ("mean", 64), ("mean", 80), ("token", 256)):
            r = _best(_sel(pod, n, tag, ref, Q))
            cells.append("not run" if r is None else "%s" % _kb(r["bytes"]["proof_per_score"]))
        r0 = _best(_sel(pod, n, "token", ref))
        A("| %d | %d B | %s | %d B |" % (n, r0["bytes"]["ciphertext_each"], " | ".join(cells),
                                       r0["bytes"]["bob_stored_each"]))
    A("")
    r1, r256 = _best(_sel(pod, N0, "mean", ref, 1)), _best(_sel(pod, N0, "token", ref))
    A("- The proof size does not depend on n here (the tail of every n pads to 2^14 entries per score). "
      "One proof of one score is %s; of 256 scores %s, i.e. %s per score, less than the ciphertext it "
      "certifies (%s at n = %d). The column \"64\" is the average over a proof of 64 scores and one of 16."
      % (_kb(r1["bytes"]["proof_full_chunk"]), _kb(r256["bytes"]["proof_full_chunk"]),
         _kb(r256["bytes"]["proof_per_score"]), _kb(r256["bytes"]["ciphertext_each"]), N0))
    A("- Bob keeps r (32 bits) and the 128 pads of 30 bits per ciphertext: 484 bytes (a 16-byte seed per "
      "ciphertext would do), plus the decision each ciphertext belongs to.")
    A("- Alice keeps the ciphertexts she accepted until Phase 2 in this implementation (%s per score at "
      "n = %d). Decrypting at acceptance and keeping the 32 + 128 x 30 decrypted bits instead (484 bytes) "
      "is possible; it is not implemented." % (_kb(r256["bytes"]["ciphertext_each"]), N0))
    if ra:
        A("- Any-token run at n = %d: %.1f MB of ciphertexts and %.1f MB of proofs for %d tokens, i.e. "
          "%.2f MB per prompt on average at inference time."
          % (N0, ra["bytes"]["ciphertext_each"] * ra["scores"] / 1e6, ra["bytes"]["proof_total"] / 1e6,
             ra["scores"], (ra["bytes"]["ciphertext_each"] * ra["scores"] + ra["bytes"]["proof_total"])
             / ra["decisions"] / 1e6))
    A("")

    # ------------------------------------------------------------ Alice verification
    A("## 4. Alice: verification of the proofs\n")
    A("Rebuilding the submission from plain types and naming the ciphertexts (SHA-256) are included; "
      "the stand-in is excluded. The proof timers are those inside `proof.py`: the second rebuild of each "
      "proof object that `verify_deferred_batch` makes just before (0.8 to 0.9 ms per proof, measured apart "
      "on the laptop) is not in these figures. Milliseconds.\n")
    A("| n | run | scores per proof | proofs | NumPy: median per proof | **NumPy: per score** | "
      "C helper, 1 thread: median per proof | **C helper: per score** |")
    A("|---|---|---|---|---|---|---|---|")
    for n in ns:
        for tag in ("mean", "token", "any"):
            for Q in sorted({r["Q"] for r in pod["ns"][str(n)]["runs"] if r["tag"] == tag}):
                rows = [r for r in _sel(pod, n, tag, ref, Q) if "numpy" in r["verifier"]] or _sel(pod, n, tag, ref, Q)
                if not rows:
                    continue
                r = rows[0]
                cells = []
                for vname in ("numpy", "native_1_thread"):
                    v = r["verifier"].get(vname)
                    if v is None:
                        cells += ["not run", "not run"]
                    else:
                        cells += [_ms(1e3 * _median(v["verify_s_full_chunks"])),
                                  "**%s**" % _ms(_ver_ms(r, vname, r["scores"]))]
                A("| %d | %s | %d | %d | %s |" % (n, tag if tag != "mean" else "(a)", Q, r["proofs"],
                                                " | ".join(cells)))
    A("")
    rv = [r for r in _sel(pod, N0, "token", ref) if "numpy" in r["verifier"]]
    if rv:
        A("Where the time goes, one proof at n = %d (milliseconds):\n" % N0)
        A("| scores per proof | backend | batching vectors | sumcheck checks | two openings | rebuild + names | total |")
        A("|---|---|---|---|---|---|---|")
        for tag, Q in (("mean", 1), ("token", 256)):
            rr = [r for r in _sel(pod, N0, tag, ref, Q) if "numpy" in r["verifier"]]
            if not rr:
                continue
            r = rr[0]
            for vname, vl in (("numpy", "NumPy"), ("native_1_thread", "C helper, 1 thread")):
                v = r["verifier"].get(vname)
                if v is None:
                    continue
                k = r["proofs"]
                ph = v["phases"]
                A("| %d | %s | %s | %s | %s | %s | %s |"
                  % (Q, vl, _ms(1e3 * ph["batch_coeffs"] / k), _ms(1e3 * ph["sumcheck_checks"] / k),
                     _ms(1e3 * ph["openings"] / k), _ms(1e3 * v["receive_s"] / k),
                     _ms(1e3 * (v["verify_s"] + v["receive_s"]) / k)))
        A("")
    A("Alice's batching vectors are computed once per proof whatever the number of scores, so her time per "
      "score falls almost like 1/Q; what grows with Q is the check of the two openings.\n")

    # ------------------------------------------------------------ phase 2
    A("## 5. Phase 2: decrypt, garble, evaluate\n")
    A("Microseconds **per decision** unless stated; both sides are single-threaded NumPy with one "
      "`hashlib` call per hash. Bytes are exact. Phase 2 does not depend on how the scores were proven, so "
      "each line is the fastest of the runs of that kind with the first prover (4 runs for (a), 3 for "
      "token, 1 for any).\n")
    A("| n | run | decisions | comparisons | Alice: decrypt | Alice: garble | **Alice total** | Alice sends per decision | "
      "**Bob** | Bob sends | message 1 in total |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        for tag in ("mean", "token", "any"):
            rows = _sel(pod, n, tag, ref)
            if not rows:
                continue
            # Phase 2 does not depend on how the scores were proven: the fastest of the runs of this tag
            r = min(rows, key=lambda q: q["phase2"]["alice_decrypt_s"] + q["phase2"]["alice_garble_s"]
                    + q["phase2"]["bob_s"])
            p2, nd = r["phase2"], r["decisions"]
            A("| %d | %s | %d | %d | %.0f | %.0f | **%.0f** | %s | **%.0f** | %d B | %s |"
              % (n, tag if tag != "mean" else "(a)", nd, r["scores"], 1e6 * p2["alice_decrypt_s"] / nd,
                 1e6 * p2["alice_garble_s"] / nd, 1e6 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / nd,
                 _kb(p2["msg1_payload_bytes"] / nd), 1e6 * p2["bob_s"] / nd, 16,
                 "%.2f MB" % (p2["msg1_payload_bytes"] / 1e6) if p2["msg1_payload_bytes"] >= 1e6
                 else _kb(p2["msg1_payload_bytes"])))
    A("")
    A("- Message 1: 2,000 bytes per comparison (64 translation rows and 61 gate rows of 16 bytes), 32 bytes "
      "per extra AND of an any-token decision, 32 bytes of output hashes per decision, 16 bytes per batch. "
      "Message 2: one 16-byte label and one abort bit per decision. Two messages per batch, whatever its "
      "size. In this implementation Alice also names every ciphertext with a 32-byte hash (not counted "
      "above; an index into the shared log would do).")
    if ra:
        p2 = ra["phase2"]
        A("- Any-token run at n = %d: %.2f s for Alice (%.2f s decrypt, %.2f s garble) and %.2f s for Bob "
          "for all %d prompts; %.0f and %.0f microseconds per token. Alice made %d hash calls per token, "
          "Bob %d."
          % (N0, p2["alice_decrypt_s"] + p2["alice_garble_s"], p2["alice_decrypt_s"], p2["alice_garble_s"],
             p2["bob_s"], ra["decisions"], 1e6 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / ra["scores"],
             1e6 * p2["bob_s"] / ra["scores"], p2["alice_hashes"] // ra["scores"],
             p2["bob_hashes"] // ra["scores"]))
        tot_car = sum(r["phase2"]["auth_carries"] for n in ns for r in pod["ns"][str(n)]["runs"])
        tot_slots = sum(r["phase2"]["auth_slots"] for n in ns for r in pod["ns"][str(n)]["runs"])
        A("- Carries Alice saw in the authentication slots (the statistical leak of `docs/DEFERRED.md` "
          "section 7.2, honest keys): %d in %s slots over all pod runs; about %.1f were expected at the "
          "rate of 4.5e-07 per slot that `bench/deferred.md` measured on the same activations."
          % (tot_car, "{:,}".format(tot_slots), 4.5e-7 * tot_slots))
    A("")

    # ------------------------------------------------------------ one-time
    A("## 6. One-time costs, and the stand-in\n")
    A("| n | public key | key generation (s) | Alice: build and hash her relation (s) | Bob: receive the key, "
      "expand the seed, build and hash the relation, limbs (s), CPU | the same with upload to the GPU (s) | "
      "first two GPU submissions (warm-up, s) |")
    A("|---|---|---|---|---|---|---|")
    for n in ns:
        k = pod["ns"][str(n)]["keys"]["mean"]
        bs = k["bob_setup_s"]
        cpu = bs.get("native") or bs.get("numpy")
        A("| %d | %.2f MB | %.2f | %.2f | %s | %s | %s |"
          % (n, k["pk_bytes"] / 1e6, k["keygen_s"], k["alice_prepare_relation_s"],
             "%.2f" % cpu["total_s"] if cpu else "not run",
             "%.2f" % bs["gpu"]["total_s"] if "gpu" in bs else "not run",
             "%.1f" % bs["gpu"]["gpu_warmup_s"] if "gpu" in bs else "not run"))
    A("")
    A("The public key is a 32-byte seed and 129 bodies for each of the d + m + 32 rows. Key generation is "
      "single-process NumPy with a non-cryptographic generator (`keys.py`). The key of the mean-pooled "
      "probe is shown; the other key has the same size.\n")
    A("**Alice's proof that the key is well formed** (`keyproof.py`; once per key; Bob's session refuses a "
      "key without it). Figures copied from `bench/deferred_keyproof.md`, pod, not measured in the runs of "
      "this file:\n")
    A("| key | proof | Alice proves: GPU | C helpers, 16 encoding processes | NumPy, one process | "
      "Bob verifies: C helper, 1 thread | NumPy |")
    A("|---|---|---|---|---|---|---|")
    for (dd, nn), c in sorted(KEYPROOF_COPIED.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        A("| d = %d, n = %d%s | %.2f MB | %.1f s | %.1f s | %.1f s | %.2f s | %.2f s |"
          % (dd, nn, " (the data of this file)" if (dd, nn) == (dt["d"], N0) else "", c["bytes"] / 1e6,
             c["gpu"], c["native"], c["numpy"], c["bob_native"], c["bob_numpy"]))
    A("")
    if kpm:
        pbn = kpm.get("proven_bounds", {})
        A("Measured again through `session.py` (`AliceSession.prove_key`, then the constructor of "
          "`BobSession`) in a short separate run with the final code, d = %d, n = %d: proof %.2f MB, "
          "Alice %.1f s (%s, %d encoding processes where they apply); Bob's whole key check, which is "
          "receiving the key, expanding its seed and verifying the proof: %s.\n"
          % (dt["d"], N0, kpm["bytes"] / 1e6, kpm["prove_s"],
             {"gpu": "GPU", "native": "C helpers", "numpy": "NumPy"}[kpm["prove_backend"]],
             kpm["encoding_processes"],
             ", ".join("%.2f s (%s)" % (v, {"native": "C helper", "numpy": "NumPy"}[k_])
                       for k_, v in sorted(kpm["bob_check_s"].items()))))
    A("The key proof bounds ranges, not distributions: errors in [-32, 31] against key generation's "
      "clipping at 20. Against a cheating Alice the worst-case noise of a slot is therefore "
      "(128 d + m + 32) x 32 = %s at d = %d, n = %d (`keyproof.proven_bounds`; %s for an honest key), "
      "still below DELTA = 2^32 - 1, which the key verifier checks.\n"
      % ("{:,}".format((128 * dt["d"] + pod["ns"][str(N0)]["params"]["m"] + 32) * 32), dt["d"], N0,
         "{:,}".format(pod["ns"][str(N0)]["params"]["bounds"]["noise_max"])))
    A("**The stand-in for the proof of inference** (not part of the route, shown for completeness):\n")
    rs = _best(_sel(pod, N0, "token", ref))
    vs = [r for r in _sel(pod, N0, "token", ref) if "numpy" in r["verifier"]]
    A("- Revealed table (used in every run above; not zero-knowledge): Bob %.2f ms and Alice %.2f ms per "
      "score at n = %d; %d bytes per score (the table [x | mask] itself)."
      % (1e3 * rs["prover"]["standin_s"] / rs["scores"],
         1e3 * (vs[0] if vs else rs)["verifier"]["native_1_thread" if "native_1_thread" in rs["verifier"]
                                                else "numpy"]["standin_s"] / rs["scores"],
         N0, rs["bytes"]["standin_total"] / rs["scores"]))
    cs = pod["ns"][str(N0)].get("committed_standin_sample")
    if cs:
        A("- Hiding commitment to [x | mask] with one opening per score (`session.CommittedStandIn`, the "
          "default of the session and what the tests use; zero-knowledge, no range check): Bob %.1f ms, "
          "Alice %.1f ms, %.0f kB per score, measured on %d scores at n = %d (%d / %d decisions right). A "
          "real proof of inference would discharge all claims of a batch together; this figure says "
          "nothing about its cost."
          % (1e3 * cs["prover_s_per_score"], 1e3 * cs["verifier_s_per_score"], cs["bytes_per_score"] / 1e3,
             cs["scores"], N0, cs["agree"], cs["scores"]))
    A("")

    # ------------------------------------------------------------ second machine
    if loc:
        A("## 7. The CPU side on a laptop\n")
        lns = sorted((int(k) for k in loc["ns"]), reverse=True)
        lconfs = [c for c in ("native", "numpy") if any(r["config"] == c for r in loc["ns"][str(lns[0])]["runs"])]
        A("Same script without a GPU (%s; NumPy on the single-threaded reference BLAS, so the ciphertext "
          "products are slow; C helpers on %d threads for the prover, one for Alice). Milliseconds per "
          "score.%s\n"
          % (loc["cpu"], loc["prover_native_threads"],
             " The script was run %d times (%s) because other jobs were using the machine; each row is "
             "from the run in which Bob was faster, and Bob's time for the same row differed by up to a "
             "factor of %.1f between the runs."
             % (loc["merged_runs"], ", ".join(loc["merged_dates"]), loc["merged_max_ratio"])
             if loc.get("merged_runs", 1) > 1 else ""))
        A("| n | run | scores per proof | prover | Bob: ciphertext | Bob: proof | Alice verifies, NumPy | "
          "Alice verifies, C helper 1 thread | = plaintext integer rule |")
        A("|---|---|---|---|---|---|---|---|---|")
        for n in lns:
            for tag in ("mean", "token", "any"):
                for Q in sorted({r["Q"] for r in loc["ns"][str(n)]["runs"] if r["tag"] == tag}):
                    for conf in lconfs:
                        r = _best(_sel(loc, n, tag, conf, Q))
                        if r is None:
                            continue
                        ct, pf = _bob_ms(r, r["scores"])
                        c = r["correct"]
                        A("| %d | %s | %d | %s | %s | %s | %s | %s | %d / %d |"
                          % (n, tag if tag != "mean" else "(a)", Q, cname[conf], _ms(ct), _ms(pf),
                             _ms(_ver_ms(r, "numpy", r["scores"])),
                             _ms(_ver_ms(r, "native_1_thread", r["scores"])),
                             c["agree_plain_integer_rule"], c["decisions"]))
        A("")
        rl = _best(_sel(loc, lns[0], "token", lconfs[0]))
        rp = _best(_sel(pod, lns[0], "token", lconfs[0])) if str(lns[0]) in pod["ns"] else None
        if rl and rp:
            A("The ciphertext column is the laptop's BLAS, not the protocol: %s ms per score in a batch here "
              "against %s ms on the pod's CPUs with OpenBLAS. The proof and verification columns are "
              "comparable across the two machines.\n"
              % (_ms(_bob_ms(rl, rl["scores"])[0]), _ms(_bob_ms(rp, rp["scores"])[0])))
        if rl:
            p2 = rl["phase2"]
            A("Phase 2 on the laptop at n = %d, batch of %d decisions: Alice %.0f microseconds per decision "
              "(decrypt %.0f, garble %.0f), Bob %.0f; one SHA-256 call takes %.2f microseconds there.\n"
              % (lns[0], rl["decisions"], 1e6 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / rl["decisions"],
                 1e6 * p2["alice_decrypt_s"] / rl["decisions"], 1e6 * p2["alice_garble_s"] / rl["decisions"],
                 1e6 * p2["bob_s"] / rl["decisions"], loc["hash_us"]))

    # ------------------------------------------------------------ comparison
    sec = 8 if loc else 7
    A("## %d. Next to the plain zk-probe\n" % sec)
    A("The plain zk-probe is the case where Bob knows the weights and proves in zero knowledge the bit "
      "[<w, x> + c >= 0] (`zkprobe/simple_probe.py`, mode \"bit, zero-knowledge\"). Its column is **copied "
      "from `bench/simple_probe.md`** (d = 3584, measured the same evening under other loads); the "
      "deferred column is this file at n = %d. Neither column includes the proof of inference.\n" % N0)
    A("| | plain zk-probe (weights known to Bob) | deferred comparison, n = %d (weights hidden from Bob) |" % N0)
    A("|---|---|---|")
    s1g, s1c = col_single(pod, N0, "gpu"), col_single(pod, N0, "native") or col_single(pod, N0, "numpy")
    sbg, sbc = col_batch(pod, N0, "gpu"), col_batch(pod, N0, "native") or col_batch(pod, N0, "numpy")
    tot = lambda r: None if r is None else sum(_bob_ms(r, r["scores"]))     # noqa: E731
    sv1 = col_single(pod, N0, ref, "native_1_thread") or col_single(pod, N0, ref, "numpy")
    svb = col_batch(pod, N0, ref, "native_1_thread") or col_batch(pod, N0, ref, "numpy")
    vn = "native_1_thread" if "native_1_thread" in sv1["verifier"] else "numpy"
    r1b = col_single(pod, N0, ref)
    rbb = col_batch(pod, N0, ref)
    p2 = rbb["phase2"]
    msu = lambda v: "not run" if v is None else "%s ms" % _ms(v)             # noqa: E731
    A("| Bob per decision, one vector alone, pod GPU / pod CPU | 32.3 ms / 48.7 ms | %s / %s |"
      % (msu(tot(s1g)), msu(tot(s1c))))
    A("| Bob per decision, 256 vectors per proof, pod GPU / pod CPU | 0.52 ms / 4.8 ms | %s / %s |"
      % (msu(tot(sbg)), msu(tot(sbc))))
    A("| Bob sends at inference time, alone / in 256 | 230,688 B / 1,852 B | %s / %s |"
      % (_kb(r1b["bytes"]["ciphertext_each"] + r1b["bytes"]["proof_per_score"]),
         _kb(rbb["bytes"]["ciphertext_each"] + rbb["bytes"]["proof_per_score"])))
    A("| Alice verifies, alone / in 256, per decision | 29.5 ms / 0.08 ms (the second on the workstation) | "
      "%s ms / %s ms (C helper, 1 thread, pod) |"
      % (_ms(_ver_ms(sv1, vn, sv1["scores"])), _ms(_ver_ms(svb, vn, svb["scores"]))))
    A("| Later interaction | none | 2 messages per batch: %s from Alice and 16 B from Bob per comparison; "
      "Alice %.0f us and Bob %.0f us per decision |"
      % (_kb(p2["msg1_payload_bytes"] / rbb["decisions"]),
         1e6 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / rbb["decisions"],
         1e6 * p2["bob_s"] / rbb["decisions"]))
    A("| Bob keeps | nothing | 484 B per score until the later step |")
    A("| One-time | nothing | public key of %.1f MB%s |"
      % (pod["ns"][str(N0)]["keys"]["mean"]["pk_bytes"] / 1e6,
         " and its proof of %.1f MB (Alice %.1f s on the GPU, Bob %.1f s with the C helper; "
         "`bench/deferred_keyproof.md`)" % (kpc["bytes"] / 1e6, kpc["gpu"], kpc["bob_native"]) if kpc else ""))
    A("| Alice learns | the bit | the bit, plus what her view of the ciphertexts reveals, for which no joint "
      "bound is proven; named channels only: the authentication low parts carry at most about 1 bit per "
      "ciphertext given the payloads for a key accepted under the six-bit policy (about 2e-4 bit per score "
      "is a Gaussian estimate for an honest key, not a bound), slot 0 is marginally within about 2^-22 of "
      "uniform; and, if she cheats as garbler, one of three outcomes of a function she chose of the "
      "decision's mask bits per decision (`docs/DEFERRED.md` 7.2 to 7.4) |")
    A("| Bob learns about the probe | everything (he holds w) | nothing: w stays encrypted |")
    A("")
    A("The plain zk-probe's pod CPU figure for 256 vectors is 1,235.6 ms per proof, its workstation "
      "verifier figure 20.3 ms per proof of 256 (`bench/simple_probe.md`, amortisation table).\n")

    # ------------------------------------------------------------ limits
    A("## %d. Limits of these measurements\n" % (sec + 1))
    A("- Shared machines, few repetitions (see \"Repetitions\"); single runs for the CPU provers at 256 "
      "scores per proof.")
    # rows that carry a visible stall of the shared machine
    odd = []
    single = [r for n in ns for r in pod["ns"][str(n)]["runs"] if r["decisions"] == r["scores"]]
    med_a = _median([(r["phase2"]["alice_decrypt_s"] + r["phase2"]["alice_garble_s"]) / r["decisions"]
                     for r in single]) if single else 0.0
    for n in ns:
        for r in pod["ns"][str(n)]["runs"]:
            v = r["verifier"]
            what = []
            if "numpy" in v and "native_1_thread" in v and v["native_1_thread"]["verify_s"] > v["numpy"]["verify_s"]:
                what.append("verification with the C helper slower than in NumPy (%s against %s ms per score)"
                            % (_ms(_ver_ms(r, "native_1_thread", r["scores"])), _ms(_ver_ms(r, "numpy", r["scores"]))))
            a = (r["phase2"]["alice_decrypt_s"] + r["phase2"]["alice_garble_s"]) / r["decisions"]
            if r["decisions"] == r["scores"] and med_a and a > 3 * med_a:
                what.append("Alice's Phase 2 at %.0f microseconds per decision against a median of %.0f"
                            % (1e6 * a, 1e6 * med_a))
            if what:
                odd.append("n = %d, run %s, %d scores per proof, %s: %s"
                           % (n, r["tag"] if r["tag"] != "mean" else "(a)", r["Q"], cname[r["config"]],
                              "; ".join(what)))
    if odd:
        A("- Stalls of the shared pod are visible in single rows and were left as measured: "
          + ". ".join(odd) + ".")
    A("- Both parties run in one Python process; nothing is serialised or sent.")
    A("- The proof of inference is replaced by a stand-in that is not zero-knowledge in these runs, and "
      "its cost is excluded. The 8-bit range of the activations is checked by that stand-in here; with "
      "the hiding stand-in it is an assumption.")
    A("- Alice's key is honestly generated. Its proof (`keyproof.py`) was not part of the timed runs, "
      "which were made just before `BobSession` started to require it; it is a one-time cost and its "
      "figures are copied from `bench/deferred_keyproof.md`%s."
      % (", with one short run of the final code as a check (section 6)" if kpm else ""))
    A("- Security levels are those of the estimator table above for the two LWE instances; the proof's "
      "soundness is the one of `proof.py` and `zkprobe/pcs/ligero.py` (241 queries, blow-up 4), not "
      "measured here.")
    A("- The key rows at n = 3072 were not run through the estimator.")
    A("- The CPU provers were not run on all %d tokens of run (b); their any-token figures are per-token "
      "figures of the first prompts." % dt["tokens"])
    A("")
    A("## Commands\n")
    A("```sh")
    A("sh zkprobe/native/build.sh                         # C helpers (optional)")
    A("python3 tests/test_deferred_e2e.py                 # the session tests (toy sizes)")
    A("OPENBLAS_NUM_THREADS=12 python bench/bench_deferred.py --e2e --gpu --n 3072 2560 1024 --threads 12 --out POD.json")
    A("python3 bench/bench_deferred.py --e2e --n 3072 --threads 16 --out LOCAL.json      # no GPU")
    A("python bench/bench_deferred.py --e2e --gpu --n 3072 --e2e-qs 16 --any-prompts 2 --threads 12 --out CHECK.json   # short run, final code")
    A("python3 bench/bench_deferred.py --render-e2e POD.json [LOCAL.json ...] [--key-proof-check CHECK.json]")
    A("```")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", nargs=2, metavar=("LOCAL_JSON", "POD_JSON"),
                    help="merge two result files into bench/deferred.json and write bench/deferred.md")
    ap.add_argument("--n", type=int, nargs="+", default=[1024, 2560])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 100, 1000, 10000])
    ap.add_argument("--token-check", type=int, default=2000)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--gpu-batch", type=int, default=4096)
    ap.add_argument("--gpu-mem-gb", type=float, default=8.0)
    ap.add_argument("--machine", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "bench/deferred_run.json"))
    ap.add_argument("--e2e", action="store_true", help="the whole route through session.py")
    ap.add_argument("--render-e2e", nargs="+", metavar="JSON",
                    help="write bench/deferred_e2e.json and bench/deferred_e2e.md from the pod run and, "
                         "optionally, one or more runs of a second machine (merged row by row: fastest)")
    ap.add_argument("--key-proof-check", default="", metavar="JSON",
                    help="with --render-e2e: a short --e2e run made with the key proof wired in, whose "
                         "key-proof timings are quoted next to the copied ones")
    ap.add_argument("--e2e-qs", type=int, nargs="+", default=[1, 16, 64, 80],
                    help="scores per proof for the 80 mean-pooled scores")
    ap.add_argument("--e2e-batch", type=int, default=256, help="scores per proof for the token scores")
    ap.add_argument("--any-cpu-prompts", type=int, default=4,
                    help="prompts of the any-token run for the CPU provers (0: all 80)")
    ap.add_argument("--any-prompts", type=int, default=0,
                    help="cap on the prompts of the any-token run for every prover (0: no cap; short check runs)")
    ap.add_argument("--numpy-single", type=int, default=80,
                    help="scores proven one by one by the numpy prover")
    ap.add_argument("--committed-sample", type=int, default=8,
                    help="scores for the cost sample of the committed stand-in (0: skip)")
    ap.add_argument("--configs", nargs="+", default=[], help="subset of: gpu native numpy")
    ap.add_argument("--threads", type=int, default=12, help="OpenMP threads of the C helpers (prover)")
    args = ap.parse_args()
    if args.render_e2e:
        runs = [json.load(open(f)) for f in args.render_e2e]
        # the first file is the pod run; any further files are runs of the second machine
        data = {"pod": runs[0], "local": merge_best(runs[1:]) if len(runs) > 1 else None,
                "local_runs_as_measured": runs[1:],
                "keyproof_check": json.load(open(args.key_proof_check)) if args.key_proof_check else None}
        with open(os.path.join(ROOT, "bench/deferred_e2e.json"), "w") as f:
            json.dump(data, f, indent=1)
        with open(os.path.join(ROOT, "bench/deferred_e2e.md"), "w") as f:
            f.write(render_e2e(data))
        log("wrote bench/deferred_e2e.json and bench/deferred_e2e.md")
        return
    if args.e2e:
        if args.gpu_mem_gb == 8.0:
            args.gpu_mem_gb = 16.0
        return e2e_main(args)
    if args.render:
        data = {"local": json.load(open(args.render[0])), "pod": json.load(open(args.render[1]))}
        with open(os.path.join(ROOT, "bench/deferred.json"), "w") as f:
            json.dump(data, f, indent=1)
        with open(os.path.join(ROOT, "bench/deferred.md"), "w") as f:
            f.write(render(data))
        log("wrote bench/deferred.json and bench/deferred.md")
        return
    cp = None
    if args.gpu:
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=int(args.gpu_mem_gb * (1 << 30)))
    log("loading the real activations")
    data_any, data_mean = load_real()
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "machine": args.machine or platform.node(),
           "cpu_count": os.cpu_count(), "numpy": np.__version__, "python": platform.python_version(),
           "loadavg": open("/proc/loadavg").read().split()[:3],
           "hash_us": None, "runs": {}}
    # speed of one hash call on this machine
    lab = gc.random_labels(os.urandom, (200000,))
    t = time.perf_counter()
    gc.hash_labels(os.urandom(16), np.arange(200000, dtype=np.uint64), lab)
    out["hash_us"] = 1e6 * (time.perf_counter() - t) / 200000
    for n in args.n:
        out["runs"][str(n)] = run_n(n, data_any, data_mean, args, cp)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("wrote", args.out)


if __name__ == "__main__":
    main()
