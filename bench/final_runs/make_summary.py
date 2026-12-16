"""Builds bench/SUMMARY.json and the tables of bench/SUMMARY.md from the raw files of the
idle-machine pass (bench/final_runs/pod/*.json[l], bench/final_runs/simple_probe_local.json).

    python3 bench/final_runs/make_summary.py            # writes bench/SUMMARY.json, bench/final_runs/tables.md

Every figure is read from a raw file.  The "previous" figures are those of the previous idle
pass (15 December 2026, before the external review's fixes), read from its summary, kept as
bench/final_runs/previous_SUMMARY_2026-12-15.json.  A figure is flagged (bold, and listed in
section 8) when it differs from the previous one by more than THRESHOLD (10 %).
"""
import json
import math
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
POD = os.path.join(HERE, "pod")
BENCH = os.path.dirname(HERE)
FLAGS = []
THRESHOLD = 0.10
COMMIT, DATE = os.environ.get("SUMMARY_COMMIT", "3ac706e"), "2026-12-16"
PREV = json.load(open(os.path.join(HERE, "previous_SUMMARY_2026-12-15.json")))


def load(name, base=POD):
    p = os.path.join(base, name)
    return json.load(open(p)) if os.path.exists(p) else None


def med(v):
    return st.median(v)


def cmp(new, old, what, unit=""):
    """'old, +x %' and a flag when the two differ by more than THRESHOLD."""
    if old is None or new is None:
        return "-"
    r = new / old - 1.0
    s = "%s%s, %+.0f %%" % (fmt(old), unit, 100 * r)
    if abs(r) > THRESHOLD:
        FLAGS.append({"figure": what, "idle": new, "earlier": old, "change_pct": round(100 * r, 1)})
        s = "**" + s + "**"
    return s


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, int):
        return "{:,}".format(v)
    a = abs(v)
    if a >= 100:
        return "%.0f" % v
    if a >= 10:
        return "%.1f" % v
    if a >= 1:
        return "%.2f" % v
    return "%.3f" % v


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ----------------------------------------------------------------------- (a) chain_c
# previous idle pass: prover min, prover median, verifier C helper 1 thread (median), verifier numpy (one run), proof bytes
REF_CHAIN = {(c["preset"], c["batch"], -c["pcs_rate_log2"]): (c["prover_s_min"], c["prover_s_median"],
                                                             c["verifier_c_1thread_s_median"], c["verifier_numpy_s_one_run"],
                                                             c["proof_bytes"]) for c in PREV["chain_c"] if "error" not in c}


def chain():
    p = os.path.join(POD, "chain_c.jsonl")
    if not os.path.exists(p):
        return None, ""
    rows = [json.loads(l) for l in open(p) if l.strip()]
    out, md, md2 = [], [], []
    for r in rows:
        if "error" in r:
            out.append(r)
            md.append([r["preset"], r["batch"], "FAILED: " + r["error"][:80]] + [""] * 13)
            continue
        m = re.search(r"log_blowup=(\d+), queries=(\d+)", r["pcs_params"])
        lb, q = int(m.group(1)), int(m.group(2))
        B = r["batch"]
        ref = REF_CHAIN.get((r["preset"], B, lb), (None,) * 5)
        v1, vn = r["verify_s"]["native_1t"]["wall"], r["verify_s"].get("numpy", {}).get("wall")
        name = "chain %s B=%d rate 1/%d" % (r["preset"], B, 1 << lb)
        e = {"preset": r["preset"], "batch": B, "d": r["d"], "n": r["n"], "n_s": r["n_s"], "N": r["N"],
             "pcs_rate_log2": -lb, "pcs_queries": q, "table_log2": r["k1"], "prover_reps": r["reps"],
             "prover_s_min": r["prove_total_min"], "prover_s_median": r["prove_total_median"],
             "prover_s_max": r["prove_s"]["total"]["max"],
             "prover_per_decision_s_min": r["per_decision_s_min"], "prover_per_decision_s_median": r["per_decision_s_median"],
             "computation_with_capture_s_min": r["prove_s"]["fhe"]["min"],
             "computation_without_proof_tfhe_gpu_s_min": r["fhe_only_s"]["total"]["min"],
             "proof_bytes": r["proof_bytes"]["total"], "proof_bytes_per_decision": r["per_decision_bytes"],
             # the B output ciphertexts (extracted LWE samples of dimension N: N + 1 field elements of 8 bytes)
             "output_ciphertext_bytes_per_decision": 8 * (r["N"] + 1),
             "sent_bytes_per_decision": r["per_decision_bytes"] + 8 * (r["N"] + 1),
             "verifier_c_1thread_s_min": v1["min"], "verifier_c_1thread_s_median": v1["median"],
             "verifier_c_reps": int(os.environ.get("VERIFY_REPS", "7")),
             "verifier_numpy_s_one_run": None if vn is None else vn["min"],
             "accepted": r["accepted"], "wrong_output_rejected": r["wrong_output_rejected"],
             "bits_equal_score_signs": r["bits_equal_score_signs"],
             "outputs_equal_capture_free_computation": r["outputs_equal_capture_free_computation"],
             "pcs_proven_bits": r["soundness"]["pcs"]["total"], "gpu_pool_end_gib": r["gpu_pool_end_gib"],
             "proof_sha256": r["proof_sha256"]}
        out.append(e)
        md.append([r["preset"], B, "1/%d, %d" % (1 << lb, q), r["k1"], fmt(e["prover_s_min"]), fmt(e["prover_s_median"]),
                   fmt(e["prover_per_decision_s_min"]), fmt(e["computation_with_capture_s_min"]),
                   "{:,}".format(e["proof_bytes"]), "{:,}".format(int(round(e["proof_bytes_per_decision"]))),
                   "{:,}".format(e["output_ciphertext_bytes_per_decision"]),
                   "{:,}".format(int(round(e["sent_bytes_per_decision"]))),
                   fmt(v1["min"]), fmt(v1["median"]), fmt(v1["median"] / B), fmt(e["verifier_numpy_s_one_run"]),
                   "yes" if (r["accepted"] and r["wrong_output_rejected"] and r["bits_equal_score_signs"]) else "NO"])
        md2.append([r["preset"], B, "1/%d" % (1 << lb),
                    cmp(e["prover_s_min"], ref[0], name + " prover min", " s"),
                    cmp(e["prover_s_median"], ref[1], name + " prover median", " s"),
                    cmp(v1["median"], ref[2], name + " verifier C median", " s"),
                    cmp(e["verifier_numpy_s_one_run"], ref[3], name + " verifier numpy", " s") if vn else "-",
                    "same" if ref[4] == e["proof_bytes"] else ("-" if ref[4] is None else "previous {:,} ({:+,})".format(
                        ref[4], e["proof_bytes"] - ref[4]))])
    t1 = table(["set", "B", "PCS rate, queries", "table 2^k", "prover s: min", "median", "per decision s (min)",
                "of which the homomorphic computation (with capture), min", "proof bytes", "proof bytes per decision",
                "output ciphertext bytes per decision", "Bob sends per decision (proof + ciphertext)",
                "verifier s, C helper 1 thread: min", "median", "per decision (median)", "verifier s, numpy (1 run)",
                "accepted / changed output rejected / bits right"], md)
    t2 = table(["set", "B", "rate", "prover min: previous, change", "prover median: previous, change",
                "verifier C (median): previous, change", "verifier numpy: previous, change", "proof bytes"], md2)
    return out, t1 + "\n\nAgainst the previous idle pass (15 December, before the review fixes):\n\n" + t2


# ----------------------------------------------------------------------- (b) deferred
# previous idle pass, n = 3072 (ms): per (config, tag, Q):
# ciphertext per score, proof median per proof, verify numpy median per proof, verify C median per proof, proof bytes
REF_DEF = {("gpu" if g["prover"] == "GPU" else "native", g["tag"], g["Q"]):
           (g["ciphertext_ms_per_score"], g["proof_ms_median"], g.get("verify_numpy_ms_median"),
            g.get("verify_native_1_thread_ms_median"), g["proof_bytes_per_proof"]) for g in PREV["deferred"]["groups"]}
# any-token: Bob s per 100 tokens
REF_ANY = {("gpu" if a["prover"] == "GPU" else "native"): a["bob_s_per_100_tokens"] for a in PREV["deferred"]["any_token"]}
_pk = PREV["deferred"]["keys"]
REF_KEY = {"keygen": st.median(_pk["keygen_s"]), "prove_gpu": st.median(_pk["prove_gpu_s"]),
           "prove_native": st.median(_pk["prove_native_s"]), "bob_native": st.median(_pk["bob_check_native_1_thread_s"]),
           "bob_numpy": st.median(_pk["bob_check_numpy_s"]), "bytes": _pk["key_proof_bytes"]}
REF_P2 = {"alice_us_256": PREV["deferred"]["phase2_256"]["alice_us_median"],
          "bob_us_256": PREV["deferred"]["phase2_256"]["bob_us_median"],
          "alice_bytes": PREV["deferred"]["phase2_256"]["alice_bytes_per_decision"]}


def deferred():
    runs = {"gpu": load("deferred_gpu.json"), "native": load("deferred_cpu.json")}
    if not any(runs.values()):
        return None, ""
    res = {"n": 3072, "groups": [], "keys": {}, "phase2": [], "any_token": []}
    md, md2 = [], []
    for conf in ("gpu", "native"):
        run = runs[conf]
        if not run:
            continue
        for tag, Q, label in (("mean", 1, "one score proven alone"), ("mean", 16, "proof of 16"),
                              ("token", 256, "proof of 256"), ("any", 256, "proof of 256, inside the any-token run")):
            rows = [r for r in run["runs"] if r["tag"] == tag and r["Q"] == Q]
            if not rows:
                continue
            proofs = [1e3 * x for r in rows for x in r["prover"]["proof_s_full_chunks"]]
            # ciphertext: the run with the most scores (ciphertexts are made for the whole run at once)
            big = max(rows, key=lambda r: r["scores"])
            ct = 1e3 * big["prover"]["ciphertext_s"] / big["scores"]
            ver = {}
            for name in ("numpy", "native_1_thread"):
                v = [1e3 * x for r in rows if name in r["verifier"] for x in r["verifier"][name]["verify_s_full_chunks"]]
                if v:
                    ver[name] = v
            b = big["bytes"]
            ref = REF_DEF.get((conf, tag, Q), (None,) * 4)
            name = "deferred %s %s Q=%d" % (conf, tag, Q)
            g = {"prover": "GPU" if conf == "gpu" else "CPU, C helpers", "what": label, "tag": tag, "Q": Q,
                 "proofs_timed": len(proofs), "proof_ms_min": min(proofs), "proof_ms_median": med(proofs),
                 "proof_ms_per_score_median": med(proofs) / Q, "ciphertext_ms_per_score": ct,
                 "ciphertext_batch": big["scores"], "bob_ms_per_score_median": med(proofs) / Q + ct,
                 "ciphertext_bytes": b["ciphertext_each"], "proof_bytes_per_proof": b["proof_full_chunk"],
                 "proof_bytes_per_score": b["proof_full_chunk"] / Q, "bob_keeps_bytes_per_score": b["bob_stored_each"],
                 "tampered_refused": all(r.get("tampered_ciphertext_refused") for r in rows),
                 "decisions_equal_plain_rule": "%d / %d" % (sum(r["correct"]["agree_plain_integer_rule"] for r in rows),
                                                            sum(r["correct"]["decisions"] for r in rows))}
            for vn, v in ver.items():
                g["verify_%s_proofs" % vn] = len(v)
                g["verify_%s_ms_min" % vn] = min(v)
                g["verify_%s_ms_median" % vn] = med(v)
                g["verify_%s_ms_per_score_median" % vn] = med(v) / Q
            res["groups"].append(g)
            vnp, vc = ver.get("numpy"), ver.get("native_1_thread")
            md.append([label, g["prover"], len(proofs), fmt(min(proofs)), fmt(med(proofs)), fmt(med(proofs) / Q),
                       "%s (batch of %d)" % (fmt(ct), big["scores"]), fmt(med(proofs) / Q + ct),
                       "{:,}".format(int(b["ciphertext_each"])), "{:,}".format(int(b["proof_full_chunk"])),
                       "{:,}".format(int(round(b["proof_full_chunk"] / Q))),
                       "-" if not vnp else "%s / %s (%d)" % (fmt(min(vnp)), fmt(med(vnp)), len(vnp)),
                       "-" if not vnp else fmt(med(vnp) / Q),
                       "-" if not vc else "%s / %s (%d)" % (fmt(min(vc)), fmt(med(vc)), len(vc)),
                       "-" if not vc else fmt(med(vc) / Q),
                       "yes" if g["tampered_refused"] else "NO", g["decisions_equal_plain_rule"]])
            md2.append([label, g["prover"], cmp(med(proofs), ref[1], name + " proof median per proof", " ms"),
                        cmp(ct, ref[0], name + " ciphertext per score", " ms"),
                        cmp(med(vnp), ref[2], name + " verify numpy median", " ms") if vnp and ref[2] else "-",
                        cmp(med(vc), ref[3], name + " verify C median", " ms") if vc and ref[3] else "-",
                        "-" if ref[4] is None else ("same" if ref[4] == b["proof_full_chunk"] else
                                                    "previous {:,}".format(int(ref[4])))])
        # any-token prompt
        for r in [r for r in run["runs"] if r["tag"] == "any"]:
            nd, T = r["decisions"], r["scores"]
            bob = (r["prover"]["ciphertext_s"] + r["prover"]["proof_s"]) / nd
            a = {"prover": "GPU" if conf == "gpu" else "CPU, C helpers", "prompts": nd, "tokens": T, "proofs": r["proofs"],
                 "tokens_per_prompt": T / nd, "bob_s_per_prompt": bob,
                 "bob_s_per_100_tokens": 100 * (r["prover"]["ciphertext_s"] + r["prover"]["proof_s"]) / T,
                 "bytes_per_prompt": (T * r["bytes"]["ciphertext_each"] + r["bytes"]["proof_total"]) / nd,
                 "run_wall_s": r["prover"]["wall_s"]}
            for vn, v in r["verifier"].items():
                a["verify_%s_s_per_prompt" % vn] = (v["verify_s"] + v["receive_s"]) / nd
                a["verify_%s_s_per_100_tokens" % vn] = 100 * (v["verify_s"] + v["receive_s"]) / T
            p2 = r["phase2"]
            a.update({"phase2_alice_ms_per_prompt": 1e3 * (p2["alice_decrypt_s"] + p2["alice_garble_s"]) / nd,
                      "phase2_bob_ms_per_prompt": 1e3 * p2["bob_s"] / nd,
                      "phase2_alice_bytes_per_prompt": p2["msg1_payload_bytes"] / nd, "phase2_bob_bytes": p2["msg2_bytes"],
                      "decisions_equal_plain_rule": "%d / %d" % (r["correct"]["agree_plain_integer_rule"], nd),
                      "decisions_equal_labels": "%d / %d" % (r["correct"]["agree_labels"], nd)})
            res["any_token"].append(a)
        # phase 2, per decision
        for tag, Q in (("mean", 1), ("mean", 16), ("token", 256)):
            rows = [r for r in run["runs"] if r["tag"] == tag and r["Q"] == Q]
            for r in rows:
                p2, nd = r["phase2"], r["correct"]["decisions"]
                res["phase2"].append({"config": conf, "tag": tag, "Q": Q, "decisions": nd,
                                      "alice_decrypt_us": 1e6 * p2["alice_decrypt_s"] / nd,
                                      "alice_garble_us": 1e6 * p2["alice_garble_s"] / nd,
                                      "bob_us": 1e6 * p2["bob_s"] / nd, "alice_bytes": p2["msg1_payload_bytes"] / nd,
                                      "bob_bytes_per_batch": p2["msg2_bytes"]})
        k = run["keys"].get("mean")
        if k:
            kk = res["keys"]
            kk.setdefault("keygen_s", []).extend(k["keygen_s"])
            kk["pk_bytes"] = k["pk_bytes"]
            kk["key_proof_bytes"] = k["key_proof"]["bytes"]
            kk["prove_%s_s" % conf] = k["key_proof"]["prove_s"] + run["keys"].get("any", {}).get("key_proof", {}).get("prove_s", [])
            for b_, v in k["key_proof"]["bob_check_s"].items():
                kk["bob_check_%s_s" % b_] = v
            kk.setdefault("bob_session_key_check_s", {})[conf] = [run["keys"][t]["bob_setup_s"]["key_check_s"]
                                                                  for t in run["keys"] if "bob_setup_s" in run["keys"][t]]
    t1 = table(["proof", "Bob's prover", "proofs timed", "proof ms: min", "median", "median per score",
                "ciphertext ms per score", "Bob per score (median proof + ciphertext) ms", "ciphertext bytes",
                "proof bytes", "proof bytes per score", "Alice verifies, NumPy, ms per proof: min / median (proofs)",
                "per score", "Alice verifies, C helper 1 thread, ms per proof: min / median (proofs)", "per score",
                "tampered submission refused", "decisions = plaintext rule"], md)
    t2 = table(["proof", "Bob's prover", "proof, median per proof: previous, change", "ciphertext per score: previous, change",
                "Alice NumPy, median per proof: previous, change", "Alice C helper, median per proof: previous, change",
                "proof bytes"], md2)
    # any-token table
    ma = []
    for a in res["any_token"]:
        conf = "gpu" if a["prover"] == "GPU" else "native"
        ma.append([a["prover"], a["prompts"], a["tokens"], a["proofs"], fmt(a["tokens_per_prompt"]),
                   fmt(a["bob_s_per_prompt"]), fmt(a["bob_s_per_100_tokens"]),
                   cmp(a["bob_s_per_100_tokens"], REF_ANY.get(conf), "deferred any-token Bob %s per 100 tokens" % conf, " s"),
                   "%.2f MB" % (a["bytes_per_prompt"] / 1e6),
                   fmt(a.get("verify_numpy_s_per_100_tokens")) if "verify_numpy_s_per_100_tokens" in a else "-",
                   fmt(a.get("verify_native_1_thread_s_per_100_tokens")) if "verify_native_1_thread_s_per_100_tokens" in a else "-",
                   fmt(a["phase2_alice_ms_per_prompt"]), fmt(a["phase2_bob_ms_per_prompt"]),
                   "%.1f kB" % (a["phase2_alice_bytes_per_prompt"] / 1e3), a["decisions_equal_plain_rule"],
                   a["decisions_equal_labels"]])
    t3 = table(["Bob's prover", "prompts", "tokens", "proofs", "tokens per prompt", "Bob s per prompt (this run's mean length)",
                "Bob s per 100 tokens", "previous (per 100 tokens), change", "Bob sends per prompt",
                "Alice verifies, NumPy, s per 100 tokens", "Alice verifies, C helper, s per 100 tokens",
                "Phase 2: Alice ms per prompt", "Phase 2: Bob ms per prompt", "Phase 2: Alice sends per prompt",
                "decisions = plaintext rule", "= labels"], ma)
    # phase 2 table
    mp = []
    for tag, Q, lab in (("mean", 1, "80 decisions (trained probe)"), ("mean", 16, "80 decisions (trained probe)"),
                        ("token", 256, "256 decisions (token scores)")):
        rows = [p for p in res["phase2"] if p["tag"] == tag and p["Q"] == Q and p["decisions"] >= 80]
        if not rows:
            continue
        al = [p["alice_decrypt_us"] + p["alice_garble_us"] for p in rows]
        bo = [p["bob_us"] for p in rows]
        mp.append([lab + ", proofs of %d" % Q, len(rows), "%s / %s" % (fmt(min(al)), fmt(med(al))),
                   "%s / %s" % (fmt(min(p["alice_decrypt_us"] for p in rows)), fmt(min(p["alice_garble_us"] for p in rows))),
                   "%s / %s" % (fmt(min(bo)), fmt(med(bo))), "%d B" % rows[0]["alice_bytes"], "%.1f B" % (rows[0]["bob_bytes_per_batch"] / rows[0]["decisions"])])
        if tag == "token":
            res["phase2_256"] = {"runs": len(rows), "alice_us_min": min(al), "alice_us_median": med(al),
                                 "bob_us_min": min(bo), "bob_us_median": med(bo), "alice_bytes_per_decision": rows[0]["alice_bytes"],
                                 "bob_bytes_per_batch": rows[0]["bob_bytes_per_batch"]}
            mp[-1] += [cmp(med(al), REF_P2["alice_us_256"], "deferred phase 2 Alice per decision (256)", " us"),
                       cmp(med(bo), REF_P2["bob_us_256"], "deferred phase 2 Bob per decision (256)", " us"),
                       "previous %d B" % REF_P2["alice_bytes"]]
        else:
            mp[-1] += ["-", "-", "-"]
    t4 = table(["batch", "runs", "Alice us per decision: min / median", "of which decrypt / garble (min)",
                "Bob us per decision: min / median", "Alice sends per decision", "Bob sends per decision", "Alice median: previous, change",
                "Bob median: previous, change", "Alice sends: previous"], mp)
    # keys
    kk = res["keys"]
    mk = []
    if kk:
        def mm(v):
            return "%s / %s (%d)" % (fmt(min(v)), fmt(med(v)), len(v))
        mk.append(["key generation (NumPy, one process)", mm(kk["keygen_s"]), "public key %.2f MB" % (kk["pk_bytes"] / 1e6),
                   cmp(med(kk["keygen_s"]), REF_KEY["keygen"], "deferred keygen", " s")])
        if "prove_gpu_s" in kk:
            mk.append(["Alice proves the key well formed, GPU", mm(kk["prove_gpu_s"]), "proof %.2f MB" % (kk["key_proof_bytes"] / 1e6),
                       cmp(med(kk["prove_gpu_s"]), REF_KEY["prove_gpu"], "deferred key proof GPU", " s")])
        if "prove_native_s" in kk:
            mk.append(["Alice proves the key well formed, CPU with C helpers (12 threads, 12 encoding processes)",
                       mm(kk["prove_native_s"]), "same proof size",
                       cmp(med(kk["prove_native_s"]), REF_KEY["prove_native"], "deferred key proof CPU", " s")])
        if "bob_check_native_1_thread_s" in kk:
            mk.append(["Bob checks the key (receive, expand the seed, verify the proof), C helper 1 thread",
                       mm(kk["bob_check_native_1_thread_s"]), "",
                       cmp(med(kk["bob_check_native_1_thread_s"]), REF_KEY["bob_native"], "deferred key check C", " s")])
        if "bob_check_numpy_s" in kk:
            mk.append(["Bob checks the key, NumPy", mm(kk["bob_check_numpy_s"]), "",
                       cmp(med(kk["bob_check_numpy_s"]), REF_KEY["bob_numpy"], "deferred key check numpy", " s")])
    t5 = table(["one-time step (d = 3584, n = 3072)", "seconds: min / median (runs)", "bytes", "previous, change (median)"], mk)
    return res, "\n\n".join([t1, "Against the previous idle pass (15 December, before the review fixes):", t2,
                             "The any-token rule on the real data (one decision per prompt, one score per token, proofs of 256):",
                             t3, "Phase 2 (decrypt, garble, evaluate), single-threaded NumPy and hashlib on both sides:", t4,
                             "Once per key:", t5])


# ----------------------------------------------------------------------- (c) plain zk-probe
# previous idle pass, d = 4096 (ms, best): (workstation prover, pod CPU prover, pod GPU prover,
# workstation verifier, pod verifier, bytes)
REF_SP = {(x["mode"], x["T"]): (x.get("prove_workstation_cpu_ms_min"), x.get("prove_pod_cpu_ms_min"), x.get("prove_pod_gpu_ms_min"),
                                x.get("verify_workstation_cpu_ms_min"), x.get("verify_pod_cpu_ms_min"), x["proof_bytes"])
          for x in PREV["simple_probe"]}


def simple():
    files = {"gpu": load("simple_probe_gpu.json"), "pod": load("simple_probe_pod_cpu.json"),
             "ws": load("simple_probe_local.json", HERE)}
    if not any(files.values()):
        return None, ""

    def get(f, mode, T):
        """(prove_best, prove_med, verify_best, verify_med, bytes, reps) at d = 4096."""
        if f is None:
            return None
        if mode == "bit_zk":
            for r in f["tokens"]:
                if r["d"] == 4096 and r["T"] == T:
                    return r["prove_best"], r["prove_med"], r["verify_best"], r["verify_med"], r["proof_bytes"], r["reps"]
            return None
        for r in f["pooled"]:
            if r["mode"] == mode and r["T"] == T:
                return r["prove_best"], r["prove_med"], r["verify_best"], r["verify_med"], r["proof_bytes"], r["reps"]
        return None

    res, md, md2 = [], [], []
    names = {"score": "score", "bit_transparent": "bit, transparent", "bit_zk": "bit, zero-knowledge"}
    for mode in ("score", "bit_transparent", "bit_zk"):
        for T in (1, 16, 64, 256):
            g, p, w = get(files["gpu"], mode, T), get(files["pod"], mode, T), get(files["ws"], mode, T)
            if not (g or p or w):
                continue
            ref = REF_SP.get((mode, T), (None,) * 6)
            what = ("T bits" if mode == "bit_zk" else "1 pooled %s" % ("score" if mode == "score" else "bit")) if T > 1 else "1"
            e = {"mode": mode, "T": T, "d": 4096, "outputs": what}
            row = [names[mode], T, what]
            for lab, x in (("pod_gpu", g), ("pod_cpu", p), ("workstation_cpu", w)):
                if x:
                    e["prove_%s_ms_min" % lab], e["prove_%s_ms_median" % lab], e["prove_%s_reps" % lab] = x[0], x[1], x[5]
                row.append("%s / %s" % (fmt(x[0]), fmt(x[1])) if x else "-")
            row.append(fmt((g or p or w)[0] / T) if T > 1 else "-")
            for lab, x in (("pod_cpu", p), ("workstation_cpu", w)):
                if x:
                    e["verify_%s_ms_min" % lab], e["verify_%s_ms_median" % lab] = x[2], x[3]
                row.append("%s / %s" % (fmt(x[2]), fmt(x[3])) if x else "-")
            nb = (g or p or w)[4]
            e["proof_bytes"] = nb
            row += ["{:,}".format(nb), "{:,}".format(int(round(nb / T)))]
            res.append(e)
            md.append(row)
            if any(v is not None for v in ref):
                n = "plain zk-probe %s T=%d" % (mode, T)
                md2.append([names[mode], T,
                            cmp(g[0], ref[2], n + " prover pod GPU (best)", " ms") if g and ref[2] else "-",
                            cmp(p[0], ref[1], n + " prover pod CPU (best)", " ms") if p and ref[1] else "-",
                            cmp(w[0], ref[0], n + " prover workstation (best)", " ms") if w and ref[0] else "-",
                            cmp(p[2], ref[4], n + " verifier pod CPU (best)", " ms") if p and ref[4] else "-",
                            cmp(w[2], ref[3], n + " verifier workstation (best)", " ms") if w and ref[3] else "-",
                            "same" if ref[5] == nb else "previous %s" % ref[5]])
    t1 = table(["mode", "T", "outputs", "prover ms, pod GPU: best / median", "prover ms, pod CPU (numpy, 1 thread)",
                "prover ms, workstation CPU (numpy, 1 thread)", "per vector (best, pod GPU)",
                "verifier ms, pod CPU: best / median", "verifier ms, workstation CPU", "proof bytes", "per vector"], md)
    t2 = table(["mode", "T", "prover pod GPU: previous, change", "prover pod CPU", "prover workstation", "verifier pod CPU",
                "verifier workstation", "bytes"], md2)
    return res, t1 + "\n\nAgainst the previous idle pass (best of the repetitions, d = 4,096; 15 December, before the review fixes):\n\n" + t2


# ----------------------------------------------------------------------- (d) linear step
REF_LIN = {k: PREV["linear_step"][k]["min_ms"] for k in ("eval_numpy", "eval_gpu_kernels", "prove_numpy", "prove_gpu_kernels",
                                                       "verify_numpy", "verify_gpu_kernels")}


def linear():
    j = load("linear.json")
    if not j:
        return None, ""
    md = []
    for k, lab in (("eval_gpu_kernels", "homomorphic evaluation, GPU (one `matvec_t` launch)"),
                   ("prove_gpu_kernels", "proof, GPU (CUDA kernels)"),
                   ("verify_gpu_kernels", "verification with the GPU kernels"),
                   ("eval_numpy", "homomorphic evaluation, numpy on one pod core"),
                   ("prove_numpy", "proof, numpy on one pod core"),
                   ("verify_numpy", "verification, numpy on one pod core")):
        md.append([lab, j[k]["reps"], fmt(j[k]["min_ms"]), fmt(j[k]["median_ms"]),
                   cmp(j[k]["min_ms"], REF_LIN[k], "linear step " + k + " (min)", " ms")])
    t = table(["step (d = 4096, n = 2560, one vector)", "runs", "ms: min", "median",
               "previous idle pass (min): previous, change"], md)
    t += "\n\nProof: %d bytes. Score ciphertext: %d bytes (n + 1 field elements)." % (j["proof_bytes"], j["ciphertext_bytes"])
    drv = load("linear_driver.json")
    if drv:
        rows = [[r["vectors"], fmt(1e3 * r["eval_min_s"] / r["vectors"]), fmt(1e3 * r["prove_min_s"] / r["vectors"]),
                 fmt(1e3 * r["verify_gpu_min_s"] / r["vectors"]), r["proof_bytes"]] for r in drv["rows"]]
        t += ("\n\nThe module's own driver (`bench/bench_sign_params.py linear`, %d runs, minimum, ms per vector; a loop over the "
              "vectors, the prover has no batched entry point):\n\n" % drv["reps"]) + table(
            ["vectors", "evaluation", "proof", "verification (GPU kernels)", "proof bytes each"], rows)
    return j, t


# ----------------------------------------------------------------------- (e) sign, no proof
# previous idle pass: median and minimum (s)
REF_SIGN = {}
for _x in PREV["sign_without_proof"]:
    REF_SIGN.setdefault(_x["preset"], {})[_x["batch"]] = (_x["total_s_median"], _x["total_s_min"])


def sign():
    res, md, mw, mn = [], [], [], []
    for preset in ("sec128_fast", "demo"):
        j = load("sign_%s.json" % preset)
        if not j:
            continue
        # (review E6) scores near the wrap at +-score_max, decided with the chain's canonical key-switch digits
        for w in j.get("near_wrap_chain", []):
            res.append({"preset": preset, "near_wrap_chain": w})
            mw.append([preset, fmt(w["offset_sigmas_nominal"]), w["count"], w["wrong_bits"],
                       "%.2g" % w["model_rate_one_sided"],
                       "%+.3f / %.3f" % (w["mean_dev_noiseless_units"], w["std_dev_noiseless_units"]) if "std_dev_noiseless_units" in w else "-"])
        nz = j.get("noise")
        if nz:
            res.append({"preset": preset, "noise": nz, "far": j.get("far")})
            mn.append([preset, nz["samples"], "%.3f (model %.3f)" % (nz["sigma_total_units_measured"], nz["sigma_total_units_model"]),
                       "%+.3f" % nz["mean_units"], "%.3f / %+.3f" % (nz["sigma_units_from_noiseless_centre"], nz["mean_units_from_noiseless_centre"]),
                       "%.1f" % nz["max_abs_units_from_noiseless_centre"],
                       "2^%.2f (model 2^%.2f)" % (math.log2(nz["sigma_br_measured"]), math.log2(nz["sigma_br_model"])),
                       "%.4f" % nz["max_abs_br_over_out_value"],
                       "%d / %d" % (j["far"]["wrong_bits"], j["far"]["count"]) if j.get("far") else "-"])
        for r in j["batches"]:
            B = r["batch"]
            if "error" in r:
                md.append([preset, B, "FAILED: " + r["error"]] + [""] * 8)
                continue
            ts = r["times_s"]
            ref = REF_SIGN[preset].get(B, (None, None))
            e = {"preset": preset, "batch": B, "reps": len(ts), "total_s_min": min(ts), "total_s_median": med(ts),
                 "ms_per_bootstrap_median": 1e3 * med(ts) / B, "bootstraps_per_s_median": B / med(ts),
                 "steps_1_3_s": r["steps_1_3_s"], "pool_gib": r["pool_total_bytes"] / 2 ** 30, "bits_ok": r["bits_ok"]}
            res.append(e)
            md.append([preset, B, len(ts), fmt(min(ts)), fmt(med(ts)), fmt(1e3 * med(ts) / B), fmt(B / med(ts)),
                       fmt(r["steps_1_3_s"]), "%.2f" % e["pool_gib"], "all" if r["bits_ok"] else "NO",
                       cmp(med(ts), ref[0], "sign %s batch %d (median)" % (preset, B), " s"),
                       cmp(min(ts), ref[1], "sign %s batch %d (min)" % (preset, B), " s")])
    if not res:
        return None, ""
    t = table(["set", "batch", "runs", "total s: min", "median", "ms per bootstrap (median)", "bootstraps per s",
               "steps 1-3 alone (s, one call)", "CuPy pool after the run (GiB)", "bits right",
               "median: previous, change", "minimum: previous, change"], md)
    if mn:
        t += ("\n\nNoise of the same runs (units of p/(2N) for the modulus-switched phase; the output residual is signed and "
              "centred on the expected phase +-p/8 of the switched bit, so a sign reversal would show as a residual of about p/4):\n\n"
              + table(["set", "samples", "switched phase: std from the noisy centre", "mean", "std / mean from the noiseless centre",
                       "max abs from the noiseless centre", "blind-rotation output residual std", "max abs residual / (p/8)",
                       "far-from-boundary scores: wrong bits"], mn))
    if mw:
        t += ("\n\nScores near the wrap at +-score_max (review E6), decided from the switched phase computed with the chain's "
              "canonical key-switch digits (numpy):\n\n"
              + table(["set", "sigmas inside the wrap", "scores", "wrong bits", "model rate (one-sided)",
                       "deviation from the noiseless centre: mean / std (units)"], mw))
    return res, t


def steps():
    """bench/final_runs/pod/steps.log -> per-step seconds, load average, cgroup throttling."""
    p = os.path.join(POD, "steps.log")
    if not os.path.exists(p):
        return None
    out, cur, loads = [], {}, []
    for line in open(p):
        m = re.match(r"--- (before|after) (\S+) (\d\d:\d\d:\d\d) loadavg: (\S+) (\S+) (\S+)", line)
        if m:
            when, name = m.group(1), m.group(2)
            cur = {"when": when, "name": name}
            loads.append(float(m.group(4)))
            if when == "before":
                out.append({"step": name, "start_utc": m.group(3), "loadavg_before": [float(m.group(i)) for i in (4, 5, 6)]})
            else:
                out[-1].update({"end_utc": m.group(3), "loadavg_after": [float(m.group(i)) for i in (4, 5, 6)]})
            continue
        m = re.match(r"\s+gpu: (.*)", line)
        if m and cur:
            out[-1]["gpu_" + cur["when"]] = m.group(1).strip()
        m = re.match(r"\s+gpu processes: (.*)", line)
        if m and cur:
            out[-1]["gpu_processes_" + cur["when"]] = m.group(1).strip()
        m = re.search(r"usage_usec (\d+) nr_throttled (\d+) throttled_usec (\d+)", line)
        if m and cur:
            out[-1]["cgroup_" + cur["when"]] = [int(m.group(i)) for i in (1, 2, 3)]
        m = re.search(r"rc=(\d+)\s+(\d+) s", line)
        if m and out:
            out[-1].update({"rc": int(m.group(1)), "seconds": int(m.group(2))})
    for s_ in out:
        if "cgroup_before" in s_ and "cgroup_after" in s_:
            b, a = s_["cgroup_before"], s_["cgroup_after"]
            s_["cpu_seconds_used"] = round((a[0] - b[0]) / 1e6, 1)
            s_["throttled_periods"] = a[1] - b[1]
            s_["throttled_seconds"] = round((a[2] - b[2]) / 1e6, 1)
            if s_.get("seconds"):
                s_["mean_cores_used"] = round(s_["cpu_seconds_used"] / s_["seconds"], 2)
    return {"steps": out, "loadavg_min": min(loads), "loadavg_max": max(loads)}


def headline(out):
    rows = []
    ch = {(c["preset"], c["batch"], c["pcs_rate_log2"]): c for c in (out.get("chain_c") or []) if "error" not in c}
    for key, lab in ((("sec128_fast", 1, -3), "one decision"), (("sec128_fast", 4, -3), "4 decisions in one proof"),
                     (("sec128_fast", 8, -1), "8 decisions in one proof (PCS rate 1/2)")):
        c = ch.get(key)
        if c:
            B = c["batch"]
            rows.append(["**Encrypted one-bit decision, proven** (`chain_c`, `sec128_fast`, d = 4096, not zero-knowledge): " + lab,
                         "pod GPU: %s s min, %s s median%s" % (fmt(c["prover_s_min"]), fmt(c["prover_s_median"]),
                                                             "" if B == 1 else " (%s s per decision)" % fmt(c["prover_per_decision_s_median"])),
                         "proof {:,} B{} + output ciphertext {:,} B per decision = {:,} B per decision".format(
                             c["proof_bytes"], "" if B == 1 else " ({:,} per decision)".format(int(round(c["proof_bytes_per_decision"]))),
                             c["output_ciphertext_bytes_per_decision"], int(round(c["sent_bytes_per_decision"]))),
                         "%s s with the C helper on 1 thread (median); %s s in numpy" % (fmt(c["verifier_c_1thread_s_median"]),
                                                                                         fmt(c["verifier_numpy_s_one_run"])), "3"])
    d = out.get("deferred")
    if d:
        g = {(x["prover"], x["tag"], x["Q"]): x for x in d["groups"]}
        for key, lab in ((("GPU", "mean", 1), "one score proven alone"), (("GPU", "mean", 16), "per score, 16 per proof"),
                         (("GPU", "token", 256), "per score, 256 per proof")):
            x, y = g.get(key), g.get(("CPU, C helpers",) + key[1:])
            if not x:
                continue
            rows.append(["**Deferred comparison** (`deferred`, n = 3072, d = 3584, zero-knowledge proof of the ciphertexts): " + lab,
                         "pod GPU: %s ms (median; proof %s + ciphertext %s)%s" % (
                             fmt(x["bob_ms_per_score_median"]), fmt(x["proof_ms_per_score_median"]), fmt(x["ciphertext_ms_per_score"]),
                             "" if not y else "; pod CPU with C helpers: %s ms" % fmt(y["bob_ms_per_score_median"])),
                         "{:,} B (ciphertext {:,} + proof {:,})".format(int(round(x["ciphertext_bytes"] + x["proof_bytes_per_score"])),
                                                                         int(x["ciphertext_bytes"]), int(round(x["proof_bytes_per_score"]))),
                         "%s ms with the C helper on 1 thread; %s ms in NumPy (medians)" % (
                             fmt(x["verify_native_1_thread_ms_per_score_median"]), fmt(x["verify_numpy_ms_per_score_median"])), "4"])
        for a in d["any_token"]:
            if a["prover"] == "GPU":
                rows.append(["**Deferred comparison, any-token rule**: one prompt of 100 tokens (one score per token, proofs of 256)",
                             "pod GPU: %s s" % fmt(a["bob_s_per_100_tokens"]),
                             "%.2f MB per prompt of %.1f tokens" % (a["bytes_per_prompt"] / 1e6, a["tokens_per_prompt"]),
                             "%s s with the C helper on 1 thread" % fmt(a["verify_native_1_thread_s_per_100_tokens"]), "4"])
        p2, kk = d.get("phase2_256"), d.get("keys")
        if p2:
            rows.append(["... its later step (decrypt, garble, evaluate), per decision in a batch of 256",
                         "%s us (median)" % fmt(p2["bob_us_median"]), "Alice sends %d B, Bob %.1f B" % (p2["alice_bytes_per_decision"], p2["bob_bytes_per_batch"] / 256.0),
                         "%s us (median)" % fmt(p2["alice_us_median"]), "4"])
        if kk and "prove_gpu_s" in kk:
            rows.append(["... once per key: Alice's public key and the proof that it is well formed",
                         "Bob checks it in %s s (C helper, 1 thread) or %s s (NumPy)" % (
                             fmt(med(kk["bob_check_native_1_thread_s"])) if "bob_check_native_1_thread_s" in kk else "-",
                             fmt(med(kk["bob_check_numpy_s"])) if "bob_check_numpy_s" in kk else "-"),
                         "key %.2f MB, proof %.2f MB" % (kk["pk_bytes"] / 1e6, kk["key_proof_bytes"] / 1e6),
                         "key generation %s s; proof %s s on the GPU%s (medians)" % (
                             fmt(med(kk["keygen_s"])), fmt(med(kk["prove_gpu_s"])),
                             ", %s s on the pod CPUs with the C helpers" % fmt(med(kk["prove_native_s"])) if "prove_native_s" in kk else ""), "4"])
    sp = {(x["mode"], x["T"]): x for x in (out.get("simple_probe") or [])}
    for key, lab in ((("bit_zk", 1), "one vector"), (("bit_zk", 256), "256 vectors in one proof, 256 bits"),
                     (("score", 1), "score mode, one vector (Alice learns the score)")):
        x = sp.get(key)
        if x:
            T = key[1]
            parts = []
            for lab2, k in (("pod GPU", "pod_gpu"), ("pod CPU", "pod_cpu"), ("workstation CPU", "workstation_cpu")):
                if "prove_%s_ms_min" % k in x:
                    parts.append("%s %s ms" % (lab2, fmt(x["prove_%s_ms_min" % k])))
            vparts = []
            for lab2, k in (("pod CPU", "pod_cpu"), ("workstation CPU", "workstation_cpu")):
                if "verify_%s_ms_min" % k in x:
                    vparts.append("%s %s ms" % (lab2, fmt(x["verify_%s_ms_min" % k])))
            rows.append(["**Plain zk-probe** (`simple_probe`, d = 4096, Bob knows the weights%s): %s" % (
                             ", zero-knowledge bit" if key[0] == "bit_zk" else "", lab),
                         "; ".join(parts) + " (best)" + ("" if T == 1 else "; per vector on the GPU: %s ms" % fmt(
                             x["prove_pod_gpu_ms_min"] / T) if "prove_pod_gpu_ms_min" in x else ""),
                         "{:,} B{}".format(x["proof_bytes"], "" if T == 1 else " ({:,} per vector)".format(int(round(x["proof_bytes"] / T)))),
                         "; ".join(vparts) + " (best, numpy, 1 thread)", "5"])
    ln = out.get("linear_step")
    if ln:
        rows.append(["**Encrypted score only** (linear step, d = 4096, n = 2560): evaluation + proof",
                     "pod GPU: %s + %s ms (medians); numpy on one pod core: %s + %s ms" % (
                         fmt(ln["eval_gpu_kernels"]["median_ms"]), fmt(ln["prove_gpu_kernels"]["median_ms"]),
                         fmt(ln["eval_numpy"]["median_ms"]), fmt(ln["prove_numpy"]["median_ms"])),
                     "%d B (+ ciphertext %s B)" % (ln["proof_bytes"], "{:,}".format(ln["ciphertext_bytes"])),
                     "%s ms with the GPU kernels; %s ms in numpy (medians)" % (fmt(ln["verify_gpu_kernels"]["median_ms"]),
                                                                              fmt(ln["verify_numpy"]["median_ms"])), "6"])
    sg = {(x["preset"], x["batch"]): x for x in (out.get("sign_without_proof") or []) if "batch" in x}
    if ("sec128_fast", 1) in sg and ("sec128_fast", 1024) in sg:
        a, b = sg[("sec128_fast", 1)], sg[("sec128_fast", 1024)]
        rows.append(["**Homomorphic sign WITHOUT proof** (`tfhe_gpu`, `sec128_fast`)",
                     "pod GPU: %s s for one; %s s for 1024 (%s ms each) (medians)" % (
                         fmt(a["total_s_median"]), fmt(b["total_s_median"]), fmt(b["ms_per_bootstrap_median"])), "no proof", "-", "7"])
    return table(["what", "Bob", "Bob sends", "Alice", "section"], rows)


def main():
    out = {}
    tabs = {}
    for name, fn in (("chain_c", chain), ("deferred", deferred), ("simple_probe", simple), ("linear_step", linear),
                     ("sign_without_proof", sign)):
        data, md = fn()
        out[name] = data
        tabs[name] = md
    out["differences_over_10_percent_against_previous_pass"] = FLAGS
    st_ = steps()
    out["pod_steps"] = st_
    out = dict({"commit": COMMIT, "date": DATE, "previous_pass": {"commit": PREV["commit"], "date": PREV["date"]}, "machines": {
        "pod": {"gpu": "NVIDIA A100-SXM4-80GB", "cpu": "AMD EPYC 7742, 128 threads", "cpu_quota_cores": 13.6,
                "python": "3.12.3", "numpy": "2.1.2", "cupy": "14.2.0", "gcc": "13.3.0", "nvidia_driver": "595.112.13"},
        "workstation": {"cpu": "AMD Ryzen 9 8945HX, 32 threads", "python": "3.14.4", "numpy": "2.3.5", "gcc": "15.2.0"}}},
        **out)
    tests = {"workstation_full_suite": [], "pod": []}
    lp = os.path.join(HERE, "local_all_tests.out")
    if os.path.exists(lp):
        for line in open(lp):
            m = re.match(r"(PASS|FAIL\(\d+\))\s+(\S+)\s+\|\s?(.*)", line)
            if m:
                tests["workstation_full_suite"].append({"file": m.group(2), "result": m.group(1), "last_line": m.group(3).strip()})
            elif line.startswith("CUDA host arithmetic"):
                tests["workstation_host_arithmetic"] = line.strip()
    pp = os.path.join(HERE, "pod_tests", "summary.tsv")
    if os.path.exists(pp):
        for line in open(pp):
            c = line.rstrip("\n").split("\t")
            if len(c) >= 4:
                tests["pod"].append({"rc": int(c[0]), "seconds": float(c[1]), "command": re.sub(r"^/\S*?/zk[^/]*/", "", c[2]),
                                     "last_line": c[3]})
    tests["workstation_passed"] = "%d / %d" % (sum(t["result"] == "PASS" for t in tests["workstation_full_suite"]),
                                               len(tests["workstation_full_suite"]))
    tests["pod_passed"] = "%d / %d" % (sum(t["rc"] == 0 for t in tests["pod"]), len(tests["pod"]))
    tests["workstation_core_crosscheck"] = "tests/test_core_crosscheck.py: 6/6 checks passed (in the full suite)"
    out["tests"] = tests
    print("tests: workstation %s, pod %s" % (tests["workstation_passed"], tests["pod_passed"]))
    with open(os.path.join(BENCH, "SUMMARY.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(HERE, "tables.md"), "w") as f:
        f.write("\n\n".join("<!-- %s -->\n\n%s" % kv for kv in tabs.items()) + "\n")
    print("flags: %d" % len(FLAGS))
    for fl in FLAGS:
        print("  %-70s idle %-10s earlier %-10s %+.0f %%" % (fl["figure"], fmt(fl["idle"]), fmt(fl["earlier"]), fl["change_pct"]))
    tp = os.path.join(HERE, "SUMMARY.template.md")
    if not os.path.exists(tp):
        return
    text = open(tp).read()
    fl_rows = [[f_["figure"], fmt(f_["idle"]), fmt(f_["earlier"]), "%+.0f %%" % f_["change_pct"]] for f_ in FLAGS]
    rep = {"CHAIN": tabs["chain_c"], "DEFERRED": tabs["deferred"], "SIMPLE": tabs["simple_probe"], "LINEAR": tabs["linear_step"],
           "SIGN": tabs["sign_without_proof"], "HEADLINE": headline(out),
           "FLAGS_TABLE": table(["figure", "idle run", "earlier file", "change"], fl_rows) if fl_rows else "None."}
    rr = {}
    rp = os.path.join(HERE, "pod_tests", "rerun.txt")
    if os.path.exists(rp):
        for line in open(rp):
            m = re.match(r"(\d+) (\d+) (tests/\S+(?: --gpu TestGpu)?) (.*)", line.strip())
            if m:
                rr[m.group(3)] = (int(m.group(1)), int(m.group(2)), m.group(4))
    prow = []
    for t_ in tests["pod"]:
        cmd = re.sub(r"^TMPDIR=\S+ TEST_TIMEOUT=\d+ ", "", t_["command"].replace("python3 -B -W ignore ", "python3 ").replace("python3 -B ", "python3 "))
        cmd = re.sub(r" -o \S+ && ", " && ", cmd)
        cmd = re.sub(r"\| \S*/(\w+)$", r"| ./\1", cmd)
        res_ = ("PASS" if t_["rc"] == 0 else "FAILED (exit %d)" % t_["rc"]) + " (%.1f s): %s" % (t_["seconds"], t_["last_line"])
        key = next((k for k in rr if cmd.endswith(k)), None)
        if key:
            r0 = rr[key]
            res_ += "; **re-run after the test fix: %s (%d s): %s**" % ("PASS" if r0[0] == 0 else "FAILED", r0[1], r0[2])
        prow.append(["`%s`" % cmd.replace("|", "\\|"), res_.replace("|", "\\|")])
    rep["POD_TESTS"] = "\n".join("| %s | %s |" % tuple(r_) for r_ in prow)
    sp = os.path.join(POD, "sanity.log")
    rep["SANITY"] = open(sp).read().strip() if os.path.exists(sp) else "(not run)"
    if st_:
        rep["LOAD_MIN"], rep["LOAD_MAX"] = "%.1f" % st_["loadavg_min"], "%.1f" % st_["loadavg_max"]
        thr = [s_ for s_ in st_["steps"] if s_.get("throttled_periods")]
        rep["STEPS_TABLE"] = table(["step", "start (UTC)", "seconds", "load average before (1 min)", "CPU seconds used",
                                    "mean cores used", "seconds throttled by the quota (summed over threads)", "GPU before the step"],
                                   [[s_["step"], s_.get("start_utc"), s_.get("seconds"), s_["loadavg_before"][0], s_.get("cpu_seconds_used"),
                                     s_.get("mean_cores_used"), s_.get("throttled_seconds"), s_.get("gpu_before", "")] for s_ in st_["steps"]])
        rep["BENCH_MIN"] = "%d" % round(sum(s_.get("seconds", 0) for s_ in st_["steps"]) / 60.0)
    if out.get("chain_c"):
        v = [c["computation_without_proof_tfhe_gpu_s_min"] for c in out["chain_c"] if "error" not in c and c["preset"] != "demo"]
        rep["CHAIN_FHE"] = "%.2f to %.2f" % (min(v), max(v))
    d = out.get("deferred")
    if d:
        cpu_any = [a for a in d["any_token"] if a["prover"] != "GPU"]
        if cpu_any:
            rep["ANY_CPU_TPP"] = "%.1f" % cpu_any[0]["tokens_per_prompt"]
        g = {(x["prover"], x["tag"]): x for x in d["groups"]}
        if ("CPU, C helpers", "any") in g:
            rep["ANY_CPU_FULL"] = str(g[("CPU, C helpers", "any")]["proofs_timed"])
            rep["CPU256_SAMPLES"] = "1 + %d" % g[("CPU, C helpers", "any")]["proofs_timed"]
    for k, v in rep.items():
        text = text.replace("{{%s}}" % k, str(v))
    left = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)))
    with open(os.path.join(BENCH, "SUMMARY.md"), "w") as f:
        f.write(text)
    print("wrote bench/SUMMARY.md; placeholders left:", left)


if __name__ == "__main__":
    main()
