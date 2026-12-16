"""Measurements for named parameter sets of the sign bootstrap, on the GPU.

Run on a GPU machine from the repository root (PYTHONPATH = repository root):

    python bench/bench_sign_params.py sign --preset sec128 --out bench/raw/sign_sec128.json
    python bench/bench_sign_params.py linear --n 2560,2048 --out bench/raw/linear.json

`sign` does, for one preset of zkprobe/threshold/params.py (SIGN_PRESETS):
  1. key generation (numpy, one core): time and key sizes;
  2. validation: encrypted scores far from the decision boundaries (every bit must be
     right), scores at chosen distances from the boundary (empirical error rate against
     the prediction of params.sign_noise_model), and the three noise terms measured
     with Alice's secret keys (key-switch noise, total noise of the modulus-switched
     phase, blind-rotation output noise).  Deviations of the switched phase are reported from
     both the noisy centre (realised input noise removed) and the noiseless centre; the output
     residual is signed and centred on the expected phase +-p/8 of the switched bit (a sign
     reversal is not hidden); scores at chosen distances INSIDE the wrap-around at
     +-score_max are decided with the chain's canonical key-switch digits (numpy);
  3. bit-identity of the GPU output with the numpy reference on a few ciphertexts;
  4. batch timings of tfhe_gpu.eval_sign_batch_gpu (numpy ciphertexts in, numpy
     ciphertexts out: key switch + modulus switch + blind rotation + extraction),
     warm, mean of --reps runs, with the size of the CuPy memory pool.

`linear` times the encrypted linear step (gpu.eval_probe_gpu + gpu.prove_probe_gpu, the
kernel mode measured in bench/prover_gpu.md) for one activation vector and for loops
over several vectors (the prover has no batched entry point).

The GPU is shared: the CuPy pool is capped (--mem-gib, default 12).
"""
import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zkprobe.threshold import _gl as gl                        # noqa: E402
from zkprobe.threshold import params as sp                     # noqa: E402
from zkprobe.threshold import tfhe, tfhe_gpu                   # noqa: E402
from zkprobe.threshold._gl import P                            # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def machine():
    import cupy as cp
    dev = cp.cuda.Device(0)
    try:
        import subprocess
        name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        load = open("/proc/loadavg").read().split()[:3]
        quota = open("/sys/fs/cgroup/cpu.max").read().strip()
    except Exception:
        name, load, quota = "?", [], "?"
    return {"gpu": name, "cupy": cp.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "loadavg": load, "cpu_quota": quota,
            "device_mem_total": int(dev.mem_info[1]), "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


def sync():
    import cupy as cp
    cp.cuda.get_current_stream().synchronize()


def other_gpu_load():
    """GPU utilisation (%) and memory of the OTHER processes, sampled while this process
    is idle: a rough indicator of contention on a shared GPU."""
    import subprocess
    try:
        time.sleep(1.5)
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip().splitlines()
        others = sum(int(x.split(",")[1]) for x in apps if int(x.split(",")[0]) != os.getpid())
        return {"gpu_util_percent_before": int(util), "other_processes_mib": others}
    except Exception:
        return {}


# ----------------------------------------------------------------------------- inputs

def encrypt_scores(S_big, scores, params, rng, noise_std):
    """LWE(Delta*s + e) under the ternary key S_big, e a rounded Gaussian of std noise_std.
    Returns (list of LweCt, int list e)."""
    B = len(scores)
    A = gl.uniform(rng, (B, params.n))
    e = np.rint(rng.normal(0.0, noise_std, size=B)).astype(np.int64)
    dots = tfhe._dot_small(A, S_big)
    cts = []
    for k in range(B):
        b = (int(dots[k]) + params.delta * int(scores[k]) + int(e[k])) % P
        cts.append(tfhe.LweCt(A[k], np.uint64(b)))
    return cts, [int(x) for x in e]


def _centred_mod_p(v):
    """v modulo p, as the representative in (-p/2, p/2]."""
    v %= P
    return v - P if v > P // 2 else v


def ideal_units(score, e, params, score_max):
    """Exact phase after step 1, in modulus-switch units p/(2N) (float), before any
    key-switch noise or rounding: (kappa*(Delta*s + e) + shift) * 2N / p."""
    ph = params.kappa(score_max) * (params.delta * int(score) + int(e)) + params.shift(score_max)
    return ph * (2 * params.N) / P


def small_phases(key, a_t, b_t, N):
    """m~ = b~ - <a~, s_small> mod 2N for a batch."""
    s = np.asarray(key.s_small, dtype=np.int64)
    return (np.asarray(b_t, dtype=np.int64) - a_t @ s) % (2 * N)


def boundary_offset_score(units, params, score_max, sign):
    """Integer score whose ideal scaled phase is `units` modulus-switch units away from
    the decision boundary (score -1/2) on the side `sign` (+1: bit should be 1)."""
    per_score = params.kappa(score_max) * params.delta * (2 * params.N) / P    # units per score
    k = int(round(units / per_score))
    return k if sign > 0 else -1 - k


# ----------------------------------------------------------------------------- sign

def run_sign(args):
    import cupy as cp
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=int(args.mem_gib * 2 ** 30))
    params = sp.sign_preset(args.preset)
    N, n_s = params.N, params.n_s
    score_max = args.score_max
    rng = np.random.default_rng(args.seed)
    res = {"preset": args.preset, "machine": machine(), "score_max": score_max,
           "params": {k: (getattr(params, k)) for k in
                      ("n", "delta_log2", "n_s", "N", "bsk_base_log2", "bsk_levels", "sigma_bsk",
                       "ks_base_log2", "ks_levels", "sigma_ks", "out_scale_div", "center_rounding")},
           "mem_cap_gib": args.mem_gib, "input_noise_std": args.input_noise}
    log("preset", args.preset, res["params"])

    # ---- 1. keys
    S_big = rng.integers(-1, 2, size=params.n, dtype=np.int8)
    t = time.perf_counter()
    key, evk = tfhe.keygen(S_big, params, rng)
    t_keygen = time.perf_counter() - t
    t = time.perf_counter()
    gk = tfhe_gpu.prepare_keys(evk)
    sync()
    t_upload = time.perf_counter() - t
    h = int(np.sum(key.s_small))
    res["keys"] = {
        "keygen_numpy_s": t_keygen, "upload_s": t_upload, "bsk_ordering": gk.ordering,
        "bsk_bytes": int(evk.bsk.nbytes),
        "ksk_bytes_field_elements": int(evk.ksk_lo.shape[0] * evk.ksk_lo.shape[1] * 8),
        "ksk_bytes_in_memory": int(evk.ksk_lo.nbytes + evk.ksk_hi.nbytes),
        "ksk_rows": int(evk.ksk_lo.shape[0]), "small_key_hamming_weight": h,
        "gpu_pool_after_upload_bytes": int(pool.total_bytes()),
    }
    log("keygen %.1f s, upload %.1f s, BSK %.0f MB, KSK %.0f MB (field elements), ordering: %s" % (
        t_keygen, t_upload, evk.bsk.nbytes / 1e6, res["keys"]["ksk_bytes_field_elements"] / 1e6, gk.ordering))

    model = sp.sign_noise_model(params, input_noise_std=args.input_noise, score_max=score_max,
                                hamming_weight=h)
    res["model"] = model
    sig = model["sigma_total_units"]
    log("model: rounding %.2f, key switch %.2f, input %.3f -> total %.2f units of p/(2N); "
        "blind rotation output noise 2^%.1f" % (model["sigma_round_units"], model["sigma_ks_units"],
                                                model["sigma_in_units"], sig, math.log2(model["sigma_br"])))

    def bootstrap(cts, chunk=args.chunk):
        outs, a_all, b_all = [], [], []
        for lo in range(0, len(cts), chunk):
            part = cts[lo:lo + chunk]
            a_t, b_t = tfhe_gpu.prepare_small_batch(part, evk, gk, params, score_max)
            acc = cp.asnumpy(tfhe_gpu.blind_rotate_batch(a_t, b_t, gk))
            outs.extend(tfhe.sample_extract(acc[k]) for k in range(len(part)))
            a_all.append(a_t)
            b_all.extend(b_t)
        return outs, np.concatenate(a_all), b_all

    def analyse(scores, es, outs, a_t, b_t):
        want = np.array([1 if s >= 0 else 0 for s in scores])
        phases = np.array([tfhe.decrypt_phase(key, o) for o in outs], dtype=object)
        got = np.array([1 if ph > 0 else 0 for ph in phases])
        m = small_phases(key, a_t, b_t, N)
        # (review E6) deviations from BOTH centres: the noisy one (includes the realised input
        # noise e, i.e. key switch + rounding only) and the noiseless one (everything)
        ideal = np.array([ideal_units(s, e, params, score_max) for s, e in zip(scores, es)])
        ideal0 = np.array([ideal_units(s, 0, params, score_max) for s in scores])
        dev = (m - ideal + N) % (2 * N) - N                      # units, centred, from the noisy centre
        dev0 = (m - ideal0 + N) % (2 * N) - N                    # units, centred, from the noiseless centre
        pred = (m < N).astype(int)                               # bit implied by the switched phase
        # signed, centred output residual from the EXPECTED phase of the switched bit (+-p/8):
        # a sign reversal shows up as a residual of about -+p/4, not hidden by abs()
        exp_ph = np.where(pred == 1, params.out_value, -params.out_value)
        # (follow-up review E6/F13) circular difference modulo p, centred in (-p/2, p/2]: a raw
        # difference of a phase near -p/2 and +p/8 would read -5p/8 instead of +3p/8
        br = np.array([float(_centred_mod_p(int(ph) - int(x))) for ph, x in zip(phases, exp_ph)])
        dev_groups.append(dev0)
        return want, got, dev, pred, br

    dev_groups = []

    def near_wrap_chain(k_sig, count):
        """(review E6) scores k_sig sigma inside the WRAP boundary at +-score_max, decided with the
        chain's canonical key-switch decomposition (zkprobe.chain_c.witness), numpy: the switched
        phase m~ decides the bit (the output noise is measured separately above)."""
        from zkprobe.chain_c import witness as cw
        per_score = params.kappa(score_max) * params.delta * (2 * N) / P
        from zkprobe.threshold import params as tparams
        out = {"offset_sigmas_nominal": k_sig, "count": 0, "wrong_bits": 0, "dev_noiseless": [],
               # (follow-up review F13) a production score_max passes the wrap guard; a run with
               # an unguarded score_max is a deliberate stress test and is labelled as such
               "score_max_passes_wrap_guard": bool(tparams.wrap_guard(
                   params, score_max, score_max - 1, 0)[0]),   # every score the bench draws, no input noise
               "actual_distance_units": [], "clamped_to_score_range": 0}
        for j in range(count):
            sign = 1 if j % 2 == 0 else -1
            # +: distance N - pos(s) = k_sig sigma;  -: distance N + pos(s) = k_sig sigma
            target = (N - k_sig * sig) / per_score - 0.5
            sc = int(math.floor(target)) if sign > 0 else -int(math.floor(target)) - 1
            if sc >= score_max or sc < -score_max:          # clamp instead of dropping the target
                sc = score_max - 1 if sign > 0 else -score_max
                out["clamped_to_score_range"] += 1
            out["actual_distance_units"].append(tparams.boundary_distances(params, score_max, sc)["to_wrap"])
            ct, e = encrypt_scores(S_big, [sc], params, rng, args.input_noise)
            scaled, _ = tfhe.scale_and_shift(ct[0], params, score_max)
            a_t, b_t = tfhe.mod_switch(cw.key_switch_ref(scaled, evk), N)
            m = int(small_phases(key, np.asarray(a_t)[None, :], [b_t], N)[0])
            ideal0 = ideal_units(sc, 0, params, score_max)
            out["count"] += 1
            out["wrong_bits"] += int((1 if m < N else 0) != (1 if sc >= 0 else 0))
            out["dev_noiseless"].append(float((m - ideal0 + N) % (2 * N) - N))
        d0 = np.array(out.pop("dev_noiseless"))
        dist = out.pop("actual_distance_units")
        out["available"] = bool(out["count"])               # an empty bin is reported as unavailable
        if d0.size:
            out.update(mean_dev_noiseless_units=float(d0.mean()), std_dev_noiseless_units=float(d0.std()))
        if dist:
            out.update(actual_distance_units_min=min(dist), actual_distance_units_max=max(dist),
                       actual_distance_sigmas_min=min(dist) / sig, actual_distance_sigmas_max=max(dist) / sig)
        out["model_rate_one_sided"] = 0.5 * math.erfc(k_sig / math.sqrt(2))
        return out

    # ---- 2a. far from the boundaries: every bit must be right
    band_units = args.far_sigmas * sig
    lo_s = boundary_offset_score(band_units, params, score_max, +1)
    hi_s = score_max - 1 - lo_s
    mags = rng.integers(lo_s, hi_s, size=args.far)
    signs = rng.integers(0, 2, size=args.far) * 2 - 1
    far_scores = [int(m) if sg > 0 else -1 - int(m) for m, sg in zip(mags, signs)]
    cts, es = encrypt_scores(S_big, far_scores, params, rng, args.input_noise)
    t = time.perf_counter()
    outs, a_t, b_t = bootstrap(cts)
    t_far = time.perf_counter() - t
    want, got, dev, pred, br = analyse(far_scores, es, outs, a_t, b_t)
    all_dev, all_br = [dev], [br]
    res["far"] = {"count": args.far, "excluded_band_sigmas": args.far_sigmas,
                  "excluded_band_fraction_of_score_max": lo_s / score_max,
                  "wrong_bits": int(np.sum(want != got)),
                  "bit_differs_from_switched_phase": int(np.sum(got != pred)),
                  "seconds": t_far}
    log("far sample: %d scores with |s + 1/2| >= %.3f%% of score_max (and as far from +-score_max): "
        "%d wrong bits, %d outputs not matching the switched phase (%.1f s)" % (
            args.far, 100 * lo_s / score_max, res["far"]["wrong_bits"],
            res["far"]["bit_differs_from_switched_phase"], t_far))
    keep_cts = cts                                               # reused for the timings

    # ---- 2b. near the boundary: error rate against the model
    near = []
    for k_sig in [float(x) for x in args.near_sigmas.split(",") if x]:
        scores = [boundary_offset_score(k_sig * sig, params, score_max, +1 if j % 2 == 0 else -1)
                  for j in range(args.near)]
        cts2, es2 = encrypt_scores(S_big, scores, params, rng, args.input_noise)
        outs, a_t, b_t = bootstrap(cts2)
        want, got, dev, pred, br = analyse(scores, es2, outs, a_t, b_t)
        all_dev.append(dev)
        all_br.append(br)
        wrong = int(np.sum(want != got))
        # exact offset of these scores from the boundary, in units
        off = abs(ideal_units(scores[0], 0, params, score_max) + 0.5)        # shift has -1/2 unit
        expect = 0.5 * math.erfc(off / (sig * math.sqrt(2)))
        near.append({"offset_sigmas_nominal": k_sig, "offset_units": off,
                     "offset_fraction_of_score_max": abs(scores[0] + 0.5) / score_max,
                     "count": args.near, "wrong_bits": wrong, "rate": wrong / args.near,
                     "model_rate": expect, "bit_differs_from_switched_phase": int(np.sum(got != pred))})
        log("near: offset %.2f sigma = %.2f units = %.4f%% of score_max: %d / %d wrong (model %.4f)" % (
            k_sig, off, 100 * abs(scores[0] + 0.5) / score_max, wrong, args.near, expect))
    res["near"] = near
    # ---- 2b'. near the WRAP boundary (review E6), chain decomposition, numpy
    res["near_wrap_chain"] = [near_wrap_chain(k, args.near_wrap) for k in
                              [float(x) for x in args.near_wrap_sigmas.split(",") if x]] if args.near_wrap else []
    for row in res["near_wrap_chain"]:
        if not row["available"]:
            log("near wrap (chain digits): %.1f sigma nominal: no samples (unavailable)" % row["offset_sigmas_nominal"])
            continue
        log("near wrap (chain digits): %.1f sigma nominal, actual %.2f..%.2f sigma (%s score_max): %d / %d wrong "
            "(model one-sided %.4f)" % (
                row["offset_sigmas_nominal"], row["actual_distance_sigmas_min"], row["actual_distance_sigmas_max"],
                "guarded" if row["score_max_passes_wrap_guard"] else "UNGUARDED stress-test",
                row["wrong_bits"], row["count"], row["model_rate_one_sided"]))

    res["kappa"] = params.kappa(score_max)
    res["circle_fraction_used"] = params.kappa(score_max) * params.delta * score_max / (P / 2)

    dev = np.concatenate(all_dev)
    br = np.concatenate(all_br)
    res["noise_groups"] = [{"samples": int(d.size), "mean_units": float(d.mean()), "std_units": float(d.std()),
                            "mean_units_noiseless_centre": float(d0.mean()), "std_units_noiseless_centre": float(d0.std())}
                           for d, d0 in zip(all_dev, dev_groups)]
    dev0 = np.concatenate(dev_groups)
    res["noise"] = {
        "samples": int(dev.size),
        "sigma_total_units_measured": float(dev.std()), "mean_units": float(dev.mean()),
        "sigma_units_from_noiseless_centre": float(dev0.std()), "mean_units_from_noiseless_centre": float(dev0.mean()),
        "max_abs_units_from_noiseless_centre": float(np.abs(dev0).max()),
        "output_residual": "signed, centred modulo p, from the expected phase +-p/8 of the switched bit",
        "labels": {"*_from_noiseless_centre (dev0)": "TOTAL decision noise: key switch + rounding + realised input noise",
                   "sigma_total_units_measured, mean_units, max_abs_units (dev)":
                       "key switch + rounding only (the centre already includes the realised input noise)"},
        "max_abs_units": float(np.abs(dev).max()),
        "sigma_total_units_model": sig,
        "sigma_br_measured": float(br.std()), "sigma_br_model": model["sigma_br"],
        "max_abs_br": float(np.abs(br).max()), "out_value": float(params.out_value),
        "max_abs_br_over_out_value": float(np.abs(br).max() / params.out_value),
    }
    log("measured total noise of the switched phase: %.3f units (model %.3f), mean %.3f, max %.1f; "
        "blind-rotation output noise 2^%.2f (model 2^%.2f), max |noise| / (p/8) = %.4f" % (
            dev.std(), sig, dev.mean(), np.abs(dev).max(), math.log2(br.std()),
            math.log2(model["sigma_br"]), np.abs(br).max() / params.out_value))

    # ---- 2c. key-switch noise alone (numpy key switch, Alice's keys)
    ks = []
    for ct in keep_cts[:args.ks_samples]:
        scaled, _ = tfhe.scale_and_shift(ct, params, score_max)
        sw = tfhe.key_switch(scaled, evk)
        ks.append(tfhe.centred(tfhe.lwe_phase(sw, key.s_small) - tfhe.lwe_phase(scaled, S_big)))
    ks = np.array([float(x) for x in ks])
    if len(ks):
        res["noise"].update({"ks_samples": len(ks), "sigma_ks_noise_measured": float(ks.std()),
                             "sigma_ks_noise_model": model["sigma_ks_noise"],
                             "mean_ks_units": float(ks.mean() * 2 * N / P),
                             "sigma_ks_units_measured": float(ks.std() * 2 * N / P)})
        log("key-switch noise: 2^%.2f measured on %d ciphertexts (model 2^%.2f) = %.3f units, mean %+.3f units" % (
            math.log2(ks.std()), len(ks), math.log2(model["sigma_ks_noise"]), ks.std() * 2 * N / P,
            ks.mean() * 2 * N / P))

    # ---- 3. bit-identity with numpy
    same = []
    t = time.perf_counter()
    for ct in keep_cts[:args.numpy_check]:
        ref = tfhe.eval_sign(ct, evk, params, score_max)
        o = tfhe_gpu.eval_sign_gpu(ct, evk, params, score_max)
        same.append(bool(np.array_equal(o.a, ref.a) and int(o.b) == int(ref.b)))
    t_np = (time.perf_counter() - t)
    res["numpy_identity"] = {"count": len(same), "identical": int(sum(same))}
    log("GPU output bit-identical to numpy on %d / %d ciphertexts" % (sum(same), len(same)))
    if args.numpy_check:
        t = time.perf_counter()
        tfhe.eval_sign(keep_cts[0], evk, params, score_max)
        res["numpy_eval_sign_s"] = time.perf_counter() - t
        log("numpy eval_sign: %.2f s (one run, one core, shared CPU)" % res["numpy_eval_sign_s"])

    # ---- 4. batch timings
    rows = []
    keys_bytes = int(pool.used_bytes())
    for B in [int(x) for x in args.batches.split(",") if x]:
        cts_b = [keep_cts[k % len(keep_cts)] for k in range(B)]
        row = {"batch": B}
        row.update(other_gpu_load())
        try:
            pool.free_all_blocks()
            tfhe_gpu.eval_sign_batch_gpu(cts_b, evk, params, score_max)        # warm-up at this size
            sync()
            ts = []
            for _ in range(args.reps):
                sync()
                t = time.perf_counter()
                out = tfhe_gpu.eval_sign_batch_gpu(cts_b, evk, params, score_max)
                sync()
                ts.append(time.perf_counter() - t)
            bits_ok = all(tfhe.decrypt_bit(key, o) == (1 if far_scores[k % len(keep_cts)] >= 0 else 0)
                          for k, o in enumerate(out))
            # steps 1-3 alone (CPU, with the two int64 matrix products on the GPU)
            t = time.perf_counter()
            tfhe_gpu.prepare_small_batch(cts_b, evk, gk, params, score_max)
            sync()
            steps123 = time.perf_counter() - t
            prof, t_prof = {}, 0.0
            if B in (1, 256, 1024):                 # per-phase profile (synchronised, slower)
                t = time.perf_counter()
                tfhe_gpu.eval_sign_batch_gpu(cts_b, evk, params, score_max, prof=prof)
                t_prof = time.perf_counter() - t
            row.update({"times_s": ts, "mean_s": float(np.mean(ts)), "min_s": float(np.min(ts)),
                        "max_s": float(np.max(ts)), "ms_per_bootstrap": 1e3 * float(np.mean(ts)) / B,
                        "bootstraps_per_s": B / float(np.mean(ts)),
                        "pool_total_bytes": int(pool.total_bytes()), "keys_bytes_on_gpu": keys_bytes,
                        "bits_ok": bool(bits_ok), "profiled_total_s": t_prof,
                        "steps_1_3_s": steps123, "profile": prof,
                        "loadavg": open("/proc/loadavg").read().split()[:3]})
            log("batch %5d: mean %.3f s (min %.3f, max %.3f) = %.2f ms each, %.1f per s, pool %.2f GiB, "
                "steps 1-3 %.3f s, bits ok %s, other GPU load before: %s%% / %s MiB" % (
                    B, row["mean_s"], row["min_s"], row["max_s"],
                    row["ms_per_bootstrap"], row["bootstraps_per_s"],
                    pool.total_bytes() / 2 ** 30, steps123, bits_ok,
                    row.get("gpu_util_percent_before"), row.get("other_processes_mib")))
        except cp.cuda.memory.OutOfMemoryError as exc:
            row["error"] = "exceeds the %.1f GiB pool cap: %s" % (args.mem_gib, str(exc)[:120])
            log("batch %5d: %s" % (B, row["error"]))
        rows.append(row)
        with open(args.out, "w") as fh:
            json.dump(dict(res, batches=rows), fh, indent=1, default=float)
    res["batches"] = rows
    res["machine_end"] = machine()
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log("wrote", args.out)


# ----------------------------------------------------------------------------- linear step

def run_linear(args):
    import cupy as cp
    from zkprobe import gpu, lwe
    from zkprobe.field import to_np
    from zkprobe.transcript import Transcript
    cp.get_default_memory_pool().set_limit(size=int(args.mem_gib * 2 ** 30))
    rng = np.random.default_rng(args.seed)
    d = args.d
    rows = []
    res = {"machine": machine(), "d": d, "reps": args.reps, "rows": rows}
    for n in [int(x) for x in args.n.split(",")]:
        A = rng.integers(0, P, size=(d, n), dtype=np.uint64)
        b = rng.integers(0, P, size=d, dtype=np.uint64)
        pc = lwe.ProbeCiphertext(seed=b"bench", b=b, d=d, n=n, delta_bits=30)
        A_dev, b_dev = gpu.to_device(A), gpu.to_device(b)
        tag = b"bench"
        for B in [int(x) for x in args.batches.split(",")]:
            X = rng.integers(-128, 128, size=(B, d)).astype(np.int64)
            X_dev = cp.asarray(X)

            def evals():
                return [gpu.eval_probe_gpu(A_dev, b_dev, X_dev[k]) for k in range(B)]

            def proofs(cts):
                return [gpu.prove_probe_gpu(pc, A_dev, X_dev[k], cts[k], Transcript(tag)) for k in range(B)]

            def verifies(cts, prs):
                return [gpu._verify_probe_gpu_nocontext(pc, A_dev, cts[k], prs[k][0], Transcript(tag)) for k in range(B)]

            cts = evals()
            prs = proofs(cts)
            verifies(cts, prs)
            gpu.synchronize()                                         # warm
            te, tp, tv = [], [], []
            for _ in range(args.reps):
                gpu.synchronize()
                t = time.perf_counter()
                cts = evals()
                gpu.synchronize()
                te.append(time.perf_counter() - t)
                t = time.perf_counter()
                prs = proofs(cts)
                gpu.synchronize()
                tp.append(time.perf_counter() - t)
                t = time.perf_counter()
                verifies(cts, prs)
                gpu.synchronize()
                tv.append(time.perf_counter() - t)
            # one numpy cross-check per (n, B): the CPU evaluator agrees on vector 0
            ref = lwe.eval_probe(A, b, X[0])
            ok = bool(np.array_equal(to_np(cts[0][0]), ref[0]) and int(to_np(cts[0][1])) == int(ref[1]))
            row = {"d": d, "n": n, "vectors": B, "eval_mean_s": float(np.mean(te)), "eval_min_s": float(np.min(te)),
                   "prove_mean_s": float(np.mean(tp)), "prove_min_s": float(np.min(tp)),
                   "verify_gpu_mean_s": float(np.mean(tv)), "verify_gpu_min_s": float(np.min(tv)),
                   "proof_bytes": int(prs[0][0].size_bytes), "eval_matches_numpy": ok,
                   "A_bytes": int(A.nbytes)}
            rows.append(row)
            log("d=%d n=%d vectors=%d: eval %.2f ms, prove %.2f ms, verify (GPU) %.2f ms per vector "
                "(means of %d runs; totals %.3f / %.3f / %.3f s); proof %d bytes; numpy agrees: %s" % (
                    d, n, B, 1e3 * row["eval_mean_s"] / B, 1e3 * row["prove_mean_s"] / B,
                    1e3 * row["verify_gpu_mean_s"] / B, args.reps, row["eval_mean_s"], row["prove_mean_s"],
                    row["verify_gpu_mean_s"], row["proof_bytes"], ok))
        del A_dev, b_dev
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sign")
    s.add_argument("--preset", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--score-max", type=int, default=4096 * 127 * 128,
                   help="public score bound (default: d = 4096, |w| <= 127, |x| <= 128)")
    s.add_argument("--input-noise", type=float, default=3.2 * 128 * 64,
                   help="std of the input ciphertext noise (default: sigma 3.2 times the largest "
                        "norm of a d = 4096 vector of 8-bit activations)")
    s.add_argument("--far", type=int, default=2048)
    s.add_argument("--far-sigmas", type=float, default=8.0)
    s.add_argument("--near", type=int, default=256)
    s.add_argument("--near-sigmas", default="0,0.5,1,1.5,2,3,4,5,6")
    s.add_argument("--near-wrap", type=int, default=64, help="scores per offset near +-score_max (0: skip)")
    s.add_argument("--near-wrap-sigmas", default="0,1,2,4,8")
    s.add_argument("--ks-samples", type=int, default=256)
    s.add_argument("--numpy-check", type=int, default=2)
    s.add_argument("--batches", default="1,4,16,64,256,1024,4096")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--chunk", type=int, default=1024)
    s.add_argument("--mem-gib", type=float, default=12.0)
    s.add_argument("--seed", type=int, default=128)
    ln = sub.add_parser("linear")
    ln.add_argument("--n", default="2560")
    ln.add_argument("--d", type=int, default=4096)
    ln.add_argument("--batches", default="1,16,64,256")
    ln.add_argument("--reps", type=int, default=3)
    ln.add_argument("--mem-gib", type=float, default=12.0)
    ln.add_argument("--seed", type=int, default=128)
    ln.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "sign":
        run_sign(args)
    else:
        run_linear(args)


if __name__ == "__main__":
    main()
