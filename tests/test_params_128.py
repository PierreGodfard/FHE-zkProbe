"""Named 128-bit parameter sets: consistency checks and the noise model against numpy.

Plain script (python3 tests/test_params_128.py), CPU only, a few seconds.

 1. Every set of SIGN_PRESETS / SIGN_PRESET_INFO is well formed: exact gadgets, the shape
    the GPU code needs, the matching probe-ciphertext preset, estimator figures >= 128 bits
    for the sec128 sets (the figures themselves come from bench/params_128.json and are
    not recomputed here), an output-noise failure probability below 2^-100.
 2. sign_noise_model is checked against the numpy bootstrap on scaled-down parameters with
    the gadgets of the 128-bit sets (the full-size check is on the GPU:
    bench/bench_sign_params.py, results in bench/params_128.md).
 3. The probe presets "sec128" and "sec128-wide": budget and a decryption at the worst case.
"""
import io
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zkprobe import lwe                                                  # noqa: E402
from zkprobe.threshold import _gl as gl                                  # noqa: E402
from zkprobe.threshold import params as sp                               # noqa: E402
from zkprobe.threshold import tfhe                                       # noqa: E402
from zkprobe.threshold._gl import P                                      # noqa: E402
from zkprobe.threshold.params import SignParams                          # noqa: E402


def check_presets():
    assert set(sp.SIGN_PRESETS) == set(sp.SIGN_PRESET_INFO)
    for name in sp.SIGN_PRESETS:
        prm, info = sp.sign_preset(name), sp.SIGN_PRESET_INFO[name]
        assert prm.bsk_base_log2 * prm.bsk_levels >= 64 and prm.ks_base_log2 * prm.ks_levels >= 64
        assert 0 < prm.bsk_base_log2 * (prm.bsk_levels - 1) < 63          # tfhe_gpu.blind_rotate_batch
        assert prm.N & (prm.N - 1) == 0
        lp = lwe.preset(info["lwe_preset"])
        assert (lp.n, lp.delta_bits) == (prm.n, prm.delta_log2), name
        assert info["bits"] == min(info[k][0] for k in ("probe", "small", "ring"))
        m = sp.sign_noise_model(prm, input_noise_std=lp.sigma * 8192, score_max=4096 * 127 * 128)
        assert m["sigma_in_units"] < 1e-6
        if name.startswith("sec128"):
            assert info["bits"] >= 128, name
            assert prm.n_s & (prm.n_s - 1) == 0                           # no padding in the proof
            assert m["log2_br_failure"] < -100, (name, m["log2_br_failure"])
            assert m["sigma_ks_units"] < 1.0
        b = m["bands_fraction_of_score_max"]
        assert b["2^-20"] < b["2^-40"] < b["2^-64"] < b["2^-128"] < 0.1
        print("  %-12s %.1f bits  sigma %.2f units = %.3f%% of score_max  band(2^-40) %.2f%%  "
              "output margin %.1f sigma" % (name, info["bits"], m["sigma_total_units"],
                                            100 * m["sigma_total_fraction_of_score_max"],
                                            100 * b["2^-40"], m["out_margin_sigmas"]))
    assert sp.sign_preset("demo") == SignParams()                          # defaults untouched
    d = sp.sign_noise_model(SignParams())
    assert abs(d["sigma_round_units"] - 4.628) < 1e-3
    # the reason for 11 levels at N = 1024: the demo gadget with sigma_bsk = 2^41 fails
    bad = sp.sign_noise_model(SignParams(n=2560, n_s=1024, N=1024, sigma_bsk=float(1 << 41),
                                         ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 42)))
    assert bad["out_margin_sigmas"] < 4 and bad["log2_br_failure"] > -15
    # the reason for the base-2^4 key switch: the demo gadget with sigma_ks = 2^42
    wide = sp.sign_noise_model(SignParams(n=2560, n_s=1024, N=2048, sigma_bsk=float(1 << 22),
                                          sigma_ks=float(1 << 42)))
    assert wide["sigma_ks_units"] > 10
    try:
        sp.sign_preset("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown preset accepted")
    print("[ok] presets are consistent")


def check_digit_moments(rng):
    for base, levels in ((8, 8), (4, 16), (6, 11), (16, 4)):
        x = gl.uniform(rng, (20000,))
        d = tfhe.signed_decompose(x, base, levels).astype(np.float64)
        got = (d * d).mean(axis=0)
        want = np.array(sp.digit_second_moments(base, levels))
        assert np.all(np.abs(got - want) <= 0.05 * want + 0.05), (base, levels, got, want)
    print("[ok] digit second moments of the exact signed decomposition")


def check_model(rng, name, prm, count, score_max=1 << 20):
    """Measure the three noise terms with the numpy bootstrap and compare with the model."""
    S_big = rng.integers(-1, 2, size=prm.n, dtype=np.int8)
    key, evk = tfhe.keygen(S_big, prm, rng)
    h = int(key.s_small.sum())
    m = sp.sign_noise_model(prm, input_noise_std=1000.0, score_max=score_max, hamming_weight=h)
    unit = P / (2 * prm.N)
    kappa, N = prm.kappa(score_max), prm.N
    per_score = kappa * prm.delta * 2 * N / P                      # units per score
    far = int(8 * m["sigma_total_units"] / per_score) + 1
    assert far < score_max // 4, "parameters too noisy for this test"
    dev, ks, br, wrong = [], [], [], 0
    for _ in range(count):
        s = int(rng.integers(far, score_max - far)) * (1 if rng.integers(2) else -1)
        a = gl.uniform(rng, (prm.n,))
        e = int(round(rng.normal(0, 1000.0)))
        ct = tfhe.LweCt(a, np.uint64((int(tfhe._dot_small(a, S_big)) + prm.delta * s + e) % P))
        scaled, _ = tfhe.scale_and_shift(ct, prm, score_max)
        sw = tfhe.key_switch(scaled, evk)
        ks.append(tfhe.centred(tfhe.lwe_phase(sw, key.s_small) - tfhe.lwe_phase(scaled, S_big)))
        a_t, b_t = tfhe.mod_switch(sw, N)
        mt = (b_t - int(a_t[key.s_small == 1].sum())) % (2 * N)
        ideal = (kappa * (prm.delta * s + e) + prm.shift(score_max)) * (2 * N) / P
        dev.append((mt - ideal + N) % (2 * N) - N)
        out = tfhe.sample_extract(tfhe.blind_rotate(a_t, b_t, evk))
        ph = tfhe.decrypt_phase(key, out)
        br.append(abs(ph) - prm.out_value)
        wrong += (1 if ph > 0 else 0) != (1 if s >= 0 else 0)
    dev, ks, br = np.array(dev, float), np.array(ks, float), np.array(br, float)
    tol = 4.0 / math.sqrt(2 * count)                               # 4 standard errors of a std
    r_tot = dev.std() / m["sigma_total_units"]
    r_ks = ks.std() / m["sigma_ks_noise"]
    r_br = br.std() / m["sigma_br"]
    print("  %-22s total %.2f units (model %.2f, ks part %.2f)  ks 2^%.2f (2^%.2f)  out 2^%.2f (2^%.2f)"
          "  wrong beyond 8 sigma: %d / %d" % (name, dev.std(), m["sigma_total_units"], m["sigma_ks_units"],
                                               math.log2(ks.std()), math.log2(m["sigma_ks_noise"]),
                                               math.log2(br.std()), math.log2(m["sigma_br"]), wrong, count))
    assert wrong == 0
    assert abs(r_tot - 1) < tol and abs(r_ks - 1) < tol and abs(r_br - 1) < tol, (r_tot, r_ks, r_br, tol)
    assert np.abs(br).max() < prm.out_value / 2
    return unit


def check_lwe_presets(rng):
    st, s128 = lwe.preset("standard"), lwe.preset("sec128")
    assert (s128.n, s128.sigma, s128.delta_bits) == (st.n, st.sigma, st.delta_bits) == (2560, 3.2, 30)
    assert lwe.PRESET_ESTIMATOR["sec128"][0] >= 128 and lwe.PRESET_ESTIMATOR["sec128-wide"][0] >= 128
    assert lwe.PRESET_ESTIMATOR["demo"][0] < 64
    for name in ("sec128", "sec128-wide"):
        assert "secur" in lwe.PRESETS[name].__doc__.lower()
        assert lwe.describe_budget(name, d=4096, act_bits=8, file=io.StringIO())["ok"]
    assert lwe.integer_bounds(4096, s128, act_bits=8, T=51, T_max=51)["ok"]
    assert not lwe.integer_bounds(4096, s128, act_bits=8, T=52, T_max=52)["ok"]
    wide = lwe.preset("sec128-wide")
    assert not lwe.describe_budget("sec128-wide", d=4096, act_bits=8, T_max=2, file=io.StringIO())["ok"]
    assert not lwe.describe_budget("sec128-wide", d=8192, act_bits=8, file=io.StringIO())["ok"]
    # worst-case decryption with the wide noise at a reduced d (same per-coordinate bounds)
    d = 256
    S = lwe.keygen(rng, wide)
    A = lwe.expand_matrix(b"t-wide", d, wide.n)
    for w, x in ((np.full(d, 127), np.full(d, -128)), (rng.integers(-127, 128, d), rng.integers(-128, 128, d))):
        pc = lwe.encrypt_probe(w, S, b"t-wide", wide, rng, A=A)
        ct = lwe.eval_probe(A, pc.b, x.astype(np.int64))
        assert lwe.decrypt_score(S, ct, wide) == int(np.dot(w.astype(object), x.astype(object)))
    print("[ok] probe presets sec128 / sec128-wide")


def check_wrap_guard(rng):
    """Review finding C1: the second decision boundary (the wrap-around at +-score_max)."""
    S = 4096 * 128 * 127                                     # worst-case score at d = 4096
    for name in ("sec128", "sec128_fast", "sec128_lean"):
        prm = sp.sign_preset(name)
        D = sp.boundary_distances(prm, S, S)
        want = 0.1249841 if prm.N == 2048 else 0.0624921
        assert abs(D["to_wrap"] - want) < 1e-6, (name, D)   # the review's 0.1249841 units (N = 2048)
        noise = 4096 * 128 * lwe.LweParams().error_bound
        assert not sp.wrap_guard(prm, S, S, noise)[0]
        G = sp.guarded_score_max(prm, S, noise)
        ok, det = sp.wrap_guard(prm, G, S, noise)
        assert ok and det["to_wrap_units"] >= det["required_units"] and G <= 1.08 * S, (name, G / S, det)
        e = sp.decision_error_bound(prm, G, S, noise)
        assert e["mode"] == "worst-digit" and e["log2_p_wrap"] <= -40, e
        assert e["log2_total"] >= max(e["log2_p_threshold"], e["log2_p_wrap"], e["log2_p_output"]), e
        t = sp.decision_error_bound(prm, G, S, noise, worst_digits=False)
        assert t["mode"] == "typical" and t["log2_p_output"] < e["log2_p_output"], (t, e)
        assert sp.decision_sigma_bound(prm) > sp.sign_noise_model(prm)["sigma_total_units"]
    check_guard_review_f08_f09()
    # the wrap boundary is real: a toy bootstrap at a score ~0 units from the wrap is wrong
    # about half the time, and right with a guarded score_max
    prm = SignParams(n=64, n_s=16, N=64, ks_base_log2=4, ks_levels=16)
    S_big = rng.integers(-1, 2, size=prm.n, dtype=np.int8)
    key, evk = tfhe.keygen(S_big, prm, rng)
    bound = 64 * 128 * 127
    tight = None
    for cand in range(bound, bound + 4096):                  # a score_max putting +bound at the wrap
        if abs(sp.boundary_distances(prm, cand, bound)["to_wrap"]) < 0.25:
            tight = cand
            break
    assert tight is not None
    G = sp.guarded_score_max(prm, bound, 64 * 128 * 20)

    def wrong(score_max, trials=48):
        bad = 0
        for _ in range(trials):
            a = gl.uniform(rng, (prm.n,))
            ct = tfhe.LweCt(a, np.uint64((int(tfhe._dot_small(a, S_big)) + prm.delta * bound) % P))
            bad += tfhe.decrypt_bit(key, tfhe.eval_sign(ct, evk, prm, score_max)) != 1
        return bad
    w_tight, w_guard = wrong(tight), wrong(G)
    assert 8 <= w_tight <= 40 and w_guard == 0, (w_tight, w_guard)
    print("[ok] wrap guard: review figure 0.1249841 reproduced; toy score at the wrap wrong %d/48, "
          "guarded 0/48" % w_tight)


def check_guard_review_f08_f09():
    """Follow-up review F08 (the guard must use the configured shift) and F09 (the error routine
    must not mix modes, must not underflow to 0, must count both output tails)."""
    import dataclasses
    fast = sp.sign_preset("sec128_fast")
    unc = dataclasses.replace(fast, center_rounding=False)
    S, b, e_in = 59240928, 57221120, 9011200                  # the review's uncentered example
    ok_c, det_c = sp.wrap_guard(fast, S, b, e_in)
    ok_u, det_u = sp.wrap_guard(unc, S, b, e_in)
    assert ok_c and abs(det_c["to_wrap_units"] - 69.826154) < 1e-5, det_c
    assert not ok_u and abs(det_u["to_wrap_units"] - 69.326154) < 1e-5, det_u   # half a bin less
    # distances follow the actual shift: centered vs uncentered differ by exactly 1/2 unit
    for s in (b, 0, -1, -b):
        dc, du = sp.boundary_distances(fast, S, s), sp.boundary_distances(unc, S, s)
        sg = 1 if s >= 0 else -1                            # the uncentered cut favours s >= 0
        assert abs((du["to_threshold"] - dc["to_threshold"]) - 0.5 * sg) < 1e-6, (s, dc, du)
        assert abs((dc["to_wrap"] - du["to_wrap"]) - 0.5 * sg) < 1e-6, (s, dc, du)
    # the scores 0 and -1 are within about half a score step of the threshold: no guard there
    st = fast.kappa(S) * fast.delta / float(sp._unit(fast))
    for s in (0, -1):
        assert abs(sp.boundary_distances(fast, S, s)["to_threshold"] - st / 2) < 1e-6
    # F09: no zero total, consistent modes, both output tails
    e = sp.decision_error_bound(fast, 68934760, 68934760 // 2, 10485760)
    assert e["mode"] == "worst-digit" and e["log2_total"] < -1000 and e["log2_total"] > -float("inf"), e
    lean = sp.sign_preset("sec128_lean")
    w = sp.decision_error_bound(lean, 71400904, 71400904 // 2, 10485760)
    t = sp.decision_error_bound(lean, 71400904, 71400904 // 2, 10485760, worst_digits=False)
    assert -40 < w["log2_p_output"] < -30 and t["log2_p_output"] < -100, (w, t)
    assert abs(sp.output_sigma_bound(lean, False) - sp.sign_noise_model(lean)["sigma_br"]) < 1e-6 * sp.sign_noise_model(lean)["sigma_br"]
    try:
        sp.wrap_guard(fast, S, b, -1)
        raise AssertionError("negative input noise accepted")
    except ValueError:
        pass
    # F13: the benchmark's output residual is a circular difference modulo p
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bench_sign_params", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench", "bench_sign_params.py"))
    bsp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bsp)
    ph, ex = -(P // 2) + 5, P // 8                          # phase near -p/2, expected +p/8
    assert bsp._centred_mod_p(ph - ex) == ph - ex + P and bsp._centred_mod_p(ph - ex) > 0
    assert bsp._centred_mod_p(-3) == -3 and bsp._centred_mod_p(P + 7) == 7
    print("[ok] guard uses the configured shift (uncentered 69.326154 < 69.822168 refused); "
          "error figure: worst-digit lean output 2^%.2f, typical 2^%.1f" % (w["log2_p_output"], t["log2_p_output"]))


def main():
    quick = "--quick" in sys.argv
    rng = np.random.default_rng(128)
    check_presets()
    check_digit_moments(rng)
    count = 60 if quick else 160
    # scaled-down sets with the gadgets of the 128-bit presets (dimensions divided by 16 or 8,
    # noise chosen so that the key-switch and output noises are visible)
    check_model(rng, "small, sec128 gadgets",
                SignParams(n=160, n_s=64, N=128, bsk_base_log2=8, bsk_levels=8, sigma_bsk=float(1 << 40),
                           ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 47)), count)
    check_model(rng, "small, fast gadgets",
                SignParams(n=160, n_s=64, N=128, bsk_base_log2=16, bsk_levels=4, sigma_bsk=float(1 << 32),
                           ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 47)), count)
    check_model(rng, "small, lean gadgets",
                SignParams(n=160, n_s=64, N=128, bsk_base_log2=6, bsk_levels=11, sigma_bsk=float(1 << 42),
                           ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 47)), count)
    print("[ok] sign_noise_model agrees with the numpy bootstrap (within 4 standard errors)")
    check_lwe_presets(rng)
    check_wrap_guard(rng)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
