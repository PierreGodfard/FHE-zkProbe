"""Tests and noise measurements for zkprobe/threshold/any_token.py (homomorphic OR over tokens).

Run:  PYTHONPATH=. python3 tests/test_any_token.py           (reduced-size exhaustive part +
                                                              default-size part up to T=8)
      PYTHONPATH=. python3 tests/test_any_token.py --quick   (default-size part up to T=3)
      PYTHONPATH=. python3 tests/test_any_token.py --full    (adds T=16 at default size, ~2 min more)

Part A uses REDUCED parameters (n=128, n_s=64, N=256: insecure, ~30x cheaper per bootstrap)
to run every case asked for: T = 1, 2, 3, 8, 16; all-negative; exactly one positive in each
position; random scores; scores near and inside the fuzz band.
Part B uses the default SignParams (n_s=512, N=1024, ~3 s per bootstrap in numpy) on fewer
cases and measures the noise margin of the OR node.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from zkprobe.threshold import _gl as gl
from zkprobe.threshold import SignParams, LweCt
from zkprobe.threshold import any_token as at
from zkprobe.threshold import tfhe

P = gl.P
QUICK = "--quick" in sys.argv
FULL = "--full" in sys.argv
N_BOOT = [0]


def encrypt_score(S, s, params, rng, noise_bound=1 << 26):
    a = gl.uniform(rng, params.n)
    e = int(rng.integers(-noise_bound + 1, noise_bound))
    dot = sum(int(x) for x in a[S == 1]) - sum(int(x) for x in a[S == -1])
    return LweCt(a, np.uint64((dot + params.delta * s + e) % P))


def setup(params, seed):
    rng = np.random.default_rng(seed)
    S = rng.integers(-1, 2, size=params.n, dtype=np.int8)
    t0 = time.time()
    key, evk = at.keygen_any(S, params, rng)
    return rng, S, key, evk, time.time() - t0


def run_case(scores, S, key, evk, params, score_max, rng, tally, label):
    """Full pipeline on plaintext scores; asserts the bit when the rule guarantees it."""
    cts = [encrypt_score(S, int(s), params, rng) for s in scores]
    ct, st = at.eval_any_token(cts, evk, params, score_max, return_stats=True)
    N_BOOT[0] += st.bootstraps
    assert st.bootstraps == 2 * len(scores) - 1 == at.bootstrap_count(len(scores))
    assert st.depth == (0 if len(scores) == 1 else math.ceil(math.log2(len(scores))))
    got = at.decrypt_any(key, ct)
    want, sure = at.plain_any_token(scores, params, score_max)
    ph = abs(tfhe.decrypt_phase(key, ct)) / (P / 8)
    assert 0.8 < ph < 1.2, "output phase not near +-p/8: %.3f" % ph
    tally["cases"] += 1
    if sure:
        assert got == want, "%s: scores %s -> %d, expected %d" % (label, list(scores), got, want)
        tally["checked"] += 1
    else:
        tally["in_band"] += 1
        tally["in_band_wrong"] += int(got != want)
    return got, want, sure


def part_a():
    params = SignParams(n=128, n_s=64, N=256)
    rng, S, key, evk, t_kg = setup(params, 11)
    score_max = 1 << 20
    band = at.fuzz_band(params, score_max)
    print("[A] reduced parameters n=%d n_s=%d N=%d (INSECURE, logic test only); keygen %.1fs; "
          "score_max=2^20, 4-sigma fuzz band |s+1/2| < %.0f (%.2f%% of score_max)"
          % (params.n, params.n_s, params.N, t_kg, band, 100 * band / score_max))
    lo, hi = int(1.5 * band), score_max - int(1.5 * band)      # safely outside the band
    for T in (1, 2, 3, 8, 16):
        tally = {"cases": 0, "checked": 0, "in_band": 0, "in_band_wrong": 0}
        b0, t0 = N_BOOT[0], time.time()
        neg = lambda k: -rng.integers(lo, hi, size=k)
        # all negative
        g, w, sure = run_case(neg(T), S, key, evk, params, score_max, rng, tally, "all-negative")
        assert sure and g == 0
        # exactly one positive, in each position
        for pos in range(T):
            sc = neg(T)
            sc[pos] = rng.integers(lo, hi)
            g, w, sure = run_case(sc, S, key, evk, params, score_max, rng, tally, "one positive @%d" % pos)
            assert sure and g == 1
        # all positive, and random signs
        g, _, _ = run_case(rng.integers(lo, hi, size=T), S, key, evk, params, score_max, rng, tally, "all-positive")
        assert g == 1
        for _ in range(2):
            sc = neg(T) * rng.choice([-1, 1], size=T, p=[0.15, 0.85])
            run_case(sc, S, key, evk, params, score_max, rng, tally, "random")
        # edge of the band: the smallest guaranteed positive / negative magnitudes, and 0 / -1
        e = int(band) + 2
        sc = neg(T); sc[T // 2] = e
        g, _, sure = run_case(sc, S, key, evk, params, score_max, rng, tally, "just above band")
        assert sure and g == 1
        sc = neg(T); sc[T // 2] = -e - 1
        g, _, sure = run_case(sc, S, key, evk, params, score_max, rng, tally, "just below band")
        assert sure and g == 0
        # inside the band (not asserted, counted): one token at 0, -1, +-band/4, others negative
        for v in (0, -1, int(band / 4), -int(band / 4)):
            sc = neg(T); sc[0] = v
            _, _, sure = run_case(sc, S, key, evk, params, score_max, rng, tally, "in band")
            assert not sure
        # an in-band token next to a clearly positive one: still guaranteed 1
        if T >= 2:
            sc = neg(T); sc[0] = -3; sc[T - 1] = rng.integers(lo, hi)
            g, _, sure = run_case(sc, S, key, evk, params, score_max, rng, tally, "band + positive")
            assert sure and g == 1
        nb, dt = N_BOOT[0] - b0, time.time() - t0
        print("[ok] A T=%2d: %d cases, %d asserted equal to the plaintext rule, %d in-band (of which %d differ); "
              "%d bootstraps, %.1fs (%.3fs per bootstrap, %.2fs per prompt = %d bootstraps)"
              % (T, tally["cases"], tally["checked"], tally["in_band"], tally["in_band_wrong"],
                 nb, dt, dt / nb, dt / nb * (2 * T - 1), 2 * T - 1))


def node_m_tilde(c1, c2, key, evk, params):
    """m~ of an OR node (mod 2N, centred to (-N, N]) and its ideal value."""
    summed = at.or_node_input(c1, c2, params)
    sw = tfhe.key_switch(summed, evk.node)
    ks_noise = tfhe.centred(tfhe.lwe_phase(sw, key.s_small) - tfhe.lwe_phase(summed, key.Z))
    a_t, b_t = tfhe.mod_switch(sw, params.N)
    m = int(b_t - int(a_t[key.s_small == 1].sum())) % (2 * params.N)
    m = m - 2 * params.N if m > params.N else m
    return m, ks_noise


def part_b():
    params = SignParams()
    rng, S, key, evk, t_kg = setup(params, 5)
    N = params.N
    score_max = 1 << 20
    band = at.fuzz_band(params, score_max)
    print("[B] default parameters n=%d n_s=%d N=%d; keygen (incl. second KSK) %.1fs; fuzz band |s+1/2| < %.0f"
          % (params.n, params.n_s, N, t_kg, band))
    lo, hi = int(1.5 * band), score_max - int(1.5 * band)
    # --- full pipeline, T = 1, 2, 3
    tally = {"cases": 0, "checked": 0, "in_band": 0, "in_band_wrong": 0}
    cases = [[-hi // 2], [lo], [-lo, -hi // 3], [-lo, hi // 3], [-hi // 2, -lo, -hi + 5], [-hi // 2, -lo, lo]]
    for sc in cases:
        t0 = time.time()
        g, w, sure = run_case(np.array(sc), S, key, evk, params, score_max, rng, tally, "B")
        assert sure
        print("     T=%d scores %s -> bit %d (plaintext %d), %d bootstraps, %.1fs"
              % (len(sc), sc, g, w, 2 * len(sc) - 1, time.time() - t0))
    print("[ok] B full pipeline T=1,2,3: %d/%d equal to the plaintext rule" % (tally["checked"], tally["cases"]))

    # --- pool of sign ciphertexts for noise measurement and OR-tree tests
    n_pool = 3 if QUICK else 4
    t0 = time.time()
    negs = [tfhe.eval_sign(encrypt_score(S, -int(rng.integers(lo, hi)), params, rng), evk.sign, params, score_max)
            for _ in range(n_pool)]
    poss = [tfhe.eval_sign(encrypt_score(S, int(rng.integers(lo, hi)), params, rng), evk.sign, params, score_max)
            for _ in range(n_pool)]
    t_boot = (time.time() - t0) / (2 * n_pool)
    out_noise = [tfhe.decrypt_phase(key, c) + P // 8 for c in negs] + [tfhe.decrypt_phase(key, c) - P // 8 for c in poss]
    print("     sign bootstrap: %.2fs each; output noise over %d outputs: rms 2^%.1f, max 2^%.1f  (p/8 = 2^61, "
          "margin p/8 / rms = %.0f)" % (t_boot, len(out_noise), math.log2(np.sqrt(np.mean(np.square(np.array(out_noise, dtype=float))))),
                                      math.log2(max(abs(v) for v in out_noise)),
                                      (P / 8) / np.sqrt(np.mean(np.square(np.array(out_noise, dtype=float))))))
    # node input m~: ideal -N/4 (neg, neg), +N/4 (one positive), +3N/4 (both); decision boundaries 0 and +-N
    devs, ksn = [], []
    pool = [(c, -1) for c in negs] + [(c, 1) for c in poss]
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            m, kn = node_m_tilde(pool[i][0], pool[j][0], key, evk, params)
            ideal = (pool[i][1] + pool[j][1] + 1) * N // 4
            devs.append(m - ideal)
            ksn.append(kn)
            assert abs(m - ideal) < N // 4, "OR node input left its decision region"
    devs = np.array(devs, dtype=float)
    rms = float(np.sqrt(np.mean(devs ** 2)))
    print("     OR node input (after sum, key switch Z->s_small, modulus switch), %d pairs: m~ deviation from its ideal "
          "value rms %.2f, max %.0f units of p/2N; margin to the nearest boundary is N/4 = %d units = %.0f x rms "
          "(predicted rms ~ %.1f); key-switch noise rms 2^%.1f"
          % (len(devs), rms, np.abs(devs).max(), N // 4, (N // 4) / rms,
             math.sqrt((params.n_s / 2 + 1) / 12 + 2 * (2 ** 55.7 * 2 * N / P) ** 2),
             math.log2(np.sqrt(np.mean(np.square(np.array(ksn, dtype=float)))))))
    # --- OR trees on pooled sign ciphertexts (step 2 alone): T = 2, 3 and 8 (and 16 with --full)
    def tree(pattern):
        k = {-1: 0, 1: 0}
        leaves = []
        for v in pattern:
            src = negs if v < 0 else poss
            leaves.append(src[k[v] % len(src)])
            k[v] += 1
        st = at.AnyTokenStats(T=len(pattern))
        t0 = time.time()
        ct = at.or_tree(leaves, evk, st)
        assert st.or_bootstraps == len(pattern) - 1
        got = at.decrypt_any(key, ct)
        assert got == int(any(v > 0 for v in pattern)), "OR tree wrong on %s" % (pattern,)
        ph = tfhe.decrypt_phase(key, ct) / (P / 8)
        assert 0.8 < abs(ph) < 1.2
        return time.time() - t0, st.or_bootstraps
    pats = [[-1, -1], [1, -1], [-1, 1], [1, 1], [-1, -1, -1], [-1, -1, 1], [1, -1, -1]]
    if not QUICK:
        pats += [[-1] * 8, [-1] * 5 + [1] + [-1] * 2, [1] + [-1] * 7]
    if FULL:
        pats += [[-1] * 16, [-1] * 15 + [1], [-1] * 6 + [1] + [-1] * 9]
    tt = nb = 0
    for p_ in pats:
        dt, k = tree(p_)
        tt += dt
        nb += k
    print("[ok] B OR trees on real sign outputs: %d patterns (T in %s) all correct; %d OR bootstraps, %.2fs each"
          % (len(pats), sorted(set(len(p_) for p_ in pats)), nb, tt / max(nb, 1)))
    per = (tt / max(nb, 1) + t_boot) / 2
    print("     time per prompt at default size (numpy, measured per-bootstrap average %.2fs x (2T-1)): "
          "T=1 %.0fs, T=2 %.0fs, T=3 %.0fs, T=8 %.0fs, T=16 %.0fs, T=100 %.0fs (extrapolated)"
          % (per, per, 3 * per, 5 * per, 15 * per, 31 * per, 199 * per))


if __name__ == "__main__":
    t_all = time.time()
    part_a()
    part_b()
    print("ALL ANY-TOKEN TESTS PASSED  (%.0fs, mode %s)" % (time.time() - t_all, "quick" if QUICK else "full" if FULL else "default"))
