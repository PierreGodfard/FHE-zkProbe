"""Tests and measurements for the sign bootstrap (zkprobe/threshold).

Run:  python3 tests/test_threshold.py        (plain script, no pytest needed; ~2 min)
      python3 tests/test_threshold.py --quick (fewer bootstraps / trials)
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from zkprobe.threshold import _gl as gl
from zkprobe.threshold import (SignParams, LweCt, keygen, eval_sign, decrypt_bit,
                               decrypt_phase, prepare_small)
from zkprobe.threshold.tfhe import signed_decompose, centred

P = gl.P
QUICK = "--quick" in sys.argv


def check_field_and_ntt(rng):
    a = gl.uniform(rng, 3000)
    b = gl.uniform(rng, 3000)
    a[:5] = [0, P - 1, P - 1, 1, (1 << 32) - 1]
    b[:5] = [P - 1, P - 1, 1, 0, (1 << 32) + 1]
    for got, f in ((gl.mul(a, b), lambda u, v: u * v), (gl.add(a, b), lambda u, v: u + v),
                   (gl.sub(a, b), lambda u, v: u - v)):
        assert all(int(x) == f(int(u), int(v)) % P for x, u, v in zip(got, a, b))
    assert int(gl.sum_mod(a)) == sum(int(x) for x in a) % P
    assert all((int(x) + int(y)) % P == 0 for x, y in zip(gl.neg(a), a))
    N = 32
    ntt = gl.NegacyclicNTT(N)
    f = gl.uniform(rng, N)
    g = gl.uniform(rng, N)
    ref = [0] * N
    for i in range(N):
        for j in range(N):
            v = int(f[i]) * int(g[j])
            if i + j >= N:
                ref[i + j - N] -= v
            else:
                ref[i + j] += v
    got = ntt.inv(gl.mul(ntt.fwd(f), ntt.fwd(g)))
    assert [int(x) for x in got] == [x % P for x in ref], "negacyclic NTT product"
    big = gl.NegacyclicNTT(1024)
    h = gl.uniform(rng, (3, 1024))
    assert np.array_equal(big.inv(big.fwd(h)), h)
    for k in (0, 5, N, N + 7, -3, 2 * N - 1):
        xk = np.zeros(N, dtype=np.uint64)
        kk = k % (2 * N)
        xk[kk % N] = 1 if kk < N else P - 1
        assert np.array_equal(ntt.inv(gl.mul(ntt.fwd(f), ntt.fwd(xk))), gl.negacyclic_rotate(f, k))
    # exact signed decomposition, including the extreme centred values
    x = gl.uniform(rng, 2000)
    x[:4] = [0, P - 1, (P - 1) // 2, (P + 1) // 2]
    for B, L in ((8, 8), (16, 4), (22, 3)):
        d = signed_decompose(x, B, L)
        rec = [sum(int(d[i, j]) << (B * j) for j in range(L)) % P for i in range(len(x))]
        assert rec == [int(v) for v in x]
        assert d.min() >= -(1 << (B - 1)) and d.max() <= (1 << (B - 1))
        assert d[:, :-1].max() < (1 << (B - 1))
    print("[ok] field arithmetic, negacyclic NTT, rotation, signed decomposition")


def encrypt_score(S, s, params, rng, noise_bound=1 << 26):
    """Input ciphertext as produced by the probe step: phase = Delta*s + e, |e| < 2^26."""
    a = gl.uniform(rng, params.n)
    e = int(rng.integers(-noise_bound + 1, noise_bound))
    dot = sum(int(x) for x in a[S == 1]) - sum(int(x) for x in a[S == -1])
    return LweCt(a, np.uint64((dot + params.delta * s + e) % P)), e


def small_phase(key, a_t, b_t, N):
    """m~ = b~ - <a~, s_small> mod 2N."""
    return int(b_t - int(a_t[key.s_small == 1].sum())) % (2 * N)


def main():
    rng = np.random.default_rng(20261215)
    check_field_and_ntt(rng)
    params = SignParams()
    N, n_s = params.N, params.n_s
    print(f"params: n={params.n} n_s={n_s} N={N} bsk base 2^{params.bsk_base_log2} x{params.bsk_levels} "
          f"ks base 2^{params.ks_base_log2} x{params.ks_levels} "
          f"sigma_bsk=2^{math.log2(params.sigma_bsk):.0f} sigma_ks=2^{math.log2(params.sigma_ks):.0f}")
    S = rng.integers(-1, 2, size=params.n, dtype=np.int8)
    t0 = time.time()
    key, evk = keygen(S, params, rng)
    print(f"keygen: {time.time() - t0:.2f} s   bsk {evk.bsk.nbytes / 2**20:.0f} MiB, "
          f"ksk {evk.ksk_lo.nbytes / 2**20:.0f} MiB (as field elements)")

    # ---------------------------------------------------------------- correctness
    cases = [(0, 8), (1, 8), (-1, 8), (7, 8), (-8, 8)]
    # scores spread over several orders of magnitude, both signs, with the natural
    # worst-case bound score_max = 2^28: |s| from 4% of score_max up to 96%.
    smax = 1 << 28
    n_rand = 8 if QUICK else 16
    for i in range(n_rand):
        mag = int(smax * 0.04 * (0.96 / 0.04) ** (i / (n_rand - 1)))
        cases.append((mag if i % 2 == 0 else -mag, smax))
    # absolute magnitudes over many decades, each with a tight power-of-two bound
    for e in (3, 6, 10, 14, 18, 22, 26, 30):
        if QUICK and e % 4:
            continue
        bound = 1 << e
        mag = int(rng.integers(bound // 4, bound - bound // 16))
        cases.append((mag if rng.integers(2) else -mag, bound))
    times, noises, fails = [], [], 0
    for s, bound in cases:
        ct, _ = encrypt_score(S, s, params, rng)
        t0 = time.time()
        out = eval_sign(ct, evk, params, bound)
        times.append(time.time() - t0)
        ph = decrypt_phase(key, out)
        bit = decrypt_bit(key, out)
        noise = abs(ph) - params.out_value
        noises.append(noise)
        # the blind rotation must reproduce exactly the sign of the mod-switched phase
        a_t, b_t = prepare_small(ct, evk, params, bound)
        pred = 1 if small_phase(key, a_t, b_t, N) < N else 0
        ok = bit == (1 if s >= 0 else 0) and bit == pred and out.a.shape == (N,)
        fails += not ok
        print(f"  s={s:>11d} score_max=2^{bound.bit_length() - 1:<2d} bit={bit} "
              f"phase/p={ph / P:+.5f} noise=2^{math.log2(abs(noise) + 1):.1f} "
              f"{'ok' if ok else 'FAIL'}")
    assert fails == 0, f"{fails} wrong bits"
    nz = np.array(noises, dtype=np.float64)
    print(f"[ok] {len(cases)} bootstraps, all bits correct "
          f"({sum(1 for s, _ in cases if s >= 0)} non-negative, {sum(1 for s, _ in cases if s < 0)} negative)")
    print(f"time per bootstrap: mean {np.mean(times):.2f} s, min {np.min(times):.2f} s (numpy, 1 core)")
    print(f"output noise (phase -+ p/8): rms 2^{math.log2(np.sqrt(np.mean(nz ** 2))):.1f}, "
          f"max 2^{math.log2(np.max(np.abs(nz))):.1f}; margin p/8 = 2^{math.log2(P / 8):.1f}")
    assert np.max(np.abs(nz)) < P / 64

    # ---------------------------------------------------------------- trace
    ct, _ = encrypt_score(S, -12345, params, rng)
    out, tr = eval_sign(ct, evk, params, 1 << 16, return_trace=True)
    assert decrypt_bit(key, out) == 0
    assert len(tr.ext_digits) == n_s and len(tr.acc_inputs) == n_s
    Bg, L = params.bsk_base_log2, params.bsk_levels
    for i in (0, 1, n_s // 2, n_s - 1):
        acc = tr.acc_inputs[i]
        diff = gl.sub(gl.negacyclic_rotate(acc, int(tr.a_tilde[i])), acc)
        d = tr.ext_digits[i].astype(np.int64)                  # (2, L, N)
        assert np.abs(d).max() <= 1 << (Bg - 1)
        rec = np.zeros_like(diff)
        for j in range(L):
            rec = gl.add(rec, gl.mul(gl.from_signed(d[:, j, :]), np.uint64(pow(2, Bg * j, P))))
        assert np.array_equal(rec, diff)
    print(f"[ok] trace: {len(tr.ext_digits)} external products, digit polys recompose exactly, "
          f"|digit| <= 2^{Bg - 1}")

    # ---------------------------------------------------------------- fuzz band
    # Steps 1-3 only (cheap); the test above checks that the bootstrap output bit is
    # exactly the sign of the mod-switched phase m~, so this predicts the decision bit.
    # score_max = 2^20 makes kappa = 8191 so kappa*Delta*score_max = 0.99988 * p/2 (tight:
    # the wrap-around side is exercised). With score_max = 2^28, kappa = 31 is a coarse
    # integer and leaves an accidental 3% guard band at +-score_max.
    smax = 1 << 20
    kappa = params.kappa(smax)
    trials = 40 if QUICK else 100
    rels = [0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
    errs_units, rows = [], []
    t0 = time.time()
    for r in rels:
        wrong_zero = wrong_edge = 0
        for t in range(trials):
            sign = 1 if t % 2 == 0 else -1
            # near zero
            s = sign * int(r * smax) if r > 0 else (0 if sign > 0 else -1)
            ct, e = encrypt_score(S, s, params, rng)
            a_t, b_t = prepare_small(ct, evk, params, smax)
            m = small_phase(key, a_t, b_t, N)
            wrong_zero += (1 if m < N else 0) != (1 if s >= 0 else 0)
            # exact scaled phase after step 1 (including the public shift); the
            # key-switch + rounding error m~ - phi*2N/p should be zero-mean
            phi = centred(kappa * (params.delta * s + e) + params.shift(smax))
            d = (m - phi * 2 * N / P + N) % (2 * N) - N
            errs_units.append(d)
            # near +-score_max (wrap-around side)
            s = sign * (smax - 1 - int(r * smax)) if sign > 0 else -(smax - int(r * smax))
            ct, e = encrypt_score(S, s, params, rng)
            a_t, b_t = prepare_small(ct, evk, params, smax)
            m = small_phase(key, a_t, b_t, N)
            wrong_edge += (1 if m < N else 0) != (1 if s >= 0 else 0)
        rows.append((r, wrong_zero, wrong_edge))
    dt = time.time() - t0
    sig_emp = float(np.std(errs_units))
    sig_exp = math.sqrt(n_s / 24)
    print(f"fuzz band (steps 1-3, {trials} trials per point and side, {dt:.0f} s):")
    print(f"  mod-switch phase error mean: {float(np.mean(errs_units)):+.2f} units")
    print(f"  mod-switch phase error std: measured {sig_emp:.2f}, expected sqrt(n_s/24) = {sig_exp:.2f} "
          f"(units of p/2N);  = {sig_emp / (2 * N):.5f} of p (expected {sig_exp / (2 * N):.5f}), "
          f"= {sig_emp / N:.5f} of score_max")
    print("  |s|/score_max   wrong near 0   wrong near +-score_max   Gaussian prediction")
    reliable = None
    for r, wz, we in rows:
        pred = 0.5 * math.erfc(r * N / (sig_emp * math.sqrt(2)))   # offset r*score_max = r*N units
        print(f"  {r:<14.3f}  {wz:>4d}/{trials:<8d} {we:>4d}/{trials:<18d} {pred:.2e}")
    for r, wz, we in reversed(rows):
        if wz or we:
            break
        reliable = r
    print(f"  smallest tested |s|/score_max with no error (and none above): {reliable}")
    print(f"  4-sigma band: {4 * sig_emp / N:.4f} of score_max (expected {4 * sig_exp / N:.4f}); "
          f"same band applies within that distance of +-score_max")
    assert 0.8 * sig_exp < sig_emp < 1.25 * sig_exp
    assert rows[-1][1] == 0 and rows[-1][2] == 0 and rows[-2][1] == 0 and rows[-2][2] == 0
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
