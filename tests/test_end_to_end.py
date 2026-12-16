"""Small, fast version of examples/demo_end_to_end.py with assertions (numpy only).

    PYTHONPATH=. python3 tests/test_end_to_end.py

Uses the real published probe direction truncated to its first 256 coordinates, synthetic
activations, a small LWE dimension and a small sign gadget.  The parameters are test-sized and
have no security meaning.
"""
import importlib.util
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("demo_end_to_end", os.path.join(ROOT, "examples", "demo_end_to_end.py"))
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from zkprobe.threshold.params import SignParams  # noqa: E402

P = demo.P


def test_fold_threshold():
    """fold_threshold is the map ct + T*ct_c - (0, Delta) and decrypts to s - 1."""
    from zkprobe import lwe
    rng = np.random.default_rng(1)
    prm = lwe.LweParams(n=32, delta_bits=30)
    S = lwe.keygen(rng, prm)
    for c_int, T, m in [(-1234, 7, 99), (55, 1, -3), (0, 16, 0)]:
        a = rng.integers(0, P, size=prm.n, dtype=np.uint64, endpoint=False)
        b = (sum(int(u) * int(s) for u, s in zip(a, S)) + prm.delta * m + 5) % P
        ct_c = demo.encrypt_constant(c_int, S, prm, rng)
        assert lwe.decrypt_score(S, (ct_c[0], np.uint64(ct_c[1])), prm) == c_int
        ct_f = demo.fold_threshold((a, np.uint64(b)), ct_c, T, prm.delta)
        assert lwe.decrypt_score(S, ct_f, prm) == m + T * c_int - 1
    print("fold_threshold: ok")


def test_flow():
    sp = SignParams(n=64, n_s=32, N=256)
    t0 = time.time()
    res = demo.run(n_examples=4, T=8, d=256, n=64, sign=True, sign_params=sp, seed=7,
                   verbose=False, force_synthetic=True)
    N = res["N"]
    assert res["synthetic"] and N == 4 and res["d"] == 256
    # both classes are present in the plaintext integer decision
    assert any(res["dec_int"]) and not all(res["dec_int"])
    # mode A: every proof verified (run() raises otherwise), scores decrypt exactly
    assert res["exact_A"] == N and res["agree_A"] == N
    assert res["tamper_rejected"]
    for r in res["rows"]:
        assert r["s_dec"] == r["s_plain"]
        assert r["proof_bytes"] > 0 and abs(r["noise"]) < (1 << res["delta_bits"]) // 2
    # quantisation: disagreements with the float decision can only be the borderline example
    assert res["quant_agree"] >= N - 1
    # mode B: the gadget was re-parameterised to the linear step, and the bit is exact outside the band
    assert res["sign_params"].n == 64 and res["sign_params"].delta_log2 == res["delta_bits"]
    outside = [r for r in res["rows"] if not r["in_band"]]
    assert len(outside) >= 2
    for r in outside:
        assert r["dec_B"] == res["dec_int"][r["i"]], r
    assert set(res["wrong_B"]) <= set(res["in_band"])
    print("flow: ok  (N=%d d=%d n=%d; mode A %d/%d, mode B %d/%d, in band %s, %.1fs)"
          % (N, res["d"], res["n"], res["agree_A"], N, res["agree_B"], N, res["in_band"], time.time() - t0))


def test_no_sign_non_pow2():
    """Linear mode alone, with d and T that are not powers of two (padding paths)."""
    res = demo.run(n_examples=2, T=6, d=200, n=48, sign=False, seed=3, verbose=False, force_synthetic=True)
    assert res["exact_A"] == 2 and res["agree_A"] == 2 and res["tamper_rejected"]
    assert "agree_B" not in res
    print("linear only, d=200 T=6: ok")


if __name__ == "__main__":
    test_fold_threshold()
    test_flow()
    test_no_sign_non_pow2()
    print("test_end_to_end PASSED")
    sys.exit(0)
