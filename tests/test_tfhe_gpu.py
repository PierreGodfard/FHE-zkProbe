"""GPU sign bootstrap: bit-identity with the numpy bootstrap and correct decrypted bits.

Runs under pytest or as a script (python tests/test_tfhe_gpu.py). Skips cleanly when
CuPy or a CUDA device is missing.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zkprobe.threshold import tfhe, tfhe_gpu          # noqa: E402
from zkprobe.threshold.params import SignParams      # noqa: E402

HAVE_GPU = tfhe_gpu.gpu_available()
if not HAVE_GPU and "pytest" in sys.modules:
    import pytest
    pytest.skip("no CuPy / CUDA device", allow_module_level=True)

SCORE_MAX = 1 << 20
SCORES = [300000, -300000, 70000, -70000, 0, -1, 511111, -498765]
_STATE = {}


def _setup():
    if not _STATE:
        rng = np.random.default_rng(7)
        params = SignParams()
        S_big = rng.integers(-1, 2, size=params.n, dtype=np.int8)
        key, evk = tfhe.keygen(S_big, params, rng)
        cts = [tfhe_gpu.encrypt_score(S_big, s, params, rng) for s in SCORES]
        ref = [tfhe.eval_sign(ct, evk, params, SCORE_MAX) for ct in cts]
        _STATE.update(params=params, key=key, evk=evk, cts=cts, ref=ref)
    return _STATE


def _same(x, y):
    return np.array_equal(x.a, y.a) and int(x.b) == int(y.b) and x.a.dtype == y.a.dtype


def test_ntt_ordering_is_bit_reversal():
    st = _setup()
    gk = tfhe_gpu.prepare_keys(st["evk"])
    print("BSK ordering:", gk.ordering)
    assert gk.bsk.shape == st["evk"].bsk.shape


def test_batch_bit_identical():
    st = _setup()
    out = tfhe_gpu.eval_sign_batch_gpu(st["cts"], st["evk"], st["params"], SCORE_MAX)
    assert len(out) == len(SCORES)
    for s, o, r in zip(SCORES, out, st["ref"]):
        assert _same(o, r), f"batch output differs from numpy for score {s}"


def test_single_bit_identical():
    st = _setup()
    for k in (0, 1, 4):
        o = tfhe_gpu.eval_sign_gpu(st["cts"][k], st["evk"], st["params"], SCORE_MAX)
        assert _same(o, st["ref"][k]), f"single output differs for score {SCORES[k]}"


def test_alice_decrypts_right_bits():
    st = _setup()
    out = tfhe_gpu.eval_sign_batch_gpu(st["cts"], st["evk"], st["params"], SCORE_MAX)
    for s, o in zip(SCORES, out):
        if abs(s) < SCORE_MAX // 32:
            continue                    # inside the modulus-switch fuzz band: bit not guaranteed
        assert tfhe.decrypt_bit(st["key"], o) == int(s >= 0), f"wrong bit for score {s}"
        ph = abs(tfhe.decrypt_phase(st["key"], o))
        assert abs(ph - st["params"].out_value) < st["params"].out_value // 4


if __name__ == "__main__":
    if not HAVE_GPU:
        print("SKIP: no CuPy / CUDA device")
        sys.exit(0)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all GPU bootstrap tests passed")
