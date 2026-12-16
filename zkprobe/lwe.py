"""LWE encryption of the probe (Alice) and homomorphic evaluation (Bob).

Field matching: the ciphertext modulus is the proof field modulus p
(Goldilocks), so Bob's homomorphic evaluation is a linear map over F_p that the
probe proof (probe.py) can check natively.

Privacy note: the evaluated ciphertext (a_out, b_out) is NOT circuit private
on its own (a_out = A^T x is a short-preimage instance in x and the noise
<x, e> is visible to Alice).  Re-randomisation / noise flooding or a
threshold-decision layer on top is out of scope of this module.
"""
import hashlib
import math
from dataclasses import dataclass

import numpy as np

from .field import (P, xp_of, to_np, add, sub, mul, fsum, dot, from_int,
                    to_centered)


@dataclass
class LweParams:
    """LWE parameters over the Goldilocks modulus (q = p ~ 2^64).

    THE DEFAULTS ARE THE "demo" PRESET AND ARE NOT SECURE (n = 1024 at a 64-bit
    modulus hides the probe weights with only tens of bits of security).  Use
    ``preset("standard")`` or ``preset("wide-noise")`` for real parameters."""
    n: int = 1024
    sigma: float = 3.2
    delta_bits: int = 30
    tail: float = 6.0          # errors are clipped to +-ceil(tail * sigma)
    secret: str = "ternary"

    @property
    def delta(self):
        return 1 << self.delta_bits

    @property
    def error_bound(self):
        return int(math.ceil(self.tail * self.sigma))


@dataclass
class ProbeCiphertext:
    """Alice's public message: seed for A (uint64[d, n]) and b (uint64[d])."""
    seed: bytes
    b: object
    d: int
    n: int
    delta_bits: int


def expand_matrix(seed, d, n, xp=np):
    """A = uint64[d, n] from SHAKE-256(seed), little-endian words reduced once mod p."""
    raw = hashlib.shake_256(seed).digest(8 * d * n)
    v = np.frombuffer(raw, dtype="<u8").astype(np.uint64).reshape(d, n)
    v = np.where(v >= np.uint64(P), v - np.uint64(P), v)
    return xp.asarray(v)


def keygen(rng, params=None):
    """Ternary secret S in {-1, 0, 1}^n as int8."""
    params = params or LweParams()
    return rng.integers(-1, 2, size=params.n).astype(np.int8)


def _matvec_ternary(A, S):
    """<A[i], S> mod p for ternary S (A may be [d, n] or [n])."""
    xp = xp_of(A)
    S = xp.asarray(to_np(S))
    pos = fsum(A[..., S == 1], axis=-1)
    negs = fsum(A[..., S == -1], axis=-1)
    return sub(pos, negs)


def noise_budget(d, params, w_bound=127, x_bound=127, check=True):
    """Worst-case correctness check for decrypting sum_i x[i]*w[i].

    |noise| <= d * x_bound * error_bound must be < Delta/2 and
    Delta * (d * w_bound * x_bound) + noise must be < p/2.
    Returns a dict with the bounds; raises ValueError if ``check`` and violated.
    """
    noise = d * x_bound * params.error_bound
    score = d * w_bound * x_bound
    out = {
        "noise_bound": noise,
        "half_delta": params.delta // 2,
        "score_bound": score,
        "noise_ok": noise < params.delta // 2,
        "range_ok": score * params.delta + noise < P // 2,
        "noise_std_estimate": params.sigma * x_bound * math.sqrt(d),
    }
    if check and not out["noise_ok"]:
        raise ValueError("noise budget exceeded: %d >= Delta/2 = %d" % (noise, params.delta // 2))
    if check and not out["range_ok"]:
        raise ValueError("score range exceeded: Delta * %d does not fit in p/2" % score)
    return out


def choose_delta_bits(d, sigma=3.2, w_bound=127, x_bound=127, n=1024, tail=6.0):
    """Smallest delta_bits whose worst-case budget holds (ValueError if none)."""
    for db in range(8, 63):
        prm = LweParams(n=n, sigma=sigma, delta_bits=db, tail=tail)
        nb = noise_budget(d, prm, w_bound, x_bound, check=False)
        if nb["noise_ok"] and nb["range_ok"]:
            return db
    raise ValueError("no delta_bits satisfies the worst-case noise/range budget")


def encrypt_probe(w_int, key, seed, params, rng, A=None, xp=np):
    """b[i] = <A[i], S> + e[i] + Delta * w[i] mod p."""
    w_host = np.asarray(to_np(w_int)).astype(np.int64)
    d = int(w_host.shape[0])
    if A is None:
        A = expand_matrix(seed, d, params.n, xp=xp)
    xp = xp_of(A)
    e = np.rint(rng.normal(0.0, params.sigma, size=d)).astype(np.int64)
    e = np.clip(e, -params.error_bound, params.error_bound)
    msg = from_int(xp.asarray(e))  # e mod p
    dw = mul(from_int(xp.asarray(w_host)), np.uint64(params.delta))
    b = add(add(_matvec_ternary(A, key), msg), dw)
    return ProbeCiphertext(seed=seed, b=b, d=d, n=params.n, delta_bits=params.delta_bits)


def eval_probe(A, b, x_int, chunk_rows=4096):
    """Bob: (a_out[k] = sum_i x[i]*A[i,k], b_out = sum_i x[i]*b[i]) mod p.

    x_int: signed integer array [d] with |x| < 2^17 (quantised, possibly pooled
    activations).  Exact: 32-bit limbs of A times x are summed in int64.
    The dtype and the extrema are checked in the SOURCE representation (as Python
    ints) before any cast: abs() of int64 -2^63 stays negative, and casting first
    would let uint64 or float inputs wrap or truncate (review finding E2)."""
    xp = xp_of(A)
    d, n = A.shape
    x_src = xp.asarray(x_int)
    if x_src.ndim != 1 or x_src.dtype.kind not in "iu":
        raise ValueError("x must be a 1-d array of an integer dtype")
    if x_src.shape[0] != d:
        raise ValueError("x has length %d, expected %d" % (x_src.shape[0], d))
    if d:
        lo, hi = int(to_np(x_src.min())), int(to_np(x_src.max()))
        if lo <= -(1 << 17) or hi >= (1 << 17):
            raise ValueError("activation magnitude too large for the limb evaluator")
    x = x_src.astype(xp.int64)
    m32 = xp.uint64(0xFFFFFFFF)
    s32 = xp.uint64(32)
    # per chunk: |x * limb| < 2^49, times chunk_rows <= 2^14 rows < 2^63
    chunk_rows = min(chunk_rows, 1 << 14)
    acc = xp.zeros(n, dtype=xp.uint64)
    for s in range(0, d, chunk_rows):
        blk = A[s:s + chunk_rows]
        xs = x[s:s + chunk_rows, None]
        lo = ((blk & m32).astype(xp.int64) * xs).sum(axis=0)
        hi = ((blk >> s32).astype(xp.int64) * xs).sum(axis=0)
        part = add(from_int(lo), mul(from_int(hi), xp.uint64(1 << 32)))
        acc = add(acc, part)
    b_out = dot(from_int(x), b)
    return acc, b_out


def decrypt_score(S, ct, params):
    """Alice: round(centered(b_out - <a_out, S>) / Delta) as a python int."""
    a_out, b_out = ct
    phase = sub(b_out, _matvec_ternary(a_out, S))
    c = int(to_np(to_centered(phase)))
    delta = params.delta
    return (c + delta // 2) // delta


def decrypt_noise(S, ct, params):
    """Residual noise (python int) left after removing Delta * score."""
    a_out, b_out = ct
    c = int(to_np(to_centered(sub(b_out, _matvec_ternary(a_out, S)))))
    return c - params.delta * ((c + params.delta // 2) // params.delta)


# --------------------------------------------------------------------------
# Named parameter presets.  The security figures that count are the lattice-
# estimator figures in PRESET_ESTIMATOR / PRESET_SECURITY (set further down,
# from bench/params_128.md); they supersede the earlier table-based
# extrapolations that the older docstrings below started from.
# --------------------------------------------------------------------------

def preset_demo():
    """"demo": n = 1024, sigma = 3.2, Delta = 2^30, q ~ 2^64.
    Fast.  NOT SECURE: roughly 50 bits or less for the probe weights (the
    HE-standard table allows log q <= 27 at n = 1024 for 128 bits)."""
    return LweParams(n=1024, sigma=3.2, delta_bits=30)


def preset_standard():
    """"standard": n = 2560, sigma = 3.2, Delta = 2^30, q ~ 2^64 (the same numbers
    as "sec128").  Security: see PRESET_SECURITY (lattice estimator: 133.6 bits in
    its default model, core-SVP 104.8)."""
    return LweParams(n=2560, sigma=3.2, delta_bits=30)


def preset_wide_noise():
    """"wide-noise": n = 2048, sigma = 2^13, Delta = 2^33, q ~ 2^64.
    Security: see PRESET_SECURITY (lattice estimator: 129.6 bits in its default
    model, core-SVP 101.1).
    WARNING: the worst-case noise d * x_bound * 6 sigma must stay below
    Delta / 2 = 2^32, i.e. d * x_bound < 2^16.4: this preset does NOT pass the
    worst-case budget for d = 4096 with 8-bit activations (see
    describe_budget); it only fits small d * x_bound."""
    return LweParams(n=2048, sigma=float(1 << 13), delta_bits=33)


PRESETS = {"demo": preset_demo, "standard": preset_standard, "wide-noise": preset_wide_noise}
PRESET_SECURITY = {"demo": "NOT secure (tens of bits)",
                   "standard": "~128 bits (estimate)",
                   "wide-noise": "~128 bits (estimate)"}


def preset(name):
    """LweParams for a named preset (security figures: PRESET_SECURITY, from the
    lattice estimator): "demo" (NOT secure), "standard" / "sec128", "wide-noise"
    (tight noise budget), "sec128-wide"."""
    try:
        return PRESETS[name]()
    except KeyError:
        raise ValueError("unknown LWE preset %r (have %s)" % (name, sorted(PRESETS)))


def matrix_digest(A):
    """SHA-256 of a probe matrix A (shape header + little-endian uint64 words,
    C order).  A verifier computes it ONCE from expand_matrix(seed, d, n) and
    passes it as ``expected_matrix_digest`` to probe.verify_probe to check a
    cached matrix."""
    host = np.ascontiguousarray(np.asarray(to_np(A)))
    if host.ndim != 2 or host.dtype != np.uint64:
        raise ValueError("matrix must be uint64[d, n]")
    h = hashlib.sha256(b"zkprobe/A/v1")
    h.update(int(host.shape[0]).to_bytes(8, "little") + int(host.shape[1]).to_bytes(8, "little"))
    h.update(host.astype("<u8").tobytes())
    return h.digest()


def integer_bounds(d, params, act_bits=8, T=1, T_max=None, w_bound=127, pooling="sum",
                   check=False, error_bound=None):
    """Public worst-case integer bounds, used identically by Bob and Alice.

    The proof shows the ciphertext relations modulo p only; decryption returns
    the integer <w, x> only if nothing wraps.  With signed ``act_bits``-bit
    activations (|X[t, i]| <= 2^(act_bits-1)), at most ``T_max`` summed tokens
    (pooling "sum"; 1 token for pooling "none"), |w[i]| <= w_bound and LWE
    errors clipped to params.error_bound:
        x_bound   = T_max * 2^(act_bits - 1)
        score_max = d * w_bound * x_bound            (worst-case |<w, x>|)
        noise_max = d * x_bound * error_bound        (worst-case |<e, x>|)
    Requirements (strict integer inequalities, with the noise term and the
    actual ``error_bound`` kept in both):  T <= T_max,  noise_max < Delta / 2,
                   Delta * score_max < p / 2  and  Delta * score_max + noise_max < p / 2.
    Returns a dict (keys: ok, score_max, noise_max, x_bound, half_delta,
    half_p, noise_ok, range_ok, tokens_ok, reasons).  ``score_max`` is the
    value the sign bootstrap needs.

    By default a violation is only REPORTED (ok = False, with reasons): the
    caller must test ``out["ok"]``.  With ``check=True`` it raises ValueError
    instead.  (ProbeContext.check, which the probe prover and verifier run,
    refuses a context whose report has ok = False.)
    """
    if T_max is None:
        T_max = T
    # ``error_bound`` (exact Python int) overrides params.error_bound, which
    # goes through floats (ceil(tail * sigma)) and rounds above 2^53.
    if error_bound is None:
        error_bound = params.error_bound
    for _v in (d, act_bits, T, T_max, w_bound, error_bound):
        if isinstance(_v, bool) or not isinstance(_v, int):
            raise ValueError("bound parameters must be Python integers")
    if error_bound < 0:
        raise ValueError("invalid bound parameters")
    tokens = 1 if pooling in (None, "none") else int(T_max)
    if act_bits < 1 or d < 1 or T < 1 or tokens < 1 or w_bound < 0:
        raise ValueError("invalid bound parameters")
    x_bound = tokens * (1 << (act_bits - 1))
    score_max = d * w_bound * x_bound
    noise_max = d * x_bound * error_bound
    half_delta = params.delta // 2
    half_p = P // 2
    noise_ok = noise_max < half_delta
    range_ok = params.delta * score_max < half_p and params.delta * score_max + noise_max < half_p
    tokens_ok = (pooling in (None, "none") and T == 1) or (pooling not in (None, "none") and T <= T_max)
    reasons = []
    if not tokens_ok:
        reasons.append("T = %d not allowed (T_max = %d, pooling %r)" % (T, T_max, pooling))
    if not noise_ok:
        reasons.append("worst-case noise %d >= Delta/2 = %d" % (noise_max, half_delta))
    if not range_ok:
        reasons.append("Delta * worst-case score %d reaches p/2" % score_max)
    out = {"ok": not reasons, "score_max": score_max, "noise_max": noise_max,
           "x_bound": x_bound, "half_delta": half_delta, "half_p": half_p,
           "noise_ok": noise_ok, "range_ok": range_ok, "tokens_ok": tokens_ok,
           "reasons": reasons}
    if check and reasons:
        raise ValueError("integer bounds violated: " + "; ".join(reasons))
    return out


def describe_budget(name_or_params="demo", d=4096, act_bits=8, T_max=1, w_bound=127,
                    pooling="sum", file=None):
    """Print (and return) the worst-case noise and score budget of a preset."""
    params = preset(name_or_params) if isinstance(name_or_params, str) else name_or_params
    label = name_or_params if isinstance(name_or_params, str) else "custom"
    nb = integer_bounds(d, params, act_bits=act_bits, T=1 if pooling in (None, "none") else T_max,
                        T_max=T_max, w_bound=w_bound, pooling=pooling)
    lines = [
        "LWE preset %r: n=%d sigma=%g Delta=2^%d error_bound=%d  security: %s"
        % (label, params.n, params.sigma, params.delta_bits, params.error_bound,
           PRESET_SECURITY.get(label, "unknown")),
        "  workload: d=%d act_bits=%d T_max=%d w_bound=%d pooling=%s"
        % (d, act_bits, T_max, w_bound, pooling),
        "  worst-case |noise| = %d (2^%.2f)   limit Delta/2 = 2^%d   %s"
        % (nb["noise_max"], math.log2(max(nb["noise_max"], 1)), params.delta_bits - 1,
           "OK" if nb["noise_ok"] else "EXCEEDED"),
        "  worst-case |score| = %d (2^%.2f)   Delta*score = 2^%.2f   limit p/2 ~ 2^63   %s"
        % (nb["score_max"], math.log2(max(nb["score_max"], 1)),
           math.log2(max(nb["score_max"], 1)) + params.delta_bits,
           "OK" if nb["range_ok"] else "EXCEEDED"),
    ]
    print("\n".join(lines), file=file)
    return nb


# --------------------------------------------------------------------------
# Presets checked with the lattice estimator (appended 2026-12-15).
#
# The figures are log2 of the cheapest attack found by
# https://github.com/malb/lattice-estimator (commit 67e4e7d, SageMath 10.7,
# default cost model RC.MATZOV, ternary secret uniform on {-1, 0, 1}, Gaussian
# error, unlimited samples), run with scripts/estimate_lwe.py; the full output
# is in bench/params_128.json and bench/params_128.md.  "core-SVP" is the
# estimator's `LWE.estimate.rough` (0.292 * beta), for comparison with the
# literature.  The parameters of the three presets above are unchanged.
# --------------------------------------------------------------------------

def preset_sec128():
    """"sec128": n = 2560, sigma = 3.2, Delta = 2^30, q ~ 2^64 (the same numbers
    as "standard").  Security by the lattice estimator: 133.6 bits (cheapest
    attack: primal BDD; core-SVP 104.8).  Worst-case budget at d = 4096 with
    8-bit activations: up to 51 summed tokens (see describe_budget).  This is
    the input ciphertext of the sign-bootstrap sets "sec128", "sec128_fast" and
    "sec128_lean" of zkprobe/threshold/params.py."""
    return LweParams(n=2560, sigma=3.2, delta_bits=30)


PRESETS["sec128"] = preset_sec128

# name -> (bits in the estimator's default model, cheapest attack, core-SVP bits)
PRESET_ESTIMATOR = {
    "demo": (54.5, "bdd", 23.1),
    "standard": (133.6, "bdd", 104.8),
    "sec128": (133.6, "bdd", 104.8),
}
PRESET_SECURITY.update({
    "demo": "NOT secure (lattice estimator: 2^54.5, block size 76; core-SVP 23 bits)",
    "standard": "133.6 bits (lattice estimator, default model; core-SVP 104.8)",
    "sec128": "133.6 bits (lattice estimator, default model; core-SVP 104.8)",
})


def preset_sec128_wide():
    """"sec128-wide": n = 2048, sigma = 2^14, Delta = 2^37, q ~ 2^64.
    Security by the lattice estimator: 132.3 bits (primal BDD; core-SVP 103.7).
    (The older "wide-noise" preset, sigma = 2^13, gets 129.6 bits.)  A smaller
    dimension paid with noise: the worst-case budget fits at d = 4096,
    8-bit activations, ONE token and |w| <= 127 (Delta = 2^37 is then the only
    power of two that fits both the noise and the range; see describe_budget).
    With those per-coordinate bounds the range inequality holds up to d = 4128
    and fails from d = 4129 (integer_bounds); sum pooling over 2 tokens fails
    already at d = 4096 (both the noise and the range inequality)."""
    return LweParams(n=2048, sigma=float(1 << 14), delta_bits=37)


PRESETS["sec128-wide"] = preset_sec128_wide
PRESET_ESTIMATOR.update({"wide-noise": (129.6, "bdd", 101.1), "sec128-wide": (132.3, "bdd", 103.7)})
PRESET_SECURITY.update({
    "wide-noise": "129.6 bits (lattice estimator, default model; core-SVP 101.1)",
    "sec128-wide": "132.3 bits (lattice estimator, default model; core-SVP 103.7)",
})
