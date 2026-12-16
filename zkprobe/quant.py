"""Quantisation of a linear probe and of residual-stream activations (numpy only).

Float probe (one row per probe direction):

    fires  <=>  pool_t( <w, x_t> + bias ) > threshold

Integer version.  With  w_int = round(w * w_scale),  x_int = round(clip(x) * x_scale)
and the combined scale  S = w_scale * x_scale:

    sum  pooling:  X = sum_t x_int[t]            s = <w_int, X> + T * c_int
    mean pooling:  X = round(sum_t x_int[t] / T) s = <w_int, X> + c_int
    with  c_int = round((bias - threshold) * S)

    fires  <=>  s > 0

so the threshold is folded into the integer constant and the decision bit is the sign of s.
(For a mean-pooled float probe, "sum" pooling is exact up to rounding of x and w because the
comparison is multiplied through by the public token count T; no division is needed.)

The LWE ciphertext carries Delta * s with |s| < 2^28 required, so `score_bound` /
`score_agreement` report the a-priori worst case and the observed maximum of |s|.
"""
import numpy as np

__all__ = ["quantise_probe", "quantise_activations", "pool_tokens", "integer_score",
           "score_bound", "score_agreement", "to_field", "P"]

P = (1 << 64) - (1 << 32) + 1  # Goldilocks
SCORE_LIMIT = 1 << 28


def _qmax(bits):
    if not 2 <= bits <= 32:
        raise ValueError("bits must be in [2, 32]")
    return (1 << (bits - 1)) - 1


def quantise_probe(w, bias, bits, threshold=None, x_scale=1.0, w_scale=None):
    """Quantise probe weights to signed `bits`-bit integers.

    w: [k, d] or [d] float; bias: [k] or scalar; threshold: [k] or None (0).
    Returns dict: w_int int64 [k, d] in [-qmax, qmax]; w_scale (float, w_int ~= w * w_scale);
    c_int int64 [k] = round((bias - threshold) * w_scale * x_scale); scale = w_scale * x_scale.
    One common w_scale is used for all k rows unless w_scale is given.
    """
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    k = w.shape[0]
    bias = np.broadcast_to(np.asarray(bias, dtype=np.float64), (k,))
    thr = np.zeros(k) if threshold is None else np.broadcast_to(np.asarray(threshold, dtype=np.float64), (k,))
    q = _qmax(bits)
    if w_scale is None:
        m = float(np.max(np.abs(w)))
        w_scale = q / m if m > 0 else 1.0
    w_int = np.clip(np.rint(w * w_scale), -q, q).astype(np.int64)
    scale = float(w_scale) * float(x_scale)
    c_int = np.rint((bias - thr) * scale).astype(np.int64)
    return {"w_int": w_int, "w_scale": float(w_scale), "x_scale": float(x_scale), "scale": scale,
            "c_int": c_int, "bits": int(bits)}


def quantise_activations(x, bits, clip):
    """x_int = round(clip(x, -clip, clip) * x_scale), x_scale = qmax / clip.

    Returns (x_int int32 array of the same shape, x_scale float). |x_int| <= 2^(bits-1) - 1.
    """
    q = _qmax(bits)
    clip = float(clip)
    if clip <= 0:
        raise ValueError("clip must be positive")
    x_scale = q / clip
    x = np.asarray(x, dtype=np.float32)
    x_int = np.rint(np.clip(x, -clip, clip) * np.float32(x_scale)).astype(np.int32)
    return x_int, float(x_scale)


def pool_tokens(x_int, mask=None, mode="sum"):
    """Integer pooling over the token axis (-2).  x_int: [..., T, d]; mask: [..., T] of 0/1.

    Returns (X int64 [..., d], T int64 [...]).  mode "sum": X = sum_t.  mode "mean":
    X = floor((2*sum + T) / (2*T))  (round half up, integer arithmetic only).
    """
    x_int = np.asarray(x_int).astype(np.int64)
    if mask is None:
        mask = np.ones(x_int.shape[:-1], dtype=np.int64)
    mask = np.asarray(mask).astype(np.int64)
    X = (x_int * mask[..., None]).sum(axis=-2)
    T = mask.sum(axis=-1)
    if mode == "sum":
        return X, T
    if mode == "mean":
        Tn = np.maximum(T, 1)[..., None]
        return (2 * X + Tn) // (2 * Tn), T
    raise ValueError("mode must be 'sum' or 'mean'")


def integer_score(probe_q, X, T, mode="sum"):
    """s [..., k] = <w_int, X> + (T if sum else 1) * c_int, exact int64.  Decision: s > 0."""
    X = np.asarray(X, dtype=np.int64)
    s = X @ probe_q["w_int"].T
    c = probe_q["c_int"]
    if mode == "sum":
        return s + np.asarray(T, dtype=np.int64)[..., None] * c
    return s + c


def score_bound(probe_q, x_bits, max_tokens, mode="sum"):
    """A-priori worst case of |s| per probe row (Python ints), for any admissible x_int."""
    q = _qmax(x_bits)
    mult = int(max_tokens) if mode == "sum" else 1
    l1 = np.abs(probe_q["w_int"]).sum(axis=1)
    return [int(a) * q * mult + abs(int(c)) * mult for a, c in zip(l1, probe_q["c_int"])]


def to_field(v):
    """Embed signed integers into Goldilocks as canonical uint64 (x mod p)."""
    v = np.asarray(v, dtype=np.int64)
    return np.where(v < 0, (v + np.int64(P - (1 << 63)) + np.int64(1 << 62) + np.int64(1 << 62)).astype(np.uint64),
                    v.astype(np.uint64))


def score_agreement(w, bias, threshold, x, mask=None, w_bits=8, x_bits=8, clip=None, mode="sum",
                    limit=SCORE_LIMIT):
    """Compare the float decision with the integer decision.

    w [k, d], bias [k], threshold [k]; x [N, T, d] float (or [N, d]); mask [N, T].
    Float decision: mean over unmasked tokens of (<w, x_t> + bias) > threshold.
    clip defaults to the 99.9th percentile of |x| over unmasked entries.
    Returns a dict with agreement rates, the observed max |s|, the worst-case bound, the bits
    needed, and whether they fit the ciphertext limit (2^28 by default).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, None, :]
    N, T, d = x.shape
    if mask is None:
        mask = np.ones((N, T), dtype=np.int64)
    mask = np.asarray(mask).astype(np.int64)
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    k = w.shape[0]
    bias = np.broadcast_to(np.asarray(bias, dtype=np.float64), (k,))
    threshold = np.broadcast_to(np.asarray(threshold, dtype=np.float64), (k,))
    cnt = np.maximum(mask.sum(axis=1), 1)

    xm = (x.astype(np.float64) * mask[..., None]).sum(axis=1) / cnt[:, None]  # [N, d]
    f_score = xm @ w.T + bias  # [N, k]
    f_dec = f_score > threshold

    if clip is None:
        clip = float(np.quantile(np.abs(x[mask.astype(bool)]), 0.999))
    x_int, x_scale = quantise_activations(x, x_bits, clip)
    pq = quantise_probe(w, bias, w_bits, threshold=threshold, x_scale=x_scale)
    X, Tn = pool_tokens(x_int, mask, mode)
    s = integer_score(pq, X, Tn, mode)  # [N, k]
    i_dec = s > 0

    denom = pq["scale"] * (cnt[:, None] if mode == "sum" else 1.0)
    i_score = s / denom + threshold  # back to float units
    bound = score_bound(pq, x_bits, int(mask.sum(axis=1).max()), mode)
    obs = int(np.abs(s).max()) if s.size else 0
    return {
        "n": N, "k": k, "mode": mode, "w_bits": w_bits, "x_bits": x_bits, "clip": float(clip),
        "w_scale": pq["w_scale"], "x_scale": x_scale, "scale": pq["scale"],
        "clipped_fraction": float((np.abs(x[mask.astype(bool)]) > clip).mean()),
        "agreement": float((f_dec == i_dec).mean()),
        "agreement_per_probe": (f_dec == i_dec).mean(axis=0).tolist(),
        "n_disagree": int((f_dec != i_dec).sum()),
        "max_abs_score_err": float(np.abs(i_score - f_score).max()),
        "min_abs_float_margin": float(np.abs(f_score - threshold).min()),
        "float_fire_rate": f_dec.mean(axis=0).tolist(),
        "max_abs_int_score_observed": obs,
        "observed_bits": obs.bit_length(),
        "worst_case_abs_int_score": max(bound),
        "worst_case_bits": max(bound).bit_length(),
        "limit": int(limit),
        "observed_fits_limit": obs < limit,
        "worst_case_fits_limit": max(bound) < limit,
        "float_decision": f_dec, "int_decision": i_dec, "int_score": s, "float_score": f_score,
        "probe_q": pq,
    }


def _selftest():
    rng = np.random.default_rng(0)
    N, T, d, k = 64, 24, 3584, 3
    w = rng.normal(size=(k, d)) / np.sqrt(d)
    mask = (np.arange(T)[None, :] < rng.integers(4, T + 1, size=N)[:, None]).astype(np.int64)
    lab = rng.integers(0, 2, size=N)
    x = rng.normal(size=(N, T, d)).astype(np.float32) * 3
    x += (lab[:, None, None] * 2 - 1) * 0.6 * (w[0] / np.linalg.norm(w[0]))[None, None, :].astype(np.float32)
    bias = np.array([0.1, -0.2, 0.0])
    thr = np.array([0.05, 0.0, 0.1])

    # exactness of the integer pipeline against a pure-Python big-int reference
    xi, xs = quantise_activations(x, 8, 12.0)
    assert xi.dtype == np.int32 and np.abs(xi).max() <= 127
    pq = quantise_probe(w, bias, 8, threshold=thr, x_scale=xs)
    assert np.abs(pq["w_int"]).max() == 127
    for mode in ("sum", "mean"):
        X, Tn = pool_tokens(xi, mask, mode)
        s = integer_score(pq, X, Tn, mode)
        n0 = 5
        tok = [xi[n0, t] for t in range(T) if mask[n0, t]]
        ref_sum = [sum(int(v[j]) for v in tok) for j in range(d)]
        t0 = len(tok)
        ref_X = ref_sum if mode == "sum" else [(2 * v + t0) // (2 * t0) for v in ref_sum]
        assert [int(v) for v in X[n0]] == ref_X and int(Tn[n0]) == t0
        for r in range(k):
            ref = sum(int(a) * b for a, b in zip(pq["w_int"][r], ref_X)) + (t0 if mode == "sum" else 1) * int(pq["c_int"][r])
            assert ref == int(s[n0, r]), (mode, r)
        assert max(score_bound(pq, 8, T, mode)) >= int(np.abs(s).max())

    # field embedding
    v = np.array([0, 1, -1, -5, 2**40, -(2**40)], dtype=np.int64)
    assert [int(t) for t in to_field(v)] == [int(t) % P for t in v]

    # agreement, several bit widths
    print(f"self-test: N={N} T<={T} d={d} k={k}")
    last = None
    for wb, xb, mode in [(4, 4, "sum"), (6, 6, "sum"), (8, 8, "sum"), (8, 8, "mean"), (6, 6, "mean")]:
        r = score_agreement(w, bias, thr, x, mask, w_bits=wb, x_bits=xb, clip=12.0, mode=mode)
        print(f"  w_bits={wb} x_bits={xb} pool={mode:4s} agreement={r['agreement']:.4f} "
              f"max_err={r['max_abs_score_err']:.4f} |s|max={r['max_abs_int_score_observed']} "
              f"({r['observed_bits']} bits) worst-case {r['worst_case_bits']} bits "
              f"fits 2^28: observed={r['observed_fits_limit']} worst={r['worst_case_fits_limit']}")
        last = r
    r = score_agreement(w, bias, thr, x, mask, w_bits=8, x_bits=8, clip=12.0, mode="sum")
    assert r["agreement"] >= 0.97, r["agreement"]
    assert r["max_abs_score_err"] < 0.05
    assert r["max_abs_int_score_observed"] <= r["worst_case_abs_int_score"]
    # disagreements may only occur where the float margin is below the quantisation error
    bad = r["float_decision"] != r["int_decision"]
    assert np.all(np.abs(r["float_score"] - thr)[bad] <= r["max_abs_score_err"] + 1e-9)
    # single-token use ([N, d] input)
    r1 = score_agreement(w[0], 0.0, 0.0, x[:, 0, :], w_bits=8, x_bits=8, clip=12.0)
    assert r1["k"] == 1 and r1["agreement"] >= 0.9
    print("quant self-test PASSED")


if __name__ == "__main__":
    _selftest()
