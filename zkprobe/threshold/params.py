"""Parameters of the sign bootstrap (decision-bit gadget).

UPDATE (2026-12-15, evening).  The lattice estimator has since been run on every instance
(bench/params_128.md).  For the demo defaults described below it gives 54.5 bits (input
ciphertexts), 58.1 bits (small key) and 117.7 bits (ring key): 54.5 bits end to end, with
block sizes that are practical.  The "rough bits" below are the earlier guesses, kept for the
record.  Sets at 128 bits: sign_preset("sec128"), "sec128_fast", "sec128_lean" and
SIGN_PRESET_INFO at the end of this file.  The class defaults are unchanged.

SECURITY WARNING.  The demo defaults are chosen so that one bootstrap runs in a few
seconds in pure numpy.  They are NOT a 128-bit parameter set:

* small LWE key: n_s = 512, binary secret, modulus p ~ 2^64, noise sigma_ks = 2^36
  (relative noise 2^-28).  This is far BELOW 128 bits (rough rule of thumb: tens of
  bits, on the order of 50-60).  About n_s ~ 1100 would be needed at this noise rate,
  or a much larger sigma_ks (possible: the key-switch noise budget is ~2^50).
* accumulator GLWE: N = 1024, k = 1, binary secret, sigma_bsk = 2^38 (relative noise
  2^-26).  This is in the region of the classic TFHE N=1024 parameter sets (roughly
  100-130 bits by analogy), but it has NOT been checked with the lattice estimator
  and must not be assumed to reach 128 bits.
* the bootstrapping key encrypts the small-key bits under Z and the key-switching key
  encrypts S_big under the small key: the usual circular-security assumption.
None of the numbers above were validated with a lattice estimator; treat them as
heuristics.  Correctness (noise growth) is measured in tests/test_threshold.py.

LWE instances at the defaults (modulus p ~ 2^64 everywhere).  NO LATTICE ESTIMATOR WAS
RUN for any row: the "rough bits" column holds rough estimates from a review and the
analogies above, not measurements.

  instance                      dim         secret    noise std        samples published        rough bits
  ----------------------------  ----------  --------  ---------------  -----------------------  ------------------
  input / probe ciphertexts     n = 1024    ternary   set by the       set by the probe step    not estimated here
    (key S_big; zkprobe/lwe.py,             S_big     probe step       (not chosen in this
    not chosen in this file)                          (Delta = 2^30)   file)
  key-switching key             n_s = 512   binary    sigma_ks = 2^36  n * ks_levels = 8192     about 45 to 55
    (LWE under s_small,                     s_small   (2^-28 of p)     (one per digit of
    encrypts S_big digit-wise)                                         every S_big[i])
  bootstrapping key             N = 1024    binary    sigma_bsk = 2^38 n_s * 2 * bsk_levels     roughly 100-130 by
    (RGSW = GLWE rank 1 under               Z         (2^-26 of p)     = 8192 GLWE rows         analogy, unchecked
    Z, encrypts s_small bits)
  output bit ciphertext         N = 1024    binary    blind-rotation   1 per evaluation         same key Z as the
    (LWE under Z, flat)                     Z         output noise                              bootstrapping key

END-TO-END LEVEL: about 45 to 55 bits.  The key-switching key encrypts the big key
S_big under the small key (n_s = 512, sigma 2^36), so recovering s_small from the
public key-switching key yields S_big and with it every input ciphertext (the scores
themselves, not only their signs).  The weakest instance, the small key, is therefore
the security level of the whole construction, whatever the big-key and GLWE rows
reach.  (The "50-60" rule of thumb in the first bullet above is superseded by the
review's 45 to 55; both are unvalidated.)
"""
from dataclasses import dataclass

P = (1 << 64) - (1 << 32) + 1


@dataclass(frozen=True)
class SignParams:
    # --- input ciphertext (produced by the linear probe step, not chosen here) ---
    n: int = 1024
    """Dimension of Alice's big ternary LWE secret S_big (input ciphertext)."""
    delta_log2: int = 30
    """Input scaling: phase = Delta * score + e with Delta = 2^delta_log2."""

    # --- small LWE key (target of the key switch, drives the blind rotation) ---
    n_s: int = 512
    """Dimension of the small BINARY LWE secret. One CMux per coefficient.
    Below 128-bit security at the demo value (see module docstring). The fuzz band
    grows like sqrt(n_s)."""

    # --- accumulator ring ---
    N: int = 1024
    """Degree of the accumulator ring Z_p[X]/(X^N + 1) (GLWE rank 1). The modulus
    switch goes to 2N, so the fuzz band shrinks like 1/N."""

    # --- bootstrapping key gadget (RGSW) ---
    bsk_base_log2: int = 8
    """log2 of the gadget base B_g for the bootstrapping key."""
    bsk_levels: int = 8
    """Number of gadget levels; base_log2 * levels must be >= 64 so the signed
    decomposition is EXACT (no approximation error, only digits to range-check).
    Digits lie in [-B_g/2, B_g/2) except the top one which lies in [-B_g/2, B_g/2]."""
    sigma_bsk: float = float(1 << 38)
    """Std of the (rounded Gaussian) noise in every GLWE row of the bootstrapping key."""

    # --- key switching key gadget ---
    ks_base_log2: int = 8
    """log2 of the key-switch base."""
    ks_levels: int = 8
    """Key-switch levels; ks_base_log2 * ks_levels >= 64 (exact signed decomposition)."""
    sigma_ks: float = float(1 << 36)
    """Std of the noise in the key-switching key (LWE under the small key)."""

    # --- output encoding ---
    out_scale_div: int = 8
    """Output phase is +p/out_scale_div (score >= 0) or -p/out_scale_div (score < 0)."""

    center_rounding: bool = True
    """Subtract half a modulus-switch unit, p/(4N), from the body in step 1. Rounding to
    Z_2N maps m~ >= 0 to 'scaled phase >= -1/2 unit'; this shift moves the decision
    threshold back to exactly 0 so the fuzz band is symmetric around score -1/2."""

    @property
    def delta(self) -> int:
        return 1 << self.delta_log2

    @property
    def out_value(self) -> int:
        return P // self.out_scale_div

    def __post_init__(self):
        assert self.N & (self.N - 1) == 0 and self.N >= 4
        assert self.bsk_base_log2 * self.bsk_levels >= 64
        assert self.ks_base_log2 * self.ks_levels >= 64
        assert self.bsk_base_log2 <= 30 and self.ks_base_log2 <= 16

    def kappa(self, score_max: int) -> int:
        """Public integer scale: kappa * Delta * score_max is just under p/2."""
        k = (P // 2) // (self.delta * int(score_max))
        if k < 1:
            raise ValueError("score_max too large: Delta * score_max must be <= p/2")
        return k

    def shift(self, score_max: int) -> int:
        """Public signed integer added to the body after scaling by kappa: half a score
        step (so that score 0 counts as positive), minus half a modulus-switch unit."""
        sh = (self.kappa(score_max) * self.delta) // 2
        if self.center_rounding:
            sh -= P // (4 * self.N)
        return sh

    def expected_fuzz_sigma(self) -> float:
        """Std of the modulus-switch rounding error as a FRACTION OF p
        (= sqrt(n_s/24) / (2N) for a binary key). Relative to score_max, double it."""
        return ((self.n_s / 2 + 1) / 12) ** 0.5 / (2 * self.N)


# =====================================================================================
# 128-bit parameter sets and the noise model of the sign bootstrap (appended 2026-12-15).
# The class and the demo defaults above are unchanged.  Security figures come from the
# lattice estimator (bench/params_128.md, bench/params_128.json, scripts/estimate_lwe.py);
# the correctness figures of each set are measured in bench/params_128.md.
# =====================================================================================
import math as _math


def digit_second_moments(base_log2: int, levels: int, width: int = 64):
    """E[digit^2] of each level of the exact signed decomposition of a uniform element of
    Z_p (tfhe.signed_decompose): the low levels are uniform on [-B/2, B/2), the top level
    carries the remaining width - base_log2*(levels-1) bits (plus a carry)."""
    out = []
    for j in range(levels):
        bits = base_log2 if j < levels - 1 else width - base_log2 * (levels - 1)
        out.append((4.0 ** bits) / 12 + 1 / 6 if bits >= 1 else 0.5)
    return out


def sign_noise_model(params: "SignParams", input_noise_std: float = 0.0, score_max=None,
                     hamming_weight=None) -> dict:
    """Predicted noise of eval_sign for ``params`` (heuristic: independent, uniform digits).

    Decision noise.  The bit is the sign of the modulus-switched phase m~ in Z_2N.  In
    units of p/(2N), m~ = (ideal scaled phase) + err with three independent terms:
      rounding     sum of (h + 1) uniforms on [-1/2, 1/2], h = weight of the small key
                   (n_s/2 on average):                 std = sqrt((h + 1) / 12)
      key switch   sum_{i,j} digit_ij * e_ij:          std = sigma_ks * sqrt(n * sum_j E[d_j^2]) * 2N/p
      input        kappa * (input noise):              std = kappa * input_noise_std * 2N/p
    (the last one needs ``score_max``; it is taken as 0 without it).
    A score at distance r * score_max from a decision boundary (score -1/2, or the
    wrap-around at +-score_max) sits r * rho * N units from it, rho = kappa * Delta *
    score_max / (p/2) <= 1, so
        P(wrong bit) ~ 0.5 * erfc(r rho N / (sigma sqrt 2))  <=  exp(-(r rho N / sigma)^2 / 2).
    (The bound holds because uniforms and Gaussians are sub-Gaussian with their own
    variance.)  ``bands`` gives r for failure bounds 2^-20, 2^-40, 2^-64, 2^-128 with rho = 1,
    PER BOUNDARY, at the AVERAGE key weight and average digit norm: a model figure, not a
    bound for every key or every input.  For the chain use decision_sigma_bound (any key,
    largest canonical digits), wrap_guard / guarded_score_max (the second boundary at
    +-score_max) and decision_error_bound (the accuracy contract at one score); decision
    failures and output-decryption failures (``log2_br_failure``) are separate events and
    add.

    Output noise.  Every CMux adds 2 * levels * N products digit * key error:
        sigma_br = sigma_bsk * sqrt(n_s * 2N * sum_j E[d_j^2]);
    the decrypted bit is wrong, whatever the score, if this noise exceeds
    p / out_scale_div: ``log2_br_failure`` = log2 of erfc(p / (out_scale_div sigma_br sqrt 2)) / 2.
    """
    N, n_s = params.N, params.n_s
    unit = P / (2 * N)
    h = n_s / 2 if hamming_weight is None else hamming_weight
    s_round = _math.sqrt((h + 1) / 12)
    ks_noise = params.sigma_ks * _math.sqrt(params.n * sum(digit_second_moments(params.ks_base_log2, params.ks_levels)))
    s_ks = ks_noise / unit
    s_in, rho, kappa = 0.0, 1.0, None
    if score_max is not None:
        kappa = params.kappa(score_max)
        s_in = kappa * input_noise_std / unit
        rho = kappa * params.delta * score_max / (P / 2)
    s_tot = _math.sqrt(s_round ** 2 + s_ks ** 2 + s_in ** 2)
    s_br = params.sigma_bsk * _math.sqrt(
        n_s * 2 * N * sum(digit_second_moments(params.bsk_base_log2, params.bsk_levels)))
    x = (P / params.out_scale_div) / (s_br * _math.sqrt(2))
    if x < 25:
        log2_fail = _math.log2(max(0.5 * _math.erfc(x), 1e-320))
    else:                                           # erfc(x) ~ exp(-x^2) / (x sqrt(pi))
        log2_fail = (-x * x - _math.log(2 * x * _math.sqrt(_math.pi))) / _math.log(2)
    bands = {"2^-%d" % b: _math.sqrt(2 * b * _math.log(2)) * s_tot / (rho * N) for b in (20, 40, 64, 128)}
    return {"sigma_round_units": s_round, "sigma_ks_noise": ks_noise, "sigma_ks_units": s_ks,
            "sigma_in_units": s_in, "sigma_total_units": s_tot,
            "sigma_total_fraction_of_score_max": s_tot / (rho * N),
            "kappa": kappa, "rho": rho, "bands_fraction_of_score_max": bands,
            "sigma_br": s_br, "out_margin_sigmas": (P / params.out_scale_div) / s_br,
            "log2_br_failure": log2_fail}



def preset_sec128() -> "SignParams":
    """"sec128": N = 2048, n_s = 1024, input dimension n = 2560 (lwe.preset("sec128")).
    Bootstrapping-key gadget unchanged (base 2^8, 8 levels); key-switch gadget base 2^4,
    16 levels (the base-2^8 one would multiply the key-switch noise standard deviation by 11.3,
    sqrt of the ratio of sum_j E[d_j^2] of digit_second_moments, see sign_noise_model).
    sigma_ks = 2^42, sigma_bsk = 2^22.  See SIGN_PRESET_INFO for the estimator figures."""
    return SignParams(n=2560, delta_log2=30, n_s=1024, N=2048,
                      bsk_base_log2=8, bsk_levels=8, sigma_bsk=float(1 << 22),
                      ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 42))


def preset_sec128_fast() -> "SignParams":
    """"sec128_fast": the same instances as "sec128" (same security) with a coarser
    bootstrapping-key gadget, base 2^16 and 4 levels: half the transforms per step and
    half the bootstrapping key.  Possible because the ring noise needed at N = 2048 is
    tiny; the digits to range-check are 17-bit instead of 9-bit."""
    return SignParams(n=2560, delta_log2=30, n_s=1024, N=2048,
                      bsk_base_log2=16, bsk_levels=4, sigma_bsk=float(1 << 22),
                      ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 42))


def preset_sec128_lean() -> "SignParams":
    """"sec128_lean": N = 1024 (half the ring), n_s = 1024, n = 2560.  At N = 1024 the
    ring key needs sigma_bsk = 2^41 for 128 bits, and with that much noise the base-2^8
    gadget no longer decrypts (the output noise would be 2^59.2 against p/8 = 2^61), so the
    gadget is base 2^6 with 11 levels.  Decision band twice as wide as "sec128"."""
    return SignParams(n=2560, delta_log2=30, n_s=1024, N=1024,
                      bsk_base_log2=6, bsk_levels=11, sigma_bsk=float(1 << 41),
                      ks_base_log2=4, ks_levels=16, sigma_ks=float(1 << 42))


SIGN_PRESETS = {"demo": SignParams, "sec128": preset_sec128, "sec128_fast": preset_sec128_fast,
                "sec128_lean": preset_sec128_lean}

# Lattice-estimator figures for each set (bench/params_128.md, section 3; commit 67e4e7d of
# malb/lattice-estimator, default cost model RC.MATZOV; core-SVP = LWE.estimate.rough).
# Per instance: (bits = log2 of the cheapest attack, cheapest attack, core-SVP bits).
# "probe": the input ciphertexts (ternary key of dimension n, sigma = 3.2: lwe.preset("sec128"),
# or lwe.preset("demo") for the demo); "small": the key-switching key (binary key of dimension
# n_s, sigma_ks); "ring": the bootstrapping key and the output bit (binary key of dimension N,
# sigma_bsk).  The chain is as strong as its weakest instance ("bits").
SIGN_PRESET_INFO = {
    "demo": {"lwe_preset": "demo", "bits": 54.5,
             "probe": (54.5, "bdd", 23.1), "small": (58.1, "bdd", 28.6), "ring": (117.7, "matzov dual", 90.9),
             "note": "NOT secure: block sizes 76 and 93 are practical"},
    "sec128": {"lwe_preset": "sec128", "bits": 133.6,
               "probe": (133.6, "bdd", 104.8), "small": (136.7, "matzov dual", 111.1),
               "ring": (152.7, "matzov dual", 125.8)},
    "sec128_fast": {"lwe_preset": "sec128", "bits": 133.6,
                    "probe": (133.6, "bdd", 104.8), "small": (136.7, "matzov dual", 111.1),
                    "ring": (152.7, "matzov dual", 125.8)},
    "sec128_lean": {"lwe_preset": "sec128", "bits": 131.5,
                    "probe": (133.6, "bdd", 104.8), "small": (136.7, "matzov dual", 111.1),
                    "ring": (131.5, "matzov dual", 105.4)},
}



def sign_preset(name: str) -> "SignParams":
    """SignParams of a named set: "demo" (the class defaults, NOT secure) or one of the
    128-bit sets below."""
    try:
        return SIGN_PRESETS[name]()
    except KeyError:
        raise ValueError("unknown sign preset %r (have %s)" % (name, sorted(SIGN_PRESETS)))


# =====================================================================================
# Both decision boundaries of the sign bootstrap, the guard margin at the wrap-around and
# the per-score accuracy figure (review findings C1, C2).
#
# After the scale and shift of tfhe.scale_and_shift and the modulus switch to Z_2N, a score s
# with input noise e sits, in units u = p/(2N) of the switched circle, at
#     pos(s, e) = kappa (Delta (s + 1/2) + e) / u        relative to the cut at  -1/2 unit
# (for the default centered shift; boundary_distances uses the configured shift exactly),
# and the bootstrap returns "s >= 0" iff the noisy rounded position lies in [0, N) (the half
# circle starting at the cut).  There are therefore TWO boundaries: the threshold (pos = 0)
# and the wrap-around (pos = N for s > 0, pos = -N for s < 0).  An admissible score near
# +-score_max can be within a fraction of a unit of the wrap: with score_max equal to the
# worst-case score, kappa = floor((p/2) / (Delta score_max)) puts +score_max at
# N - pos = N (1 - rho) - kappa Delta / (2u), which is 0.125 unit for d = 4096 at the 128-bit
# sets, against a decision noise of about 6.6 units.  The guard below refuses such a choice.
# =====================================================================================
from fractions import Fraction as _Fr


def _unit(params):
    return _Fr(P, 2 * params.N)


def _floor_float(fr):
    """A float <= the rational fr (outward rounding of a lower bound)."""
    x = float(fr)
    return x if _Fr(x) <= fr else _math.nextafter(x, -_math.inf)


def boundary_distances(params, score_max, score, input_noise=0):
    """Distances, in units u = p/(2N), of a score from the two boundaries of the bootstrap, after
    the WORST input noise of magnitude |input_noise|.

    Computed from the scaling and shift the bootstrap actually applies (params.kappa and
    params.shift, so center_rounding=False or any other configured shift is accounted for):
    the real position a = (kappa Delta s + shift) / u is rounded to the nearest integer by the
    modulus switch, so the bit is "s >= 0" iff the noisy position lies in [-1/2, N - 1/2).  For
    s >= 0 the distances are a + 1/2 (threshold) and N - 1/2 - a (wrap); for s < 0 they are
    -1/2 - a and N + 1/2 + a; each is then reduced by kappa |input_noise| / u.  Exact rational
    arithmetic; the returned distances are rounded DOWN to floats (a guard comparison against
    them is never optimistic).  Returns {"pos": a + 1/2 (float), "to_threshold": ...,
    "to_wrap": ...}; a distance <= 0 means the noiseless (or worst-noise) point is already on the
    wrong side.  Neither distance is bounded away from zero for every admissible score: the
    scores 0 and -1 sit about half a score step from the threshold, so the threshold always has
    an error band (see decision_error_bound)."""
    k, u, s = params.kappa(score_max), _unit(params), int(score)
    a = _Fr(k * params.delta * s + params.shift(score_max)) / u
    half = _Fr(1, 2)
    noise = _Fr(k * abs(int(input_noise))) / u
    if s >= 0:
        thr, wrap = a + half - noise, params.N - half - a - noise
    else:
        thr, wrap = -half - a - noise, params.N + half + a - noise
    return {"pos": float(a + half), "to_threshold": _floor_float(thr), "to_wrap": _floor_float(wrap)}


def decision_sigma_bound(params, hamming_weight=None, worst_digits=True):
    """Standard deviation (units p/(2N)) of the decision noise of the CHAIN, conservative in the
    two places where sign_noise_model takes an average:
      * the key weight: h = n_s (every key) unless a weight is given (sign_noise_model uses
        n_s/2, the average);
      * the key-switch digits: worst_digits replaces E[d_j^2] by the largest square a digit of
        chain_c's canonical decomposition can take, (B_j/2)^2, so the bound holds for every
        input, not on average (the KSK errors are independent of the digits, so conditional on
        the digits the key-switch noise is Gaussian with variance sigma_ks^2 sum d_ij^2).
    The rounding term remains the usual heuristic: (h + 1) independent uniforms on [-1/2, 1/2]
    (the rounding errors are deterministic functions of the input and the key; treating them as
    independent uniforms is the standard TFHE assumption, not a theorem)."""
    N, n_s = params.N, params.n_s
    h = n_s if hamming_weight is None else hamming_weight
    s_round = _math.sqrt((h + 1) / 12)
    if worst_digits:
        lb, L = params.ks_base_log2, params.ks_levels
        top = 64 - lb * (L - 1)
        dsq = [4.0 ** (lb - 1)] * (L - 1) + [4.0 ** (top - 1)]
    else:
        dsq = digit_second_moments(params.ks_base_log2, params.ks_levels)
    s_ks = params.sigma_ks * _math.sqrt(params.n * sum(dsq)) / (P / (2 * N))
    return _math.sqrt(s_round ** 2 + s_ks ** 2)


def _tail(dist, sigma):
    """One-sided sub-Gaussian tail exp(-(dist/sigma)^2 / 2); 1 for dist <= 0."""
    if dist <= 0:
        return 1.0
    return _math.exp(-0.5 * (dist / sigma) ** 2)


def _log2_tail(dist, sigma):
    """log2 of _tail (no underflow): -(dist/sigma)^2 / (2 ln 2); 0 for dist <= 0."""
    if dist <= 0:
        return 0.0
    return -0.5 * (dist / sigma) ** 2 / _math.log(2)


def _log2_sum(logs):
    """log2 of a sum of probabilities given by their log2, capped at 0 (probability 1) and
    rounded up by a few ulps."""
    m = max(logs)
    v = m + _math.log2(sum(2.0 ** (x - m) for x in logs))
    return min(0.0, _math.nextafter(_math.nextafter(v, _math.inf), _math.inf))


def output_sigma_bound(params, worst_digits=True):
    """Standard deviation of the output (blind-rotation) noise, sigma_bsk sqrt(n_s 2N sum_j D_j):
    D_j = E[d_j^2] of digit_second_moments (worst_digits=False: the TYPICAL figure of
    sign_noise_model, average digits of a uniform input) or the largest square a canonical
    digit can take, (B_j/2)^2 (worst_digits=True: an envelope on the digit norm for every
    input, including digits a prover chooses).  Conditional on the digits, the BSK errors give
    a Gaussian with this variance or less; this is a bound on a norm, not a proof that the
    output noise is Gaussian for adaptively chosen inputs."""
    lb, L = params.bsk_base_log2, params.bsk_levels
    if worst_digits:
        top = 64 - lb * (L - 1)
        dsq = [4.0 ** (lb - 1)] * (L - 1) + [4.0 ** (top - 1)]
    else:
        dsq = digit_second_moments(lb, L)
    return params.sigma_bsk * _math.sqrt(params.n_s * 2 * params.N * sum(dsq))


def decision_error_bound(params, score_max, score, input_noise=0, hamming_weight=None, worst_digits=True):
    """The accuracy figure of the sign bootstrap at ONE score: a MODEL upper bound on the
    probability that the decrypted bit differs from [score >= 0], split by event:
        P(wrong) <= exp(-(D_thr / sigma)^2 / 2) + exp(-(D_wrap / sigma)^2 / 2) + P(output),
        P(output) = exp(-(m1 / sigma_out)^2 / 2) + exp(-(m2 / sigma_out)^2 / 2),
    D = boundary_distances(...) with the worst input noise, sigma = decision_sigma_bound(...),
    sigma_out = output_sigma_bound(...), m1 = p/out_scale_div the distance of the output value
    from the decoding boundary at 0 and m2 = p/2 - p/out_scale_div the distance from the far
    periodic boundary at p/2.

    ``worst_digits`` selects ONE mode for every term: True (default, "worst-digit") uses the
    largest canonical digits for both the key-switch (decision) and the blind-rotation (output)
    noise; False ("typical") uses the average digits of a uniform input for both.  The
    "typical" mode is an estimate, not a bound for chosen inputs.

    Assumptions (not proven here): the rounding errors are modelled as independent uniforms
    (the standard TFHE heuristic) and the key-switch and BSK errors as independent of the
    digits; the sub-Gaussian tail is then the standard bound for such sums.  With inputs chosen
    after the public keys are seen, independence is a modelling assumption.

    Returns a dict with the mode, the distances, the log2 of every term ("log2_p_threshold",
    "log2_p_wrap", "log2_p_output", "log2_total", rounded up, never underflowing) and the
    corresponding probabilities (which may underflow to 0.0 as floats; use the log2 fields)."""
    D = boundary_distances(params, score_max, score, input_noise)
    sig = decision_sigma_bound(params, hamming_weight, worst_digits)
    s_out = output_sigma_bound(params, worst_digits)
    m1 = P / params.out_scale_div
    m2 = P / 2 - m1
    l_thr, l_wrap = _log2_tail(D["to_threshold"], sig), _log2_tail(D["to_wrap"], sig)
    l_out = _log2_sum([_log2_tail(m1, s_out), _log2_tail(m2, s_out)])
    l_tot = _log2_sum([l_thr, l_wrap, l_out])
    return {"mode": "worst-digit" if worst_digits else "typical",
            "sigma_units": sig, "sigma_out": s_out,
            "to_threshold_units": D["to_threshold"], "to_wrap_units": D["to_wrap"],
            "log2_p_threshold": l_thr, "log2_p_wrap": l_wrap, "log2_p_output": l_out, "log2_total": l_tot,
            "p_threshold": 2.0 ** l_thr, "p_wrap": 2.0 ** l_wrap, "p_output": 2.0 ** l_out,
            "total": 2.0 ** l_tot}


def wrap_guard(params, score_max, score_bound, input_noise_max=0, tail_bits=40, hamming_weight=None,
               worst_digits=True):
    """The guard margin at the wrap-around: True iff every score s with |s| <= score_bound and
    every input noise |e| <= input_noise_max sits at least z sigma from the wrap, z = sqrt(2
    tail_bits ln 2) (one-sided sub-Gaussian tail 2^-tail_bits), sigma = decision_sigma_bound.
    The distances come from boundary_distances, i.e. from the kappa and shift the bootstrap
    actually uses (a custom shift or center_rounding=False is accounted for) and are rounded
    down; the required margin is rounded up.  The position is affine in s, so the extreme
    scores +-score_bound are the closest to the wrap.

    This guards the WRAP only.  No guard forces individual scores away from zero: scores near
    the threshold (0 and -1 are about half a score step from it) keep an error band, quantified
    per score by decision_error_bound.  Returns (ok, details)."""
    if type(tail_bits) is not int or tail_bits < 1 or int(input_noise_max) < 0 or int(score_bound) < 0:
        raise ValueError("wrap_guard: tail_bits must be a positive int, input_noise_max and score_bound >= 0")
    if int(score_bound) > int(score_max):
        return False, {"reason": "score_bound above score_max"}
    sig = decision_sigma_bound(params, hamming_weight, worst_digits)
    need = _math.nextafter(_math.sqrt(2 * tail_bits * _math.log(2)) * sig, _math.inf)
    hi = boundary_distances(params, score_max, int(score_bound), input_noise_max)["to_wrap"]
    lo = boundary_distances(params, score_max, -int(score_bound), input_noise_max)["to_wrap"]
    d = min(hi, lo)
    return d >= need, {"to_wrap_units": d, "required_units": need, "sigma_units": sig, "tail_bits": tail_bits}


def guarded_score_max(params, score_bound, input_noise_max=0, tail_bits=40, hamming_weight=None,
                      worst_digits=True):
    """A score_max (>= score_bound) that passes wrap_guard: the bound grown by the guard margin
    (about required_units / N of it), then increased in steps of 1/4096 until it passes."""
    sig = decision_sigma_bound(params, hamming_weight, worst_digits)
    need = _math.sqrt(2 * tail_bits * _math.log(2)) * sig
    if need >= params.N / 2:
        raise ValueError("the guard margin alone exceeds half the circle")
    S = max(int(score_bound), int(_math.ceil((int(score_bound) + 1) * params.N / (params.N - need))))
    for _ in range(1 << 14):
        if wrap_guard(params, S, score_bound, input_noise_max, tail_bits, hamming_weight, worst_digits)[0]:
            return S
        S += max(1, S >> 12)
    raise ValueError("no guarded score_max found")
