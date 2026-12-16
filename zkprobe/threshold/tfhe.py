"""Sign bootstrap over the Goldilocks prime: LWE(score) -> LWE(sign bit).

README
======
Goal.  Bob holds ct = (a, b), an LWE encryption under Alice's big ternary key S_big
with phase  b - <a, S_big> = Delta*s + e  (mod p),  s the signed probe score.  Alice
must learn only the bit [s >= 0].  Bob runs eval_sign with Alice's public evaluation
keys and returns an LWE ciphertext whose phase is +p/8 or -p/8 (plus small noise that
is independent of |s| up to the blind-rotation noise); Alice decrypts one bit.

Algorithm (eval_sign), everything modulo p = 2^64 - 2^32 + 1:
 1. Scale.  Multiply ct by the public integer kappa = floor(p/2 / (Delta*score_max))
    and add kappa*Delta/2 to b.  The phase becomes kappa*Delta*(s + 1/2) + kappa*e,
    which lies in (-p/2, p/2) for |s| < score_max: the score sign is the sign of the
    centred phase, score 0 counts as positive, nothing wraps.  (With
    params.center_rounding, the default, the added constant is params.shift(score_max)
    = kappa*Delta/2 - p/(4N): the extra half modulus-switch unit compensates the
    rounding of step 3, which would otherwise put the threshold at -1/2 unit.)
 2. Key switch from S_big (dim n) to the small binary key (dim n_s) with an exact
    signed digit decomposition of every a_i and the key-switching key.
 3. Modulus switch p -> 2N by rounding each coordinate: (a~, b~) in Z_{2N}^{n_s+1},
    with b~ - <a~, s_small> = m~ ~ phase * 2N / p  (mod 2N).
 4. Blind rotation.  acc = (0, X^{-b~} * TV) with TV = (p/8) * (1 + X + ... + X^{N-1}).
    For each i:  acc += BSK_i [x] (X^{a~_i} * acc - acc)   (CMux by the key bit, where
    [x] is the RGSW (x) GLWE external product: exact signed gadget decomposition of
    the 2 GLWE polynomials into 2*L digit polynomials, NTT, pointwise products with
    the 2L x 2 RGSW rows, sum, inverse NTT).  The result encrypts X^{-m~} * TV whose
    constant coefficient is +p/8 if m~ in [0, N) and -p/8 if m~ in [N, 2N).
 5. Sample-extract the constant coefficient: an LWE ciphertext of dimension N under
    Z read as a flat key.
decrypt_bit returns 1 iff the centred phase is positive.

Fuzz band.  Step 3 is the only lossy step.  Rounding each a_i*2N/p to an integer adds
an error uniform in [-1/2, 1/2] weighted by the key bit, so m~ carries an error of
standard deviation about sqrt(n_s/24) (binary key) in units of p/(2N), i.e.
sqrt(n_s/24)/(2N) as a fraction of p, or twice that as a fraction of score_max
(score_max maps to p/2).  With n_s = 512, N = 1024: sigma ~ 4.6/2048 ~ 0.23% of p
~ 0.45% of score_max.  Scores with |s| below a few sigma of zero (and, symmetrically,
within a few sigma of +-score_max, where the phase wraps) can be misclassified; a
4-sigma band is ~1.8% of score_max.  There is NO sharp band outside which the bit is
exact: the rounding error is a sum of ~n_s/2 uniforms, well approximated by a Gaussian,
and the error probability only decays with the distance from the decision boundary:
    P(error) = 0.5 * erfc( r * N / (sigma * sqrt(2)) ),
    sigma = sqrt((n_s/2 + 1)/12)  in units of p/(2N)   (4.63 at n_s = 512),
where r is the distance from the nearest decision boundary (score -1/2, or the
wrap-around at +-score_max) as a fraction of score_max, i.e. of the half circle p/2.
(Measured as a fraction rc of the FULL circle p, rc = r/2, the same quantity reads
0.5 * erfc(rc * 2N / (sigma * sqrt(2))).)  At the defaults n_s = 512, N = 1024:
    failure rate 2^-20:  4.76 sigma = 22.0 units:  r >= 2.15% of score_max (1.08% of p)
    failure rate 2^-33:  6.34 sigma = 29.3 units:  r >= 2.86% of score_max (1.43% of p)
(the 4-sigma band above corresponds to a failure rate of 3.2e-5 ~ 2^-15 at its edge).
These figures are the Gaussian approximation, not a measured tail.  Consequently
score_max should be the tightest bound known for |s|: the band is relative to it.
(The input noise e only shifts things by |e|/Delta < 1/16 of a score unit.)
kappa is an integer, so kappa*Delta*score_max can fall short of p/2 by up to a factor
1/kappa: for score_max = 2^28, kappa = 31 and the top 3% of the circle is unused (an
accidental guard band at +-score_max); for smaller score_max the fit is tight and the
wrap-around band at +-score_max is real.  A caller that wants a guaranteed guard band
should pass a score_max a few percent above the true bound.

Valid range.  The bit is meaningful only for  -score_max <= s < score_max.  A score
outside this range wraps around the circle and the bit FLIPS SILENTLY: nothing in
eval_sign or decrypt_bit detects it (reproduced in a review at s = +score_max and at
1.02 and 1.5 times score_max; whether a given out-of-range score flips also depends on
the unused top of the circle left by the integer kappa, see above).  score_max must
therefore come from a PROVEN bound on |s| (e.g. the integer bounds of the probe proof),
not from an estimate, and must include a guard band at least as wide as the fuzz
band for the target failure rate, since scores within the band of +-score_max are
misclassified with the same tail as scores near 0.  With score_max EQUAL to the worst-case
score, +score_max can sit a fraction of a unit from the wrap (0.125 unit of p/(2N) at
d = 4096 for the 128-bit sets, against ~6.6 units of noise): such a score is wrong about
half the time (tests/test_params_128.py measures 24/48 on a toy set).  Use
params.guarded_score_max(params, bound, input_noise_max) to choose score_max and
check_score_max_guard below (or params.wrap_guard) to check one; chain_c's verifier refuses
a score_max that fails it.  The accuracy contract at a score s is
params.decision_error_bound(params, score_max, s, input_noise_max): a model bound on
P(wrong bit) with one term per boundary (threshold, wrap) and one for the output decryption.

Security caveats.
 * NOT circuit-private.  eval_sign is deterministic: the output ciphertext is a fixed
   function of the input ciphertext and the public keys, and its noise depends on the
   input.  Alice, who holds the keys, can recompute eval_sign on encryptions of
   guessed inputs and compare, so the output reveals more to her than the bit.  No
   re-randomisation / noise flooding is applied.
 * The decrypted bit is a KEY-RECOVERY ORACLE if Bob can observe Alice's reaction to
   ciphertexts he chooses (the usual reaction / decryption-failure attack on LWE:
   LWE is only IND-CPA).  The bit must therefore only be used together with the proof
   chain that shows ct_bit was computed honestly from the committed activations;
   Alice must not act on, or reveal, the bit of an unproven ciphertext.
 * keygen draws the secrets, the errors and the public masks from the caller's numpy
   Generator (rng.integers / rng.normal), which is NOT a cryptographic generator.
   Prototype only: real keys need a CSPRNG and a proper discrete Gaussian sampler.

Narrowing the band.
 * Larger N: the band scales like sqrt(n_s)/N; N = 2^15 gives ~0.014% of score_max at
   one sigma, at ~40x the cost per CMux.  Smaller n_s helps too but costs security.
 * Multi-bootstrap large-precision sign (Liu-Micciancio-Polyakov, "Large-precision
   homomorphic sign evaluation using FHEW/TFHE"): work with a ciphertext modulus
   Q = 2N * B^k, bootstrap the low-order chunk to clear it (a "floor" bootstrap that
   removes the least significant log2(B) bits), divide by B, and repeat; after k
   rounds the remaining value fits the 2N-coefficient table and one last bootstrap
   gives the sign.  Each round costs one blind rotation and removes log2(B) bits of
   fuzz, so k rounds give a band of ~ B^-k times the single-bootstrap one without
   growing N.  Not implemented here (the Goldilocks modulus is not a power of two, so
   the digit-clearing step needs care: either an extra exact modulus switch to
   2N*B^k, with its own rounding error handled in the last digit, or homomorphic
   subtraction of bootstrapped digits at modulus p).

Trace.  With return_trace=True, eval_sign also returns a SignTrace holding every
intermediate needed by a later proof of the bootstrap (key-switch digits, the
modulus-switched ciphertext, and the digit polynomials of each external product).

This module only depends on numpy and zkprobe/threshold/_gl.py.
"""
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import numpy as np

from . import _gl as gl
from ._gl import P
from .params import SignParams


class LweCt(NamedTuple):
    a: np.ndarray        # uint64[dim]
    b: np.uint64


@dataclass
class AliceSignKey:
    s_small: np.ndarray  # int8[n_s], binary
    Z: np.ndarray        # int8[N], binary GLWE secret (also the flat LWE key of ct_bit)
    params: SignParams


@dataclass
class EvalKeys:
    ksk_lo: np.ndarray   # int64[n*ks_levels, n_s+1], low 32 bits of the KSK rows
    ksk_hi: np.ndarray   # int64[n*ks_levels, n_s+1], high 32 bits of the KSK rows
    bsk: np.ndarray      # uint64[n_s, 2*bsk_levels, 2, N], RGSW rows in NTT form
    params: SignParams

    @property
    def ksk(self) -> np.ndarray:
        """KSK as field elements: row i*ks_levels+j = LWE_small(S_big[i] * B_ks^j),
        columns 0..n_s-1 the mask, column n_s the body."""
        return (self.ksk_hi.astype(np.uint64) << np.uint64(32)) | self.ksk_lo.astype(np.uint64)


@dataclass
class SignTrace:
    kappa: int = 0
    scaled: Optional[LweCt] = None              # after step 1 (dimension n)
    ks_digits: Optional[np.ndarray] = None      # int64[n, ks_levels]
    switched: Optional[LweCt] = None            # after step 2 (dimension n_s, mod p)
    a_tilde: Optional[np.ndarray] = None        # int64[n_s] in [0, 2N)
    b_tilde: int = 0                            # in [0, 2N)
    acc_inputs: list = field(default_factory=list)   # uint64[2, N] acc before step i
    ext_digits: list = field(default_factory=list)   # int32[2, L, N] digits of X^a*acc - acc
    acc_final: Optional[np.ndarray] = None      # uint64[2, N]


# ----------------------------------------------------------------------------- helpers

def signed_decompose(x, base_log2, levels):
    """Exact signed digit decomposition of canonical field elements.

    Returns int64 digits d with shape x.shape + (levels,) such that
    sum_j d[..., j] * 2^(base_log2*j) == centred(x) over the integers (hence == x mod p).
    Digits are in [-B/2, B/2), the last one in [-B/2, B/2]. Needs base_log2*levels >= 64.
    """
    v = gl.to_signed(x)
    mask = np.int64((1 << base_log2) - 1)
    half = np.int64(1 << (base_log2 - 1))
    sh = np.int64(base_log2)
    out = np.empty(v.shape + (levels,), dtype=np.int64)
    for j in range(levels - 1):
        d = v & mask
        v = v >> sh
        carry = (d >= half).astype(np.int64)
        out[..., j] = d - (carry << sh)
        v = v + carry
    out[..., levels - 1] = v
    return out


def _gaussian(rng, sigma, shape):
    return gl.from_signed(np.rint(rng.normal(0.0, sigma, size=shape)).astype(np.int64))


def _ct(ct) -> LweCt:
    if isinstance(ct, LweCt):
        return ct
    if isinstance(ct, (tuple, list)):
        a, b = ct
    else:
        a, b = ct.a, ct.b
    return LweCt(np.asarray(a, dtype=np.uint64), np.uint64(int(b)))


def _dot_small(a, key):
    """<a, key> mod p for a small-integer key (binary/ternary int8)."""
    key = np.asarray(key)
    pos = gl.sum_mod(a[..., key == 1], axis=-1)
    if np.any(key == -1):
        pos = gl.sub(pos, gl.sum_mod(a[..., key == -1], axis=-1))
    return pos


def lwe_phase(ct, key) -> int:
    """Canonical phase b - <a, key> mod p."""
    ct = _ct(ct)
    return (int(ct.b) - int(_dot_small(ct.a, key))) % P


def centred(x: int) -> int:
    x %= P
    return x - P if x > P // 2 else x


# ----------------------------------------------------------------------------- keygen

def keygen(S_big, params: SignParams, rng):
    """Alice: sample the small LWE key and GLWE key, build KSK and BSK.

    S_big: int8[n] ternary secret of the input ciphertexts.
    rng: numpy Generator; secrets, errors and public masks are all drawn from it.
    It is NOT a cryptographic generator (prototype only, see the module docstring).
    Returns (AliceSignKey, EvalKeys)."""
    S_big = np.asarray(S_big, dtype=np.int64)
    n, n_s, N = params.n, params.n_s, params.N
    assert S_big.shape == (n,)
    s_small = rng.integers(0, 2, size=n_s, dtype=np.int8)
    Z = rng.integers(0, 2, size=N, dtype=np.int8)

    # Key-switching key: row (i, j) = LWE_{s_small}( S_big[i] * B_ks^j ).
    Lk, Bk = params.ks_levels, params.ks_base_log2
    rows = n * Lk
    A = gl.uniform(rng, (rows, n_s))
    body = gl.add(_dot_small(A, s_small), _gaussian(rng, params.sigma_ks, (rows,)))
    gad = np.array([pow(2, Bk * j, P) for j in range(Lk)], dtype=np.uint64)
    msg = gl.mul(gl.from_signed(S_big)[:, None], gad[None, :]).reshape(rows)
    body = gl.add(body, msg)
    ksk = np.concatenate([A, body[:, None]], axis=1)
    ksk_lo = (ksk & np.uint64(0xFFFFFFFF)).astype(np.int64)
    ksk_hi = (ksk >> np.uint64(32)).astype(np.int64)

    # Bootstrapping key: RGSW_Z(s_small[i]) in NTT form.
    # Row r < L :  (A + m*g_r, A*Z + E)        row L + r :  (A, A*Z + E + m*g_r)
    L, Bg = params.bsk_levels, params.bsk_base_log2
    ntt = gl.NegacyclicNTT(N)
    Zhat = ntt.fwd(gl.from_signed(Z.astype(np.int64)))
    g = np.array([pow(2, Bg * j, P) for j in range(L)], dtype=np.uint64)
    bsk = np.empty((n_s, 2 * L, 2, N), dtype=np.uint64)
    chunk = 32
    for lo in range(0, n_s, chunk):
        hi = min(n_s, lo + chunk)
        c = hi - lo
        Ahat = gl.uniform(rng, (c, 2 * L, N))            # uniform mask, sampled in NTT form
        Ehat = ntt.fwd(_gaussian(rng, params.sigma_bsk, (c, 2 * L, N)))
        Bhat = gl.add(gl.mul(Ahat, Zhat), Ehat)
        # m * g_j is a constant polynomial: its NTT is the constant in every slot.
        mg = gl.mul(s_small[lo:hi].astype(np.uint64)[:, None], g[None, :])   # (c, L)
        Ahat[:, :L, :] = gl.add(Ahat[:, :L, :], mg[:, :, None])
        Bhat[:, L:, :] = gl.add(Bhat[:, L:, :], mg[:, :, None])
        bsk[lo:hi, :, 0, :] = Ahat
        bsk[lo:hi, :, 1, :] = Bhat
    return (AliceSignKey(s_small=s_small, Z=Z, params=params),
            EvalKeys(ksk_lo=ksk_lo, ksk_hi=ksk_hi, bsk=bsk, params=params))


# ----------------------------------------------------------------------------- eval steps

def scale_and_shift(ct, params: SignParams, score_max: int):
    """Step 1: kappa * ct + (0, params.shift(score_max)). Returns (LweCt, kappa)."""
    ct = _ct(ct)
    kappa = params.kappa(score_max)
    k = np.uint64(kappa % P)
    a = gl.mul(ct.a, k)
    b = (int(ct.b) * kappa + params.shift(score_max)) % P
    return LweCt(a, np.uint64(b)), kappa


def key_switch(ct: LweCt, evk: EvalKeys, trace: Optional[SignTrace] = None) -> LweCt:
    """Step 2: big key (dim n) -> small key (dim n_s), modulus p."""
    params = evk.params
    d = signed_decompose(ct.a, params.ks_base_log2, params.ks_levels)   # (n, Lk)
    if trace is not None:
        trace.ks_digits = d
    dv = d.reshape(-1)
    # exact integer sums: |digit| <= 2^(Bk-1), limb < 2^32, rows <= 2^15  ->  < 2^63
    acc = gl.signed_combo(dv @ evk.ksk_lo, dv @ evk.ksk_hi)             # (n_s + 1,)
    a = gl.neg(acc[:-1])
    b = (int(ct.b) - int(acc[-1])) % P
    return LweCt(a, np.uint64(b))


def mod_switch(ct: LweCt, N: int):
    """Step 3: round each coordinate from Z_p to Z_{2N}. Returns (int64[n_s], int)."""
    two_n = 2 * N
    a = np.array([((int(x) * two_n + P // 2) // P) % two_n for x in ct.a], dtype=np.int64)
    b = ((int(ct.b) * two_n + P // 2) // P) % two_n
    return a, b


def external_product(bsk_i, glwe, params: SignParams, ntt, trace_list=None):
    """RGSW (NTT rows, uint64[2L, 2, N]) [x] GLWE (uint64[2, N]) -> GLWE."""
    L = params.bsk_levels
    d = signed_decompose(glwe, params.bsk_base_log2, L)      # (2, N, L)
    d = np.moveaxis(d, -1, 1)                                # (2, L, N)
    if trace_list is not None:
        trace_list.append(d.astype(np.int32))
    dhat = ntt.fwd(gl.from_signed(d.reshape(2 * L, -1)))     # (2L, N)
    prod = gl.mul(dhat[:, None, :], bsk_i)                   # (2L, 2, N)
    return ntt.inv(gl.sum_mod(prod, axis=0))                 # (2, N)


def blind_rotate(a_tilde, b_tilde, evk: EvalKeys, trace: Optional[SignTrace] = None):
    """Step 4: returns the accumulator GLWE (uint64[2, N]) encrypting X^{-m~} * TV."""
    params = evk.params
    N = params.N
    ntt = gl.NegacyclicNTT(N)
    tv = np.full(N, params.out_value, dtype=np.uint64)
    acc = np.zeros((2, N), dtype=np.uint64)
    acc[1] = gl.negacyclic_rotate(tv, -int(b_tilde))
    for i in range(params.n_s):
        ai = int(a_tilde[i])
        if trace is not None:
            trace.acc_inputs.append(acc.copy())
        if ai == 0 and trace is None:
            continue                                         # X^0*acc - acc = 0
        diff = gl.sub(gl.negacyclic_rotate(acc, ai), acc)
        acc = gl.add(acc, external_product(
            evk.bsk[i], diff, params, ntt, None if trace is None else trace.ext_digits))
    return acc


def sample_extract(acc) -> LweCt:
    """Step 5: LWE (dim N, key Z as flat vector) of the constant coefficient."""
    A, B = acc[0], acc[1]
    a = np.empty_like(A)
    a[0] = A[0]
    a[1:] = gl.neg(A[:0:-1])                                 # a_j = -A_{N-j}
    return LweCt(a, np.uint64(B[0]))


def prepare_small(ct, evk: EvalKeys, params: SignParams, score_max: int, trace=None):
    """Steps 1-3. Returns (a_tilde int64[n_s], b_tilde int) modulo 2N."""
    scaled, kappa = scale_and_shift(ct, params, score_max)
    switched = key_switch(scaled, evk, trace)
    a_t, b_t = mod_switch(switched, params.N)
    if trace is not None:
        trace.kappa, trace.scaled, trace.switched = kappa, scaled, switched
        trace.a_tilde, trace.b_tilde = a_t, b_t
    return a_t, b_t


def check_score_max_guard(params: SignParams, score_max: int, score_bound: int, input_noise_max: int = 0,
                          tail_bits: int = 40):
    """Raise ValueError unless every score |s| <= score_bound (input noise up to
    input_noise_max) sits at least sqrt(2 tail_bits ln 2) conservative standard deviations from
    the wrap-around at +-score_max (zkprobe.threshold.params.wrap_guard).  Returns the details."""
    from .params import wrap_guard
    ok, det = wrap_guard(params, score_max, score_bound, input_noise_max, tail_bits)
    if not ok:
        raise ValueError("score_max %d has no guard margin at the wrap-around: %r" % (score_max, det))
    return det


def eval_sign(ct, evk: EvalKeys, params: SignParams, score_max: int, return_trace: bool = False):
    """Bob: LWE(Delta*s + e) under S_big  ->  LWE(+-p/8) of dimension N under Z.

    score_max: public bound with |s| < score_max (the fuzz band is relative to it).
    Returns ct_bit, or (ct_bit, SignTrace) when return_trace is True."""
    trace = SignTrace() if return_trace else None
    a_t, b_t = prepare_small(ct, evk, params, score_max, trace)
    acc = blind_rotate(a_t, b_t, evk, trace)
    out = sample_extract(acc)
    if return_trace:
        trace.acc_final = acc
        return out, trace
    return out


# ----------------------------------------------------------------------------- Alice

def decrypt_phase(key: AliceSignKey, ct_bit) -> int:
    """Centred phase of ct_bit under Z (about +p/8 or -p/8)."""
    return centred(lwe_phase(ct_bit, key.Z))


def decrypt_bit(key: AliceSignKey, ct_bit) -> int:
    """1 if the score was >= 0, else 0.  Only for -score_max <= s < score_max and
    up to the Gaussian fuzz tail near the boundaries; an out-of-range score flips the
    bit silently.  Acting on the bit of an unproven ciphertext gives Bob a
    key-recovery oracle (see the module docstring)."""
    return 1 if decrypt_phase(key, ct_bit) > 0 else 0
