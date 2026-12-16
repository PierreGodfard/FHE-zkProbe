"""Ring-free sign bootstrap. Each of T positions is a separate LWE under z.

N in the shared SignParams interface means T here. Rotation is a signed
permutation of whole ciphertexts. There is no polynomial key, transform or
sample extraction. The small LWE, scaling, rounding, input range, fuzz band
and security caveats (including lack of circuit privacy) are those of tfhe.
Use keygen only for small examples. At full size use keygen_front and stream
one matrix at a time. The RNGs in this prototype are for experiments only.

Noise model (see also params.sign_noise_model)
------------------------------------------------
In units p/(2T), decision variance is (h+1)/12 for rounding at small-key
weight h, plus (2T/p)^2 times
    sigma_ks^2 n sum_j E[d_ks,j^2] + (kappa sigma_input)^2.
This is unchanged. With h=512 and the sec128 score bound the standard
deviation is 6.60 units. The 2^-128 model band is about 4.29% of score_max
at both the threshold and the wrap. There is no uniform guarantee on scores.

For mask column k a GSW row has phase -s_i z_k g_j + e, for the last
column +s_i g_j + e. Exact recomposition thus selects the old or shifted
phase, plus a dot product of digits with fresh row errors. Follow position
zero backwards through the signed permutations. Only ONE predecessor
contributes at each step, even though the T dot products share errors.
With w = n_acc + 1, B = 2^b, L levels and independent rounded Gaussians,
    sigma_br^2 ~ sigma_bsk^2 n_s w sum_j E[d_j^2].
Use B^2/12 + 1/6 per balanced digit, replacing b by 64-b(L-1) for
the top digit (uniform-input heuristic, early sparse steps can be quieter).
A conservative check dispenses with uniform digits. Conditional on earlier
steps the coefficients are fixed, |d| <= B/2. The path depends on small
key bits and rotations, independent of GSW errors. Iterating Gaussian
moment bounds gives variance proxy V = sigma_bsk^2 n_s w L (B/2)^2.
Reserve n_s w L B/4 for rounding each Gaussian by at most 1/2. The chance
of changing the switched bit is at most
    2 exp(-(floor(p/8) - rounding_reserve)^2 / (2V))
under that sampling model. Both full presets clear 128 bits even here.
This tail concerns the output only, separate from the decision band.
"""
from dataclasses import dataclass
import math

import numpy as np

from . import _gl as gl, tfhe
from .params import SignParams, digit_second_moments, sign_noise_model


@dataclass(frozen=True)
class LweBootParams(SignParams):
    n: int = 2560
    n_s: int = 1024
    N: int = 2048
    ks_base_log2: int = 4
    ks_levels: int = 16
    sigma_ks: float = 2.0**42
    n_acc: int = 1024
    bsk_base_log2: int = 5
    bsk_levels: int = 13
    sigma_bsk: float = 2.0**41

    @property
    def T(self):
        return self.N

    @property
    def width(self):
        return self.n_acc + 1

    @property
    def rows(self):
        return self.width * self.bsk_levels

    def __post_init__(self):
        super().__post_init__()
        if self.n_acc < 1 or self.rows * (1 << (self.bsk_base_log2 - 1)) >= 1 << 31:
            raise ValueError("signed 32-bit-limb sums must fit int64")


PRESETS = {
    "lwe1024": LweBootParams(),
    "lwe2048": LweBootParams(n_acc=2048, bsk_base_log2=16, bsk_levels=4, sigma_bsk=2.0**14),
}


def noise_model(params, **kwargs):
    result = sign_noise_model(params, **kwargs)
    b, L = params.bsk_base_log2, params.bsk_levels
    terms = params.n_s * params.width
    sigma = params.sigma_bsk * math.sqrt(terms * sum(digit_second_moments(b, L)))
    half = 1 << (b - 1)
    reserve = terms * L * half / 2
    worst = params.sigma_bsk * half * math.sqrt(terms * L)
    x = max(0, params.out_value - reserve) / worst
    result.update(sigma_br=sigma, out_margin_sigmas=params.out_value / sigma,
                  worst_sigma_br=worst, log2_br_failure=min(0, 1 - x*x / (2 * math.log(2))))
    return result


@dataclass
class EvalKeys:
    ksk_lo: np.ndarray
    ksk_hi: np.ndarray
    params: LweBootParams
    bsk: np.ndarray | None = None   # [n_s, rows, width], small examples only

    def matrix_at(self, i):
        if self.bsk is None:
            raise ValueError("no stored BSK, supply a matrix_at(i) callback")
        return self.bsk[i]


def keygen_front(S_big, params, rng):
    """Same KSK as tfhe.keygen, without constructing any RGSW rows."""
    S_big = np.asarray(S_big, dtype=np.int64)
    if S_big.shape != (params.n,):
        raise ValueError("wrong input key dimension")
    s = rng.integers(0, 2, params.n_s, dtype=np.int8)
    z = rng.integers(0, 2, params.n_acc, dtype=np.int8)
    L = params.ks_levels
    rows = params.n * L
    mask = gl.uniform(rng, (rows, params.n_s))
    body = gl.add(tfhe._dot_small(mask, s), tfhe._gaussian(rng, params.sigma_ks, (rows,)))
    gadget = np.array([pow(2, params.ks_base_log2*j, gl.P) for j in range(L)], np.uint64)
    msg = gl.mul(gl.from_signed(S_big)[:, None], gadget).reshape(rows)
    ksk = np.column_stack((mask, gl.add(body, msg)))
    evk = EvalKeys((ksk & 0xffffffff).astype(np.int64), (ksk >> 32).astype(np.int64), params)
    return tfhe.AliceSignKey(s, z, params), evk


def gsw_matrix(key, i, rng):
    """Encrypt s_i. Keep masks uniform and apply all gadget offsets to bodies.

    This equivalent form allows deriving the *published* masks from a seed
    without disclosing a bit via the difference from the unshifted mask.
    """
    p = key.params
    mask = gl.uniform(rng, (p.rows, p.n_acc))
    body = gl.add(tfhe._dot_small(mask, key.Z), tfhe._gaussian(rng, p.sigma_bsk, (p.rows,)))
    phase = np.append(-key.Z, 1) * int(key.s_small[i])
    gadget = np.array([pow(2, p.bsk_base_log2*j, gl.P) for j in range(p.bsk_levels)], np.uint64)
    msg = gl.mul(gl.from_signed(phase)[:, None], gadget).reshape(p.rows)
    return np.column_stack((mask, gl.add(body, msg)))


def keygen(S_big, params, rng):
    """Materialize a toy evaluation key for repeated CPU/GPU evaluations."""
    if params.n_s * params.rows * params.width * 8 > 2**30:
        raise ValueError("large BSK: use keygen_front and stream GSW matrices")
    key, evk = keygen_front(S_big, params, rng)
    evk.bsk = np.empty((params.n_s, params.rows, params.width), np.uint64)
    for i in range(params.n_s):
        evk.bsk[i] = gsw_matrix(key, i, rng)
    return key, evk


def external_product(matrix, diff, params):
    digits = tfhe.signed_decompose(diff, params.bsk_base_log2, params.bsk_levels)
    digits = digits.reshape(params.T, params.rows)
    return gl.signed_combo(digits @ (matrix & 0xffffffff).astype(np.int64),
                           digits @ (matrix >> 32).astype(np.int64))


def blind_rotate(a_tilde, b_tilde, evk, matrix_at=None):
    p = evk.params
    if matrix_at is None:
        matrix_at = evk.matrix_at
    acc = np.zeros((p.T, p.width), np.uint64)
    tv = np.full(p.T, p.out_value, np.uint64)
    acc[:, -1] = gl.negacyclic_rotate(tv, -int(b_tilde))
    for i in range(p.n_s):
        shifted = gl.negacyclic_rotate(acc.T, int(a_tilde[i])).T
        acc = gl.add(acc, external_product(matrix_at(i), gl.sub(shifted, acc), p))
    return acc


def eval_sign(ct, evk, params, score_max, matrix_at=None):
    """Return position zero, directly decryptable by tfhe.decrypt_bit."""
    a, b = tfhe.prepare_small(ct, evk, params, score_max)
    row = blind_rotate(a, b, evk, matrix_at)[0]
    return tfhe.LweCt(row[:-1].copy(), row[-1])
