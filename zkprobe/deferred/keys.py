"""Alice's one-time key material for the deferred-comparison protocol.

Encryption scheme: packed Regev (PVW-style) LWE over the Goldilocks modulus
q = p = 2^64 - 2^32 + 1.  One mask vector a in F_p^n per row and SLOTS = 1 + C
body slots, slot k with its own secret column S[:, k] (ternary).

    DELTA = 2^32 - 1.   p - 1 = 2^32 * DELTA, so DELTA * 2^32 = -1 (mod p):
    a slot holds a plaintext in Z_{2^32} and a wrap-around of the plaintext
    only moves the phase by 1.

Rows (all mask vectors come from a public seed, SHAKE-256):
    probe rows  i < d     b_i[0] = <A_i, S_0> + e + DELTA * G * w_i
                          b_i[k] = <A_i, S_k> + e                (k >= 1)
    re-randomisation rows j < m     encryptions of 0 in every slot
    authentication rows   t < 32    encryption of 0 in slot 0 and in every slot
                          that does not belong to wire t; in slot 1 + 4 t + c
                          (c < 4) an encryption of DELTA * 4 * D_c
D = (D_0, ..., D_3), four 30-bit chunks, D_0 odd, is Alice's secret global
offset (the correlated-OT / MAC key of the garbled-circuit input wires).

Everything here is numpy; `small_dot` also accepts CuPy arrays.

RANDOMNESS: key generation takes a numpy Generator (reproducible tests).  A
deployment must use a cryptographic generator; numpy's PCG64 is not one.
"""
import hashlib
import math
import os
from dataclasses import dataclass, replace

import numpy as np

from ..canon import canon
from ..field import P, add, mul, from_int, xp_of, to_np

U64 = np.uint64

WIRES = 32                 # bits of the mask r = wires of Bob's garbled-circuit input
CHUNKS = 4                 # authentication chunks per wire
CHUNK_BITS = 30            # bits per chunk (wire keys are CHUNKS * CHUNK_BITS = 120 bits)
C = WIRES * CHUNKS         # authentication slots
SLOTS = 1 + C              # body slots of a packed ciphertext
DELTA = (1 << 32) - 1      # plaintext scale; p - 1 = 2^32 * DELTA
AUTH_GUARD = 4             # authentication payloads are multiplied by 4 (two guard bits)
MASK32 = (1 << 32) - 1
CHUNK_MASK = (1 << CHUNK_BITS) - 1

assert P - 1 == (1 << 32) * DELTA


@dataclass(frozen=True)
class EncParams:
    """Parameters of the packed LWE scheme.  n is a free parameter.  Two LWE
    instances decide it (lattice estimator, bench/params_128.md):
      * the key rows (ternary secret, sigma = 3.2): 54.5 bits at n = 1024,
        133.6 bits at n = 2560;
      * Bob's binary re-randomiser u with m = 2 n rows, which is LWE of
        dimension n with binary secret and error and n samples (section 2.d
        there): 51.9 bits at n = 1024, 125.6 at n = 2560, 152.1 at n = 3072.
    So the 128-bit setting of this protocol is n = 3072 (preset "sec128")."""
    n: int = 1024
    m: int = 0                 # re-randomisation rows; 0 means 2 * n
    sigma: float = 3.2
    tail: float = 6.0          # errors are clipped to +-ceil(tail * sigma)
    guard: int = 8             # G: the score is encrypted as DELTA * G * s
    act_bits: int = 8          # activations are signed act_bits-bit integers
    w_bound: int = 127         # |w_i| <= w_bound
    name: str = "custom"

    @property
    def m_rows(self):
        return self.m if self.m else 2 * self.n

    @property
    def error_bound(self):
        return int(math.ceil(self.tail * self.sigma))

    @property
    def x_bound(self):
        return 1 << (self.act_bits - 1)


PRESETS = {
    # toy: tests only, no security at all
    "toy": EncParams(n=32, m=64, name="toy"),
    # the two lwe.py presets.  "demo" is NOT secure (about 52 bits).  "standard" has
    # 133.6 bits for Alice's key but only 125.6 bits for Bob's re-randomiser.
    "demo": EncParams(n=1024, name="demo"),
    "standard": EncParams(n=2560, name="standard"),
    # the 128-bit setting: n = 3072, m = 2 n = 6144 (re-randomiser 152.1 bits; the key
    # rows at n = 3072, sigma 3.2: 162.4 bits, bench/params_128.md table 2.a)
    "sec128": EncParams(n=3072, name="sec128"),
}


def preset(name, **overrides):
    try:
        prm = PRESETS[name]
    except KeyError:
        raise ValueError("unknown preset %r (have %s)" % (name, sorted(PRESETS)))
    return replace(prm, **overrides) if overrides else prm


def proven_w_abs(params):
    """Largest |w_i| of the weight range the key proof establishes.  The proof
    (keyproof.py) shows w_i + 2^(wb-1) in [0, 2^wb) with wb =
    w_bound.bit_length() + 1, i.e. w_i in [-2^(wb-1), 2^(wb-1) - 1]: for
    w_bound = 127 that is [-128, 127], one value more than key generation's
    |w_i| <= 127.  Every score bound and every threshold clamp uses this
    figure, so the comparison is exact for ANY key that has a valid proof,
    not only for one that key generation produced."""
    return 1 << int(params.w_bound).bit_length()


def bounds(d, params, x_bound=None):
    """Public worst-case integer bounds (used identically by Alice and Bob).

    noise_max : |noise| of ANY slot of an evaluated ciphertext, for any x with
                -x_bound <= x_i < x_bound and any bits u, R (errors clipped at
                error_bound): (d * x_bound + m + 32) * error_bound.  Bob
                replaces it with the key proof's figure (error bound 32,
                keyproof.proven_bounds).
    score_max : |<w, x>| <= d * proven_w_abs * x_bound: the PROVEN weight range
                ([-128, 127] for w_bound = 127), not key generation's |w_i| <= 127.
                With both factors at -128 the score reaches this value.
    t_max     : largest |threshold| Alice may use (she clamps to it; a threshold
                beyond score_max + 1 gives the same decision as score_max + 1
                for every score the proven ranges allow).
    Requirements (ValueError otherwise):
      * guard G even and >= 4 (the slot-0 carry is in {-1, 0, 1});
      * noise_max + 3 < DELTA   (carry of every slot in {-1, 0, 1});
      * G * (2 * score_max + 1) + G / 2 + 1 < 2^31   (the comparison is the sign
        of a 32-bit two's-complement number).  At x_bound = 128, G = 8 this
        holds up to d = 8191 and fails at d = 8192.
    """
    x_bound = params.x_bound if x_bound is None else int(x_bound)
    G = params.guard
    E = params.error_bound
    noise_max = (d * x_bound + params.m_rows + WIRES) * E
    score_max = d * proven_w_abs(params) * x_bound
    t_max = score_max + 1
    reasons = []
    if G < 4 or G % 2:
        reasons.append("guard factor must be even and >= 4")
    if noise_max + 3 >= DELTA:
        reasons.append("worst-case noise %d does not stay below DELTA" % noise_max)
    if G * (score_max + t_max) + G // 2 + 1 >= (1 << 31):
        reasons.append("G * (score_max + t_max) = %d does not fit in 31 bits"
                       % (G * (score_max + t_max)))
    if reasons:
        raise ValueError("deferred-comparison bounds violated: " + "; ".join(reasons))
    return {"noise_max": noise_max, "score_max": score_max, "t_max": t_max,
            "x_bound": x_bound, "error_bound": E}


def _exact_int(v, lo, what):
    """``v`` as a Python int >= lo; bool, float, numpy scalars and anything
    else are refused (no silent narrowing or truncation)."""
    if type(v) is not int or v < lo:
        raise ValueError("%s must be a Python int >= %d" % (what, lo))
    return v


def leakage_bounds(d, params, error_bound=None, x_bound=None, key_proof_params=None):
    """Figures for TWO NAMED CHANNELS of one ciphertext, for a key whose
    errors lie in [-error_bound, error_bound].  docs/DEFERRED.md section 7.2
    derives them; this function only evaluates the formulas (Python integers
    and floats).  They are NOT a bound on what Alice learns: the mask vector
    a_out, the dependence between the channels, and the garbled reply are
    outside them, and no bound on Alice's joint view is proven.

    Which error bound:
      * key_proof_params (keyproof.KeyProofParams): the bound the key proof
        establishes under that verifier policy, 2^(error_bits - 1) (32 for the
        default six error bits; 128 for eight).  Use this for "any key that
        the verifier with this policy accepts".
      * error_bound (a Python int >= 0): that bound, as given.
      * neither: key generation's clipping bound (params.error_bound, 20 for
        the presets): the HONEST-key figure only.
    Inputs are checked exactly (Python ints, no narrowing); ValueError if the
    span condition w <= DELTA fails (the edge-pairing formula does not apply).

    B = noise_max = (d * x_bound + m + 32) * error_bound.

    auth_bits_per_slot : upper bound, in bits, on I(H_k ; l_k | y_k, key),
        where Alice reads l_k = nu_k + H_k from authentication slot k and
        H_k = eta_k - j_k is the slot noise minus the reduction quotient
        j_k = [R_t D_c + mu_k >= 2^30] = R_t [y_k < D_c].  At fixed key and
        payload y_k, H_k lies in [-B - 1, B] (span w = 2B + 1), nu_k is
        uniform on [0, DELTA) and independent of (H_k, y_k), and then
        I = sum_i H_b(F(i)) / DELTA <= w / DELTA for ANY conditional law of
        H_k (edge pairing, valid for w <= DELTA).  The payload y_k is NOT
        independent of l_k (j_k depends on y_k), so the bound is stated
        conditionally on the payloads: it survives conditioning on y, the key
        and any prior on x; it does NOT survive conditioning on further
        observations correlated with (x, u, R) such as a_out or slot 0.
    auth_bits_per_ciphertext : C * auth_bits_per_slot, a bound on
        I(l_1..l_C ; (x, u, R) | y, key): given the inputs and y the pads nu_k
        are independent, so the per-slot terms add even when the H_k are
        correlated.
    slot0_tv : upper bound on the statistical distance of the slot-0 phase
        from uniform on Z_p, conditioned on x, u and the key ONLY and averaged
        over a fresh uniform mask r (the 32 bits R) and the low pad r_low:
        1/p + (32 * error_bound + 1) / DELTA.  A MARGINAL statement: given R
        (or anything that depends on it, e.g. the authentication slots or
        a_out) only r_low varies and the phase is far from uniform (distance
        1 - DELTA / p).  The mask-dependent displacement is <R, e''[:, 0]>
        (at most 32 * error_bound) plus one unit from the reduction of
        DELTA (G s + r) modulo p.
    """
    from . import keyproof as _kp          # keyproof imports this module
    d = _exact_int(d, 1, "d")
    if type(params) is not EncParams:
        raise ValueError("params must be keys.EncParams")
    if key_proof_params is not None:
        if error_bound is not None:
            raise ValueError("give error_bound or key_proof_params, not both")
        E = _kp.proven_bounds(d, params, key_proof_params)["error_bound"]
        source = "key proof (error_bits = %d)" % key_proof_params.error_bits
    elif error_bound is not None:
        E = _exact_int(error_bound, 0, "error_bound")
        source = "given"
    else:
        E = params.error_bound
        source = "key generation's clipping (honest key only)"
    x_bound = params.x_bound if x_bound is None else _exact_int(x_bound, 1, "x_bound")
    B = (d * x_bound + params.m_rows + WIRES) * E
    w = 2 * B + 1
    if w > DELTA:
        raise ValueError("noise span exceeds DELTA: the edge-pairing bound does not apply")
    per_slot = w / DELTA
    return {"error_bound": E, "error_bound_source": source, "B": B, "span": w,
            "auth_bits_per_slot": per_slot,
            "auth_bits_per_ciphertext": C * per_slot,
            "slot0_tv": 1.0 / P + (WIRES * E + 1) / DELTA,
            "covers": "two channels only (authentication low parts given the payloads; slot 0 "
                      "marginally over a fresh mask); not a_out, not their joint dependence, "
                      "not the garbled reply; no bound on the joint view is proven"}


# ---------------------------------------------------------------- arithmetic
def _limbs_f64(M, bits):
    """Split a uint64 matrix into float64 limbs of ``bits`` bits (low first)."""
    xp = xp_of(M)
    mask = U64((1 << bits) - 1)
    return [((M >> U64(bits * j)) & mask).astype(xp.float64) for j in range(64 // bits)]


class LimbMatrix:
    """A uint64 matrix M (rows, cols) prepared for exact products W @ M mod p
    with SMALL integer W through float64 BLAS (numpy or CuPy).

    Exactness: every partial sum is an integer of magnitude at most
    L1(W row) * (2^bits - 1); `dot` checks that this is below 2^53."""

    def __init__(self, M, bits=32):
        self.xp = xp_of(M)
        self.shape = M.shape
        self.bits = bits
        self.limbs = _limbs_f64(M, bits)

    def dot(self, W):
        """(T, rows) small signed integers times M -> uint64 (T, cols) mod p."""
        xp = self.xp
        W = xp.asarray(W)
        one = W.ndim == 1
        if one:
            W = W[None, :]
        Wf = W.astype(xp.float64)
        l1 = float(to_np(xp.abs(Wf).sum(axis=1).max())) if W.size else 0.0
        if l1 * float((1 << self.bits) - 1) >= float(1 << 53):
            raise ValueError("small_dot: integer weights too large for exact float64 sums")
        out = None
        for j, L in enumerate(self.limbs):
            part = from_int((Wf @ L).astype(xp.int64))
            if j:
                part = mul(part, U64((1 << (self.bits * j)) % P))
            out = part if out is None else add(out, part)
        return out[0] if one else out


def small_dot(W, M):
    """Exact W @ M mod p for small integer W (T, rows) and uint64 M (rows, cols)."""
    xp = xp_of(M)
    W = xp.asarray(W)
    l1 = float(to_np(xp.abs(W.astype(xp.float64)).sum(axis=-1).max())) if W.size else 0.0
    bits = 32 if l1 * float(MASK32) < float(1 << 53) else 16
    return LimbMatrix(M, bits).dot(W)


def dot_small_right(M, S):
    """Exact M @ S mod p for uint64 M (rows, n) and small integer S (n, cols)."""
    xp = xp_of(M)
    Sf = xp.ascontiguousarray(xp.asarray(S).astype(xp.float64))
    l1 = float(to_np(xp.abs(Sf).sum(axis=0).max())) if Sf.size else 0.0
    bits = 32 if l1 * float(MASK32) < float(1 << 53) else 16
    if l1 * float((1 << bits) - 1) >= float(1 << 53):
        raise ValueError("dot_small_right: integer weights too large for exact float64 sums")
    out = None
    for j, L in enumerate(_limbs_f64(xp.ascontiguousarray(M), bits)):
        part = from_int((L @ Sf).astype(xp.int64))
        if j:
            part = mul(part, U64((1 << (bits * j)) % P))
        out = part if out is None else add(out, part)
    return out


# ------------------------------------------------------------------ the keys
def expand_masks(seed, d, m, n):
    """All mask vectors as one uint64 matrix (d + m + 32, n): probe rows, then
    re-randomisation rows, then authentication rows.  SHAKE-256 with a domain
    tag, little-endian words reduced once mod p (as lwe.expand_matrix)."""
    rows = d + m + WIRES
    h = hashlib.shake_256(b"zkprobe/deferred/masks/v1" + int(d).to_bytes(8, "little")
                          + int(m).to_bytes(8, "little") + int(n).to_bytes(8, "little") + bytes(seed))
    v = np.frombuffer(h.digest(8 * rows * n), dtype="<u8").astype(U64).reshape(rows, n)
    return np.where(v >= U64(P), v - U64(P), v)


@dataclass
class PublicKey:
    """What Alice publishes once: the seed of the mask vectors and the bodies."""
    seed: bytes
    d: int
    params: EncParams
    bodies: object            # uint64 (d + m + 32, SLOTS): probe, re-randomisation, auth rows
    _masks: object = None

    @property
    def n(self):
        return self.params.n

    @property
    def m(self):
        return self.params.m_rows

    def masks(self):
        if self._masks is None:
            self._masks = expand_masks(self.seed, self.d, self.m, self.n)
        return self._masks

    def validate(self):
        """Type / shape / canonical-form checks (run by receive_public_key on a
        canonical copy; they do NOT show that the key is a well-formed
        encryption: see docs/DEFERRED.md)."""
        prm = self.params
        if type(prm) is not EncParams:
            raise ValueError("public key: params must be EncParams")
        for v in (self.d, prm.n, prm.m, prm.guard, prm.act_bits, prm.w_bound):
            if type(v) is not int:
                raise ValueError("public key: integer parameters must be Python ints")
        if type(prm.sigma) is not float or type(prm.tail) is not float or not (
                0.0 < prm.sigma < 2.0 ** 40 and 0.0 < prm.tail < 64.0):
            raise ValueError("public key: sigma / tail out of range")
        if not (1 <= self.d <= 1 << 24 and 1 <= prm.n <= 1 << 16 and 0 <= prm.m <= 1 << 18
                and 2 <= prm.act_bits <= 16 and 1 <= prm.w_bound < 1 << 16 and 4 <= prm.guard <= 1 << 16):
            raise ValueError("public key: parameter out of range")
        if type(self.seed) is not bytes or len(self.seed) != 32:
            raise ValueError("public key: seed must be 32 bytes")
        b = self.bodies
        if type(b) is not np.ndarray or b.dtype != U64 or b.shape != (self.d + self.m + WIRES, SLOTS):
            raise ValueError("public key: bodies have the wrong shape")
        if bool((b >= U64(P)).any()):
            raise ValueError("public key: non-canonical field element")
        bounds(self.d, prm)

    def size_bytes(self):
        return len(self.seed) + 8 * int(np.asarray(self.bodies).size)

    def digest(self):
        h = hashlib.sha256(b"zkprobe/deferred/pk/v1")
        prm = self.params
        for v in (self.d, prm.n, self.m, prm.guard, prm.act_bits, prm.w_bound, prm.error_bound):
            h.update(int(v).to_bytes(8, "little"))
        h.update(bytes(self.seed))
        h.update(np.ascontiguousarray(to_np(self.bodies)).astype("<u8").tobytes())
        return h.digest()


def receive_public_key(pk, expected_params=None, expected_d=None):
    """What Bob does with a public key handed to him by Alice: a canonical deep
    copy (zkprobe/canon.py: exact builtin types and plain arrays only), the
    mask vectors re-derived from the seed (a cached matrix supplied with the
    key is dropped), and validate().  ``expected_params``: the parameter set
    Bob agreed to; pass it, otherwise the key's own (n, m, ...) are used as
    they are (m and n decide how well the re-randomiser hides his activations).
    ``expected_d``: his activation dimension, compared with the key's d BEFORE
    the canonical copy is made (on the exact PublicKey object received, read
    as plain attributes), and, if expected_params is also given, the shape of
    the bodies array likewise: an oversized key is refused before anything
    proportional to its size is copied or allocated (the mask vectors are
    expanded later, on first use).  Without expected_d the copy is made
    first.  Raises ValueError (CanonError is one)."""
    if expected_d is not None and type(expected_d) is not int:
        raise ValueError("expected_d must be an int")
    if expected_d is not None:
        if type(pk) is not PublicKey or type(pk.d) is not int or pk.d != expected_d:
            raise ValueError("public key: dimension differs from the agreed one")
        if type(expected_params) is EncParams and (
                type(pk.bodies) is not np.ndarray
                or pk.bodies.shape != (expected_d + expected_params.m_rows + WIRES, SLOTS)):
            raise ValueError("public key: bodies have the wrong shape")
    pk = canon(pk)
    if type(pk) is not PublicKey:
        raise ValueError("not a deferred-comparison public key")
    if expected_d is not None and (type(pk.d) is not int or pk.d != expected_d):
        raise ValueError("public key: dimension differs from the agreed one")
    if expected_params is not None and pk.params != expected_params:
        raise ValueError("public key: parameters differ from the agreed set")
    pk._masks = None
    pk.validate()
    if expected_params is not None and pk.params != expected_params:
        raise ValueError("public key: parameters differ from the agreed set")
    return pk


@dataclass
class SecretKey:
    S: object                 # int8 (n, SLOTS), ternary
    D: object                 # uint64 (CHUNKS,), 30-bit chunks, D[0] odd
    params: EncParams
    errors: object = None     # int64 (d + m + 32, SLOTS) if kept (tests / noise statistics only)


def _checked_ints(v, lo, hi, what):
    """int64 copy of an integer array whose entries all lie in [lo, hi]; the
    check is made on Python-integer extrema of the source dtype."""
    a = np.asarray(v)
    if a.dtype.kind not in "iu":
        raise ValueError("%s: an integer array is required" % what)
    if a.size and (int(a.min()) < lo or int(a.max()) > hi):
        raise ValueError(what)
    return a.astype(np.int64)


def sample_errors(rng, sigma, bound, shape):
    e = np.rint(rng.normal(0.0, sigma, size=shape)).astype(np.int64)
    return np.clip(e, -bound, bound)


def keygen(w_int, params, rng, seed=None, keep_errors=False, errors=None):
    """Alice: secret key and public key for the integer probe w (|w_i| <= w_bound).
    ``errors`` (int (d + m + 32, SLOTS), within the error bound) replaces the
    sampled errors: worst-case tests only.

    Range checks are made on the extrema in the SOURCE representation,
    converted to Python integers, before any narrowing: an int64 -2^63 (whose
    numpy absolute value is still negative) or a uint64 above 2^63 is
    refused, never wrapped.  Non-integer arrays (float, bool, object) are
    refused."""
    w = _checked_ints(w_int, -params.w_bound, params.w_bound, "probe weight exceeds w_bound").reshape(-1)
    d = int(w.shape[0])
    bounds(d, params)
    n, m = params.n, params.m_rows
    if seed is None:
        seed = os.urandom(32)
    A = expand_masks(seed, d, m, n)
    S = rng.integers(-1, 2, size=(n, SLOTS)).astype(np.int8)
    D = rng.integers(0, 1 << CHUNK_BITS, size=CHUNKS, dtype=np.uint64)
    D[0] |= U64(1)
    if errors is None:
        E = sample_errors(rng, params.sigma, params.error_bound, (d + m + WIRES, SLOTS))
    else:
        E = _checked_ints(errors, -params.error_bound, params.error_bound,
                          "errors override exceeds the error bound")
        if E.shape != (d + m + WIRES, SLOTS):
            raise ValueError("errors override has the wrong shape")
    bodies = add(dot_small_right(A, S), from_int(E))
    # messages: DELTA * G * w in slot 0 of the probe rows
    msg0 = mul(from_int(w * params.guard), U64(DELTA))
    bodies[:d, 0] = add(bodies[:d, 0], msg0)
    # DELTA * 4 * D_c in slot 1 + 4 t + c of authentication row t
    for t in range(WIRES):
        for c in range(CHUNKS):
            val = (DELTA * AUTH_GUARD * int(D[c])) % P
            k = 1 + CHUNKS * t + c
            bodies[d + m + t, k] = add(bodies[d + m + t, k], U64(val))
    pk = PublicKey(seed=bytes(seed), d=d, params=params, bodies=bodies, _masks=A)
    sk = SecretKey(S=S, D=D, params=params, errors=E if keep_errors else None)
    return sk, pk
