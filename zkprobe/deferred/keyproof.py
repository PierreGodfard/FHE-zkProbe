"""Alice's ONE-TIME zero-knowledge proof that her deferred-comparison public key is well formed.

WHY (docs/DEFERRED.md section 7.4).  Bob multiplies the rows of Alice's packed
LWE key by his secrets (activations x, re-randomiser bits u, mask bits R) and
adds pads.  His privacy rests on the key having exactly the prescribed form:
with authentication rows that encrypt DELTA * (4 D_c + 2) instead of
DELTA * 4 D_c the guard bits show R_t, hence the mask r, hence every score
(tests/test_deferred.py::test_malformed_key_that_reveals_the_score_is_refused_by_the_key_proof);
oversized "errors" turn the low-order part of a slot into a linear measurement
of x.  Bob cannot see either: the rows are LWE ciphertexts to him.  This module
is the proof that closes that hole; it reveals no key material.

STATEMENT (layout of keys.py; rows = d + m + 32, SLOTS = 1 + C = 129, C = 128)
    public   the seed (hence the mask matrix A in F_p^{rows x n}: d probe rows,
             m re-randomisation rows, 32 authentication rows) and the bodies
             B in F_p^{rows x SLOTS}
    witness  S in Z^{n x SLOTS}, E in Z^{rows x SLOTS}, w in Z^d, D in Z^4
    claim    for every row i and slot k
                 B[i, k] = <A_i, S[:, k]> + E[i, k] + DELTA * pay[i, k]   (mod p)
             with   pay[i, 0]              = G * w_i        for probe rows i < d
                    pay[d + m + t, 1+4t+c] = 4 * D_c        for t < 32, c < 4
                    pay = 0 everywhere else (every re-randomisation row, slot 0
                    of the authentication rows, the 124 foreign slots of an
                    authentication row, slots >= 1 of the probe rows)
             and    S[j, k] in {-1, 0, 1}
                    E[i, k] in [-2^(eb-1), 2^(eb-1) - 1]      eb = error_bits (6: |e| <= 32)
                    w_i     in [-2^(wb-1), 2^(wb-1) - 1]      wb = 8 for w_bound = 127
                    D_c     in [0, 2^30),  D_0 odd.
The same four D_c sit in all 32 wires because the witness holds ONE copy.

Why this is an integer statement.  Every committed entry is shown to be 0 or 1
(as an element of F_p).  The integers S, E, w, D are DEFINED from those bits:
    S[j, k] = s0 + s1 - 1,   E[i, k] = sum_b 2^b e_b - 2^(eb-1),
    w_i = sum_b 2^b w_b - 2^(wb-1),   D_c = sum_b 2^b D_{c,b}  (D_{0,0} := 1),
so they lie in the stated ranges by construction, with no reduction mod p
anywhere.  The linear form checked by the proof has, for each bit, the image in
F_p of the bit's integer weight (A[i, j], 2^b, DELTA * G * 2^b, 4 * DELTA * 2^b);
Z -> F_p is a ring homomorphism, so the field identity IS the congruence
B = A S + E + DELTA * pay (mod p) for those integers.  That congruence is the
definition of a well-formed key (LWE is defined mod p; no "no wrap-around"
side condition is needed for the statement itself).  What the ranges give the
protocol: the phase of row i, slot k is DELTA * pay + E with |E| <= 2^(eb-1)
and pay in [0, 2^32) (4 D_c <= 2^32 - 4) or |pay| <= G 2^(wb-1) << 2^31, so
every bound of keys.bounds() holds with error bound 2^(eb-1) in place of the
key generation's clipping bound (proven_bounds() computes them; the verifier
refuses parameters for which the worst-case noise would reach DELTA).

What each part of the statement is for:
  * Slots >= 1: E bounded in EVERY row, the authentication payloads exactly
    4 D_c (a multiple of 4 below 2^32) on the wire diagonal and 0 everywhere
    else (re-randomisation rows, probe rows, foreign slots).  Bob's privacy
    NEEDS this: any deviation is a channel into the guard bits or the
    low-order part that Alice decrypts, many bits per ciphertext.
  * Slot 0: its phase is masked by (r, r_low), but NOT perfectly for every
    key: the slot-0 errors of the authentication rows enter its noise as
    <R, e''[:, 0]>, a displacement that depends on the mask r.  With the
    proven error range the distance from uniform, marginally over a fresh
    mask r (not given r), is at most 1/p + (32 * 32 + 1) / DELTA, about
    2^-22 (docs/DEFERRED.md 7.2.2); without a range there is no
    such bound, which is one more reason to bound E in every row, slot 0
    included.  And the one bit Alice obtains per
    decision is a predicate of z - r, and z - r is G <w, x> plus whatever the
    key put into slot 0.  The statement (G w_i with w_i in the 8-bit range in
    the probe rows, payload 0 in the other rows, small errors) makes it the
    score of an 8-bit linear probe plus a carry, instead of an arbitrary
    linear function modulo 2^32 of (x, u, R).
  * S ternary: not needed by Bob (any S for which B - A S has the right shape
    gives Alice the same view); it is part of the prescribed form of the key.
  * D_0 odd: a CONVENIENCE of the translation table (the two keys of a wire
    must differ in their last bit so that point-and-permute can place the two
    rows, docs/DEFERRED.md 5.2), not something Bob's privacy rests on.  It is
    in the statement because it costs nothing: bit 0 of D_0 is not committed,
    it is the constant 1 in the linear form.
  * The proven weight range is [-128, 127], one more value than keygen's
    |w_i| <= 127; the proven error range is [-32, 31] against keygen's
    clipping at 20.  Both are the power-of-two ranges that contain the honest
    values; the protocol's noise analysis against a malicious Alice must use
    32, not 20 (proven_bounds()).

CONSTRUCTION.  One committed table of bits, one masked sumcheck of degree 3
(linear form + bit check), two one-time hiding openings (the table T at the
sumcheck point, and the mask polynomial g).  The table T has 2^kh "lines"
of 128 entries (flat index = line * 128 + position; position = low 7 variables):
    lines [0, 2n)              line h n + j:      bit h of S[j, 1 + pos]       (S + 1 = s0 + s1)
    lines [2n, NLM)            line 2n + b rows + i:  bit b of E[i, 1 + pos] + 2^(eb-1)
    lines [NLM, NLR)           the slot-0 block, flat: for every line L < NLM
                               its slot-0 bit (same order), then the bits of
                               w_i + 2^(wb-1) (b * d + i), then the 119 bits of
                               D (D_0 bits 1..29, then D_1, D_2, D_3), then zeros
    lines [NLR, 2^kh - 1)      zero (no constraint, weight 0)
    line  2^kh - 1             128 fresh uniform field elements (the mask of T~(r))
The rows x SLOTS equations are batched with powers of two challenges drawn
AFTER the commitment: rho_i = rho^i (rows), gamma_k = gamma^k (slots).  The
coefficient of a table entry in sum_{i,k} rho_i gamma_k (A S + E + DELTA pay)
is then a rank-one function of (line, position) on the lines below NLM,
    lc[L] * gamma_{1 + pos},   lc = (c | c | 2^b rho_i ...),   c = rho^T A in E^n,
and an explicit vector Wm on the slot-0 block (gamma_0 lc[L]; gamma_0 DELTA G
2^b rho_i for the weight bits; 4 DELTA 2^b sigma_c for the D bits, sigma_c =
sum_t rho_{d+m+t} gamma_{1+4t+c}).  Nobody ever forms the rows x SLOTS x n
tensor: the prover's sumcheck works with (line, position) factors, and the
verifier evaluates the multilinear extension of the coefficient table at the
sumcheck point from c, rho, gamma in O(lines) operations.  The offsets
(-1, -2^(eb-1), -2^(wb-1), the constant bit of D_0) go to the right-hand side V.

PROTOCOL (Fiat-Shamir; a fresh transcript made here on both sides)
  1. absorb: domain, caller's context, every size and parameter, the digest of
     the statement (seed, bodies, d, n, m, G, w_bound).
  2. Alice commits (ligero_zk, salted) to T and to the 1 + 3k coefficients of a
     random g(z) = g_0 + sum_j (a_j z_j + b_j z_j^2 + c_j z_j^3) over E, and
     sends s_g = sum of g over {0,1}^k.  All absorbed.
  3. challenges rho, gamma (batching), rho_b in E^k (bit-check point), lambda
     (weight of the bit check), rho_g (weight of g).
  4. sumcheck, k = kh + 7 rounds of degree 3, positions first, for
         sum_idx [ W(idx) T(idx) + lambda eq(rho_b, idx) [line < NLR] T(idx) (T(idx) - 1)
                   + rho_g g ]   =   V + rho_g s_g.
  5. Alice sends y = T~(r) and g(r); absorbed.
  6. final check with W~(r) and the restricted eq~ computed by the verifier:
         last claim == y W~(r) + lambda eq~(r) y (y - 1) + rho_g g(r).
  7. one opening of T at r (ligero_zk.open), one opening of g(r)
     (zkproof.pcs_open with weights 1, r_j, r_j^2, r_j^3).

EVERYTHING THE PROOF REVEALS, and why it is simulatable without the witness
(honest verifier, random-oracle model; same tools and same argument as
proof.py, which see):
  com_t, com_q  Merkle roots over column hashes salted with 32 fresh bytes.
  s_g           uniform in E (g_0 is uniform and enters with weight 2^k).
  rounds        for rho_g != 0 the three non-constant coefficients of round j
                are those of the plain round polynomial plus rho_g 2^(k-j-1)
                (a_j, b_j, c_j): uniform and independent; the constant term is
                fixed by the verifier's check h(0) + h(1) = claim.
  y             T~(r) = (function of the bits) + sum_pos eq(r, (pos, last line))
                * (uniform F_p element).  Positions 0..3 of the mask line are a
                2-cube: the F_p-span of their four coefficients is all of E
                unless r_0 and r_1 both lie in F_p (probability p^-2) or one of
                the other k - 2 factors vanishes ((k - 2) / |E|).  So y is
                uniform in E.
  g(r)          determined by the values above through the final check.
  2 openings    zero-knowledge for ONE opening per commitment (ligero_zk.py;
                textbook argument, not proven for this exact code).  Each
                commitment is opened exactly once.
simulate_view() samples this distribution without a witness, and
explain_simulated_view() tests the bijection: for any witness and any simulated
view it solves for the prover randomness (g and two mask entries) under which
the honest prover code outputs that very view.  Nothing else leaves Alice: no
evaluation of S, E, w or D, no linear combination of them.  The public key
itself hides them under LWE (docs/DEFERRED.md 7.6); the proof adds no leak.

SOUNDNESS (sketch; no formal proof for this exact code).  T is fixed (and
extractable) by com_t before any challenge.  If some real entry is not a bit,
or some equation fails, accepting needs one of: the batching (Schwartz-Zippel
on sum rho^i gamma^k resid[i, k], (rows + SLOTS - 2) / |E|), the bit-check
point k / |E|, lambda 1 / |E|, rho_g 1 / |E| (s_g and g are fixed before it),
the sumcheck 3k / |E|, or one of the two PCS openings (ligero.py: about
(5/8)^queries per opening for the best known attack, (3/4)^queries by the
bound quoted there; 241 queries).  |E| = p^2 ~ 2^128.  Fiat-Shamir without
grinding: subtract log2 of the prover's hash budget.  Entries of T on the
lines >= NLR are unconstrained and have weight zero.

WHAT IS NOT PROVEN / ASSUMPTIONS
  * That w is any particular probe, or that S and E were sampled as key
    generation prescribes: only their ranges.  A malicious Alice may choose
    every error at the bound (the channels of docs/DEFERRED.md 7.2 must be
    evaluated with the proven bound 2^(error_bits - 1): 32 for the default
    six error bits, about ten times the honest standard deviation; 128 for
    eight error bits; keys.leakage_bounds(..., key_proof_params=...)).
  * Nothing about Alice's later behaviour (garbling, section 7.3 there).
  * The verifier must hold the key it will USE: verify_key() returns the
    canonical copy made by keys.receive_public_key; use that object.
  * Proofs are Python objects; the verifier starts with canon() and builds the
    two commitment objects from ITS OWN parameters (only the roots come from
    the proof).  Every size is derived from (d, n, m, w_bound) and the
    verifier's KeyProofParams; (n, m, G, w_bound, ...) must equal the
    expected_params the verifier passes (a required argument: a key with a
    tiny n or m would be "well formed" and hide nothing of Bob's activations).
  * One proof per commitment pair: every call draws fresh randomness.

COSTS (bench/deferred_keyproof.md; d = 4096, n = 3072, m = 6144: 8.78 million
witness bits, 91 % of them error bits, a table of 2^24 entries; the proof is
2.3 MB next to a 10.6 MB key).  Prover, once per key: 7.0 s with the GPU,
18 s on the pod's CPUs (C helpers, 16 encoding processes), 45 to 90 s in one
numpy process; 3.0 GB of host memory.  On the CPU the Reed-Solomon encoding of
the commitment dominates (516 transforms of length 2^18 in numpy), then the
seven "position" rounds of the sumcheck.  Verifier: 0.8 to 1.4 s with the C
helpers, 3.1 to 4.3 s in numpy, of which 0.6 to 0.9 s is the SHAKE expansion
of the mask matrix that Bob needs anyway; the proof-specific part is rho^T A
(rows * n base-by-extension products) and the two opening checks.  With
d = 3584, or n = 2560, or 5 error bits, the table is 2^23 and the prover costs
about half.

HOW TO CALL
    proof = prove_key(sk, pk, w)                  # Alice, once per key
    pk = verify_key(pk, proof, prm, expected_d=d)  # Bob (prm: the agreed EncParams); raises VerificationError
"""
import hashlib
import os
import time
from dataclasses import dataclass

import numpy as np

from ..canon import canon
from ..errors import VerificationError
from ..field import (P, xp_of, to_np, add, sub, mul, fsum, from_int, to_centered, e_add, e_sub, e_mul,
                     e_mul_base, e_powers)
from .. import zkproof as _zp
from ..pcs import _gl as g
from ..pcs import ligero as _lig
from ..pcs import ligero_zk as _zk
from ..pcs.ligero import PCSParams, DEFAULT_QUERIES, DEFAULT_BLOWUP
from . import keys as ky
from . import proof as dp
from .keys import WIRES, CHUNKS, CHUNK_BITS, C, SLOTS, DELTA, AUTH_GUARD
from .proof import (_t, _a, _ea, _es, _em, _esc, _einv, _rand_e, _interp4, _pow2ceil, _log2, _best_m1,
                    _prefix_eq_dot, _q_random, _q_sum, _q_table, _q_weights, _pcs_q, _fold, _is_e_array,
                    _solve2, _tick, _INV2, _INV6, _ONE, _ZERO)

U64 = np.uint64
DOMAIN = b"zkprobe/deferred-keyproof/v1"
LINE = C                                  # entries per line = authentication slots
KC = LINE.bit_length() - 1                # position variables
N_DBITS = CHUNKS * CHUNK_BITS - 1         # committed bits of D (bit 0 of D_0 is the constant 1)
MAX_VARS = 34

assert LINE == 1 << KC and SLOTS == LINE + 1 and WIRES * CHUNKS == C


# ------------------------------------------------------------ the statement
@dataclass(frozen=True)
class KeyProofParams:
    """Parameters the VERIFIER fixes (never read from the proof)."""
    blowup: int = DEFAULT_BLOWUP
    queries: int = DEFAULT_QUERIES
    error_bits: int = 6          # E[i, k] in [-2^(eb-1), 2^(eb-1) - 1]


@dataclass(frozen=True)
class KeyLayout:
    d: int
    n: int
    m: int
    rows: int
    guard: int
    eb: int          # bits of an error entry
    wb: int          # bits of a weight
    nlm: int         # lines of the main block (S and E, slots 1..C)
    n_misc: int      # entries of the slot-0 block
    nm: int          # lines of the slot-0 block
    nlr: int         # lines under the bit constraint = nlm + nm
    nl: int          # all lines (power of two, >= nlr + 1)
    kh: int          # line variables
    k: int           # sumcheck variables = variables of the committed table = kh + KC
    m1: int          # log2(#rows) of the table commitment
    q_len: int       # padded number of coefficients of the mask polynomial g
    kq: int          # variables of the g commitment

    # flat index (line * LINE + position) of a witness bit
    def s_pos(self, h, j, k):
        line = h * self.n + j
        return self.nlm * LINE + line if k == 0 else line * LINE + (k - 1)

    def e_pos(self, b, i, k):
        line = 2 * self.n + b * self.rows + i
        return self.nlm * LINE + line if k == 0 else line * LINE + (k - 1)

    def w_pos(self, b, i):
        return self.nlm * LINE + self.nlm + b * self.d + i

    def d_pos(self, c, b):
        if not (0 <= c < CHUNKS and (1 if c == 0 else 0) <= b < CHUNK_BITS):
            raise ValueError("no such D bit (bit 0 of D_0 is the constant 1)")
        off = self.nlm * LINE + self.nlm + self.wb * self.d
        return off + (b - 1 if c == 0 else (CHUNK_BITS - 1) + (c - 1) * CHUNK_BITS + b)

    @property
    def real_bits(self):
        """Number of committed witness bits."""
        return self.nlm * LINE + self.n_misc


def _check_params(params):
    params = KeyProofParams() if params is None else params
    if type(params) is not KeyProofParams or any(type(v) is not int for v in (
            params.blowup, params.queries, params.error_bits)) \
            or params.blowup < 2 or params.blowup & (params.blowup - 1) or params.blowup > 64 \
            or not (1 <= params.queries < 1 << 20) or not (2 <= params.error_bits <= 16):
        raise ValueError("bad KeyProofParams")
    return params


def make_layout(d, enc, params=None):
    """Every size of the proof, from the dimensions of the key and the
    verifier's parameters.  ``enc``: keys.EncParams."""
    params = _check_params(params)
    if type(enc) is not ky.EncParams or any(type(v) is not int for v in (d, enc.n, enc.m, enc.guard, enc.w_bound)):
        raise ValueError("make_layout needs plain ints and keys.EncParams")
    n, m, eb = enc.n, enc.m_rows, params.error_bits
    if not (1 <= d <= 1 << 24 and 1 <= n <= 1 << 16 and 1 <= m <= 1 << 18 and 1 <= enc.w_bound < 1 << 16
            and 1 <= enc.guard <= 1 << 16):
        raise ValueError("key dimensions out of range")
    if enc.error_bound > (1 << (eb - 1)) - 1:
        raise ValueError("error_bits = %d cannot hold errors clipped at %d" % (eb, enc.error_bound))
    wb = enc.w_bound.bit_length() + 1
    rows = d + m + WIRES
    nlm = 2 * n + eb * rows
    n_misc = nlm + wb * d + N_DBITS
    nm = -(-n_misc // LINE)
    nlr = nlm + nm
    nl = _pow2ceil(nlr + 1)
    kh = _log2(nl)
    k = kh + KC
    if k > MAX_VARS:
        raise ValueError("table too large")
    q_len = _pow2ceil(1 + 3 * k)
    return KeyLayout(d, n, m, rows, enc.guard, eb, wb, nlm, n_misc, nm, nlr, nl, kh, k,
                     _best_m1(k, params.blowup, params.queries), q_len, _log2(q_len) + 1)


def proven_bounds(d, enc, params=None):
    """The worst-case bounds of keys.bounds() recomputed with the ranges this
    proof establishes (error bound 2^(eb-1), |w_i| <= 2^(wb-1)) instead of the
    ones honest key generation respects.  ``noise_ok``: noise_max + 3 < DELTA
    (every carry in {-1, 0, 1}).  ``score_ok``: the comparison fits in 31 bits
    even for weights at the proven bound.  verify_key REQUIRES both; keys.bounds
    uses the same proven weight range (keys.proven_w_abs), so its score_max and
    threshold clamp are the ones computed here."""
    lay = make_layout(d, enc, params)
    e_max = 1 << (lay.eb - 1)
    w_max = 1 << (lay.wb - 1)
    noise_max = (d * enc.x_bound + lay.m + WIRES) * e_max
    score_max = d * w_max * enc.x_bound
    G = enc.guard
    return {"error_bound": e_max, "w_bound": w_max, "noise_max": noise_max, "score_max": score_max,
            "noise_ok": noise_max + 3 < DELTA,
            "score_ok": G * (2 * score_max + 1) + G // 2 + 1 < (1 << 31)}


def statement_digest(pk, lay, params):
    """SHA-256 of everything that defines the statement (the mask matrix is a
    function of seed, d, m, n)."""
    h = hashlib.sha256(DOMAIN + b"/statement")
    prm = pk.params
    for v in (lay.d, lay.n, lay.m, lay.rows, SLOTS, WIRES, CHUNKS, CHUNK_BITS, DELTA, AUTH_GUARD, prm.guard,
              prm.w_bound, lay.eb, lay.wb):
        h.update(int(v).to_bytes(8, "little"))
    h.update(bytes(pk.seed))
    h.update(np.ascontiguousarray(np.asarray(pk.bodies)).astype("<u8").tobytes())
    return h.digest()


# ---------------------------------------------------------------- witness
def payload_matrix(lay, w, D):
    """F_p^{rows x SLOTS}: DELTA * pay for integer weights w and chunks D."""
    pay = np.zeros((lay.rows, SLOTS), dtype=U64)
    w = np.asarray(w).astype(np.int64).reshape(lay.d)
    pay[:lay.d, 0] = mul(from_int(w * lay.guard), U64(DELTA))
    for t in range(WIRES):
        for c in range(CHUNKS):
            pay[lay.d + lay.m + t, 1 + CHUNKS * t + c] = U64((DELTA * AUTH_GUARD * int(D[c])) % P)
    return pay


def derive_errors(pk, lay, S, w, D):
    """E = B - A S - DELTA pay as centred integers (int64 (rows, SLOTS)): what
    the errors of this key ARE, given the other secrets.  For a well-formed
    key they are the small errors of key generation."""
    AS = ky.dot_small_right(pk.masks(), np.asarray(S).astype(np.int64))
    resid = sub(sub(np.asarray(pk.bodies, dtype=U64), AS), payload_matrix(lay, w, D))
    return np.asarray(to_centered(resid))


def _digits(v, nbits):
    """int64 array -> list of ``nbits`` int64 arrays d_b with sum 2^b d_b = v:
    bits for b < nbits - 1, and the (possibly out-of-range) rest on top."""
    v = np.asarray(v).astype(np.int64)
    low = v & np.int64((1 << (nbits - 1)) - 1)
    out = [(low >> np.int64(b)) & np.int64(1) for b in range(nbits - 1)]
    out.append((v - low) >> np.int64(nbits - 1))
    return out


def pack_witness(lay, S, E, w, D, strict=True):
    """The constrained part of the table, uint64 (NLR, 128), for integer
    secrets.  strict=True refuses secrets outside the proven ranges.
    strict=False (cheating-prover tests) writes them anyway: the excess goes
    into the top digit (S: into the second bit; an even D_0: into bit 1 as a
    half), so that the LINEAR relation still holds over F_p and only the bit
    check can refuse the table."""
    S = np.asarray(S).astype(np.int64)
    E = np.asarray(E).astype(np.int64)
    w = np.asarray(w).astype(np.int64).reshape(-1)
    D = [int(v) for v in np.asarray(D).reshape(-1).tolist()]
    n, rows, d, eb, wb = lay.n, lay.rows, lay.d, lay.eb, lay.wb
    if S.shape != (n, SLOTS) or E.shape != (rows, SLOTS) or w.shape != (d,) or len(D) != CHUNKS:
        raise ValueError("secrets have the wrong shape")
    if strict:
        e_max, w_max = 1 << (eb - 1), 1 << (wb - 1)
        if int(np.abs(S).max(initial=0)) > 1:
            raise ValueError("key is not well formed: S is not ternary")
        if int(E.min(initial=0)) < -e_max or int(E.max(initial=0)) >= e_max:
            raise ValueError("key is not well formed: an error is outside [-%d, %d)" % (e_max, e_max))
        if int(w.min(initial=0)) < -w_max or int(w.max(initial=0)) >= w_max:
            raise ValueError("key is not well formed: a weight is outside [-%d, %d)" % (w_max, w_max))
        if any(not (0 <= v < 1 << CHUNK_BITS) for v in D) or D[0] % 2 != 1:
            raise ValueError("key is not well formed: D must be four 30-bit chunks with D_0 odd")
    s0 = (S >= 0).astype(np.int64)
    s1 = S + 1 - s0
    ed = _digits(E + (1 << (eb - 1)), eb)
    wd = _digits(w + (1 << (wb - 1)), wb)
    X = np.zeros((lay.nlr, LINE), dtype=U64)
    misc = np.zeros(lay.nm * LINE, dtype=U64)
    X[:n], X[n:2 * n] = from_int(s0[:, 1:]), from_int(s1[:, 1:])
    misc[:n], misc[n:2 * n] = from_int(s0[:, 0]), from_int(s1[:, 0])
    for b in range(eb):
        lo = 2 * n + b * rows
        X[lo:lo + rows] = from_int(ed[b][:, 1:])
        misc[lo:lo + rows] = from_int(ed[b][:, 0])
    for b in range(wb):
        misc[lay.nlm + b * d:lay.nlm + (b + 1) * d] = from_int(wd[b])
    base = lay.nlm * LINE
    for c in range(CHUNKS):
        v = D[c] - 1 if c == 0 else D[c]
        first = 2 if c == 0 else 0
        for b in range(first, CHUNK_BITS - 1):
            misc[lay.d_pos(c, b) - base] = (v >> b) & 1
        misc[lay.d_pos(c, CHUNK_BITS - 1) - base] = (v >> (CHUNK_BITS - 1)) % P
        if c == 0:                                   # 2 * bit_1 = (D_0 - 1) mod 4
            misc[lay.d_pos(0, 1) - base] = ((v % 4) * _INV2) % P
    X[lay.nlm:] = misc.reshape(lay.nm, LINE)
    return X


def unpack_witness(lay, X):
    """Inverse of pack_witness for a table of BITS: (S int64 (n, SLOTS),
    E int64 (rows, SLOTS), w int64 (d,), D list of 4 ints)."""
    X = np.asarray(to_np(X))
    if X.shape != (lay.nlr, LINE) or X.dtype != U64 or bool((X > U64(1)).any()):
        raise ValueError("not a table of bits")
    n, rows, d, eb, wb = lay.n, lay.rows, lay.d, lay.eb, lay.wb
    Xi = X.astype(np.int64)
    misc = Xi[lay.nlm:].reshape(-1)
    full = np.concatenate([misc[:lay.nlm, None], Xi[:lay.nlm]], axis=1)       # (NLM, SLOTS)
    S = full[:n] + full[n:2 * n] - 1
    E = -(1 << (eb - 1)) + sum(full[2 * n + b * rows:2 * n + (b + 1) * rows] << b for b in range(eb))
    w = -(1 << (wb - 1)) + sum(misc[lay.nlm + b * d:lay.nlm + (b + 1) * d] << b for b in range(wb))
    base = lay.nlm * LINE
    D = []
    for c in range(CHUNKS):
        D.append((1 if c == 0 else 0) + sum(int(misc[lay.d_pos(c, b) - base]) << b
                                           for b in range(1 if c == 0 else 0, CHUNK_BITS)))
    return S, E, w, D


def check_key(pk, lay, S, E, w, D):
    """Plain (NOT zero-knowledge) check of the statement, with the secrets in
    hand: ranges and B = A S + E + DELTA pay.  The reference for the tests."""
    S, E, w = (np.asarray(v).astype(np.int64) for v in (S, E, w))
    D = [int(v) for v in D]
    e_max, w_max = 1 << (lay.eb - 1), 1 << (lay.wb - 1)
    if S.shape != (lay.n, SLOTS) or E.shape != (lay.rows, SLOTS) or w.shape != (lay.d,) or len(D) != CHUNKS:
        return False
    if int(np.abs(S).max(initial=0)) > 1 or int(E.min(initial=0)) < -e_max or int(E.max(initial=0)) >= e_max \
            or int(w.min(initial=0)) < -w_max or int(w.max(initial=0)) >= w_max \
            or any(not (0 <= v < 1 << CHUNK_BITS) for v in D) or D[0] % 2 != 1:
        return False
    rhs = add(add(ky.dot_small_right(pk.masks(), S), from_int(E)), payload_matrix(lay, w, D))
    return bool((rhs == np.asarray(pk.bodies, dtype=U64)).all())


# ------------------------------------------------- public coefficients
def _draw_challenges(transcript, lay):
    rho = transcript.challenge_ext()
    gamma = transcript.challenge_ext()
    rho_b = transcript.challenge_ext_vec(lay.k)
    lam = _t(transcript.challenge_ext())
    rho_g = _t(transcript.challenge_ext())
    return dict(rho=np.asarray(rho, dtype=U64), gamma=np.asarray(gamma, dtype=U64),
                rho_b=np.asarray(rho_b, dtype=U64), lam=lam, rho_g=rho_g)


def _public(lay, A, B, ch, backend=None):
    """Everything public that depends on (rho, gamma) but not on the sumcheck
    point: c = rho^T A, the line coefficients lc, the position vector gv, the
    slot-0 coefficients Wm and the right-hand side V.  ``A``: the mask matrix
    (a CuPy array with backend "gpu").  The rows * n products are here."""
    d, n, m, rows, eb, wb = lay.d, lay.n, lay.m, lay.rows, lay.eb, lay.wb
    rp = e_powers(ch["rho"], rows)                         # rho^i
    gp = e_powers(ch["gamma"], SLOTS)                      # gamma^k
    lin = backend if backend in ("native", "gpu") else None
    c = np.stack([np.asarray(to_np(dp._matvec_t(A, np.ascontiguousarray(rp[:, i]), lin)), dtype=U64)
                  for i in (0, 1)], axis=-1)               # E[n]
    lc = np.empty((lay.nlm, 2), dtype=U64)
    lc[:n], lc[n:2 * n] = c, c
    for b in range(eb):
        lc[2 * n + b * rows:2 * n + (b + 1) * rows] = mul(rp, U64(1 << b))
    g0 = gp[0]
    Wm = np.zeros((lay.nm * LINE, 2), dtype=U64)
    Wm[:lay.nlm] = e_mul(lc, g0[None])
    rg = e_mul(rp[:d], g0[None])
    dg = (DELTA * lay.guard) % P
    for b in range(wb):
        Wm[lay.nlm + b * d:lay.nlm + (b + 1) * d] = mul(rg, U64((dg << b) % P))
    sig = fsum(e_mul(rp[d + m:].reshape(WIRES, 1, 2), gp[1:].reshape(WIRES, CHUNKS, 2)), axis=0)   # E[CHUNKS]
    base = lay.nlm * LINE
    for cc in range(CHUNKS):
        for b in range(1 if cc == 0 else 0, CHUNK_BITS):
            Wm[lay.d_pos(cc, b) - base] = mul(sig[cc], U64(((AUTH_GUARD * DELTA) << b) % P))
    Bg = dp.row_combine(np.ascontiguousarray(B), gp, "native" if backend == "native" else None)    # E[rows]
    v = _t(g.edot(Bg, rp))
    s_c, s_g, s_r, s_rd = (_t(fsum(a, axis=0)) for a in (c, gp, rp, rp[:d]))
    v = _ea(v, _em(s_c, s_g))                                               # S = s0 + s1 - 1
    v = _ea(v, _esc(_em(s_r, s_g), 1 << (eb - 1)))                           # E = digits - 2^(eb-1)
    v = _ea(v, _esc(_em(_t(g0), s_rd), ((1 << (wb - 1)) * dg) % P))          # w = digits - 2^(wb-1)
    v = _es(v, _esc(_t(sig[0]), (AUTH_GUARD * DELTA) % P))                   # bit 0 of D_0 is 1
    return dict(c=c, lc=lc, gv=np.ascontiguousarray(gp[1:]), Wm=Wm, V=v)


def coeff_table(lay, pub):
    """The dense coefficient table W, E[2^kh * 128] (tests and documentation;
    neither party needs it)."""
    W = np.zeros((lay.nl, LINE, 2), dtype=U64)
    W[:lay.nlm] = e_mul(pub["lc"][:, None, :], pub["gv"][None, :, :])
    W[lay.nlm:lay.nlr] = pub["Wm"].reshape(lay.nm, LINE, 2)
    return W.reshape(-1, 2)


def _weights_at(lay, pub, ch, rs):
    """(W~(r), restricted eq~(r)) as E tuples: the verifier's two public
    factors at the sumcheck point, in O(lines) operations."""
    rs = np.asarray(rs, dtype=U64).reshape(lay.k, 2)
    eq_lo = g.eq_table(rs[:KC])
    eq_hi = g.eq_table(rs[KC:])
    gv_r = _t(g.edot(eq_lo, pub["gv"]))
    lc_r = _t(g.edot(eq_hi[:lay.nlm], pub["lc"]))
    inner = fsum(e_mul(pub["Wm"].reshape(lay.nm, LINE, 2), eq_lo[None]), axis=1)      # E[nm]
    ms_r = _t(g.edot(eq_hi[lay.nlm:lay.nlr], inner))
    w_lin = _ea(_em(gv_r, lc_r), ms_r)
    rb = [_t(x) for x in ch["rho_b"]]
    r = [_t(x) for x in rs]
    w_zc = _em(_prefix_eq_dot(LINE, rb[:KC], r[:KC]), _prefix_eq_dot(lay.nlr, rb[KC:], r[KC:]))
    return w_lin, w_zc


def _final_rhs(w_lin, w_zc, lam, rho_g, y, q_r):
    y = _t(y)
    rhs = _ea(_em(y, w_lin), _em(lam, _em(w_zc, _em(y, _es(y, _ONE)))))
    if rho_g is not None:
        rhs = _ea(rhs, _em(rho_g, _t(q_r)))
    return rhs


def algebraic_checks(lay, rounds, claim, rs, w_lin, w_zc, lam, rho_g, y, q_r):
    """The verifier's sumcheck-layer checks for explicit challenges."""
    for j in range(lay.k):
        h = [_t(rounds[j][i]) for i in range(4)]
        if _ea(h[0], h[1]) != claim:
            raise VerificationError("key proof: round %d sum check failed" % j)
        claim = _interp4(h, _t(rs[j]))
    if claim != _final_rhs(w_lin, w_zc, lam, rho_g, y, q_r):
        raise VerificationError("key proof: final sumcheck claim does not match")


# --------------------------------------------------------- prover's sumcheck
def _rowdot(X, v, base, backend):
    """E[rows]: sum_pos X[L, pos] * v[pos]   (X base (rows, w) or E (rows, w, 2); v E[w])."""
    if backend in ("native", "gpu"):
        if backend == "native":
            from .. import native
            rc, xp = native.row_combine, np
        else:
            import cupy as xp
            from ..cuda import kernels
            rc = kernels.row_combine
        v = xp.ascontiguousarray(v)
        if base:
            return rc(xp.ascontiguousarray(X), v)
        a = rc(xp.ascontiguousarray(X[..., 0]), v)
        b = rc(xp.ascontiguousarray(X[..., 1]), v)           # (a + X b),  X (b0 + b1 X) = 7 b1 + b0 X
        return xp.stack([add(a[:, 0], mul(b[:, 1], U64(7))), add(a[:, 1], b[:, 0])], axis=-1)
    if base:
        return fsum(e_mul_base(v[None], X), axis=1)
    return fsum(e_mul(X, v[None]), axis=1)


def _h_low(Xz, gz, ez, Wz, lc, eh, lam_a, nlm, base, backend):
    """One evaluation of the (unmasked) round polynomial in a position round."""
    xp = xp_of(Xz)
    lin = _rowdot(Xz, gz, base, backend)
    if base:
        zc = _rowdot(mul(Xz, sub(Xz, U64(1))), ez, True, backend)
        ms = fsum(e_mul_base(Wz, Xz[nlm:]).reshape(-1, 2), axis=0)
    else:
        one = xp.asarray(np.array([1, 0], dtype=U64))
        zc = _rowdot(e_mul(Xz, e_sub(Xz, one)), ez, False, backend)
        ms = fsum(e_mul(Wz, Xz[nlm:]).reshape(-1, 2), axis=0)
    tot = e_add(e_add(fsum(e_mul(lc, lin), axis=0), ms), e_mul(fsum(e_mul(eh, zc), axis=0), lam_a))
    return _t(tot)


def _h_high(Yz, WLz, WZz, lam_a):
    one = np.array([1, 0], dtype=U64)
    lin = fsum(e_mul(Yz, WLz), axis=0)
    zc = fsum(e_mul(WZz, e_mul(Yz, e_sub(Yz, one))), axis=0)
    return _t(e_add(lin, e_mul(zc, lam_a)))


def sumcheck_rounds(X, mask_line, lc, gv, el, eh, Wm, lam, lay, q, rho_g, claim, next_r, backend=None):
    """Prover side of the sumcheck on
        sum_{L < NLR, pos} [ (lc[L] gv[pos] + Wm[L - NLM, pos]) X[L, pos]
                             + lam eh[L] el[pos] X[L, pos] (X[L, pos] - 1) ]      (+ rho_g g)
    over the table whose lines are X (NLR lines), zeros, and ``mask_line``
    (line 2^kh - 1; weight zero, so it only enters the final evaluation).
    X: base (NLR, 128), numpy or CuPy; lc: E[NLR] (zero on the slot-0 lines);
    gv, el: E[128]; eh: E[NLR]; Wm: E[nm, 128].  The first KC rounds fold the
    positions, the last kh rounds fold the line index (on the host).  h(1) is
    derived from the running claim.  ``next_r(msg)`` returns the challenge
    (Fiat-Shamir, or a fixed sequence in the tests).
    Returns (rounds E[k, 4], rs E[k], T~(r), g(r) or None)."""
    xp = xp_of(X)
    k, nlm, nlr, nl = lay.k, lay.nlm, lay.nlr, lay.nl
    rounds = np.zeros((k, 4, 2), dtype=U64)
    rs = np.zeros((k, 2), dtype=U64)
    lc, gv, el, eh, Wm = (xp.asarray(v) for v in (lc, gv, el, eh, Wm))
    lam_a = xp.asarray(_a(lam))
    ml = np.asarray(to_np(mask_line), dtype=U64)
    base = True
    pre = None
    if q is not None:
        q0, qa, qb, qc = q
        pre = q0
        tail = [_ZERO] * (k + 1)
        for j in range(k - 1, -1, -1):
            tail[j] = _ea(tail[j + 1], _ea(qa[j], _ea(qb[j], qc[j])))
    Y = WL = WZ = None
    for j in range(k):
        if j == KC:                                # switch to the line variables, on the host
            Y = np.zeros((nl, 2), dtype=U64)
            Y[:nlr] = to_np(X[:, 0])
            Y[nl - 1] = ml[0]
            WL = np.zeros((nl, 2), dtype=U64)
            WL[:nlr] = to_np(e_mul(lc, gv[0][None]))
            WL[nlm:nlr] = add(WL[nlm:nlr], to_np(Wm[:, 0]))
            WZ = np.zeros((nl, 2), dtype=U64)
            WZ[:nlr] = to_np(e_mul(eh, el[0][None]))
            lam_a = np.asarray(to_np(lam_a))
            X = None
        hs = [None] * 4
        if j < KC:
            X0, X1 = X[:, 0::2], X[:, 1::2]
            dX = sub(X1, X0)
            g0, e0, W0 = gv[0::2], el[0::2], Wm[:, 0::2]
            dg, de, dW = sub(gv[1::2], g0), sub(el[1::2], e0), sub(Wm[:, 1::2], W0)
            hs[0] = _h_low(X0, g0, e0, W0, lc, eh, lam_a, nlm, base, backend)
            cur = [X1, gv[1::2], el[1::2], Wm[:, 1::2]]
            for z in (2, 3):
                cur = [add(a, da) for a, da in zip(cur, (dX, dg, de, dW))]
                hs[z] = _h_low(cur[0], cur[1], cur[2], cur[3], lc, eh, lam_a, nlm, base, backend)
            del cur
        else:
            Y0, L0, Z0 = Y[0::2], WL[0::2], WZ[0::2]
            dY, dL, dZ = sub(Y[1::2], Y0), sub(WL[1::2], L0), sub(WZ[1::2], Z0)
            hs[0] = _h_high(Y0, L0, Z0, lam_a)
            cur = [Y[1::2], WL[1::2], WZ[1::2]]
            for z in (2, 3):
                cur = [add(a, da) for a, da in zip(cur, (dY, dL, dZ))]
                hs[z] = _h_high(cur[0], cur[1], cur[2], lam_a)
            del cur
        if q is not None:
            sc = pow(2, k - j - 1, P)
            const = _ea(pre, _esc(tail[j + 1], _INV2))
            for z in (0, 2, 3):
                qz = _ea(const, _ea(_esc(qa[j], z), _ea(_esc(qb[j], z * z), _esc(qc[j], z ** 3))))
                hs[z] = _ea(hs[z], _em(rho_g, _esc(qz, sc)))
        hs[1] = _es(claim, hs[0])
        msg = np.stack([_a(h) for h in hs])
        rounds[j] = msg
        r_host = np.asarray(next_r(msg), dtype=U64)
        rs[j] = r_host
        rj = _t(r_host)
        claim = _interp4(hs, rj)
        if j < KC:
            r = xp.asarray(r_host)
            X = _fold(X0, dX, r, base)
            gv, el = (e_add(f0, e_mul(df, r[None])) for f0, df in ((g0, dg), (e0, de)))
            Wm = e_add(W0, e_mul(dW, r[None, None]))
            ml = _fold(ml[0::2], sub(ml[1::2], ml[0::2]), r_host, base)
            base = False
        else:
            r = r_host[None]
            Y, WL, WZ = (e_add(f0, e_mul(df, r)) for f0, df in ((Y0, dY), (L0, dL), (Z0, dZ)))
        if q is not None:
            r2 = _em(rj, rj)
            pre = _ea(pre, _ea(_em(qa[j], rj), _ea(_em(qb[j], r2), _em(qc[j], _em(r2, rj)))))
    return rounds, rs, _t(Y[0]), pre


# ------------------------------------------------------------- commitment
_FORK = None          # (rows, codewords, N) for the forked encoding workers; never pickled


def _encode_span(span):
    rows, out, N = _FORK
    for i in range(span[0], span[1]):
        out[i] = _zk._encode(rows[i], N)
    return span[0]


def _commit_host(v, pcs_params, workers):
    """ligero_zk.commit with the rows encoded ONE AT A TIME (the reference code
    transforms the whole matrix at once: about ten temporaries of the size of
    the codeword matrix, 1 GB each at the real sizes, and it is slower because
    nothing fits a cache) and, for workers > 1, by forked worker processes
    that write into an anonymous shared mapping (numpy's transform does not
    scale with threads; the workers inherit the rows by fork, nothing secret
    is pickled or written to disk).  The codewords are kept row-major and the
    state's enc_t is the transposed VIEW.  Same layout, same calls for the
    randomness, an ordinary ZKProverState; tests/test_deferred_keyproof.py
    checks that it returns the commitment of ligero_zk.commit when both are
    fed the same random bytes."""
    global _FORK
    n = v.shape[0]
    if v.ndim != 1 or v.dtype != U64 or n == 0 or n & (n - 1) or not g.is_canonical(v):
        raise ValueError("table must be canonical field elements, length a power of two")
    m = n.bit_length() - 1
    m1 = m // 2 if pcs_params.m1 is None else pcs_params.m1
    R, Kc, t = 1 << m1, 1 << (m - m1), pcs_params.queries
    N = _zk.ZKCommitment(b"", m, m1, m - m1, pcs_params.blowup, t).n_cols
    Mx = _zk._rand_field((R + _zk.N_MASK, Kc + t))
    Mx[:R, :Kc] = v.reshape(R, Kc)
    n_rows = R + _zk.N_MASK
    workers = min(int(workers), n_rows)
    if workers > 1 and n_rows * N >= 1 << 19:
        import mmap
        import multiprocessing
        import warnings
        enc = np.frombuffer(mmap.mmap(-1, 8 * n_rows * N), dtype="<u8").reshape(n_rows, N)
        step = max(1, min(8, n_rows // (4 * workers)))
        _FORK = (Mx, enc, N)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)      # fork from a process with BLAS threads
                with multiprocessing.get_context("fork").Pool(workers) as pool:
                    done = list(pool.imap_unordered(_encode_span, [(s0, min(s0 + step, n_rows))
                                                                   for s0 in range(0, n_rows, step)]))
            if len(done) * step < n_rows:
                raise RuntimeError("an encoding worker did not finish")
        finally:
            _FORK = None
    else:
        enc = np.empty((n_rows, N), dtype="<u8")
        for i in range(n_rows):
            enc[i] = _zk._encode(Mx[i], N)
    salt_bytes = os.urandom(32 * N)
    salts = [salt_bytes[32 * j:32 * j + 32] for j in range(N)]
    leaves = []
    blk = max(1, (1 << 21) // n_rows)                       # transpose a few MB at a time
    for j0 in range(0, N, blk):
        cols = np.ascontiguousarray(enc[:, j0:j0 + blk].T)
        leaves.extend(hashlib.sha256(b"\x02" + col.tobytes() + salts[j0 + j]).digest()
                      for j, col in enumerate(cols))
    layers = _lig._merkle_layers(leaves)
    com = _zk.ZKCommitment(layers[-1][0], m, m1, m - m1, pcs_params.blowup, t)
    return com, _zk.ZKProverState(com, Mx, enc.T, salts, layers)


def _commit_table(v, pcs_params, backend, threads):
    if backend == "gpu":
        return dp._commit_tail(v, pcs_params, "gpu")       # Reed-Solomon encoding on the device
    return _commit_host(v, pcs_params, max(1, int(threads or 1)))


def _pcs_table(lay, params):
    return PCSParams(blowup=params.blowup, queries=params.queries, m1=lay.m1)


# ------------------------------------------------------------------- proof
@dataclass
class KeyProof:
    com_t: object      # ZKCommitment to the table of bits
    com_q: object      # ZKCommitment to the coefficients of the mask polynomial g
    q_sum: object      # E scalar: s_g = sum of g over the hypercube
    rounds: object     # E[k, 4]: masked round polynomials at 0, 1, 2, 3
    y: object          # E scalar: T~(r)
    q_r: object        # E scalar: g(r)
    open_t: object     # ZKOpeningProof
    open_q: object     # ZKOpeningProof

    def breakdown(self):
        return {
            "commitments": len(self.com_t.to_bytes()) + len(self.com_q.to_bytes()),
            "sumcheck_rounds": int(np.asarray(self.rounds).size) * 8,
            "scalars": 16 * 3,
            "opening_table": self.open_t.size_bytes(),
            "opening_mask_poly": self.open_q.size_bytes(),
        }

    def size_bytes(self):
        return sum(self.breakdown().values())


def _new_transcript(lay, params, context, digest):
    from ..transcript import Transcript
    if type(context) is not bytes:
        raise TypeError("context must be bytes")
    tr = Transcript(DOMAIN)
    tr.absorb("keyproof/context", context)
    tr.absorb("keyproof/shape", (lay.d, lay.n, lay.m, lay.rows, SLOTS, LINE, lay.guard, lay.eb, lay.wb,
                                 lay.nlm, lay.n_misc, lay.nm, lay.nlr, lay.nl, lay.kh, lay.k, lay.m1,
                                 lay.q_len, lay.kq, params.blowup, params.queries, N_DBITS))
    tr.absorb("keyproof/statement", digest)
    return tr


def _absorb_commitments(transcript, com_t, com_q, q_sum):
    transcript.absorb("keyproof/com_t", com_t.to_bytes())
    transcript.absorb("keyproof/com_q", com_q.to_bytes())
    transcript.absorb("keyproof/G", q_sum)


# ------------------------------------------------------------------ prover
def prove_key(sk, pk, w, params=None, context=b"", backend=None, threads=1, timings=None):
    """Alice.  ``sk``: keys.SecretKey (S and D are used; the errors are
    re-derived from the public key, so keep_errors is not needed), ``pk`` her
    PublicKey, ``w`` the integer probe.  Raises ValueError if the key is not
    well formed (an honest keygen output always is).  Returns a KeyProof.

    backend  None (numpy), "native" (C helpers for the matrix products) or
             "gpu" (CuPy: rho^T A, the Reed-Solomon encoding of the table and
             the position rounds on the device; hashing, the line rounds and
             the openings on the host)
    threads  worker processes for the Reed-Solomon encoding of the commitment
             (numpy / native backends; 1 = in this process)"""
    params = _check_params(params)
    lay = make_layout(pk.d, pk.params, params)
    t0 = time.perf_counter()
    E = derive_errors(pk, lay, sk.S, w, sk.D)
    X = pack_witness(lay, sk.S, E, w, sk.D, strict=True)
    _tick(timings, "witness", t0)
    return prove_key_table(pk, X, params=params, context=context, backend=backend, threads=threads,
                           timings=timings)


def prove_key_table(pk, X, params=None, context=b"", backend=None, threads=1, timings=None,
                    _unsafe=False, _secrets=None):
    """The proof for a packed table X (pack_witness).  Without _unsafe the
    prover refuses a table that is not made of bits, and a table that does not
    satisfy the statement (it runs the verifier's final check on itself)."""
    params = _check_params(params)
    _check_backend(backend)
    lay = make_layout(pk.d, pk.params, params)
    X = np.asarray(to_np(X))
    if X.shape != (lay.nlr, LINE) or X.dtype != U64 or bool((X >= U64(P)).any()):
        raise ValueError("table must be canonical uint64 (NLR, %d)" % LINE)
    if not _unsafe and bool((X > U64(1)).any()):
        raise ValueError("table entries must be bits")
    t0 = time.perf_counter()
    A, B = pk.masks(), np.asarray(pk.bodies, dtype=U64)
    if A.shape != (lay.rows, lay.n) or B.shape != (lay.rows, SLOTS):
        raise ValueError("public key has inconsistent shapes")
    transcript = _new_transcript(lay, params, context, statement_digest(pk, lay, params))
    t0 = _tick(timings, "statement", t0)

    T = np.zeros((lay.nl, LINE), dtype=U64)
    T[:lay.nlr] = X
    T[lay.nl - 1] = _zk._rand_field((LINE,))             # the mask of T~(r)
    if _secrets is not None and "mask_line" in _secrets:  # test hook: fixed randomness
        T[lay.nl - 1] = _secrets["mask_line"]
    com_t, st_t = _commit_table(T.reshape(-1), _pcs_table(lay, params), backend, threads)
    qm = _q_random(lay.k)
    if _secrets is not None and "q" in _secrets:
        qm = _secrets["q"]
    com_q, st_q = _zk.commit(_q_table(qm, lay), _pcs_q(params))
    G = _q_sum(qm, lay.k)
    _absorb_commitments(transcript, com_t, com_q, _a(G))
    t0 = _tick(timings, "commit", t0)

    ch = _draw_challenges(transcript, lay)
    xp = np
    if backend == "gpu":
        import cupy as xp
        A = xp.asarray(A)
    pub = _public(lay, A, B, ch, backend)
    del A
    t0 = _tick(timings, "public_coeffs", t0)
    claim = _ea(pub["V"], _em(ch["rho_g"], G))
    transcript.absorb("keyproof/claim", _a(claim))

    def next_r(msg):
        transcript.absorb("keyproof/round", msg)
        return transcript.challenge_ext()

    lc = np.zeros((lay.nlr, 2), dtype=U64)
    lc[:lay.nlm] = pub["lc"]
    el = g.eq_table(ch["rho_b"][:KC])
    eh = g.eq_table(ch["rho_b"][KC:])[:lay.nlr]
    rounds, rs, y, q_r = sumcheck_rounds(xp.asarray(X), T[lay.nl - 1], lc, pub["gv"], el, eh,
                                         pub["Wm"].reshape(lay.nm, LINE, 2), ch["lam"], lay, qm,
                                         ch["rho_g"], claim, next_r, backend=backend)
    t0 = _tick(timings, "sumcheck", t0)
    if not _unsafe:                                       # the verifier's final check, on ourselves
        w_lin, w_zc = _weights_at(lay, pub, ch, rs)
        try:
            algebraic_checks(lay, rounds, claim, rs, w_lin, w_zc, ch["lam"], ch["rho_g"], _a(y), _a(q_r))
        except VerificationError:
            raise ValueError("the table does not satisfy the statement for this public key") from None
        t0 = _tick(timings, "self_check", t0)
    transcript.absorb("keyproof/y", _a(y))
    transcript.absorb("keyproof/g_r", _a(q_r))
    y_open, open_t = _zk.open(st_t, rs, transcript)
    w_row, w_col = _q_weights(rs, lay)
    qr_open, open_q = _zp.pcs_open(st_q, w_row, w_col, transcript)
    if not (np.array_equal(y_open, _a(y)) and np.array_equal(qr_open, _a(q_r))):
        raise RuntimeError("internal error: opened values differ from the sumcheck values")
    _tick(timings, "openings", t0)
    if _secrets is not None:
        _secrets.update(T=T, q=qm, rs=rs, ch=ch, pub=pub, lay=lay, claim=claim)
    return KeyProof(com_t, com_q, _a(G), rounds, _a(y), _a(q_r), open_t, open_q)


def _check_backend(backend):
    """A missing C library or GPU is the caller's problem, not a bad proof."""
    if backend not in (None, "native", "gpu"):
        raise ValueError("backend must be None, 'native' or 'gpu'")
    if backend == "native":
        from .. import native
        native._load()
    if backend == "gpu":
        import cupy  # noqa: F401


# ----------------------------------------------------------------- verifier
def verify_key(pk, proof, expected_params, params=None, context=b"", expected_d=None, backend=None,
               timings=None):
    """Bob.  ``pk`` and ``proof`` come from Alice.  Everything else is Bob's own:
    ``expected_params`` (REQUIRED: the keys.EncParams he agreed to; n and m
    decide how well the re-randomiser hides his activations, G and w_bound are
    part of the statement), ``expected_d`` (his activation dimension; checked
    if given), ``params`` (KeyProofParams) and ``context``.  Returns the
    canonical copy of the public key (the one made by keys.receive_public_key:
    exact types, mask vectors re-derived from the seed), which is the object
    Bob must use from then on.  Raises VerificationError otherwise; fails
    closed (any exception caused by a malformed key or proof is a rejection).
    backend: None (numpy), "native" or "gpu" for rho^T A."""
    params = _check_params(params)
    if type(context) is not bytes:
        raise TypeError("context must be bytes")
    if type(expected_params) is not ky.EncParams:
        raise TypeError("expected_params must be the keys.EncParams the verifier agreed to")
    if expected_d is not None and type(expected_d) is not int:
        raise TypeError("expected_d must be an int")
    _check_backend(backend)
    t0 = time.perf_counter()
    try:
        pk = ky.receive_public_key(pk, expected_params, expected_d)   # d and body shape pinned before the copy
        if pk.params != expected_params or (expected_d is not None and pk.d != expected_d):
            raise VerificationError("key proof: the key is not for the agreed parameters")
        lay = make_layout(pk.d, pk.params, params)
        pb = proven_bounds(pk.d, pk.params, params)
        if not pb["noise_ok"]:
            raise VerificationError("key proof: with the proven error bound the noise can reach DELTA")
        if not pb["score_ok"]:
            raise VerificationError("key proof: with the proven weight range the comparison can overflow")
        proof = canon(proof)
        t0 = _tick(timings, "receive_key", t0)
        _verify(pk, lay, params, proof, context, backend, timings)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("key proof: malformed key or proof (%s)" % type(exc).__name__)
    return pk


def _verify(pk, lay, params, proof, context, backend, timings):
    """``pk`` and ``proof`` are canonical copies (see verify_key)."""
    t0 = time.perf_counter()
    if type(proof) is not KeyProof:
        raise VerificationError("key proof: wrong proof type")
    com_t = _zk.pinned_commitment(proof.com_t, lay.k, _pcs_table(lay, params), "key proof: table commitment")
    com_q = _zk.pinned_commitment(proof.com_q, lay.kq, _pcs_q(params), "key proof: mask commitment")
    open_t, open_q = proof.open_t, proof.open_q
    if type(open_t) is not _zk.ZKOpeningProof or type(open_q) is not _zk.ZKOpeningProof:
        raise VerificationError("key proof: wrong opening type")
    q_sum, rounds, y, q_r = proof.q_sum, proof.rounds, proof.y, proof.q_r
    if not (_is_e_array(q_sum, (2,)) and _is_e_array(y, (2,)) and _is_e_array(q_r, (2,))):
        raise VerificationError("key proof: malformed or non-canonical scalar")
    if not _is_e_array(rounds, (lay.k, 4, 2)):
        raise VerificationError("key proof: malformed or non-canonical round messages")
    del proof                                  # only the checked locals are used below

    A, B = pk.masks(), pk.bodies               # A: expanded from the seed, here (the copy has no cache)
    t0 = _tick(timings, "expand_masks", t0)
    transcript = _new_transcript(lay, params, context, statement_digest(pk, lay, params))
    _absorb_commitments(transcript, com_t, com_q, q_sum)
    ch = _draw_challenges(transcript, lay)
    t0 = _tick(timings, "statement", t0)
    if backend == "gpu":
        import cupy as cp
        A = cp.asarray(A)
    pub = _public(lay, A, B, ch, backend)
    del A
    t0 = _tick(timings, "public_coeffs", t0)
    claim = _ea(pub["V"], _em(ch["rho_g"], _t(q_sum)))
    transcript.absorb("keyproof/claim", _a(claim))
    rs = np.zeros((lay.k, 2), dtype=U64)
    for j in range(lay.k):
        transcript.absorb("keyproof/round", rounds[j])
        rs[j] = transcript.challenge_ext()
    w_lin, w_zc = _weights_at(lay, pub, ch, rs)
    algebraic_checks(lay, rounds, claim, rs, w_lin, w_zc, ch["lam"], ch["rho_g"], y, q_r)
    t0 = _tick(timings, "sumcheck_checks", t0)
    transcript.absorb("keyproof/y", y)
    transcript.absorb("keyproof/g_r", q_r)
    if not _zk.verify(com_t, rs, y, open_t, transcript, min_queries=params.queries, min_blowup=params.blowup):
        raise VerificationError("key proof: opening of the table commitment failed")
    w_row, w_col = _q_weights(rs, lay)
    if not _lig.check_params(com_q, params.queries, params.blowup) \
            or not _zp.pcs_verify(com_q, w_row, w_col, q_r, open_q, transcript):
        raise VerificationError("key proof: opening of the mask polynomial failed")
    _tick(timings, "openings", t0)


# ------------------------------------------- honest-verifier simulator (test)
def simulate_view(pk, params=None):
    """Sumcheck-layer view produced WITHOUT a witness, for challenges drawn
    uniformly here: G, the round messages and y are uniform subject to the
    verifier's checks and g(r) is solved from the final check.  The two PCS
    openings are not simulated (see the module docstring)."""
    params = _check_params(params)
    lay = make_layout(pk.d, pk.params, params)
    ch = dict(rho=_a(_rand_e()), gamma=_a(_rand_e()), rho_b=_zk._rand_field((lay.k, 2)),
              lam=_rand_e(), rho_g=_rand_e())
    rs = _zk._rand_field((lay.k, 2))
    pub = _public(lay, pk.masks(), np.asarray(pk.bodies, dtype=U64), ch)
    G = _rand_e()
    claim0 = claim = _ea(pub["V"], _em(ch["rho_g"], G))
    rounds = np.zeros((lay.k, 4, 2), dtype=U64)
    for j in range(lay.k):
        h0, h2, h3 = _rand_e(), _rand_e(), _rand_e()
        h = [h0, _es(claim, h0), h2, h3]
        rounds[j] = np.stack([_a(v) for v in h])
        claim = _interp4(h, _t(rs[j]))
    y = _zk._rand_field((2,))
    w_lin, w_zc = _weights_at(lay, pub, ch, rs)
    q_r = _em(_es(claim, _final_rhs(w_lin, w_zc, ch["lam"], None, y, None)), _einv(ch["rho_g"]))
    return dict(ch=ch, rs=rs, G=G, rounds=rounds, y=y, q_r=_a(q_r), claim=claim0, w_lin=w_lin, w_zc=w_zc,
                lay=lay, pub=pub)


def check_simulated_view(view):
    algebraic_checks(view["lay"], view["rounds"], view["claim"], view["rs"], view["w_lin"], view["w_zc"],
                     view["ch"]["lam"], view["ch"]["rho_g"], view["y"], view["q_r"])
    return True


def _run_rounds(lay, pub, ch, X, mask_line, qm, claim, rs):
    lc = np.zeros((lay.nlr, 2), dtype=U64)
    lc[:lay.nlm] = pub["lc"]
    it = iter(rs)
    return sumcheck_rounds(np.asarray(X), mask_line, lc, pub["gv"], g.eq_table(ch["rho_b"][:KC]),
                           g.eq_table(ch["rho_b"][KC:])[:lay.nlr], pub["Wm"].reshape(lay.nm, LINE, 2),
                           ch["lam"], lay, qm, None if qm is None else ch["rho_g"], claim,
                           lambda msg: next(it))


def explain_simulated_view(view, X):
    """Test of the simulation argument (sumcheck layer).  Given a simulated
    view and a REAL packed witness X, solve for the prover randomness (the
    1 + 3k coefficients of g and two entries of the mask line) under which the
    honest prover code (sumcheck_rounds), run on the view's challenges,
    outputs exactly this view.  Returns the recomputed (rounds, y, g(r), G)."""
    lay, ch, pub, rs = view["lay"], view["ch"], view["pub"], view["rs"]
    X = np.asarray(X, dtype=U64)
    eq_lo, eq_hi = g.eq_table(rs[:KC]), g.eq_table(rs[KC:])
    inner = np.stack([g.dot(X, eq_lo[None, :, c], axis=1) for c in range(2)], axis=-1)     # E[nlr]
    cur = _t(g.edot(eq_hi[:lay.nlr], inner))
    last = _t(eq_hi[lay.nl - 1])
    c1, c2 = _solve2(_em(last, _t(eq_lo[0])), _em(last, _t(eq_lo[1])), _es(_t(view["y"]), cur))
    mask_line = np.zeros(LINE, dtype=U64)
    mask_line[0], mask_line[1] = c1, c2
    plain, _, _, _ = _run_rounds(lay, pub, ch, X, mask_line, None, pub["V"], rs)
    rho_inv = _einv(ch["rho_g"])
    qa, qb, qc = [], [], []
    for j in range(lay.k):
        sv = [_em(_es(_t(view["rounds"][j][z]), _t(plain[j][z])), rho_inv) for z in range(4)]
        sc_inv = pow(pow(2, lay.k - j - 1, P), P - 2, P)
        c3 = _esc(_es(_ea(sv[3], _esc(sv[1], 3)), _ea(_esc(sv[2], 3), sv[0])), _INV6)
        b2 = _es(_esc(_ea(_es(sv[2], _esc(sv[1], 2)), sv[0]), _INV2), _esc(c3, 3))
        a1 = _es(_es(_es(sv[1], sv[0]), b2), c3)
        qa.append(_esc(a1, sc_inv)); qb.append(_esc(b2, sc_inv)); qc.append(_esc(c3, sc_inv))
    tot = _ZERO
    for j in range(lay.k):
        tot = _ea(tot, _ea(qa[j], _ea(qb[j], qc[j])))
    two_k = pow(2, lay.k, P)
    q0 = _esc(_es(view["G"], _esc(tot, two_k * _INV2 % P)), pow(two_k, P - 2, P))
    qm = (q0, qa, qb, qc)
    rounds, _, y, q_r = _run_rounds(lay, pub, ch, X, mask_line, qm, view["claim"], rs)
    return rounds, _a(y), _a(q_r), _q_sum(qm, lay.k)
