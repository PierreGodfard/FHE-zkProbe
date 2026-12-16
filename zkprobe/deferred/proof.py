"""Bob's zero-knowledge proof that a "deferred comparison" ciphertext is well formed.

STATEMENT (one query; the batch form has Q of them, index q)
    public   M_x (d, K), M_u (m, K), M_R (rb, K) dense over F_p, the sparse bit
             rows (cols[s], coeffs[s]), s < S, and the ciphertext out in F_p^K
    witness  x in F_p^d (the activations: VIRTUAL, not committed here) and the
             tail tau = (u | R | sparse bits) in F_p^L, L = m + rb + S
    claim    (1) out = M_x^T x + M_u^T u + M_R^T R + sum_s coeffs[s] tau_s e_{cols[s]}
             (2) every entry of tau is 0 or 1
             (3) x is the activation vector of this query: the proof ends in ONE
                 evaluation claim on the activation polynomial (EvalClaim), which
                 the proof of inference must discharge (ClaimDischarger).
Only the lengths and Relation.sparse_rows() are used: the meaning of the sparse
rows (Rlow / mu / nu ...) is irrelevant here.  Tail order: u, then R, then the
sparse bit rows in the order of sparse_rows().

PROTOCOL (Fiat-Shamir order; identical on both sides)
  0. BEFORE this module: whatever binds x_q (discharger.bind) is absorbed by
     the caller (prove_deferred_run / verify_deferred_run do it).
  1. absorb: domain, every size and PCS parameter, the relation digest, the Q
     contexts and polynomial ids, the Q ciphertexts.
  2. Bob commits (hiding PCS ligero_zk, salted) to the tail table
         T[q, j],  q < Q_pad, j < L_pad,   L_pad = least power of two >= L + 4,
     with T[q, j] = tau_q[j] on S = {q < Q, j < L} and a FRESH UNIFORM field
     element everywhere else, and to the 1 + 3k coefficients of a random
         g(z) = g_0 + sum_j (a_j z_j + b_j z_j^2 + c_j z_j^3)      (over E)
     and sends G = sum_{z in {0,1}^k} g(z).  Both commitments and G are absorbed.
  3. challenges: gamma (batches the K coordinates), rho_q in E^s (batches the
     queries, beta_q = eq(rho_q, q) for q < Q), rho_b in E^kt (zero-check
     point), lambda (weight of the zero-check), rho (weight of the mask g).
  4. ONE sumcheck of degree 3 over k = klow + s variables z = (low, q) for
         sum_z [ beta(q) c_x(low) X(q, low) + beta(q) c_tau(low) T(q, low)
                 + lambda w(q, low) T(q, low) (T(q, low) - 1) + rho g(z) ]
             =  sum_{q < Q} beta_q <gamma-powers, out_q>  +  rho G
     c_x = M_x gamma-powers (zero on the mask half, see below), c_tau =
     (M_u gamma-powers ; M_R gamma-powers ; coeffs[s] gamma^cols[s]), w = eq(rho_b, .)
     restricted to S.  Tables shorter than 2^klow are zero padded.
  5. Bob sends y_tau = T~(r) (one evaluation of the committed table),
     y_x[q] = X_q~(r_low) for every q < Q, and g(r); all are absorbed.
  6. final check (Alice computes every public factor herself):
         last claim == beta~ (A~ gx~ + B~ gt~) + lambda W~ B~ (B~ - 1) + rho g(r)
     with A~ = pi_x sum_q eq(r_q, q) y_x[q],  B~ = pi_t y_tau  (pi_* = the
     padding factors prod (1 - r_j)), gx~ = pi_x (1 - r_e) c_x~(r_i), ...
  7. one opening of T at r (ligero_zk) and one opening of g(r) (the
     generalised masked opening of zkproof.py, weights 1, r_j, r_j^2, r_j^3).
  8. output: EvalClaim(poly_id_q, r_low[:kx], y_x[q]) for every q < Q.

THE CLAIM ON x (mask_x=True, the default and the only zero-knowledge mode).
As in zkproof.py the activation polynomial of a query is the table
[x | mask] of length 2 * d_pad (extra top variable e; mask uniform in F_p^d,
chosen by Bob and bound together with x by the proof of inference).  The weight
is c_x[i] (1 - e), so only the e = 0 half enters the sum, and the value handed
over is  y_x = (1 - r_e) x~(r_i) + r_e mask~(r_i).  The proof of inference must
therefore (a) bind the table before step 1, (b) show that its e = 0 half is the
8-bit quantised activation vector of this query, (c) discharge the claim.  The
range of x is NOT proven here (docs/PROTOCOL.md: it is the inference proof's
job).  With mask_x=False the claim is on the plain x~ and y_x is sent in the
clear: use it only with a discharger that reveals x anyway (the transparent
stub); it is NOT zero-knowledge.

EVERYTHING THE PROOF REVEALS, and why it is simulatable without (x, tau)
(honest-verifier, random-oracle model; Alice knowing the LWE key does not
matter because nothing below depends on the witness):
  com_t, com_q   Merkle roots over column hashes salted with 32 fresh bytes:
                 hiding in the random-oracle model.
  G              uniform in E (g_0 is uniform and enters G with weight 2^k).
  rounds         for rho != 0 the three non-constant coefficients of round j
                 are those of the plain round polynomial plus rho 2^(k-j-1)
                 (a_j, b_j, c_j): uniform and independent; the constant term is
                 fixed by the verifier's own check h(0) + h(1) = claim.
  y_tau          T~(r) = (function of tau) + sum over the positions outside S
                 of eq(r, .) times a uniform F_p element.  The last four
                 positions of every row are outside S and form a 2-cube; their
                 contribution is f(r_hi) * (eq of the 2-cube at (r_0, r_1)) .
                 (four uniform F_p values), where f(r_hi) is the product of the
                 eq factors of the remaining l - 2 coordinates (l = number of
                 variables of T) at that cube's fixed bits.  The map (masks) ->
                 E is onto unless both r_0 and r_1 lie in F_p (probability
                 p^-2) or f(r_hi) = 0 (each factor is r_j or 1 - r_j, so at
                 most (l - 2) / |E|).  Exceptional probability <= p^-2 +
                 (l - 2) / |E|; outside it y_tau is uniform in E.
  y_x[q]         (1 - r_e) x_q~(r_i) + r_e mask_q~(r_i): uniform in E unless
                 r_e = 0 (1/|E|), or both r_0 and r_1 lie in F_p (p^-2), or
                 the eq factor of the other kx - 3 low coordinates at the
                 cube of mask cells 0..3 vanishes ((kx - 3)/|E|).  The mask
                 needs d >= 4 uniform entries (a complete 2-cube; enforced:
                 with one cell the map F_p -> E has rank one and y_x is not
                 uniform), and an INDEPENDENT mask per query: two queries with
                 the same mask at the same point would let their difference
                 cancel it.  prove_deferred_batch refuses equal masks within
                 a batch; freshness across batches and through the discharger
                 (one opening of each [x | mask] commitment) is the caller's
                 job (session.py draws a new mask per score).
  g(r)           determined by the values above through the final check.
  the 2 openings zero-knowledge for ONE opening per commitment (ligero_zk.py;
                 its simulation argument is the textbook one, see there).
                 Each commitment here is opened exactly once.
  out            part of the public statement, not of what the proof reveals.
                 What the ciphertext itself tells Alice is a separate
                 obligation of the protocol (docs/DEFERRED.md 7.2: bounded
                 statistical terms per slot, a computational argument for the
                 mask vector, no joint proof).
simulate_view() samples exactly this distribution without a witness;
explain_simulated_view() is the test of the bijection: for ANY witness and ANY
simulated view it solves for the prover randomness (g, two mask entries of T,
two mask entries per x-mask) under which the honest prover code outputs that
very view.  The openings themselves are not simulated in this file, and the
discharge of the x-claims is the discharger's business (the committed path
with zk=True is one masked opening of [x | mask]; the transparent stub reveals x).

SOUNDNESS (sketch; no formal proof for this exact code).  Given a binding of
x_q made before step 1 and the extractable T, accepting with a false statement
needs one of: gamma-batching (K - 1)/|E|, query batching s/|E|, zero-check
point kt/|E|, lambda 1/|E|, rho 1/|E| (G and g are fixed before rho), sumcheck
3k/|E|, the two PCS openings (ligero.py estimate), or the discharge of a false
x-claim.  |E| = p^2 ~ 2^128.  Entries of T outside S are unconstrained and have
weight zero in the linear relation.

WHAT IS NOT PROVEN / ASSUMPTIONS
  * x small (8-bit) and "x is the activation of this query": the inference proof.
  * any relation between the tail bits beyond "each is a bit" and the linear form.
  * the contexts are only absorbed (replay protection); checking them
    (nonce length, bounds) is the caller's job.
  * the verifier must use HER OWN Relation (built from the public key).
  * Fiat-Shamir without grinding; PCS figures as in ligero.py.
  * ONE proof per binding: an x_mask, the commitment that binds [x | mask] and
    the two commitments made here are one-time (a second opening of a
    ligero_zk commitment is not zero-knowledge; the backend refuses it).
  * A proof is a Python object here; size_bytes() counts every byte a
    serialisation needs, but there is no parser.  The verifier therefore
    starts with canon() (zkprobe/canon.py) on the proof, the ciphertexts and
    the openings: it works on a deep copy made of exact builtin types and
    plain arrays, so no field can misreport itself or change between two
    reads.  The two commitment objects handed to the PCS verifiers are built
    by the verifier from HER parameters; only the 32-byte roots come from
    the proof.

Costs: Alice's dominant work is c_x = M_x gamma-powers and c_tau, i.e.
(d + m + rb) * K base-by-extension products ONCE per proof, whatever Q
(bench/deferred_proof.md).

HOW TO CALL (protocol.py; one query, then Q queries)
    key = prepare(build_relation(pk))            # each side, once per public key
    tail = rel.tail(u, R, Rlow, mu, nu)          # flat bits, order of sparse_rows()
    out = concatenate(ct.a, ct.b)                # uint64[K]
    # Bob (after the inference proof / discharger has bound [x | x_mask]):
    proof, out, claim = prove_deferred(key, context, x, tail, transcript, out=out, x_mask=x_mask)
    # Alice (same transcript state):
    claim = verify_deferred(key, context, out, proof, transcript)     # raises VerificationError
    # then the proof of inference discharges ``claim``.  With ClaimDischargers:
    proof, outs, openings, claims = prove_deferred_run(key, contexts, xs, tails, dischargers, transcript,
                                                       outs=outs, x_masks=x_masks)
    claims = verify_deferred_run(key, contexts, outs, proof, verifier_dischargers, openings, transcript)
"""
import hashlib
import os as _os
import time
from dataclasses import dataclass

import numpy as np

from ..canon import canon, canon_all, CanonError
from ..claims import EvalClaim
from ..errors import VerificationError
from ..field import (P, xp_of, to_np, add, sub, mul, fsum, from_int, e_add, e_sub, e_mul,
                     e_mul_base, e_from_base, e_powers)
from ..mle import mle_eval
from .. import lwe as _lwe
from .. import zkproof as _zp
from ..pcs import _gl as g
from ..pcs import ligero as _lig
from ..pcs import ligero_zk as _zk
from ..pcs.ligero import PCSParams, DEFAULT_QUERIES, DEFAULT_BLOWUP

U64 = np.uint64
DOMAIN = b"zkprobe/deferred-proof/v1"
MASK_MIN = 4             # uniform entries at the end of every tail row (a 2-cube)
MAX_QUERIES_BATCH = 1 << 16
_INV2 = (P + 1) // 2
_INV6 = pow(6, P - 2, P)
_ONE = (1, 0)
_ZERO = (0, 0)


# ------------------------------------------------ scalar E arithmetic (ints)
def _t(a):
    a = np.asarray(to_np(a)).reshape(2)
    return (int(a[0]), int(a[1]))


def _a(t):
    return np.array([t[0] % P, t[1] % P], dtype=U64)


def _ea(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P)


def _es(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P)


def _em(a, b):
    return ((a[0] * b[0] + 7 * a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)


def _esc(a, s):
    return ((a[0] * s) % P, (a[1] * s) % P)


def _einv(a):
    nrm = pow((a[0] * a[0] - 7 * a[1] * a[1]) % P, P - 2, P)
    return ((a[0] * nrm) % P, (-a[1] * nrm) % P)


def _rand_e():
    return _t(_zk._rand_field((2,)))


def _interp4(h, r):
    """Cubic through (0, h0), (1, h1), (2, h2), (3, h3), evaluated at r."""
    r1, r2, r3 = _es(r, _ONE), _es(r, (2, 0)), _es(r, (3, 0))
    l0 = _esc(_em(_em(r1, r2), r3), P - _INV6)
    l1 = _esc(_em(_em(r, r2), r3), _INV2)
    l2 = _esc(_em(_em(r, r1), r3), P - _INV2)
    l3 = _esc(_em(_em(r, r1), r2), _INV6)
    return _ea(_ea(_em(h[0], l0), _em(h[1], l1)), _ea(_em(h[2], l2), _em(h[3], l3)))


def _pow2ceil(v):
    return 1 << max(0, int(v) - 1).bit_length()


def _log2(n):
    k = int(n).bit_length() - 1
    if n <= 0 or (1 << k) != n:
        raise ValueError("%d is not a power of two" % n)
    return k


# ------------------------------------------------------------ the statement
@dataclass(frozen=True)
class DeferredParams:
    """Parameters the VERIFIER fixes (never read from the proof)."""
    blowup: int = DEFAULT_BLOWUP
    queries: int = DEFAULT_QUERIES
    mask_x: bool = True


class DeferredKey:
    """A validated Relation with its digest.  Build it ONCE per public key
    (prepare(rel)); the verifier must build it from her own Relation."""

    def __init__(self, rel):
        M_x, M_u, M_R = (np.asarray(to_np(a)) for a in (rel.M_x, rel.M_u, rel.M_R))
        cols, coeffs = rel.sparse_rows()
        cols = np.asarray(to_np(cols))
        coeffs = np.asarray(to_np(coeffs))
        for nm, M in (("M_x", M_x), ("M_u", M_u), ("M_R", M_R)):
            if M.ndim != 2 or M.dtype != U64 or M.shape[0] < 1:
                raise ValueError("%s must be a non-empty uint64 matrix" % nm)
            if bool((M >= U64(P)).any()):
                raise ValueError("%s has a non-canonical entry" % nm)
        K = M_x.shape[1]
        if K < 1 or M_u.shape[1] != K or M_R.shape[1] != K:
            raise ValueError("the three matrices must have the same number of columns")
        if cols.ndim != 1 or coeffs.shape != cols.shape or cols.dtype.kind not in "iu":
            raise ValueError("malformed sparse rows")
        if coeffs.dtype != U64 or bool((coeffs >= U64(P)).any()):
            raise ValueError("sparse coefficients must be canonical uint64")
        cols = cols.astype(np.int64)
        if cols.size and (int(cols.min()) < 0 or int(cols.max()) >= K):
            raise ValueError("sparse column out of range")
        self.M_x, self.M_u, self.M_R = (np.ascontiguousarray(M) for M in (M_x, M_u, M_R))
        self.cols, self.coeffs = cols, np.ascontiguousarray(coeffs)
        self.d, self.m, self.rb, self.S, self.K = M_x.shape[0], M_u.shape[0], M_R.shape[0], cols.size, K
        self.L = self.m + self.rb + self.S
        h = hashlib.sha256(b"zkprobe/deferred-relation/v1")
        for v in (self.d, self.m, self.rb, self.S, self.K):
            h.update(int(v).to_bytes(8, "little"))
        for M in (self.M_x, self.M_u, self.M_R):
            h.update(_lwe.matrix_digest(M))
        h.update(self.cols.astype("<u8").tobytes())
        h.update(self.coeffs.astype("<u8").tobytes())
        self.digest = h.digest()
        self._gpu = None

    def gpu_matrices(self):
        """The three dense matrices on the current CuPy device (cached)."""
        if self._gpu is None:
            import cupy as cp
            self._gpu = tuple(cp.ascontiguousarray(cp.asarray(M)) for M in (self.M_x, self.M_u, self.M_R))
        return self._gpu


def prepare(rel):
    return rel if isinstance(rel, DeferredKey) else DeferredKey(rel)


def pack_tail(rel, u, R, *groups):
    """Flat tail (u | R | sparse bits) as uint64[L]; ``groups`` are the bit
    arrays of the sparse rows IN THE ORDER OF Relation.sparse_rows() (any
    shapes, each flattened in C order, then concatenated).  For the real
    relation that order is Rlow, then per slot k: mu[k], nu[k] (interleaved),
    so pass Relation.sparse_bits(Rlow, mu, nu) or simply use Relation.tail();
    "all mu, then all nu" is a DIFFERENT tail (the prover then refuses the
    ciphertext: it does not match)."""
    key = prepare(rel)
    parts = [np.asarray(to_np(p)).reshape(-1) for p in (u, R) + tuple(groups)]
    flat = np.concatenate([from_int(p) if p.dtype != U64 else p for p in parts]).astype(U64)
    if parts[0].size != key.m or parts[1].size != key.rb or flat.size != key.L:
        raise ValueError("tail parts do not match the relation (m=%d, rb=%d, S=%d)"
                         % (key.m, key.rb, key.S))
    return flat


def new_x_mask(rel):
    """Fresh one-time mask half of an activation table (uniform, uint64[d])."""
    return _zk._rand_field((prepare(rel).d,))


def masked_activation_table(x_int, x_mask):
    """uint64[2, d]: row 0 = x (field embedding of signed ints), row 1 = mask.
    This is the table the proof of inference binds when mask_x=True."""
    x = _as_field(x_int)
    x_mask = np.asarray(to_np(x_mask))
    if x_mask.shape != x.shape or x_mask.dtype != U64 or bool((x_mask >= U64(P)).any()):
        raise ValueError("x_mask must be canonical uint64 of the shape of x")
    return np.stack([x, x_mask])


def _as_field(v):
    v = np.asarray(to_np(v))
    if v.dtype == U64:
        if bool((v >= U64(P)).any()):
            raise ValueError("non-canonical field element")
        return v
    if v.dtype.kind not in "iu":
        raise ValueError("expected an integer array")
    return np.asarray(from_int(v.astype(np.int64)), dtype=U64)


# ------------------------------------------------------- public linear algebra
def row_combine(M, gp, backend=None):
    """E[rows]: out[i] = sum_k gp[k] * M[i, k]   (M base, gp in E^K)."""
    if backend == "native":
        from .. import native
        return native.row_combine(M, np.ascontiguousarray(gp))
    gp = np.asarray(gp)
    out = np.zeros((M.shape[0], 2), dtype=U64)
    g0, g1 = gp[None, :, 0], gp[None, :, 1]
    step = max(1, (1 << 20) // max(1, M.shape[1]))
    for s0 in range(0, M.shape[0], step):
        blk = M[s0:s0 + step]
        out[s0:s0 + step, 0] = fsum(mul(blk, g0), axis=1)
        out[s0:s0 + step, 1] = fsum(mul(blk, g1), axis=1)
    return out


def _matvec_t(M, v, backend=None):
    """F[K]: sum_i v[i] * M[i, :]  (M a CuPy matrix with backend "gpu")."""
    if backend == "native":
        from .. import native
        return native.matvec_t(M, np.ascontiguousarray(v))
    if backend == "gpu":
        import cupy as cp
        from ..cuda import kernels
        return cp.asnumpy(kernels.matvec_t(M, cp.asarray(np.ascontiguousarray(v))))
    out = np.zeros(M.shape[1], dtype=U64)
    step = max(1, (1 << 20) // max(1, M.shape[1]))
    bits = bool((v <= U64(1)).all())           # a bit vector: add the selected rows
    for s0 in range(0, M.shape[0], step):
        blk, w = M[s0:s0 + step], v[s0:s0 + step]
        out = add(out, fsum(blk[w == U64(1)], axis=0) if bits else fsum(mul(blk, w[:, None]), axis=0))
    return out


def _scatter_sum(K, cols, vals):
    """F[K]: out[c] = sum of vals[s] over cols[s] == c (exact, mod p)."""
    lo = np.zeros(K, dtype=U64)
    hi = np.zeros(K, dtype=U64)
    np.add.at(lo, cols, vals & U64(0xFFFFFFFF))
    np.add.at(hi, cols, vals >> U64(32))
    return add(lo % U64(P), mul(hi % U64(P), U64(1 << 32)))


def apply_relation(rel, x, tail, backend=None):
    """out = M_x^T x + M_u^T u + M_R^T R + sparse part, for a FLAT tail (any
    field elements, not only bits).  x: signed ints or canonical uint64."""
    key = prepare(rel)
    x, tail = _as_field(x), _as_field(tail)
    if x.shape != (key.d,) or tail.shape != (key.L,):
        raise ValueError("x or tail has the wrong length")
    m, rb = key.m, key.rb
    M_x, M_u, M_R = key.gpu_matrices() if backend == "gpu" else (key.M_x, key.M_u, key.M_R)
    out = _matvec_t(M_x, x, backend)
    out = add(out, _matvec_t(M_u, tail[:m], backend))
    out = add(out, _matvec_t(M_R, tail[m:m + rb], backend))
    return add(out, _scatter_sum(key.K, key.cols, mul(key.coeffs, tail[m + rb:])))


def _batch_coeffs(key, gamma, backend=None):
    """(gamma-powers E[K], c_x E[d], c_tau E[L]); the (d + m + rb) * K part."""
    gp = e_powers(np.asarray(gamma, dtype=U64), key.K)
    c_t = np.zeros((key.L, 2), dtype=U64)
    if backend == "gpu":
        import cupy as cp
        from ..cuda import kernels
        gpd = cp.asarray(np.ascontiguousarray(gp))
        Mx, Mu, MR = key.gpu_matrices()
        c_x = cp.asnumpy(kernels.row_combine(Mx, gpd))
        c_t[:key.m] = cp.asnumpy(kernels.row_combine(Mu, gpd))
        c_t[key.m:key.m + key.rb] = cp.asnumpy(kernels.row_combine(MR, gpd))
    else:
        c_x = row_combine(key.M_x, gp, backend)
        c_t[:key.m] = row_combine(key.M_u, gp, backend)
        # a few rows only: not worth a parallel region
        c_t[key.m:key.m + key.rb] = row_combine(key.M_R, gp, backend if key.rb >= 256 else None)
    c_t[key.m + key.rb:] = e_mul_base(gp[key.cols], key.coeffs)
    return gp, c_x, c_t


# ------------------------------------------------------------------ layout
@dataclass(frozen=True)
class Layout:
    Q: int
    Q_pad: int
    s: int          # query variables
    d_pad: int
    md: int
    kx: int         # variables of one activation polynomial (md, + 1 with the mask)
    L: int
    L_pad: int
    ell: int        # low variables of the tail table
    klow: int       # max(kx, ell)
    k: int          # sumcheck variables = klow + s
    kt: int         # variables of the committed tail table = ell + s
    m1: int         # log2(#rows) of the tail commitment
    q_len: int      # padded number of coefficients of the mask polynomial g
    kq: int         # variables of the g commitment (two rows of q_len)


def opening_bytes(m, m1, blowup, queries):
    """Size of one ligero_zk opening of a 2^m table split as 2^m1 rows."""
    R, Kc = 1 << m1, 1 << (m - m1)
    row_len = Kc + queries
    N = _pow2ceil(blowup * row_len)
    n_open = min(queries, N)
    return 16 + 2 * row_len * 16 + n_open * (R + _zk.N_MASK) * 8 + n_open * 32 + n_open * _log2(N) * 32


def _best_m1(m, blowup, queries):
    """Row split of the tail commitment minimising the opening size (public,
    recomputed by the verifier)."""
    return min(range(0, m + 1), key=lambda m1: (opening_bytes(m, m1, blowup, queries), m1))


def pcs_params_ok(blowup, queries):
    """True iff (blowup, queries) pass the commitment backend's own validator
    (pcs.ligero.well_formed, which the verifier applies to every pinned
    commitment): exact Python ints, blow-up a power of two in [2, 64],
    1 <= queries < 2^32.  make_layout uses it so that the deferred layout
    refuses exactly what the backend refuses, before anything is allocated."""
    if type(blowup) is not int or type(queries) is not int:
        return False
    return _lig.well_formed(_lig.Commitment(root=bytes(32), m=2, m1=1, m2=1, blowup=blowup, queries=queries))


def make_layout(key, Q, params):
    if type(Q) is not int:
        if isinstance(Q, np.integer):
            Q = int(Q)
        else:
            raise ValueError("number of queries must be an integer")
    if not (1 <= Q <= MAX_QUERIES_BATCH):
        raise ValueError("number of queries out of range")
    if type(params) is not DeferredParams or type(params.mask_x) is not bool \
            or not pcs_params_ok(params.blowup, params.queries):
        raise ValueError("bad DeferredParams")
    if params.mask_x and key.d < 4:
        raise ValueError("the masked activation claim needs d >= 4")
    d_pad = _pow2ceil(key.d)
    md = _log2(d_pad)
    kx = md + (1 if params.mask_x else 0)
    L_pad = _pow2ceil(key.L + MASK_MIN)
    ell = _log2(L_pad)
    klow = max(kx, ell)
    Q_pad = _pow2ceil(Q)
    s = _log2(Q_pad)
    k = klow + s
    kt = ell + s
    q_len = _pow2ceil(1 + 3 * k)
    return Layout(Q, Q_pad, s, d_pad, md, kx, key.L, L_pad, ell, klow, k, kt,
                  _best_m1(kt, params.blowup, params.queries), q_len, _log2(q_len) + 1)


def _pcs_tail(lay, params):
    return PCSParams(blowup=params.blowup, queries=params.queries, m1=lay.m1)


def _pcs_q(params):
    return PCSParams(blowup=params.blowup, queries=params.queries, m1=1)


# ------------------------------------------------------------------- proof
@dataclass
class DeferredProof:
    com_t: object      # ZKCommitment to the tail table T
    com_q: object      # ZKCommitment to the coefficients of the mask polynomial g
    q_sum: object      # E scalar: G = sum of g over the hypercube
    rounds: object     # E[k, 4]: masked round polynomials at 0, 1, 2, 3
    y_tail: object     # E scalar: T~(r)
    y_x: object        # E[Q]: the masked evaluations handed to the inference proofs
    q_r: object        # E scalar: g(r)
    open_t: object     # ZKOpeningProof
    open_q: object     # ZKOpeningProof

    def breakdown(self):
        return {
            "commitments": len(self.com_t.to_bytes()) + len(self.com_q.to_bytes()),
            "sumcheck_rounds": int(np.asarray(self.rounds).size) * 8,
            "scalars": 16 * 3 + int(np.asarray(self.y_x).size) * 8,
            "opening_tail": self.open_t.size_bytes(),
            "opening_mask_poly": self.open_q.size_bytes(),
        }

    def size_bytes(self):
        return sum(self.breakdown().values())


# -------------------------------------------------------- transcript helpers
def _ctx_bytes(ctx):
    if isinstance(ctx, (bytes, bytearray)):
        raw = bytes(ctx)
    elif hasattr(ctx, "to_bytes") and not isinstance(ctx, int):
        raw = ctx.to_bytes()
    else:
        raise TypeError("a context must be bytes or offer to_bytes()")
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise TypeError("empty context")
    return bytes(raw)


def _absorb_statement(transcript, key, lay, params, contexts, poly_ids, outs):
    transcript.absorb("deferred/domain", DOMAIN)
    transcript.absorb("deferred/shape", (key.d, key.m, key.rb, key.S, key.K, lay.L, lay.L_pad, lay.Q,
                                         lay.Q_pad, lay.kx, lay.klow, lay.k, lay.kt, lay.m1, lay.q_len,
                                         int(bool(params.mask_x)), params.blowup, params.queries, MASK_MIN))
    transcript.absorb("deferred/relation", key.digest)
    for ctx, pid in zip(contexts, poly_ids):
        transcript.absorb("deferred/context", _ctx_bytes(ctx))
        transcript.absorb("deferred/poly_id", pid.encode())
    transcript.absorb("deferred/out", outs)


def _absorb_commitments(transcript, com_t, com_q, q_sum):
    transcript.absorb("deferred/com_t", com_t.to_bytes())
    transcript.absorb("deferred/com_q", com_q.to_bytes())
    transcript.absorb("deferred/G", q_sum)


def _draw_challenges(transcript, lay):
    gamma = transcript.challenge_ext()
    rho_q = transcript.challenge_ext_vec(lay.s)
    rho_b = transcript.challenge_ext_vec(lay.kt)
    lam = _t(transcript.challenge_ext())
    rho = _t(transcript.challenge_ext())
    return dict(gamma=np.asarray(gamma, dtype=U64), rho_q=np.asarray(rho_q, dtype=U64),
                rho_b=np.asarray(rho_b, dtype=U64), lam=lam, rho=rho)


def _public(key, lay, ch, outs, backend=None):
    """Everything public that depends on the challenges but not on r."""
    gp, c_x, c_t = _batch_coeffs(key, ch["gamma"], backend)
    beta = np.zeros((lay.Q_pad, 2), dtype=U64)
    beta[:lay.Q] = g.eq_table(ch["rho_q"])[:lay.Q]
    # v = sum_q beta_q <gamma-powers, out_q> = <gamma-powers, sum_q beta_q out_q>
    v = _t(g.edot(g.ext_combine_rows(beta[:lay.Q], outs), gp))
    return dict(gp=gp, c_x=c_x, c_t=c_t, beta=beta, v=v)


def _prefix_eq_dot(n, a, b):
    """sum_{j < n} eq(a, j) eq(b, j) for a, b in E^k (lists of E tuples),
    0 <= n <= 2^k, variable 0 = least significant bit of j.  O(k)."""
    k = len(a)
    if not (0 <= n <= (1 << k)):
        raise ValueError("prefix length out of range")
    f0 = [_em(_es(_ONE, a[i]), _es(_ONE, b[i])) for i in range(k)]
    f1 = [_em(a[i], b[i]) for i in range(k)]
    full = [_ONE]                                  # full[i] = prod_{t < i} (f0 + f1)
    for i in range(k):
        full.append(_em(full[-1], _ea(f0[i], f1[i])))
    if n == (1 << k):
        return full[k]
    acc, pref = _ZERO, _ONE
    for i in range(k - 1, -1, -1):
        if (n >> i) & 1:
            acc = _ea(acc, _em(_em(pref, f0[i]), full[i]))
            pref = _em(pref, f1[i])
        else:
            pref = _em(pref, f0[i])
    return acc


def _pad_e(tab, size):
    out = np.zeros((size, 2), dtype=U64)
    out[:tab.shape[0]] = tab
    return out


def _weights_at(key, lay, params, ch, pub, rs):
    """The verifier's public factors at the sumcheck point r."""
    r = [_t(x) for x in rs]
    r_low, r_q = r[:lay.klow], r[lay.klow:]
    pi_x = pi_t = _ONE
    for j in range(lay.kx, lay.klow):
        pi_x = _em(pi_x, _es(_ONE, r_low[j]))
    for j in range(lay.ell, lay.klow):
        pi_t = _em(pi_t, _es(_ONE, r_low[j]))
    gx = _em(pi_x, _t(mle_eval(_pad_e(pub["c_x"], lay.d_pad), rs[:lay.md], base=False)))
    if params.mask_x:
        gx = _em(gx, _es(_ONE, r_low[lay.md]))
    gt = _em(pi_t, _t(mle_eval(_pad_e(pub["c_t"], lay.L_pad), rs[:lay.ell], base=False)))
    rho_b = [_t(x) for x in ch["rho_b"]]
    w = _em(pi_t, _em(_prefix_eq_dot(lay.L, rho_b[:lay.ell], r_low[:lay.ell]),
                      _prefix_eq_dot(lay.Q, rho_b[lay.ell:], r_q)))
    beta = _prefix_eq_dot(lay.Q, [_t(x) for x in ch["rho_q"]], r_q)
    return dict(pi_x=pi_x, pi_t=pi_t, gx=gx, gt=gt, w=w, beta=beta,
                eq_q=g.eq_table(np.asarray(rs[lay.klow:], dtype=U64).reshape(-1, 2)))


def _final_rhs(lay, wts, lam, rho, y_tail, y_x, q_r):
    a_r = _ZERO
    for q in range(lay.Q):
        a_r = _ea(a_r, _em(_t(wts["eq_q"][q]), _t(y_x[q])))
    a_r = _em(wts["pi_x"], a_r)
    b_r = _em(wts["pi_t"], _t(y_tail))
    rhs = _em(wts["beta"], _ea(_em(a_r, wts["gx"]), _em(b_r, wts["gt"])))
    rhs = _ea(rhs, _em(lam, _em(wts["w"], _em(b_r, _es(b_r, _ONE)))))
    if rho is not None:
        rhs = _ea(rhs, _em(rho, _t(q_r)))
    return rhs


def algebraic_checks(lay, rounds, claim, rs, wts, lam, rho, y_tail, y_x, q_r):
    """The verifier's sumcheck-layer checks for explicit challenges."""
    for j in range(lay.k):
        h = [_t(rounds[j][i]) for i in range(4)]
        if _ea(h[0], h[1]) != claim:
            raise VerificationError("deferred proof: round %d sum check failed" % j)
        claim = _interp4(h, _t(rs[j]))
    if claim != _final_rhs(lay, wts, lam, rho, y_tail, y_x, q_r):
        raise VerificationError("deferred proof: final sumcheck claim does not match")


# ------------------------------------------------------- the mask polynomial
def _q_random(k):
    return (_rand_e(), [_rand_e() for _ in range(k)], [_rand_e() for _ in range(k)],
            [_rand_e() for _ in range(k)])


def _q_sum(q, k):
    q0, qa, qb, qc = q
    tot = _ZERO
    for j in range(k):
        tot = _ea(tot, _ea(qa[j], _ea(qb[j], qc[j])))
    return _ea(_esc(q0, pow(2, k, P)), _esc(tot, pow(2, k, P) * _INV2 % P))


def _q_table(q, lay):
    """Committed layout: [coordinate 0 | coordinate 1] of (g_0, a_0, b_0, c_0, a_1, ...)."""
    q0, qa, qb, qc = q
    coef = np.zeros((lay.q_len, 2), dtype=U64)
    coef[0] = _a(q0)
    for j in range(lay.k):
        coef[1 + 3 * j], coef[2 + 3 * j], coef[3 + 3 * j] = _a(qa[j]), _a(qb[j]), _a(qc[j])
    return np.concatenate([coef[:, 0], coef[:, 1]])


def _q_weights(rs, lay):
    w = np.zeros((lay.q_len, 2), dtype=U64)
    w[0] = (1, 0)
    for j in range(lay.k):
        rj = _t(rs[j])
        r2 = _em(rj, rj)
        w[1 + 3 * j], w[2 + 3 * j], w[3 + 3 * j] = _a(rj), _a(r2), _a(_em(r2, rj))
    return np.array([[1, 0], [0, 1]], dtype=U64), w


# --------------------------------------------------------- prover's sumcheck
def _h_eval(At, Bt, gxt, gtt, wlt, bq, wq, lam_a, a_base, b_base):
    """One evaluation of the (unmasked) round polynomial, as an E tuple."""
    if a_base:
        sa = fsum(e_mul_base(gxt[None], At), axis=1)
    else:
        sa = fsum(e_mul(At, gxt[None]), axis=1)
    if b_base:
        sb = fsum(e_mul_base(gtt[None], Bt), axis=1)
        sw = fsum(e_mul_base(wlt[None], mul(Bt, sub(Bt, U64(1)))), axis=1)
    else:
        one = xp_of(Bt).asarray(np.array([1, 0], dtype=U64))
        sb = fsum(e_mul(Bt, gtt[None]), axis=1)
        sw = fsum(e_mul(e_mul(Bt, e_sub(Bt, one)), wlt[None]), axis=1)
    lin = fsum(e_mul(bq, e_add(sa, sb)), axis=0)
    zc = e_mul(fsum(e_mul(wq, sw), axis=0), lam_a)
    return _t(e_add(lin, zc))


def _fold(f0, df, r, base):
    if base:
        return e_add(e_from_base(f0), e_mul_base(r.reshape((1,) * df.ndim + (2,)), df))
    return e_add(f0, e_mul(df, r.reshape((1,) * (df.ndim - 1) + (2,))))


def sumcheck_rounds(A, B, gx, gt, wl, bq, wq, lam, lay, q, rho, claim, next_r, host_below=0):
    """Prover side of the sumcheck on
        sum_{q, low} bq[q] (A gx + B gt) + lam wq[q] wl B (B - 1)   (+ rho g).
    A, B: base tables (Q_pad, 2^klow); gx, gt, wl: E[2^klow]; bq, wq: E[Q_pad].
    The first klow rounds fold the low variables (the three weight tables stay
    of size 2^klow), the last s rounds fold the query index.  h(1) is derived
    from the running claim.  ``next_r(msg)`` returns the challenge, so the same
    code serves Fiat-Shamir and fixed challenge sequences (tests).  Arrays may
    be numpy or cupy; ``host_below``: move to numpy once A has at most that
    many entries.  Returns (rounds E[k, 4], rs E[k], A~(r), B~(r), g(r) or None)."""
    xp = xp_of(B)
    k = lay.k
    rounds = np.zeros((k, 4, 2), dtype=U64)
    rs = np.zeros((k, 2), dtype=U64)
    lam_a = xp.asarray(_a(lam))
    a_base = b_base = True
    pre = None
    if q is not None:
        q0, qa, qb, qc = q
        pre = q0
        tail = [_ZERO] * (k + 1)
        for j in range(k - 1, -1, -1):
            tail[j] = _ea(tail[j + 1], _ea(qa[j], _ea(qb[j], qc[j])))
    for j in range(k):
        if j == lay.klow:                          # switch to the query variables
            A, B = A[:, 0].reshape(1, -1, 2), B[:, 0].reshape(1, -1, 2)
            gx, gt, wl = e_mul(bq, gx[0][None]), e_mul(bq, gt[0][None]), e_mul(wq, wl[0][None])
            bq = wq = xp.asarray(np.array([[1, 0]], dtype=U64))
        if xp is not np and A.shape[0] * A.shape[1] <= host_below:
            A, B, gx, gt, wl, bq, wq, lam_a = (to_np(v) for v in (A, B, gx, gt, wl, bq, wq, lam_a))
            xp = np
        A0, A1, B0, B1 = A[:, 0::2], A[:, 1::2], B[:, 0::2], B[:, 1::2]
        dA, dB = sub(A1, A0), sub(B1, B0)
        gx0, gt0, wl0 = gx[0::2], gt[0::2], wl[0::2]
        dgx, dgt, dwl = sub(gx[1::2], gx0), sub(gt[1::2], gt0), sub(wl[1::2], wl0)
        hs = [None] * 4
        hs[0] = _h_eval(A0, B0, gx0, gt0, wl0, bq, wq, lam_a, a_base, b_base)
        cur = [A1, B1, gx[1::2], gt[1::2], wl[1::2]]
        for z in (2, 3):
            cur = [add(c, dc) for c, dc in zip(cur, (dA, dB, dgx, dgt, dwl))]
            hs[z] = _h_eval(cur[0], cur[1], cur[2], cur[3], cur[4], bq, wq, lam_a, a_base, b_base)
        del cur
        if q is not None:
            sc = pow(2, k - j - 1, P)
            const = _ea(pre, _esc(tail[j + 1], _INV2))
            for z in (0, 2, 3):
                qz = _ea(const, _ea(_esc(qa[j], z), _ea(_esc(qb[j], z * z), _esc(qc[j], z ** 3))))
                hs[z] = _ea(hs[z], _em(rho, _esc(qz, sc)))
        hs[1] = _es(claim, hs[0])
        msg = np.stack([_a(h) for h in hs])
        rounds[j] = msg
        r_host = np.asarray(next_r(msg), dtype=U64)
        rs[j] = r_host
        rj = _t(r_host)
        claim = _interp4(hs, rj)
        r = xp.asarray(r_host)
        A, B = _fold(A0, dA, r, a_base), _fold(B0, dB, r, b_base)
        a_base = b_base = False
        gx, gt, wl = (e_add(f0, e_mul(df, r[None])) for f0, df in ((gx0, dgx), (gt0, dgt), (wl0, dwl)))
        if q is not None:
            r2 = _em(rj, rj)
            pre = _ea(pre, _ea(_em(qa[j], rj), _ea(_em(qb[j], r2), _em(qc[j], _em(r2, rj)))))
    return rounds, rs, _t(A.reshape(-1, 2)[0]), _t(B.reshape(-1, 2)[0]), pre


def _tables(key, lay, params, ch, pub, x_tabs, T, xp=np):
    """The prover's sumcheck tables (see sumcheck_rounds)."""
    n_low = 1 << lay.klow
    A = np.zeros((lay.Q_pad, n_low), dtype=U64)
    A[:lay.Q, :x_tabs.shape[1]] = x_tabs
    B = np.zeros((lay.Q_pad, n_low), dtype=U64)
    B[:, :lay.L_pad] = T
    gx = _pad_e(pub["c_x"], n_low)
    gt = _pad_e(pub["c_t"], n_low)
    wl = _pad_e(g.eq_table(ch["rho_b"][:lay.ell])[:lay.L], n_low)
    wq = _pad_e(g.eq_table(ch["rho_b"][lay.ell:])[:lay.Q], lay.Q_pad)
    return tuple(xp.asarray(v) for v in (A, B, gx, gt, wl, pub["beta"], wq))


def _x_tables(key, lay, params, xs, x_masks):
    """(Q, 2^kx) base tables [x_q | mask_q] (or x_q alone)."""
    out = np.zeros((lay.Q, 1 << lay.kx), dtype=U64)
    for q in range(lay.Q):
        x = _as_field(xs[q])
        if x.shape != (key.d,):
            raise ValueError("activation vector %d has the wrong length" % q)
        out[q, :key.d] = x
        if params.mask_x:
            mk = np.asarray(to_np(x_masks[q]))
            if mk.shape != (key.d,) or mk.dtype != U64 or bool((mk >= U64(P)).any()):
                raise ValueError("x_mask %d must be canonical uint64[d]" % q)
            out[q, lay.d_pad:lay.d_pad + key.d] = mk
    if params.mask_x:
        seen = set()
        for q in range(lay.Q):           # independent masks: equal ones would cancel in a difference
            h = out[q, lay.d_pad:].tobytes()
            if h in seen:
                raise ValueError("two activation masks of one batch are equal")
            seen.add(h)
    return out


def _eval_rows(tab, point):
    """E[rows]: MLE of every row of a base table at ``point``."""
    eq = g.eq_table(np.asarray(point, dtype=U64).reshape(-1, 2))
    return np.stack([fsum(mul(tab, eq[None, :, c]), axis=1) for c in range(2)], axis=-1)


def _tick(timings, name, t0):
    if timings is not None:
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - t0)
    return time.perf_counter()


def _norm_inputs(key, contexts, poly_ids):
    if isinstance(contexts, (bytes, bytearray)) or not isinstance(contexts, (list, tuple)):
        raise TypeError("contexts must be a list (one context per query)")
    Q = len(contexts)
    if poly_ids is None:
        poly_ids = ["activations"] * Q if Q == 1 else ["activations/%d" % q for q in range(Q)]
    if len(poly_ids) != Q or not all(isinstance(pid, str) for pid in poly_ids):
        raise TypeError("poly_ids must be one string per query")
    return Q, list(poly_ids)


def _commit_tail(v, pcs_params, backend=None):
    """ligero_zk.commit; with backend "gpu" the Reed-Solomon encoding (the
    costly part) runs on the GPU, everything else is the same code path:
    same random rows and pads (os.urandom), salted SHA-256 leaves and Merkle
    tree on the host.  The state is an ordinary ZKProverState."""
    if backend != "gpu":
        return _zk.commit(v, pcs_params)
    import cupy as cp
    from ..cuda import pcs_gpu
    n = v.shape[0]
    if v.ndim != 1 or v.dtype != U64 or n == 0 or n & (n - 1) or not g.is_canonical(v):
        raise ValueError("table must be canonical field elements, length a power of two")
    m = n.bit_length() - 1
    m1 = m // 2 if pcs_params.m1 is None else pcs_params.m1
    R, Kc, t = 1 << m1, 1 << (m - m1), pcs_params.queries
    N = _zk.ZKCommitment(b"", m, m1, m - m1, pcs_params.blowup, t).n_cols
    Mx = _zk._rand_field((R + _zk.N_MASK, Kc + t))
    Mx[:R, :Kc] = v.reshape(R, Kc)
    padded = cp.zeros((R + _zk.N_MASK, N // pcs_params.blowup), dtype=cp.uint64)
    padded[:, :Kc + t] = cp.asarray(Mx)
    enc = pcs_gpu.rs_encode_gpu(padded, pcs_params.blowup)           # (R + 4, N), natural order
    # transpose on the device: the same transposition on the host is the slowest step of the commit
    enc_t = np.ascontiguousarray(cp.asnumpy(cp.ascontiguousarray(enc.T)), dtype="<u8")
    del enc, padded
    salt_bytes = _os.urandom(32 * N)
    salts = [salt_bytes[32 * j:32 * j + 32] for j in range(N)]
    leaves = [hashlib.sha256(b"\x02" + row.tobytes() + sl).digest() for row, sl in zip(enc_t, salts)]
    layers = _lig._merkle_layers(leaves)
    com = _zk.ZKCommitment(layers[-1][0], m, m1, m - m1, pcs_params.blowup, t)
    return com, _zk.ZKProverState(com, Mx, enc_t, salts, layers)


# ------------------------------------------------------------------- prover
def prove_deferred_batch(rel, contexts, xs, tails, transcript, outs=None, x_masks=None,
                         params=None, poly_ids=None, backend=None, timings=None,
                         check_witness=True, _unsafe=False, _secrets_out=None):
    """Bob, Q queries with one tail commitment and one sumcheck.

    contexts  list of Q contexts (ProbeContext-like: to_bytes(), or bytes)
    xs        list of Q activation vectors (signed ints [d])
    tails     list of Q flat tails (pack_tail), every entry 0 or 1
    x_masks   list of Q masks (new_x_mask), REQUIRED when params.mask_x: the
              proof of inference must have bound masked_activation_table(x, mask)
    outs      the Q ciphertexts (computed with apply_relation if None).  Given
              ciphertexts are re-derived from the witness and refused if they
              differ (one relation evaluation per query); check_witness=False
              skips that, the proof then simply fails to verify if they differ
    backend   None (numpy), "native" (C helpers for the matrix products) or
              "gpu" (CuPy: kernels.matvec_t / row_combine for the matrix
              products, Reed-Solomon encoding of the tail commitment on the
              device, generic CuPy arithmetic for the large sumcheck rounds;
              hashing, the openings and the small rounds stay on the host)
    The caller must ALREADY have absorbed whatever binds the activations.
    Returns (DeferredProof, outs uint64[Q, K], [EvalClaim] * Q)."""
    params = params or DeferredParams()
    key = prepare(rel)
    Q, poly_ids = _norm_inputs(key, contexts, poly_ids)
    lay = make_layout(key, Q, params)
    if len(xs) != Q or len(tails) != Q or (params.mask_x and (x_masks is None or len(x_masks) != Q)):
        raise ValueError("need one x, one tail (and one x_mask) per query")
    t0 = time.perf_counter()
    lin_backend = backend if backend in ("native", "gpu") else None
    x_tabs = _x_tables(key, lay, params, xs, x_masks)
    tau = np.stack([_as_field(t) for t in tails])
    if tau.shape != (Q, key.L):
        raise ValueError("a tail has the wrong length")
    if not _unsafe and bool((tau > U64(1)).any()):
        raise ValueError("tail entries must be bits")
    given = outs is not None
    if not given:
        outs = np.stack([apply_relation(key, x_tabs[q, :key.d], tau[q], lin_backend) for q in range(Q)])
    outs = _check_outs(outs, Q, key.K)
    if given and check_witness and not _unsafe:         # e.g. a tail packed in the wrong order
        for q in range(Q):
            if not np.array_equal(outs[q], apply_relation(key, x_tabs[q, :key.d], tau[q], lin_backend)):
                raise ValueError("ciphertext %d does not match the witness" % q)
    t0 = _tick(timings, "ciphertext", t0)

    _absorb_statement(transcript, key, lay, params, contexts, poly_ids, outs)
    T = _zk._rand_field((lay.Q_pad, lay.L_pad))       # uniform outside S
    T[:Q, :key.L] = tau
    if _secrets_out is not None and "T" in _secrets_out:      # test hook: fixed randomness
        T = np.array(_secrets_out["T"], dtype=U64)
    com_t, st_t = _commit_tail(T.reshape(-1), _pcs_tail(lay, params), backend)
    qm = _q_random(lay.k)
    if _secrets_out is not None and "q" in _secrets_out:
        qm = _secrets_out["q"]
    com_q, st_q = _zk.commit(_q_table(qm, lay), _pcs_q(params))
    G = _q_sum(qm, lay.k)
    _absorb_commitments(transcript, com_t, com_q, _a(G))
    t0 = _tick(timings, "commit", t0)

    ch = _draw_challenges(transcript, lay)
    pub = _public(key, lay, ch, outs, backend)
    t0 = _tick(timings, "batch_coeffs", t0)
    claim = _ea(pub["v"], _em(ch["rho"], G))
    transcript.absorb("deferred/claim", _a(claim))

    xp = np
    if backend == "gpu":
        import cupy as xp
    tabs = _tables(key, lay, params, ch, pub, x_tabs, T, xp)

    def next_r(msg):
        transcript.absorb("deferred/round", msg)
        return transcript.challenge_ext()

    rounds, rs, a_fin, b_fin, q_r = sumcheck_rounds(*tabs, ch["lam"], lay, qm, ch["rho"], claim, next_r,
                                                    host_below=1 << 17)
    del tabs
    t0 = _tick(timings, "sumcheck", t0)

    y_x = _eval_rows(x_tabs, rs[:lay.kx])
    point_t = np.concatenate([rs[:lay.ell], rs[lay.klow:]])
    pi_t = _ONE
    for j in range(lay.ell, lay.klow):
        pi_t = _em(pi_t, _es(_ONE, _t(rs[j])))
    if pi_t != _ZERO:                         # B~(r) = pi_t * T~(point_t)
        y_tail = _a(_em(b_fin, _einv(pi_t)))
    else:                                     # probability ~ 2^-128
        y_tail = np.asarray(to_np(mle_eval(T.reshape(-1), point_t, base=True)), dtype=U64)
    transcript.absorb("deferred/y_tail", y_tail)
    transcript.absorb("deferred/y_x", y_x)
    transcript.absorb("deferred/g_r", _a(q_r))
    y_open, open_t = _zk.open(st_t, point_t, transcript)
    w_row, w_col = _q_weights(rs, lay)
    qr_open, open_q = _zp.pcs_open(st_q, w_row, w_col, transcript)
    if not (np.array_equal(y_open, y_tail) and np.array_equal(qr_open, _a(q_r))):
        raise RuntimeError("internal error: opened values differ from the sumcheck values")
    _tick(timings, "openings", t0)
    if _secrets_out is not None:
        _secrets_out.update(T=T, q=qm, rs=rs, ch=ch, x_tabs=x_tabs, a_fin=a_fin, b_fin=b_fin, lay=lay, pub=pub)
    proof = DeferredProof(com_t, com_q, _a(G), rounds, y_tail, y_x, _a(q_r), open_t, open_q)
    claims = [EvalClaim(poly_ids[q], rs[:lay.kx].copy(), y_x[q].copy()) for q in range(Q)]
    return proof, outs, claims


def prove_deferred(rel, context, x, tail, transcript, out=None, x_mask=None, params=None,
                   poly_id="activations", **kw):
    """Bob, one query.  Returns (DeferredProof, out uint64[K], EvalClaim)."""
    params = params or DeferredParams()
    proof, outs, claims = prove_deferred_batch(
        rel, [context], [x], [tail], transcript, outs=None if out is None else np.asarray(to_np(out))[None],
        x_masks=[x_mask] if params.mask_x else None, params=params, poly_ids=[poly_id], **kw)
    return proof, outs[0], claims[0]


# ----------------------------------------------------------------- verifier
def _check_outs(outs, Q, K):
    outs = np.asarray(to_np(outs))
    if outs.shape != (Q, K) or outs.dtype != U64:
        raise VerificationError("malformed ciphertext array (need uint64[Q, K])")
    if bool((outs >= U64(P)).any()):
        raise VerificationError("non-canonical ciphertext entry")
    return np.ascontiguousarray(outs)


def _is_e_array(a, shape):
    return (type(a) is np.ndarray and a.shape == shape and a.dtype == U64
            and bool((a < U64(P)).all()))


def _own_commitment(com, m, m1, params, what):
    """The commitment object the PCS verifier is given: built HERE from the
    verifier's own parameters; the prover contributes only the 32-byte root.
    ``com`` is already canonical (exact types).  A commitment that declares
    other parameters than the verifier's is refused."""
    if type(com) is not _zk.ZKCommitment:
        raise VerificationError("deferred proof: %s commitment has the wrong type" % what)
    want = (("m", m), ("m1", m1), ("m2", m - m1), ("blowup", params.blowup), ("queries", params.queries))
    for name, val in want:
        got = getattr(com, name, None)
        if type(got) is not int or got != val:
            raise VerificationError("deferred proof: %s commitment has unexpected parameters" % what)
    root = getattr(com, "root", None)
    if type(root) is not bytes or len(root) != 32:
        raise VerificationError("deferred proof: %s commitment has a malformed root" % what)
    return _zk.ZKCommitment(bytes(root), m, m1, m - m1, params.blowup, params.queries)


def verify_deferred_batch(rel, contexts, outs, proof, transcript, params=None, poly_ids=None,
                          backend=None, timings=None):
    """Alice.  ``rel`` must be HER OWN Relation / DeferredKey, ``params`` her own
    parameters, ``contexts`` her own contexts (one per query, fixing Q).
    ``outs`` (uint64[Q, K]) and ``proof`` come from Bob: both are first rebuilt
    with canon() (exact builtin types and plain arrays only), so every later
    read sees one fixed value, as if they had been parsed from bytes.
    The caller must ALREADY have absorbed whatever binds the activations.
    Returns the Q EvalClaims that the proofs of inference still have to
    discharge; raises VerificationError otherwise (fails closed: any exception
    raised by a malformed proof is turned into a rejection)."""
    params = params or DeferredParams()
    key = prepare(rel)
    Q, poly_ids = _norm_inputs(key, contexts, poly_ids)
    lay = make_layout(key, Q, params)
    for ctx in contexts:
        _ctx_bytes(ctx)
    try:
        outs, proof = canon_all(outs, proof)
        if type(outs) is not np.ndarray:
            raise VerificationError("malformed ciphertext array (need uint64[Q, K])")
        outs = _check_outs(outs, Q, key.K)
        return _verify(key, lay, params, contexts, poly_ids, outs, proof, transcript, backend, timings)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError("deferred proof: malformed proof (%s)" % type(exc).__name__)


def _verify(key, lay, params, contexts, poly_ids, outs, proof, transcript, backend, timings):
    """``outs`` and ``proof`` are canonical copies (see verify_deferred_batch)."""
    t0 = time.perf_counter()
    if type(proof) is not DeferredProof:
        raise VerificationError("deferred proof: wrong proof type")
    com_t = _own_commitment(proof.com_t, lay.kt, lay.m1, params, "tail")
    com_q = _own_commitment(proof.com_q, lay.kq, 1, params, "mask")
    open_t, open_q = proof.open_t, proof.open_q
    if type(open_t) is not _zk.ZKOpeningProof or type(open_q) is not _zk.ZKOpeningProof:
        raise VerificationError("deferred proof: wrong opening type")
    q_sum, rounds, y_tail, y_x, q_r = proof.q_sum, proof.rounds, proof.y_tail, proof.y_x, proof.q_r
    if not (_is_e_array(q_sum, (2,)) and _is_e_array(y_tail, (2,)) and _is_e_array(q_r, (2,))):
        raise VerificationError("deferred proof: malformed or non-canonical scalar")
    if not _is_e_array(rounds, (lay.k, 4, 2)):
        raise VerificationError("deferred proof: malformed or non-canonical round messages")
    if not _is_e_array(y_x, (lay.Q, 2)):
        raise VerificationError("deferred proof: malformed or non-canonical activation claims")
    del proof                                  # only the checked locals are used below

    _absorb_statement(transcript, key, lay, params, contexts, poly_ids, outs)
    _absorb_commitments(transcript, com_t, com_q, q_sum)
    ch = _draw_challenges(transcript, lay)
    t0 = _tick(timings, "transcript", t0)
    pub = _public(key, lay, ch, outs, backend)
    t0 = _tick(timings, "batch_coeffs", t0)
    claim = _ea(pub["v"], _em(ch["rho"], _t(q_sum)))
    transcript.absorb("deferred/claim", _a(claim))
    rs = np.zeros((lay.k, 2), dtype=U64)
    for j in range(lay.k):
        transcript.absorb("deferred/round", rounds[j])
        rs[j] = transcript.challenge_ext()
    wts = _weights_at(key, lay, params, ch, pub, rs)
    algebraic_checks(lay, rounds, claim, rs, wts, ch["lam"], ch["rho"], y_tail, y_x, q_r)
    t0 = _tick(timings, "sumcheck_checks", t0)
    transcript.absorb("deferred/y_tail", y_tail)
    transcript.absorb("deferred/y_x", y_x)
    transcript.absorb("deferred/g_r", q_r)
    point_t = np.concatenate([rs[:lay.ell], rs[lay.klow:]])
    if not _zk.verify(com_t, point_t, y_tail, open_t, transcript,
                      min_queries=params.queries, min_blowup=params.blowup):
        raise VerificationError("deferred proof: opening of the tail commitment failed")
    w_row, w_col = _q_weights(rs, lay)
    if not _lig.check_params(com_q, params.queries, params.blowup) \
            or not _zp.pcs_verify(com_q, w_row, w_col, q_r, open_q, transcript):
        raise VerificationError("deferred proof: opening of the mask polynomial failed")
    _tick(timings, "openings", t0)
    return [EvalClaim(poly_ids[q], rs[:lay.kx].copy(), y_x[q].copy()) for q in range(lay.Q)]


def verify_deferred(rel, context, out, proof, transcript, params=None, poly_id="activations", **kw):
    """Alice, one query.  Returns the EvalClaim on the activation polynomial."""
    try:
        out = canon(out)
    except CanonError:
        raise VerificationError("malformed ciphertext")
    if type(out) is not np.ndarray or out.ndim != 1:
        raise VerificationError("malformed ciphertext")
    return verify_deferred_batch(rel, [context], out[None], proof, transcript, params=params,
                                 poly_ids=[poly_id], **kw)[0]


# ------------------------------------------------- full runs (with discharge)
def _absorb_and_bind(contexts, dischargers, transcript):
    if len(dischargers) != len(contexts):
        raise ValueError("need one discharger per query")
    for ctx in contexts:
        transcript.absorb("deferred/run-context", _ctx_bytes(ctx))
    for dis in dischargers:
        dis.bind(transcript)


def prove_deferred_run(rel, contexts, xs, tails, dischargers, transcript, **kw):
    """Bob, the safe order for Q queries: contexts, the binding of every
    activation table, the proof, then the discharge of every claim.
    Returns (proof, outs, openings, claims)."""
    _absorb_and_bind(contexts, dischargers, transcript)
    proof, outs, claims = prove_deferred_batch(rel, contexts, xs, tails, transcript, **kw)
    return proof, outs, [dis.discharge(c) for dis, c in zip(dischargers, claims)], claims


def verify_deferred_run(rel, contexts, outs, proof, dischargers, openings, transcript, **kw):
    """Alice, matching prove_deferred_run.  ``dischargers`` are verifier-side
    ClaimDischargers (one per query), built by Alice from canon()-ised
    commitments; what a discharger checks about its opening is its own
    business.  Returns the claims; raises VerificationError otherwise."""
    try:
        openings = canon(openings)           # prover-supplied: exact types, one fixed value
    except CanonError:
        raise VerificationError("malformed openings")
    if type(openings) not in (list, tuple) or len(openings) != len(contexts):
        raise VerificationError("need one opening per query")
    _absorb_and_bind(contexts, dischargers, transcript)
    claims = verify_deferred_batch(rel, contexts, outs, proof, transcript, **kw)
    for dis, claim, opening in zip(dischargers, claims, openings):
        dis.verify(claim, opening)
    return claims


# ------------------------------------------- honest-verifier simulator (test)
def simulate_view(rel, outs, params=None):
    """Sumcheck-layer view produced WITHOUT a witness, for challenges drawn
    uniformly here: G, the round messages, y_tail and y_x are uniform subject
    to the verifier's checks and g(r) is solved from the final check.  The two
    PCS openings are not simulated (see the module docstring)."""
    params = params or DeferredParams()
    if not params.mask_x:
        raise ValueError("no simulator without mask_x")
    key = prepare(rel)
    outs = _check_outs(outs, len(outs), key.K)
    lay = make_layout(key, outs.shape[0], params)
    ch = dict(gamma=_a(_rand_e()), rho_q=_zk._rand_field((lay.s, 2)), rho_b=_zk._rand_field((lay.kt, 2)),
              lam=_rand_e(), rho=_rand_e())
    rs = _zk._rand_field((lay.k, 2))
    pub = _public(key, lay, ch, outs)
    G = _rand_e()
    claim0 = claim = _ea(pub["v"], _em(ch["rho"], G))
    rounds = np.zeros((lay.k, 4, 2), dtype=U64)
    for j in range(lay.k):
        h0, h2, h3 = _rand_e(), _rand_e(), _rand_e()
        h = [h0, _es(claim, h0), h2, h3]
        rounds[j] = np.stack([_a(v) for v in h])
        claim = _interp4(h, _t(rs[j]))
    y_tail = _zk._rand_field((2,))
    y_x = _zk._rand_field((lay.Q, 2))
    wts = _weights_at(key, lay, params, ch, pub, rs)
    q_r = _em(_es(claim, _final_rhs(lay, wts, ch["lam"], None, y_tail, y_x, None)), _einv(ch["rho"]))
    return dict(ch=ch, rs=rs, G=G, rounds=rounds, y_tail=y_tail, y_x=y_x, q_r=_a(q_r), claim=claim0,
                wts=wts, lay=lay, pub=pub)


def check_simulated_view(view):
    algebraic_checks(view["lay"], view["rounds"], view["claim"], view["rs"], view["wts"],
                     view["ch"]["lam"], view["ch"]["rho"], view["y_tail"], view["y_x"], view["q_r"])
    return True


def _solve2(e1, e2, target):
    """(c1, c2) in F_p^2 with c1 * e1 + c2 * e2 = target (E tuples)."""
    det_inv = pow((e1[0] * e2[1] - e2[0] * e1[1]) % P, P - 2, P)
    return (((target[0] * e2[1] - target[1] * e2[0]) * det_inv) % P,
            ((target[1] * e1[0] - target[0] * e1[1]) * det_inv) % P)


def explain_simulated_view(view, rel, xs, tails, params=None):
    """Test of the simulation argument (sumcheck layer).  Given a simulated
    view and a REAL witness, solve for the prover randomness (the 1 + 3k
    coefficients of g, two mask entries of T, two mask entries of every
    x-mask) under which the honest prover code (sumcheck_rounds), run on the
    view's challenges, outputs exactly this view.  Returns the recomputed
    (rounds, y_tail, y_x, g(r), G); the caller compares them with the view."""
    params = params or DeferredParams()
    key = prepare(rel)
    lay, ch, pub, rs = view["lay"], view["ch"], view["pub"], view["rs"]
    Q = lay.Q
    # T: witness on S, zero elsewhere, then two entries of the last row solved for y_tail
    T = np.zeros((lay.Q_pad, lay.L_pad), dtype=U64)
    T[:Q, :key.L] = np.stack([_as_field(t) for t in tails])
    point_t = np.concatenate([rs[:lay.ell], rs[lay.klow:]])
    eq_t = g.eq_table(point_t)
    cur = _t(g.edot_base(eq_t, T.reshape(-1)))
    c1, c2 = _solve2(_t(eq_t[-1]), _t(eq_t[-2]), _es(_t(view["y_tail"]), cur))
    T[-1, -1], T[-1, -2] = c1, c2
    # x masks: two entries each, solved for y_x[q]
    eq_i = g.eq_table(rs[:lay.md])
    r_e = _t(rs[lay.md])
    masks = []
    for q in range(Q):
        x_r = _t(g.edot_base(eq_i[:key.d], _as_field(xs[q])))
        tgt = _em(_es(_t(view["y_x"][q]), _em(_es(_ONE, r_e), x_r)), _einv(r_e))
        mk = np.zeros(key.d, dtype=U64)
        mk[0], mk[1] = _solve2(_t(eq_i[0]), _t(eq_i[1]), tgt)
        masks.append(mk)
    x_tabs = _x_tables(key, lay, params, xs, masks)
    tabs = _tables(key, lay, params, ch, pub, x_tabs, T)
    it = iter(rs)
    plain, _, _, _, _ = sumcheck_rounds(*tabs, ch["lam"], lay, None, None, pub["v"], lambda msg: next(it))
    rho_inv = _einv(ch["rho"])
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
    it = iter(rs)
    rounds, _, _, _, q_r = sumcheck_rounds(*tabs, ch["lam"], lay, qm, ch["rho"], view["claim"],
                                           lambda msg: next(it))
    y_tail = np.asarray(g.edot_base(eq_t, T.reshape(-1)), dtype=U64)
    y_x = _eval_rows(x_tabs, rs[:lay.kx])
    return rounds, y_tail, y_x, _a(q_r), _q_sum(qm, lay.k)
