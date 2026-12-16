"""Committed-activation, zero-knowledge linear probe proof (prototype).

Statement.  Public: Alice's probe ciphertext (seed -> A in F_p^{d x n}, b),
the number of real tokens T, Bob's output ciphertext (a_out, b_out) and a
commitment to an activation table X[t, i] (T_pad x d_pad, zero padded).
Claim:  (a_out, b_out) = (x^T A, x^T b)  with  x[i] = sum_{t < T} X[t, i].

One sumcheck for pooling and probe together.  With gamma from the transcript,
c[i] = sum_k gamma^k A[i,k] + gamma^n b[i] and v = sum_k gamma^k a_out[k] +
gamma^n b_out, the n + 1 relations are batched into
    sum_{t, i} X[t, i] * m(t) * c[i] = v,        m(t) = [t < T]  (public).
Table index = e * (T_pad * d_pad) + t * d_pad + i; variable 0 is the least
significant bit (i first, then t, then e).

Three modes (flags mask_eval / mask_rounds).  ONLY the third one is called
zero-knowledge in this module; the other two DISCLOSE information about X and
are kept as cost and test baselines:
  transparent    (False, False): rounds and y = X~(r) are linear in X: X leaks.
  masked eval    (True,  False): DISCLOSING.  y is masked, but the round
                 messages are not: before the selector round the mask half has
                 weight zero, so (for instance) the round message at token
                 argument 0 is the first row's MLE times the public weight MLE.
                 Two tables with the same pooled sum (rows swapped) give the
                 same ciphertext and DIFFERENT round messages (reproduced in
                 tests/test_zkproof.py, TestReviewFixes.test_masked_eval_mode_discloses).
  zero-knowledge (True,  True): the default; the only hiding mode.

Masking the handed-over evaluation (mask_eval).  The committed table is
[X | Rmask] (twice the size, extra top variable e; Rmask uniform in F_p,
fresh for every proof: os.urandom inside prove_zk_probe, never an input).  The
sumcheck weight is g(t, i, e) = m(t) c[i] (1 - e), so the sum is unchanged,
and the final evaluation is  y = (1 - r_e) X~(r') + r_e Rmask~(r')  (r' = the
challenges of the k - 1 data variables).
Why one random half suffices for ONE evaluation: Rmask -> Rmask~(r') is an
F_p-linear map F_p^{2^(k-1)} -> E = F_p^2 given by the two coordinate vectors
of eq(r', .).  It has rank 2 (onto E) unless every entry of eq(r', .) lies in
F_p; since the entries sum to 1 and the partial sum over the indices with bit
j set is r'_j, that happens iff EVERY coordinate of r' lies in F_p
(probability p^-(k-1) for uniform challenges).  With a single data cell (k - 1
= 0) the map has rank 1 and y would determine x (y = x + r_e (R - x) with R in
F_p: two coordinates, one unknown); the masked modes therefore pad the feature
axis to at least 2 cells (d' >= 2), so k - 1 >= 1 always.
EXCEPTIONAL SET of the hiding argument (full ZK mode, per proof): r_e = 0
(1/|E|), all of r' in F_p (p^-(k-1) <= 1/p), rho = 0 (1/|E|): at most
1/p + 2/|E| ~ 2^-64.  The verifier sees exactly one evaluation of the table
(the PCS opening is zero-knowledge for one opening), i.e. one E-linear
functional, and one uniform E element of mask covers it.  A second evaluation
of the same commitment would NOT be covered by an argument of this kind in
general (pcs_open refuses a second opening of one prover state).

Masking the round messages (mask_rounds; Chiesa-Forbes-Spooner / Libra).
Before gamma is drawn the prover commits to a random
    q(z) = q_0 + sum_j (a_j z_j + b_j z_j^2),     q_0, a_j, b_j uniform in E,
and sends Q = sum_{z in {0,1}^k} q(z).  After gamma the verifier draws rho and
the sumcheck runs on P + rho * q with claim v + rho * Q.  Final check:
    last claim == y * m~(r_t) * c~(r_i) * (1 - r_e) + rho * q(r).
q(r) is a public linear functional of the committed coefficient vector
(weights 1, r_j, r_j^2) and is proven by ONE opening of its commitment.
Requirement on the number of coefficients (standard): q must have per-variable
degree >= the degree of the round polynomials (2) and at least
1 + 2k independent coefficients = 1 (for Q) + 2 per round (a degree-2 round
message has 3 coefficients, one fixed by h(0) + h(1) = claim).  Here q has
exactly 1 + 2k: the map q -> (Q, non-constant coefficients of every round
mask) is a bijection (triangular: round j's z and z^2 coefficients are
2^{k-j-1} (a_j, b_j)), so for rho != 0 the messages are uniform subject to
the verifier's checks, and q(r) is then determined by the view and y.
q has E coefficients (the messages live in E): the committed base table is
[coord0 | coord1] as a 2 x K matrix and the opening uses row weights (1, X).

Commitments: zkprobe/pcs/ligero_zk.py (masked Ligero; one opening each).  This
module reuses its commit and its internals for a generalised opening with
arbitrary public row weights w_row and column weights w_col: the proof shows
value = w_row^T M w_col (for an MLE evaluation w_row = eq(r_hi), w_col =
eq(r_lo)).

Fiat-Shamir order: statement and parameters, commitment to the table,
commitment to q and Q, the output ciphertext, gamma, rho, the rounds, then
y and q(r), then the two openings.

HONEST LIMITS
  * The range / quantisation of X is NOT proven in this mode (the range proof
    of rangeproof.py is not zero-knowledge and is not wired in).  Without it
    a cheating Bob may use any field elements as activations.
  * Nothing here ties the committed X to a model inference.
  * Zero-knowledge is honest-verifier, in the random-oracle model, and rests
    on the masked Ligero backend, whose simulation argument (ligero_zk.py
    docstring) is the textbook one and has NOT been proven for this exact
    code; for the generalised (w_row, w_col) opening of q it is the same
    argument and equally heuristic.  The simulator in this file
    (simulate_view) covers the sumcheck layer only, not the PCS openings.
  * The output ciphertext itself is not circuit private (see lwe.py): Alice
    learns x^T A and the noise <x, e>.  That leak is outside this proof.
  * Soundness is the sum of the sumcheck error (~ (n + 2k) / |E|), 1/|E| for
    rho, and the PCS error of the two openings (see pcs/ligero.py: query
    term, field and composition terms); no formal proof for this code.

STATEMENT CONSISTENCY (public entry point).  The token count and the padded
row count are DERIVED from the ProbeContext: n_tokens must equal context.T,
and the rows pad to run_padded_tokens(context) for pooling "sum" (one row,
T = T_max = 1, for pooling "none"); n_tokens and T_rows may be passed as None
to take them from the context.  Both must be exact integers (bool and float
are refused).  The transcript absorbs the PADDED row count, so a prover that
passes its unpadded tensor and a verifier that passes the padded count agree.
"""
from dataclasses import dataclass

import numpy as np

from .errors import VerificationError, vcanon
from .canon import canon_all
from .field import (P, to_np, add, sub, fsum, mul, from_int, e_add, e_sub, e_mul,
                    e_mul_base, e_from_base, e_sum, e_powers)
from .mle import pad_pow2, mle_eval, log2_exact
from .pooling import pool_sum, prefix_mask_eval
from .probe import batch_columns, canon_ct, ProbeContext
from . import lwe as _lwe
from .pcs import _gl as g
from .pcs import ligero as _lig
from .pcs import ligero_zk as _zk
from .pcs.ligero import PCSParams, _merkle_path, _draw_rho, _draw_indices

U64 = np.uint64
DOMAIN = b"zkprobe/zk-linear/v1"
_INV2 = (P + 1) // 2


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


def _interp3(h, r):
    """Degree-2 polynomial through (0, h0), (1, h1), (2, h2), evaluated at r."""
    one, two = (1, 0), (2, 0)
    rm1, rm2 = _es(r, one), _es(r, two)
    l0 = _esc(_em(rm1, rm2), _INV2)
    l1 = _es((0, 0), _em(r, rm2))
    l2 = _esc(_em(r, rm1), _INV2)
    return _ea(_ea(_em(h[0], l0), _em(h[1], l1)), _em(h[2], l2))


def _rand_e():
    return _t(_zk._rand_field((2,)))


# ----------------------------------------- generalised masked Ligero opening
def pcs_open(state, w_row, w_col, transcript, allow_reuse=False):
    """Zero-knowledge opening of value = w_row^T M w_col (w_row: E[R], w_col:
    E[K], both public).  Same structure and masks as ligero_zk.open."""
    com = state.commitment
    if state.opened and not allow_reuse:
        raise RuntimeError("ZK commitment already opened once")
    R, K = 1 << com.m1, 1 << com.m2
    w_row = np.asarray(w_row, dtype=U64).reshape(R, 2)
    w_col = np.asarray(w_col, dtype=U64).reshape(K, 2)
    data = state.Mx[:R]
    z = np.stack([state.Mx[R], state.Mx[R + 1]], axis=-1)
    y = np.stack([state.Mx[R + 2], state.Mx[R + 3]], axis=-1)
    u = g.ext_combine_rows(w_row, data)                  # secret, never sent
    value = g.edot(u[:K], w_col)
    s = g.edot(z[:K], w_col)
    _absorb_open(transcript, com, w_row, w_col, value, s)
    alpha = np.asarray(transcript.challenge_ext(), dtype=U64)
    rho = _draw_rho(transcript, R)
    u_star = g.eadd(z, g.emul(u, alpha))
    u_prox = g.eadd(y, g.ext_combine_rows(rho, data))
    _zk._absorb_rows(transcript, u_star, u_prox)
    idx = _draw_indices(transcript, com.queries, com.n_cols)
    state.opened = True
    return value, _zk.ZKOpeningProof(s, u_star, u_prox,
                                     np.ascontiguousarray(state.enc_t[idx]).astype(U64),
                                     [state.salts[j] for j in idx],
                                     [_merkle_path(state.layers, j) for j in idx])


def _absorb_open(transcript, com, w_row, w_col, value, s):
    transcript.absorb(b"zkpcs/commitment", com.to_bytes())
    transcript.absorb(b"zkpcs/w_row", np.ascontiguousarray(w_row, dtype=U64).reshape(-1))
    transcript.absorb(b"zkpcs/w_col", np.ascontiguousarray(w_col, dtype=U64).reshape(-1))
    transcript.absorb(b"zkpcs/value", np.ascontiguousarray(value, dtype=U64).reshape(-1))
    transcript.absorb(b"zkpcs/s", np.ascontiguousarray(s, dtype=U64).reshape(-1))


def pcs_verify(com, w_row, w_col, value, proof, transcript, expect=None):
    """Verifier of pcs_open.  Returns bool.  com, value and proof are rebuilt by
    zkprobe.canon.canon first, so an object that misreports itself is rejected.

    The sizes, blow-up and number of queries are read from ``com``.  This function does NOT
    pin them by itself: either the CALLER passes a commitment it built with
    ligero_zk.pinned_commitment from its own parameters (what every verifier of this package
    does), or it passes ``expect=(m, params)`` (table size log2 m and the verifier's
    ligero_zk.PCSParams, None for the defaults) and the commitment is pinned here; a declared
    field that differs is then a rejection.  A prover-supplied commitment object passed without
    either is trusted for its parameters (e.g. a lowered query count)."""
    try:
        if expect is not None:
            m, pp = expect
            com = _zk.pinned_commitment(com, m, pp, "generalised opening: commitment")
        com, value, proof = canon_all(com, value, proof)
        if type(com) is not _zk.ZKCommitment or type(proof) is not _zk.ZKOpeningProof:
            return False
        if not _lig.well_formed(com, _zk.ZKCommitment):
            return False
        return _pcs_verify(com, w_row, w_col, value, proof, transcript)
    except Exception:
        return False


def _pcs_verify(com, w_row, w_col, value, proof, transcript):
    """com, value, proof: canonical objects (see pcs_verify)."""
    R, K, N, L = 1 << com.m1, 1 << com.m2, com.n_cols, com.row_len
    w_row = np.asarray(w_row, dtype=U64).reshape(R, 2)
    w_col = np.asarray(w_col, dtype=U64).reshape(K, 2)
    n_open = min(com.queries, N)
    if com.m1 + com.m2 != com.m:
        return False
    value = _lig._u64_array(np.asarray(value), (2,))
    s, us, up = (_lig._u64_array(proof.s, (2,)), _lig._u64_array(proof.u_star, (L, 2)),
                 _lig._u64_array(proof.u_prox, (L, 2)))
    cols = _lig._u64_array(proof.columns, (n_open, R + _zk.N_MASK))
    if any(x is None for x in (value, s, us, up, cols)):
        return False
    _absorb_open(transcript, com, w_row, w_col, value, s)
    alpha = np.asarray(transcript.challenge_ext(), dtype=U64)
    rho = _draw_rho(transcript, R)
    _zk._absorb_rows(transcript, us, up)
    idx = _draw_indices(transcript, com.queries, N)
    if len(idx) != n_open:
        return False
    if not np.array_equal(g.edot(us[:K], w_col), g.eadd(s, g.emul(alpha, value))):
        return False
    depth = N.bit_length() - 1
    # salts and Merkle paths: index loops over the verifier's own n_open
    if not _zk.check_salted_paths(com.root, idx, cols, proof.salts, proof.paths, depth):
        return False
    idx_a = np.asarray(idx, dtype=np.int64)
    enc_s = _zk._encode_ext(us, N)[idx_a]
    enc_p = _zk._encode_ext(up, N)[idx_a]
    data = cols[:, :R]
    comb_w = np.stack([g.dot(data, w_row[None, :, c], axis=1) for c in range(2)], axis=-1)
    comb_rho = np.stack([g.dot(data, rho[None, :, c], axis=1) for c in range(2)], axis=-1)
    rhs_s = g.eadd(cols[:, R:R + 2], g.emul(comb_w, alpha))
    rhs_p = g.eadd(cols[:, R + 2:R + 4], comb_rho)
    return bool(np.array_equal(enc_s, rhs_s) and np.array_equal(enc_p, rhs_p))


# ------------------------------------------------------------------ helpers
@dataclass
class ZKProbeProof:
    com_x: object        # ZKCommitment to X or [X | Rmask]
    com_q: object        # ZKCommitment to the coefficients of q (or None)
    Q: object            # E scalar: sum of q over the hypercube (or None)
    rounds: object       # E[k, 3]: (masked) round polynomials at 0, 1, 2
    y: object            # E scalar: (masked) evaluation of the committed table at r
    qr: object           # E scalar: q(r) (or None)
    open_x: object       # ZKOpeningProof
    open_q: object       # ZKOpeningProof (or None)

    def size_bytes(self):
        n = len(self.com_x.to_bytes()) + self.rounds.size * 8 + 16 + self.open_x.size_bytes()
        if self.com_q is not None:
            n += len(self.com_q.to_bytes()) + 32 + self.open_q.size_bytes()
        return n


def _exact_int(v, name):
    """A plain integer (Python int or NumPy integer, not bool) as a Python int, or
    VerificationError: floats such as 2.7 are refused instead of truncated."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise VerificationError("%s must be an integer" % name)
    return int(v)


def _pow2ceil(v):
    return 1 << max(0, int(v) - 1).bit_length()


def _statement_rows(context, n_tokens, T_rows):
    """(T, T_rows) of the statement.  With a ProbeContext both are DERIVED from it:
    T = context.T and T_rows = run_padded_tokens(context) for pooling "sum", T = T_rows
    = 1 for pooling "none" (which needs T = T_max = 1).  A given n_tokens / T_rows must
    agree (T_rows up to padding to a power of two); None means "take it from the
    context".  Without a context both must be given.  VerificationError otherwise."""
    if context is None:
        if n_tokens is None or T_rows is None:
            raise VerificationError("n_tokens and T_rows are required without a context")
        T, R = _exact_int(n_tokens, "n_tokens"), _exact_int(T_rows, "T_rows")
    else:
        context.check()
        if context.pooling == "none":
            if context.T != 1 or context.T_max != 1:
                raise VerificationError("context: pooling 'none' needs T = T_max = 1")
            T, R = 1, 1
        elif context.pooling == "sum":
            T, R = int(context.T), _pow2ceil(context.T_max)
        else:
            raise VerificationError("context: unknown pooling mode")
        if n_tokens is not None and _exact_int(n_tokens, "n_tokens") != T:
            raise VerificationError("n_tokens differs from the context's token count")
        if T_rows is not None:
            raw = _exact_int(T_rows, "T_rows")
            # (follow-up review F06) the RAW row count must hold the tokens before padding
            if raw < T or raw < 1:
                raise VerificationError("T_rows is smaller than the context's token count")
            if _pow2ceil(raw) != R:
                raise VerificationError("T_rows does not pad to the context's padded row count")
    if not (0 < T <= R):
        raise VerificationError("n_tokens out of range")
    return T, R


def _shape(T_rows, d, mask_eval):
    Tp = 1 << max(0, (T_rows - 1).bit_length())
    Dp = 1 << max(0, (d - 1).bit_length())
    if mask_eval:
        Dp = max(Dp, 2)          # a one-cell mask half cannot hide (rank 1 into E)
    md, mt = log2_exact(Dp), log2_exact(Tp)
    return Tp, Dp, md, mt, md + mt + (1 if mask_eval else 0)


def _q_len(k):
    return 1 << (2 * k).bit_length()          # power of two >= 2k + 1


def _q_params(pcs_params):
    return PCSParams(blowup=pcs_params.blowup, queries=pcs_params.queries, m1=1)


def _expected_com(com, m, params):
    """The verifier's own ZKCommitment for a table of 2^m entries: only the 32-byte root
    of ``com`` is the prover's; a declared field that differs from the verifier's values
    is a VerificationError (ligero_zk.pinned_commitment).  The caller must use ONLY the
    returned object."""
    return _zk.pinned_commitment(com, m, params, "zk probe: commitment")


def _q_weights(rs, k):
    """Column weights (1, r_0, r_0^2, r_1, r_1^2, ...) zero padded, and the row
    weights (1, X) selecting the two E coordinates."""
    w = np.zeros((_q_len(k), 2), dtype=U64)
    w[0] = (1, 0)
    for j in range(k):
        rj = _t(rs[j])
        w[1 + 2 * j] = _a(rj)
        w[2 + 2 * j] = _a(_em(rj, rj))
    return np.array([[1, 0], [0, 1]], dtype=U64), w


def _absorb_statement(transcript, pc, T, T_rows, d, n, mask_eval, mask_rounds, params, context):
    if context is not None:
        context.check(pc)
        context.absorb(transcript)
    b_pub = np.asarray(to_np(pc.b))
    if b_pub.shape != (pc.d,) or b_pub.dtype != U64 or bool((b_pub >= U64(P)).any()):
        raise VerificationError("malformed or non-canonical probe ciphertext b")
    if d != pc.d or n != pc.n:
        raise VerificationError("matrix shape does not match the probe ciphertext")
    if not (0 < int(T) <= int(T_rows)):
        raise VerificationError("n_tokens out of range")
    transcript.absorb("zk/domain", DOMAIN)
    # the PADDED row count: an unpadded tensor and its padded count describe one statement
    transcript.absorb("zk/shape", (d, n, int(T), _pow2ceil(T_rows), int(mask_eval), int(mask_rounds),
                                   params.blowup, params.queries,
                                   -1 if params.m1 is None else params.m1))
    transcript.absorb("zk/seed", pc.seed)
    transcript.absorb("zk/b", pc.b)


def _check_ct(ct_out, n):
    """(a_out, b_out) as fresh canonical host arrays (probe.canon_ct), or VerificationError."""
    return canon_ct(ct_out, n)


def _batch(pc, A, a_host, b_host, gamma, chunk_rows, Dp=None):
    n = A.shape[1]
    gp = e_powers(np.asarray(gamma), n + 1)
    c = batch_columns(A, pc.b, gp, chunk_rows)
    v = e_add(e_sum(e_mul_base(gp[:n], a_host), 0), e_mul_base(gp[n], b_host))
    c_pad = pad_pow2(to_np(c), axis=0)
    if Dp is not None and c_pad.shape[0] < Dp:          # d = 1 in a masked mode
        c_pad = np.concatenate([c_pad, np.zeros((Dp - c_pad.shape[0], 2), dtype=U64)])
    return c_pad, _t(v)


def weight_eval(c_pad, T, md, mt, rs, mask_eval):
    """g~(r) = m~(r_t) * c~(r_i) * (1 - r_e), computed by the verifier."""
    w = _em(_t(mle_eval(c_pad, rs[:md], base=False)), _t(prefix_mask_eval(T, rs[md:md + mt])))
    if mask_eval:
        w = _em(w, _es((1, 0), _t(rs[md + mt])))
    return w


def algebraic_checks(rounds, claim, rs, w_r, y, rho=None, qr=None):
    """The verifier's sumcheck-layer checks for explicit challenges rs.
    claim = v (+ rho * Q).  Raises VerificationError."""
    for j in range(len(rs)):
        h = [_t(rounds[j][i]) for i in range(3)]
        if _ea(h[0], h[1]) != claim:
            raise VerificationError("zk sumcheck: round %d sum check failed" % j)
        claim = _interp3(h, _t(rs[j]))
    rhs = _em(_t(y), w_r)
    if rho is not None:
        rhs = _ea(rhs, _em(rho, _t(qr)))
    if claim != rhs:
        raise VerificationError("zk sumcheck: final claim != y * g~(r) + rho * q(r)")


def weight_table(c_pad, T, Tp, Dp, mask_eval):
    """g(t, i, e) = m(t) c[i] (1 - e) as a flat E table (public given gamma)."""
    G = np.zeros((2 if mask_eval else 1, Tp, Dp, 2), dtype=U64)
    G[0, :T] = c_pad[None]
    return G.reshape(-1, 2)


def q_hypercube_sum(q0, qa, qb):
    """Q = sum over {0,1}^k of q_0 + sum_j (a_j z_j + b_j z_j^2)."""
    k = len(qa)
    tot = (0, 0)
    for j in range(k):
        tot = _ea(tot, _ea(qa[j], qb[j]))
    return _ea(_esc(q0, pow(2, k, P)), _esc(tot, pow(2, k, P) * _INV2 % P))


def sumcheck_rounds(table, gt, k, q, rho, next_r):
    """Prover side of the sumcheck on  table * gt + rho * q  (q = (q0, qa, qb)
    or None).  ``next_r(msg)`` returns the challenge for a round message, so
    the same code serves Fiat-Shamir and fixed challenge sequences (tests).
    Returns (rounds E[k, 3], rs E[k], table~(r) as E array, q(r) or None)."""
    f = table
    f_base = True
    rounds = np.zeros((k, 3, 2), dtype=U64)
    rs = np.zeros((k, 2), dtype=U64)
    pre = None
    if q is not None:
        q0, qa, qb = q
        pre = q0                                 # q_0 + sum_{i<j} q_i(r_i)
        tail = [(0, 0)] * (k + 1)                # tail[j] = sum_{i >= j} (a_i + b_i)
        for j in range(k - 1, -1, -1):
            tail[j] = _ea(tail[j + 1], _ea(qa[j], qb[j]))
    for j in range(k):
        f0, f1 = f[0::2], f[1::2]
        g0, g1 = gt[0::2], gt[1::2]
        g2 = e_sub(e_add(g1, g1), g0)
        if f_base:
            f2 = sub(add(f1, f1), f0)
            hs = [e_sum(e_mul_base(g0, f0), 0), e_sum(e_mul_base(g1, f1), 0),
                  e_sum(e_mul_base(g2, f2), 0)]
        else:
            f2 = e_sub(e_add(f1, f1), f0)
            hs = [e_sum(e_mul(g0, f0), 0), e_sum(e_mul(g1, f1), 0), e_sum(e_mul(g2, f2), 0)]
        hs = [_t(h) for h in hs]
        if q is not None:
            # sum over the 2^{k-j-1} suffixes of q(r_<j, z, suffix)
            sc = pow(2, k - j - 1, P)
            const = _ea(pre, _esc(tail[j + 1], _INV2))
            for zi in range(3):
                qz = _ea(const, _ea(_esc(qa[j], zi), _esc(qb[j], zi * zi)))
                hs[zi] = _ea(hs[zi], _em(rho, _esc(qz, sc)))
        msg = np.stack([_a(h) for h in hs])
        rounds[j] = msg
        r_host = np.asarray(next_r(msg), dtype=U64)
        rs[j] = r_host
        r = r_host[None, :]
        if f_base:
            f = e_add(e_from_base(f0), e_mul_base(r, sub(f1, f0)))
            f_base = False
        else:
            f = e_add(f0, e_mul(e_sub(f1, f0), r))
        gt = e_add(g0, e_mul(e_sub(g1, g0), r))
        if q is not None:
            rj = _t(r_host)
            pre = _ea(pre, _ea(_em(qa[j], rj), _em(qb[j], _em(rj, rj))))
    if f_base:
        f = e_from_base(f)
    return rounds, rs, f, pre


# ------------------------------------------------------------------- prover
def prove_zk_probe(pc, A, X_int, n_tokens, transcript, ct_out=None, mask_eval=True,
                   mask_rounds=True, pcs_params=None, context=None, chunk_rows=512,
                   _secrets_out=None):
    """Bob.  X_int: signed integer array [T_rows, d] (an integer dtype; floats are
    refused); rows t >= n_tokens are padding (masked out).  Only the default
    mask_eval = mask_rounds = True is zero-knowledge (module docstring).  With a
    ``context`` the token count must be context.T (n_tokens=None takes it from the
    context) and the rows must pad to the context's padded row count.
    Returns (ZKProbeProof, ct_out)."""
    if mask_rounds and not mask_eval:
        raise ValueError("mask_rounds requires mask_eval")
    params = pcs_params or PCSParams()
    X_int = np.asarray(to_np(X_int))
    if X_int.ndim != 2 or X_int.dtype.kind not in "iu":
        raise ValueError("X_int must be a 2-d array of an integer dtype")
    if X_int.size and (int(X_int.min()) < -(1 << 62) or int(X_int.max()) >= (1 << 62)):
        raise ValueError("activation entries out of range")
    X_int = X_int.astype(np.int64)
    T_rows, d = X_int.shape
    n = A.shape[1]
    T, _rows = _statement_rows(context, n_tokens, T_rows)
    Tp, Dp, md, mt, k = _shape(T_rows, d, mask_eval)
    if ct_out is None:
        ct_out = _lwe.eval_probe(A, pc.b, pool_sum(X_int, T))
    _absorb_statement(transcript, pc, T, T_rows, d, n, mask_eval, mask_rounds, params, context)

    # commitment to the table
    half = np.zeros((Tp, Dp), dtype=U64)
    half[:T_rows, :d] = to_np(from_int(X_int))
    table = half.reshape(-1)
    if mask_eval:
        table = np.concatenate([table, _zk._rand_field((Tp * Dp,))])
    com_x, st_x = _zk.commit(table, params)
    transcript.absorb("zk/com_x", com_x.to_bytes())

    # commitment to q and Q
    com_q = st_q = Q = q0 = qa = qb = None
    if mask_rounds:
        q0 = _rand_e()
        qa = [_rand_e() for _ in range(k)]
        qb = [_rand_e() for _ in range(k)]
        coef = np.zeros((_q_len(k), 2), dtype=U64)
        coef[0] = _a(q0)
        for j in range(k):
            coef[1 + 2 * j], coef[2 + 2 * j] = _a(qa[j]), _a(qb[j])
        com_q, st_q = _zk.commit(np.concatenate([coef[:, 0], coef[:, 1]]), _q_params(params))
        Q = q_hypercube_sum(q0, qa, qb)
        transcript.absorb("zk/com_q", com_q.to_bytes())
        transcript.absorb("zk/Q", _a(Q))

    a_host, b_host = _check_ct(ct_out, n)
    transcript.absorb("zk/a_out", a_host)
    transcript.absorb("zk/b_out", b_host)
    gamma = transcript.challenge_ext()
    c_pad, v = _batch(pc, A, a_host, b_host, gamma, chunk_rows, Dp)
    rho = None
    claim = v
    if mask_rounds:
        rho = _t(transcript.challenge_ext())
        claim = _ea(v, _em(rho, Q))
    transcript.absorb("zk/k", k)
    transcript.absorb("zk/claim", _a(claim))

    gt = weight_table(c_pad, T, Tp, Dp, mask_eval)

    def next_r(msg):
        transcript.absorb("zk/round", msg)
        return transcript.challenge_ext()

    rounds, rs, f, pre = sumcheck_rounds(table, gt, k, (q0, qa, qb) if mask_rounds else None, rho, next_r)
    if _secrets_out is not None:        # test hook only: the prover's secrets
        _secrets_out.update(table=table, q=(q0, qa, qb) if mask_rounds else None, rs=rs, rho=rho,
                            gamma=np.asarray(gamma), Q=Q)
    y = np.asarray(to_np(f[0]), dtype=U64)
    transcript.absorb("zk/y", y)
    qr = None
    if mask_rounds:
        qr = _a(pre)
        transcript.absorb("zk/qr", qr)
    y_open, open_x = pcs_open(st_x, g.eq_table(rs[com_x.m2:]), g.eq_table(rs[:com_x.m2]), transcript)
    assert np.array_equal(y_open, y)
    open_q = None
    if mask_rounds:
        w_row, w_col = _q_weights(rs, k)
        qr_open, open_q = pcs_open(st_q, w_row, w_col, transcript)
        assert np.array_equal(qr_open, qr)
    return ZKProbeProof(com_x, com_q, None if Q is None else _a(Q), rounds, y, qr, open_x, open_q), ct_out


# ----------------------------------------------------------------- verifier
def _is_e(a):
    """a (already canonical): exact uint64 ndarray of shape (2,) with entries < p."""
    return (type(a) is np.ndarray and a.shape == (2,) and a.dtype == U64
            and bool((a < U64(P)).all()))


def verify_zk_probe(pc, A, n_tokens, T_rows, ct_out, proof, transcript, context, mask_eval=True,
                    mask_rounds=True, pcs_params=None, chunk_rows=512):
    """Alice.  Returns True or raises VerificationError.  Only in the full ZK mode
    (mask_eval = mask_rounds = True, the default) does she learn nothing about X
    beyond ct_out (honest verifier, random-oracle model, exceptional set and
    backend assumption in the module docstring); the masked-eval mode DISCLOSES
    round messages that depend on individual rows, the transparent mode discloses X.

    ``n_tokens`` / ``T_rows``: derived from the context (pass None, or values that
    agree: n_tokens == context.T, T_rows padding to run_padded_tokens(context) for
    pooling "sum", 1 for pooling "none"); exact integers only.

    ``context`` (the run's ProbeContext) is REQUIRED.  ``A=None``: Alice expands the
    matrix from pc.seed herself (a passed A is a trusted cache of that expansion).
    The proof is rebuilt by zkprobe.canon.canon; the two commitments are rebuilt from
    their 32-byte roots and ALICE's PCS parameters and only the rebuilt objects are used."""
    if type(context) is not ProbeContext:
        raise VerificationError("verify_zk_probe needs the run's ProbeContext")
    return _verify_zk_probe(pc, A, n_tokens, T_rows, ct_out, proof, transcript,
                            vcanon(context, "context"), mask_eval, mask_rounds, pcs_params,
                            chunk_rows)


def _verify_zk_probe_nocontext(pc, A, n_tokens, T_rows, ct_out, proof, transcript, mask_eval=True,
                               mask_rounds=True, pcs_params=None, chunk_rows=512):
    """NOT A PUBLIC ENTRY POINT (tests only): no ProbeContext, hence no nonce (the proof
    can be replayed) and no integer-bound check."""
    return _verify_zk_probe(pc, A, n_tokens, T_rows, ct_out, proof, transcript, None, mask_eval,
                            mask_rounds, pcs_params, chunk_rows)


def _verify_zk_probe(pc, A, n_tokens, T_rows, ct_out, proof, transcript, context, mask_eval,
                     mask_rounds, pcs_params, chunk_rows):
    if mask_rounds and not mask_eval:
        raise ValueError("mask_rounds requires mask_eval")
    params = pcs_params or PCSParams()
    proof = vcanon(proof, "zk probe proof")
    if type(proof) is not ZKProbeProof:
        raise VerificationError("malformed zk probe proof")
    if A is None:
        A = _lwe.expand_matrix(bytes(pc.seed), int(pc.d), int(pc.n))
    d, n = A.shape
    T, T_rows = _statement_rows(context, n_tokens, T_rows)
    Tp, Dp, md, mt, k = _shape(T_rows, d, mask_eval)
    _absorb_statement(transcript, pc, T, T_rows, d, n, mask_eval, mask_rounds, params, context)
    com_x = _expected_com(proof.com_x, k, params)          # verifier-owned from here on
    transcript.absorb("zk/com_x", com_x.to_bytes())
    rounds = proof.rounds
    if type(rounds) is not np.ndarray or rounds.shape != (k, 3, 2) or rounds.dtype != U64 \
            or bool((rounds >= U64(P)).any()):
        raise VerificationError("malformed round messages")
    y = proof.y
    if not _is_e(y):
        raise VerificationError("malformed y")
    Q = com_q = qr = None
    if mask_rounds:
        kq = log2_exact(_q_len(k)) + 1
        com_q = _expected_com(proof.com_q, kq, _q_params(params))
        qr = proof.qr
        if not _is_e(proof.Q) or not _is_e(qr):
            raise VerificationError("malformed Q or q(r)")
        Q = _t(proof.Q)
        transcript.absorb("zk/com_q", com_q.to_bytes())
        transcript.absorb("zk/Q", _a(Q))
    a_host, b_host = _check_ct(ct_out, n)
    transcript.absorb("zk/a_out", a_host)
    transcript.absorb("zk/b_out", b_host)
    gamma = transcript.challenge_ext()
    c_pad, v = _batch(pc, A, a_host, b_host, gamma, chunk_rows, Dp)
    rho = None
    claim = v
    if mask_rounds:
        rho = _t(transcript.challenge_ext())
        claim = _ea(v, _em(rho, Q))
    transcript.absorb("zk/k", k)
    transcript.absorb("zk/claim", _a(claim))
    rs = np.zeros((k, 2), dtype=U64)
    for j in range(k):
        transcript.absorb("zk/round", rounds[j])
        rs[j] = transcript.challenge_ext()
    w_r = weight_eval(c_pad, T, md, mt, rs, mask_eval)
    algebraic_checks(rounds, claim, rs, w_r, y, rho, qr)
    transcript.absorb("zk/y", y)
    if mask_rounds:
        transcript.absorb("zk/qr", qr)
    if not pcs_verify(com_x, g.eq_table(rs[com_x.m2:]), g.eq_table(rs[:com_x.m2]), y,
                      proof.open_x, transcript):
        raise VerificationError("opening of the committed table failed")
    if mask_rounds:
        w_row, w_col = _q_weights(rs, k)
        if not pcs_verify(com_q, w_row, w_col, qr, proof.open_q, transcript):
            raise VerificationError("opening of q(r) failed")
    return True


# ------------------------------------------- honest-verifier simulator (test)
def simulate_view(pc, A, n_tokens, T_rows, ct_out, chunk_rows=512):
    """Sumcheck-layer view of the full ZK mode produced WITHOUT X, for a
    challenge sequence (gamma, rho, r) fixed in advance (drawn uniformly
    here): Q and every round message are uniform subject to the verifier's
    checks, y is uniform, and q(r) is solved from the final check.  The two
    PCS openings are NOT simulated here (they are simulatable from y and q(r)
    by the backend's own argument).  Returns a dict; feed it to
    check_simulated_view."""
    d, n = A.shape
    Tp, Dp, md, mt, k = _shape(int(T_rows), d, True)
    a_host, b_host = _check_ct(ct_out, n)
    gamma, rho = _a(_rand_e()), _rand_e()
    rs = _zk._rand_field((k, 2))
    c_pad, v = _batch(pc, A, a_host, b_host, gamma, chunk_rows, Dp)
    Q = _rand_e()
    claim = _ea(v, _em(rho, Q))
    rounds = np.zeros((k, 3, 2), dtype=U64)
    for j in range(k):
        h0, h2 = _rand_e(), _rand_e()
        h = [h0, _es(claim, h0), h2]
        rounds[j] = np.stack([_a(x) for x in h])
        claim = _interp3(h, _t(rs[j]))
    y = _rand_e()
    w_r = weight_eval(c_pad, int(n_tokens), md, mt, rs, True)
    qr = _em(_es(claim, _em(y, w_r)), _einv(rho))
    return dict(gamma=gamma, rho=rho, rs=rs, Q=Q, rounds=rounds, y=_a(y), qr=_a(qr), v=v, w_r=w_r)


def check_simulated_view(view):
    """Run the verifier's algebraic checks on a simulated view."""
    claim = _ea(view["v"], _em(view["rho"], view["Q"]))
    algebraic_checks(view["rounds"], claim, view["rs"], view["w_r"], view["y"], view["rho"], view["qr"])
    return True


def explain_simulated_view(view, pc, A, X_int, n_tokens, ct_out, chunk_rows=512):
    """Test helper for the simulation argument (sumcheck layer, full ZK mode).
    Given a view from simulate_view and the REAL witness X, solve for the
    prover randomness (the 1 + 2k coefficients of q and a base-field Rmask)
    under which the honest prover, run on the view's challenges, outputs
    exactly this view.  Returns (rounds, y, q(r), Q) recomputed by the honest
    prover code (sumcheck_rounds) with that randomness; the caller compares
    them with the view.  Existence and uniqueness of (q, Rmask~(r)) for every
    view is what makes the real and simulated views identically distributed."""
    X_int = np.asarray(to_np(X_int)).astype(np.int64)
    T_rows, d = X_int.shape
    n = A.shape[1]
    Tp, Dp, md, mt, k = _shape(T_rows, d, True)
    a_host, b_host = _check_ct(ct_out, n)
    c_pad, _v = _batch(pc, A, a_host, b_host, view["gamma"], chunk_rows, Dp)
    gt = weight_table(c_pad, int(n_tokens), Tp, Dp, True)
    rs, rho = view["rs"], view["rho"]
    half = np.zeros((Tp, Dp), dtype=U64)
    half[:T_rows, :d] = to_np(from_int(X_int))
    half = half.reshape(-1)
    # Rmask with (1 - r_e) X~(r') + r_e Rmask~(r') = y: two nonzero entries.
    r_e = _t(rs[k - 1])
    x_r = _t(mle_eval(half, rs[:k - 1], base=True))
    tgt = _em(_es(_t(view["y"]), _em(_es((1, 0), r_e), x_r)), _einv(r_e))
    eq = g.eq_table(rs[:k - 1])
    # pivot on ANY two equality weights that are independent over the base field (follow-up
    # review F19: the first two can be dependent while the full map is still surjective)
    piv = None
    nz = [i for i in range(eq.shape[0]) if int(eq[i, 0]) or int(eq[i, 1])]
    if nz:
        i0 = nz[0]
        for j in nz[1:]:
            if (int(eq[i0, 0]) * int(eq[j, 1]) - int(eq[j, 0]) * int(eq[i0, 1])) % P:
                piv = (i0, j)
                break
    if piv is None:
        raise ValueError("explain_simulated_view: the equality weights have rank < 2 over F_p "
                         "(an exceptional challenge of the rank argument)")
    i0, j0 = piv
    m00, m01, m10, m11 = int(eq[i0, 0]), int(eq[j0, 0]), int(eq[i0, 1]), int(eq[j0, 1])
    det_inv = pow((m00 * m11 - m01 * m10) % P, P - 2, P)
    rmask = np.zeros(half.shape[0], dtype=U64)
    rmask[i0] = ((tgt[0] * m11 - tgt[1] * m01) * det_inv) % P
    rmask[j0] = ((tgt[1] * m00 - tgt[0] * m10) * det_inv) % P
    table = np.concatenate([half, rmask])
    it = iter(rs)
    plain, _, _, _ = sumcheck_rounds(table, gt, k, None, None, lambda msg: next(it))
    rho_inv = _einv(rho)
    qa, qb = [], []
    for j in range(k):
        s = [_em(_es(_t(view["rounds"][j][z]), _t(plain[j][z])), rho_inv) for z in range(3)]
        sc_inv = pow(pow(2, k - j - 1, P), P - 2, P)
        b2 = _esc(_ea(_es(s[2], _esc(s[1], 2)), s[0]), _INV2)
        a1 = _es(_es(s[1], s[0]), b2)
        qa.append(_esc(a1, sc_inv))
        qb.append(_esc(b2, sc_inv))
    tot = (0, 0)
    for j in range(k):
        tot = _ea(tot, _ea(qa[j], qb[j]))
    q0 = _esc(_es(view["Q"], _esc(tot, pow(2, k, P) * _INV2 % P)), pow(pow(2, k, P), P - 2, P))
    it = iter(rs)
    rounds, _, f, qr = sumcheck_rounds(table, gt, k, (q0, qa, qb), rho, lambda msg: next(it))
    return rounds, np.asarray(to_np(f[0]), dtype=U64), _a(qr), q_hypercube_sum(q0, qa, qb)
