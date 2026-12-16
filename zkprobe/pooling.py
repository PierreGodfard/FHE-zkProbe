"""Sum-pooling over tokens as a GKR-style layer.

x[i] = sum_t X[t, i] for an integer tensor X[T, d]; T and d are zero-padded to
powers of two (2^s tokens, 2^m features); flat index t * 2^m + i, so MLE
variables 0..m-1 address i and m..m+s-1 address t.

A claim x~(r) = y is reduced to X~(r, r_t) = y' by a sumcheck over the token
variables of f(t) = sum_i eq(r, i) X[t, i] against g = 1:
    sum_t f(t) = x~(r),   f~(r_t) = X~(r, r_t).
"""
from dataclasses import dataclass

import numpy as np

from .claims import EvalClaim
from .errors import VerificationError, vcanon_all
from .field import (P, xp_of, to_np, from_int, e_add, e_sub, e_mul, e_mul_base, e_sum, e_eq)
from .mle import eq_table, pad_pow2, log2_exact
from .sumcheck import prove_product_sumcheck, verify_product_sumcheck


@dataclass
class PoolProof:
    rounds: object   # numpy E[s, 3]
    y: object        # numpy E scalar: claimed X~(r, r_t)

    def to_bytes(self):
        return (np.ascontiguousarray(to_np(self.rounds)).astype("<u8").tobytes()
                + np.ascontiguousarray(to_np(self.y)).astype("<u8").tobytes())

    @property
    def size_bytes(self):
        return len(self.to_bytes())


def pool_sum(X, n_tokens=None):
    """x[i] = sum_{t < n_tokens} X[t, i] (int64); all rows if n_tokens is None.
    Rows t >= n_tokens are padding and never enter the pooled vector."""
    xp = xp_of(X)
    if n_tokens is not None:
        if not (0 < int(n_tokens) <= X.shape[0]):
            raise ValueError("n_tokens out of range")
        X = X[:int(n_tokens)]
    return X.astype(xp.int64).sum(axis=0)


def prefix_mask_eval(n_tokens, r_t):
    """m~(r_t) for the prefix indicator m(t) = [t < n_tokens] on {0,1}^s
    (variable 0 = least significant bit of t), 0 <= n_tokens <= 2^s.
    O(s) extension-field operations; computed by the verifier herself.

    Recurrence over bits j = 0..s-1 with L = [t_{<j} < T_{<j}] (L = 0 at start):
        bit_j(T) = 1:  L <- (1 - t_j) + t_j * L
        bit_j(T) = 0:  L <- (1 - t_j) * L
    Each step is multilinear and exact on the hypercube, so L is the MLE."""
    r_t = np.asarray(to_np(r_t))
    s = r_t.shape[0]
    n_tokens = int(n_tokens)
    if not (0 <= n_tokens <= (1 << s)):
        raise ValueError("n_tokens out of range")
    one = np.array([1, 0], dtype=np.uint64)
    if n_tokens == (1 << s):
        return one
    L = np.zeros(2, dtype=np.uint64)
    for j in range(s):
        tj = r_t[j]
        if (n_tokens >> j) & 1:
            L = e_add(e_sub(one, tj), e_mul(tj, L))
        else:
            L = e_mul(e_sub(one, tj), L)
    return L


def _mask_ext(xp, size, n_tokens):
    g = xp.zeros((size, 2), dtype=xp.uint64)
    g[:n_tokens, 0] = 1
    return g


def _ones_ext(xp, size):
    g = xp.zeros((size, 2), dtype=xp.uint64)
    g[:, 0] = 1
    return g


def _context_tokens(context, n_tokens, T_pad, d_pad, exc):
    """With a ProbeContext: T comes from the context, nothing else is accepted."""
    if getattr(context, "pooling", None) != "sum":
        raise exc("pooling proof under a context whose pooling mode is not 'sum'")
    T = context.T
    if isinstance(T, bool) or not isinstance(T, int) or T < 1:
        raise exc("context: bad token count")
    if n_tokens is not None and int(n_tokens) != T:
        raise exc("n_tokens does not equal the context's T")
    if T > context.T_max or T > T_pad:
        raise exc("context T exceeds T_max or the padded token count")
    if d_pad != 1 << max(0, int(context.d) - 1).bit_length():
        raise exc("feature dimension does not match the context")
    return T


def prove_pooled_claim(X, claim, transcript, poly_id="activations", chunk_rows=64,
                       n_tokens=None, context=None):
    """Prover: reduce claim x~(r) = y to X~(r, r_t) = y'.  Returns (PoolProof, EvalClaim).

    ``n_tokens`` = T, the public number of real tokens: the pooled vector is
    x[i] = sum_{t < T} X[t, i] and rows t >= T of X (padding, possibly non-zero)
    are masked out by m(t) = [t < T].  None means every row of X is a token."""
    xp = xp_of(X)
    if context is not None:
        n_tokens = _context_tokens(context, n_tokens, X.shape[0],
                                   1 << max(0, int(X.shape[1]) - 1).bit_length(), ValueError)
    n_tokens = int(X.shape[0] if n_tokens is None else n_tokens)
    if not (0 < n_tokens <= X.shape[0]):
        raise ValueError("n_tokens out of range")
    Xp = pad_pow2(pad_pow2(X.astype(xp.int64), axis=0), axis=1)
    T, d = Xp.shape
    r = xp.asarray(to_np(claim.point))
    if (1 << r.shape[0]) != d:
        raise ValueError("claim point does not match the feature dimension")
    eq = eq_table(r)                                  # E[d]
    f = xp.zeros((T, 2), dtype=xp.uint64)
    for s in range(0, T, chunk_rows):
        blk = from_int(Xp[s:s + chunk_rows])          # [c, d]
        f[s:s + chunk_rows] = e_sum(e_mul_base(eq[None, :, :], blk), 1)
    transcript.absorb("pool/domain", b"zkprobe/sumpool/v2-masked")
    transcript.absorb("pool/shape", (T, d))
    transcript.absorb("pool/n_tokens", n_tokens)
    transcript.absorb("pool/claim", claim.to_bytes())
    msgs, r_t, y2, _ = prove_product_sumcheck(f, _mask_ext(xp, T, n_tokens), claim.value,
                                              transcript, label="pool/sumcheck")
    transcript.absorb("pool/y", y2)
    point = np.concatenate([np.asarray(to_np(claim.point)), r_t], axis=0)
    return PoolProof(rounds=msgs, y=y2), EvalClaim(poly_id, point, y2)


_UNSET = object()        # "argument not given" (None is a meaningful value of n_tokens)


def verify_pooled_claim(T, d, claim, proof, transcript, poly_id="activations",
                        n_tokens=_UNSET, context=None):
    """Verifier: T, d are the padded (power-of-two) tensor dimensions (HER values).
    The verifier evaluates the mask m~(r_t) herself from the token count, which she
    MUST state: either ``context`` (a ProbeContext with pooling "sum": the count is
    context.T and nothing else is accepted), or an explicit ``n_tokens`` (an int; or an
    explicit ``n_tokens=None``, by which the caller states that all T padded rows are
    tokens).  A call that gives neither is REFUSED: there is no silent default.
    ``claim`` and ``proof`` are rebuilt by zkprobe.canon.canon before use."""
    try:
        s = log2_exact(T)
    except ValueError:
        raise VerificationError("padded token count is not a power of two")
    if context is not None:
        from .probe import ProbeContext
        if type(context) is not ProbeContext:
            raise VerificationError("verify_pooled_claim: context must be the run's ProbeContext")
        n_tokens = _context_tokens(context, None if n_tokens is _UNSET else n_tokens, T, d,
                                   VerificationError)
    elif n_tokens is _UNSET:
        raise VerificationError("verify_pooled_claim: the token count must come from context= "
                                "or from an explicit n_tokens= (no default)")
    if n_tokens is not None and (isinstance(n_tokens, bool)
                                 or not isinstance(n_tokens, (int, np.integer))):
        raise VerificationError("n_tokens must be an integer")
    n_tokens = int(T if n_tokens is None else n_tokens)
    if not (0 < n_tokens <= T):
        raise VerificationError("n_tokens out of range")
    claim, proof = vcanon_all(claim, proof, what="pooling claim or proof")
    if type(claim) is not EvalClaim or type(proof) is not PoolProof:
        raise VerificationError("malformed pooling claim or proof")
    point_in, val_in, y2 = claim.point, claim.value, proof.y
    if any(type(a) is not np.ndarray or a.dtype != np.uint64 or bool((a >= np.uint64(P)).any())
           for a in (point_in, val_in, y2)):
        raise VerificationError("malformed or non-canonical input claim or y")
    if point_in.ndim != 2 or point_in.shape[1] != 2 or (1 << point_in.shape[0]) != d:
        raise VerificationError("claim point does not match the feature dimension")
    if val_in.shape != (2,):
        raise VerificationError("malformed or non-canonical input claim")
    if y2.shape != (2,):
        raise VerificationError("malformed y")
    transcript.absorb("pool/domain", b"zkprobe/sumpool/v2-masked")
    transcript.absorb("pool/shape", (T, d))
    transcript.absorb("pool/n_tokens", n_tokens)
    transcript.absorb("pool/claim", claim.to_bytes())
    r_t, final = verify_product_sumcheck(proof.rounds, val_in, s, transcript,
                                         label="pool/sumcheck")
    # final check: final == m~(r_t) * y', with the mask evaluated by the verifier
    if not e_eq(final, e_mul(prefix_mask_eval(n_tokens, r_t), y2)):
        raise VerificationError("pooling: final sumcheck claim != claimed X~(r, r_t)")
    transcript.absorb("pool/y", y2)
    return EvalClaim(poly_id, np.concatenate([point_in, r_t], axis=0), y2)


# name used in the project plan
reduce_pooled_claim = prove_pooled_claim
