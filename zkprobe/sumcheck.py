"""Product sumcheck: sum_{i in {0,1}^k} f(i) * g(i) = claim.

f is a base-field table (shape [2^k]) or an E table (shape [2^k, 2]); g is an
E table.  Variable 0 (least significant index bit) is folded first.  Each
round message is the degree-2 round polynomial given by its values at 0, 1, 2.
"""
import numpy as np

from .errors import VerificationError, vcanon
from .field import (P, xp_of, to_np, add, sub, e_add, e_sub, e_mul, e_mul_base,
                    e_from_base, e_sum, e_eq, e_from_ints)
from .mle import log2_exact

_INV2 = (P + 1) // 2


def _interp3(h, r):
    """Evaluate the degree-2 polynomial with h(0), h(1), h(2) = h[0..2] at r (numpy E)."""
    one = e_from_ints(1)
    two = e_from_ints(2)
    inv2 = np.uint64(_INV2)
    rm1 = e_sub(r, one)
    rm2 = e_sub(r, two)
    l0 = e_mul_base(e_mul(rm1, rm2), inv2)
    l1 = e_sub(np.zeros(2, dtype=np.uint64), e_mul(r, rm2))
    l2 = e_mul_base(e_mul(r, rm1), inv2)
    return e_add(e_add(e_mul(h[0], l0), e_mul(h[1], l1)), e_mul(h[2], l2))


def prove_product_sumcheck(f, g, claim, transcript, label="sumcheck"):
    """Returns (msgs: numpy E[k, 3], r: numpy E[k], f(r), g(r)) with f(r), g(r)
    numpy E scalars."""
    xp = xp_of(g)
    k = log2_exact(g.shape[0])
    f_base = f.ndim == 1
    if f.shape[0] != g.shape[0]:
        raise ValueError("table length mismatch")
    transcript.absorb(label + "/k", k)
    transcript.absorb(label + "/claim", claim)
    msgs = np.zeros((k, 3, 2), dtype=np.uint64)
    rs = np.zeros((k, 2), dtype=np.uint64)
    for j in range(k):
        f0, f1 = f[0::2], f[1::2]
        g0, g1 = g[0::2], g[1::2]
        g2 = e_sub(e_add(g1, g1), g0)
        if f_base:
            f2 = sub(add(f1, f1), f0)
            h0 = e_sum(e_mul_base(g0, f0), 0)
            h1 = e_sum(e_mul_base(g1, f1), 0)
            h2 = e_sum(e_mul_base(g2, f2), 0)
        else:
            f2 = e_sub(e_add(f1, f1), f0)
            h0 = e_sum(e_mul(g0, f0), 0)
            h1 = e_sum(e_mul(g1, f1), 0)
            h2 = e_sum(e_mul(g2, f2), 0)
        msg = np.stack([to_np(h0), to_np(h1), to_np(h2)], axis=0)
        msgs[j] = msg
        transcript.absorb(label + "/round", msg)
        r_host = transcript.challenge_ext()
        rs[j] = r_host
        r = xp.asarray(r_host)[None, :]
        if f_base:
            f = e_add(e_from_base(f0), e_mul_base(r, sub(f1, f0)))
            f_base = False
        else:
            f = e_add(f0, e_mul(e_sub(f1, f0), r))
        g = e_add(g0, e_mul(e_sub(g1, g0), r))
    if f_base:  # k == 0
        f = e_from_base(f)
    return msgs, rs, to_np(f[0]), to_np(g[0])


def verify_product_sumcheck(msgs, claim, k, transcript, label="sumcheck"):
    """Returns (r: numpy E[k], final_claim).  The CALLER must check that
    final_claim == f(r) * g(r)."""
    msgs = vcanon(msgs, "sumcheck round messages")      # the prover's object: exact types only
    k = int(k)                                          # the verifier's own round count
    if type(msgs) is not np.ndarray or msgs.shape != (k, 3, 2) or msgs.dtype != np.uint64:
        raise VerificationError("sumcheck: malformed round messages")
    if bool((msgs >= np.uint64(P)).any()):
        raise VerificationError("sumcheck: non-canonical field element")
    claim = np.asarray(to_np(claim), dtype=np.uint64)
    transcript.absorb(label + "/k", k)
    transcript.absorb(label + "/claim", claim)
    rs = np.zeros((k, 2), dtype=np.uint64)
    for j in range(k):
        h = msgs[j]
        if not e_eq(e_add(h[0], h[1]), claim):
            raise VerificationError("sumcheck: round %d sum check failed" % j)
        transcript.absorb(label + "/round", h)
        r = transcript.challenge_ext()
        rs[j] = r
        claim = _interp3(h, r)
    return rs, claim
