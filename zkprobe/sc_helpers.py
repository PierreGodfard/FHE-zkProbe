"""Sumcheck and commitment helpers used by zkprobe/simple_probe.py: a generic
sumcheck of arbitrary degree (sum_x comp(T_0(x), ..., T_k(x)) = claim), the
canonicalisation of prover-supplied extension-field elements, and the check that
pins a Ligero commitment's parameters to the verifier's own values.

Index convention as in zkprobe/mle.py (variable 0 = least significant index bit);
the sumcheck point r is directly a Ligero opening point.

These are PRIMITIVES: they check what they are given and nothing more (no
statement header, no nonce, no binding of the activations).  The protocol
WRAPPERS that call them (simple_probe.verify_bit, ...) own the header and the
binding.  check_commitment returns the verifier's canonical commitment, and the
caller must use THAT object for every later absorb and opening check (the one
received from the prover is discarded); simple_probe.verify_bit does so.
"""
import numpy as np

from .errors import VerificationError, vcanon
from .field import P, e_add, e_sub, e_mul, e_mul_base, e_sum, e_eq, e_from_ints
from .mle import log2_exact
from .pcs import ligero

U64 = np.uint64


def canon_e(x, shape):
    """Field element(s) received from the prover: rebuilt by zkprobe.canon.canon, then
    required to be an exact uint64 ndarray of that shape with entries < p."""
    x = vcanon(x, "field element(s)")
    if type(x) is not np.ndarray or x.shape != shape or x.dtype != U64 or bool((x >= U64(P)).any()):
        raise VerificationError("malformed or non-canonical field element(s)")
    return x


# ------------------------------------------------------------ generic sumcheck
def prove_sumcheck(tables, comp, deg, claim, transcript, label):
    """sum_x comp([T_0(x), ..., T_k(x)]) = claim, comp of total degree <= deg.
    tables: list of E arrays [2^m, 2].  Returns (msgs E[m, deg+1], r E[m], finals)."""
    m = log2_exact(tables[0].shape[0])
    transcript.absorb(label + "/k", m)
    transcript.absorb(label + "/deg", deg)
    transcript.absorb(label + "/claim", claim)
    msgs = np.zeros((m, deg + 1, 2), dtype=U64)
    rs = np.zeros((m, 2), dtype=U64)
    for j in range(m):
        lo = [t[0::2] for t in tables]
        diff = [e_sub(t[1::2], t[0::2]) for t in tables]
        cur = lo
        for t in range(deg + 1):
            msgs[j, t] = e_sum(comp(cur), 0)
            if t < deg:
                cur = [e_add(c, d) for c, d in zip(cur, diff)]
        transcript.absorb(label + "/round", msgs[j])
        r = transcript.challenge_ext()
        rs[j] = r
        tables = [e_add(l, e_mul(d, r[None, :])) for l, d in zip(lo, diff)]
    return msgs, rs, [t[0] for t in tables]


def _interp(h, r):
    """Value at r (E scalar) of the polynomial of degree <= deg with h[t] = value at t."""
    deg = h.shape[0] - 1
    acc = np.zeros(2, dtype=U64)
    for i in range(deg + 1):
        num = e_from_ints(1)
        den = 1
        for j in range(deg + 1):
            if j != i:
                num = e_mul(num, e_sub(r, e_from_ints(j)))
                den = den * (i - j) % P
        acc = e_add(acc, e_mul(h[i], e_mul_base(num, U64(pow(den, P - 2, P)))))
    return acc


def verify_sumcheck(msgs, deg, claim, m, transcript, label):
    """Returns (r, final claim); the caller checks final == comp(T_i(r))."""
    msgs = canon_e(msgs, (m, deg + 1, 2))
    claim = np.asarray(claim, dtype=U64)
    transcript.absorb(label + "/k", m)
    transcript.absorb(label + "/deg", deg)
    transcript.absorb(label + "/claim", claim)
    rs = np.zeros((m, 2), dtype=U64)
    for j in range(m):
        h = msgs[j]
        if not e_eq(e_add(h[0], h[1]), claim):
            raise VerificationError("%s: round %d sum check failed" % (label, j))
        transcript.absorb(label + "/round", h)
        r = transcript.challenge_ext()
        rs[j] = r
        claim = _interp(h, r)
    return rs, claim


# ------------------------------------------------ commitment parameters (PUBLIC)
def expected_shape(size, pcs_params=None):
    """(m, m1, m2, blowup, queries) that an honest ligero.commit of a table of
    ``size`` entries produces under pcs_params (default: the scheme defaults)."""
    params = pcs_params or ligero.PCSParams()
    size = int(size)
    if size <= 0 or size & (size - 1):
        raise ValueError("table size must be a power of two")
    m = size.bit_length() - 1
    m1 = m // 2 if getattr(params, "m1", None) is None else int(params.m1)
    return (m, m1, m - m1, int(params.blowup), int(params.queries))


def check_commitment(com, size, pcs_params=None, name="commitment"):
    """The commitment's security parameters are part of the PUBLIC statement: reject
    unless com is a ligero.Commitment with a 32-byte root and exactly the expected
    (m, m1, m2, blowup, queries).  Never trust the values carried by com itself:
    RETURNS A NEW Commitment built from the 32-byte root and the verifier's own values
    (ligero.pinned_commitment); callers must use the returned object, not ``com``."""
    exp = expected_shape(size, pcs_params)
    com = vcanon(com, name)
    if type(com) is not ligero.Commitment:
        raise VerificationError(name + ": not a ligero.Commitment")
    if exp[4] < 1 or exp[3] < 2:
        raise VerificationError(name + ": degenerate expected parameters")
    params = ligero.PCSParams(blowup=exp[3], queries=exp[4], m1=exp[1])
    return ligero.pinned_commitment(com, exp[0], params, name)
