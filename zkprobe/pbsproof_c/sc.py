"""Generic higher-degree sumcheck (LSB variable first) on top of the hooks.

Claim:   sum_x  sum_{(eq_idx, terms) in groups}  T[eq_idx](x) * sum_{(c, idx) in terms} c * prod_{a in idx} T[a](x)  =  claim.
Round polynomials have degree <= deg and are sent as deg + 1 evaluations at 0..deg.
The verifier returns (point, final_claim); the CALLER checks final_claim against the table
evaluations at the point.  Tables may live on the GPU (CuPy); once they are shorter than
HOST_BELOW they are moved to the host, where the small rounds are faster.
"""
import numpy as np

from ..field import P, xp_of, to_np, e_add, e_sub, e_mul, e_mul_base, e_from_base
from . import hooks

U64 = np.uint64
HOST_BELOW = 1 << 13


def E(x):
    return np.array([int(x) % P, 0], dtype=U64)


def chal(tr):
    return np.asarray(tr.challenge_ext(), dtype=U64).reshape(2)


def to_host_if_small(tables):
    if tables and xp_of(tables[0]) is not np and tables[0].shape[0] <= HOST_BELOW:
        return [np.ascontiguousarray(to_np(t)) for t in tables]
    return tables


def run_rounds(tables, groups, deg, tr, label, nrounds, msgs, rs, start=0):
    """Rounds start .. start + nrounds - 1 of a sumcheck on ``tables`` (all the same length);
    fills msgs[j], rs[j] and returns the folded tables."""
    for j in range(start, start + nrounds):
        tables = to_host_if_small(tables)
        h = np.zeros((deg + 1, 2), dtype=U64)
        for eq_idx, terms in groups:
            h = e_add(h, hooks.round_eq_terms(tables, tables[eq_idx], terms, deg))
        msgs[j] = h
        tr.absorb(label + "/round", msgs[j])
        r = chal(tr)
        rs[j] = r
        tables = hooks.fold_tables(tables, r)
    return tables


def finals(tables):
    """Host E values of fully folded tables (length 1)."""
    out = []
    for t in tables:
        v = np.asarray(to_np(t[0]), dtype=U64)
        out.append(e_from_base(v) if v.ndim == 0 else v)
    return np.stack(out)


def sc_prove(tables, groups, deg, tr, label):
    """Returns (msgs [k, deg+1, 2], point [k, 2], finals [len(tables), 2]) (host arrays)."""
    n = tables[0].shape[0]
    k = n.bit_length() - 1
    assert n == 1 << k and all(t.shape[0] == n for t in tables)
    tr.absorb(label + "/k", np.array([k, deg], dtype=U64))
    msgs = np.zeros((k, deg + 1, 2), dtype=U64)
    rs = np.zeros((k, 2), dtype=U64)
    tables = run_rounds(list(tables), groups, deg, tr, label, k, msgs, rs)
    return msgs, rs, finals(tables)


_LAGRANGE_DEN = {}


def _lagrange_den(d):
    """1 / prod_{j != i} (i - j) mod p for the nodes 0..d (cached per degree)."""
    if d not in _LAGRANGE_DEN:
        inv = []
        for i in range(d + 1):
            den = 1
            for j in range(d + 1):
                if j != i:
                    den = den * (i - j) % P
            inv.append(pow(den, P - 2, P))
        _LAGRANGE_DEN[d] = inv
    return _LAGRANGE_DEN[d]


def interp(h, r):
    """Value at r (E scalar) of the degree-d polynomial with values h[0..d] at 0..d.
    Exact Python-integer arithmetic in E = F_p[X]/(X^2 - 7) (scalars: faster than numpy)."""
    d = len(h) - 1
    r0, r1 = int(r[0]), int(r[1])
    inv = _lagrange_den(d)
    out0 = out1 = 0
    for i in range(d + 1):
        n0, n1 = inv[i], 0                               # numerator of the Lagrange basis, times 1/den
        for j in range(d + 1):
            if j != i:
                a0 = (r0 - j) % P                        # times (r - j) = a0 + r1 X
                n0, n1 = (n0 * a0 + 7 * n1 * r1) % P, (n0 * r1 + n1 * a0) % P
        h0, h1 = int(h[i][0]), int(h[i][1])
        out0 = (out0 + h0 * n0 + 7 * h1 * n1) % P
        out1 = (out1 + h0 * n1 + h1 * n0) % P
    return np.array([out0, out1], dtype=U64)


def sc_verify(msgs, claim, k, deg, tr, label):
    """Returns (point, final_claim) or None if the messages are malformed or a round fails."""
    msgs = np.asarray(msgs)
    if msgs.shape != (k, deg + 1, 2) or msgs.dtype != U64 or bool((msgs >= U64(P)).any()):
        return None
    claim = np.asarray(claim, dtype=U64)
    tr.absorb(label + "/k", np.array([k, deg], dtype=U64))
    rs = np.zeros((k, 2), dtype=U64)
    for j in range(k):
        h = msgs[j]
        if not np.array_equal(e_add(h[0], h[1]), claim):
            return None
        tr.absorb(label + "/round", h)
        r = chal(tr)
        rs[j] = r
        claim = interp(h, r)
    return rs, claim


def eq_eval(a, b):
    """eq(a, b) for two points in E^k (k = 0: 1)."""
    out = E(1)
    one = E(1)
    for x, y in zip(a, b):
        xy = e_mul(x, y)
        out = e_mul(out, e_add(e_add(xy, xy), e_sub(one, e_add(x, y))))
    return out


def eq_bits(r, value):
    """eq(r, bits(value)) for r in E^k and an integer value < 2^k (bit 0 = r[0])."""
    out = E(1)
    one = E(1)
    for j in range(len(r)):
        out = e_mul(out, r[j] if (value >> j) & 1 else e_sub(one, r[j]))
    return out
