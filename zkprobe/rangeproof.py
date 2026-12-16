"""Range proof for a committed table: every entry of X lies in
[-2^(b-1), 2^(b-1)) for a public bit width b (default 8).

Why: the probe equations are proven modulo p, so a committed activation that
is not a small integer could wrap the score.  (Zero padding is in range.)

LogUp lookup of X (length N = 2^m, committed with pcs/ligero.py) against the
table of the 2^b allowed values v_j = j - 2^(b-1):

  1. absorb the commitment to X; commit the multiplicities mult[j] = #{x :
     X[x] = v_j} (base table of length 2^b) and absorb that commitment;
  2. alpha = challenge (extension field);
  3. commit the helper h[x] = 1 / (alpha - X[x]) (an E table: its two
     coordinates h0, h1 are committed separately); send
     S = sum_j mult[j] / (alpha - v_j); absorb all three;
  4. rho in E^m, lam in E = challenges; ONE degree-3 sumcheck (4 evaluations
     per round) of
        G(x) = h(x) + lam * eq(rho, x) * (h(x) * (alpha - X(x)) - 1)
     with claimed sum S + lam * 0:  the eq part is the zero-check of
     h[x] * (alpha - X[x]) = 1 for all x, the h part is the LogUp sum
     identity sum_x h[x] = S;
  5. at the sumcheck point z the prover sends X(z), h0(z), h1(z) and opens the
     three commitments there; the verifier checks
        final == h(z) + lam * eq(rho, z) * (h(z) * (alpha - X(z)) - 1),
     h(z) = h0(z) + W * h1(z) with W = (0, 1) the extension generator;
  6. S = sum_j mult[j] * t[j], t[j] = 1 / (alpha - v_j) public: degree-2
     product sumcheck (zkprobe/sumcheck.py), ending in mult(z') which is
     opened; the verifier evaluates t~(z') itself (2^b work).

Soundness sketch (review finding A11: poles and cardinalities made explicit).
POLES.  field.e_inv maps 0 to 0, so a pole is never "handled" by the inversion
itself.  Verifier side: the public table has a pole at alpha = v_j; the
verifier REJECTS such an alpha before using any inverse (exceptional challenge,
probability 2^b / |E| over alpha; an honest prover aborts on the same event).
Prover side: alpha = X[x] + shift for a committed entry makes h[x] (alpha -
X[x] - shift) = 0, which the zero-check rejects; an honest prover aborts.
ROOT COUNT.  Let D be the set of DISTINCT values among the entries of X + shift
and the 2^b table values.  If some entry is out of range, the rational function
F(a) = sum_x 1/(a - X[x] - shift) - sum_j mult[j]/(a - v_j) is non-zero (needs
N < p, so no multiplicity can cancel a pole mod p); over the common
denominator its numerator has degree < |D| <= min(N, p) + 2^b, so F(alpha) = 0
with probability <= (|D| - 1) / |E| for alpha outside the poles.
OTHER TERMS.  The zero-check uses rho (m / |E| for eq(rho, .) to hide a
non-zero vector) and the INDEPENDENT mixing challenge lam (1 / |E|: the two
claims sum_x h[x] = S and sum_x eq(rho, x)(h(alpha - X) - 1) = 0 are mixed
by lam, drawn after S and the helper commitments); the cubic sumcheck 3m / |E|;
the multiplicity sumcheck 2b / |E|.  Total field error
    (2^b + |D| - 1 + m + 1 + 3m + 2b) / |E|,
plus the PCS error of the four openings (pcs/ligero.py, per opening).
Prototype-level argument, not a line-by-line proof of this code.

SHIFTED RANGE (``shift``, a public integer; default 0).  The same protocol run on the
virtual table X + shift proves  X[x] + shift in [-2^(b-1), 2^(b-1))  for every x, i.e.
X[x] in [-2^(b-1) - shift, 2^(b-1) - shift), WITHOUT a second commitment: the prover uses
h[x] = 1 / (alpha - shift - X[x]) and the verifier replaces X(z) by X(z) + shift in the
final check (the MLE of the constant table is the constant).  The shift is absorbed with
the statement.  Two shifted proofs on one commitment pin an interval of any length
<= 2^b exactly (meanpool.py: the rounding remainder).

LIMITATIONS
* Plain (non-hiding) ligero backend only.  X is opened here at a second point
  z (the first opening is the claim discharge in committed.py); the masked
  backend ligero_zk.py allows only ONE zero-knowledge opening per commitment,
  so the range proof refuses a masked commitment.  A zero-knowledge version
  needs the two X-claims batched into one opening and a masked sumcheck.
* The four openings (X, h0, h1 at z; mult at z') are not batched.
* The sumcheck messages are not masked: not zero-knowledge.
"""
from dataclasses import dataclass

import numpy as np

from .errors import VerificationError, vcanon_all
from .field import (P, to_np, from_int, add, sub, e_add, e_sub, e_mul, e_mul_base, e_neg,
                    e_inv, e_sum, e_eq, e_from_base, e_from_ints)
from .mle import eq_table, mle_eval
from .sumcheck import prove_product_sumcheck, verify_product_sumcheck
from .pcs import ligero

DOMAIN = b"zkprobe/rangeproof/logup/v1"
MAX_BITS = 24        # the verifier builds the table of 2^bits allowed values itself
_INV2 = pow(2, P - 2, P)
_INV6 = pow(6, P - 2, P)
_W = np.array([0, 1], dtype=np.uint64)       # the extension generator X


def _sz(opening):
    sb = opening.size_bytes
    return int(sb() if callable(sb) else sb)


@dataclass
class RangeProof:
    bits: int
    com_mult: object
    com_h0: object
    com_h1: object
    S: object            # E scalar
    rounds: object       # E[m, 4]: round polynomials at 0, 1, 2, 3
    Xz: object           # E scalars: X(z), h0(z), h1(z)
    h0z: object
    h1z: object
    open_X: object
    open_h0: object
    open_h1: object
    mult_rounds: object  # E[b, 3]
    mult_y: object       # E scalar mult(z')
    open_mult: object

    def sizes(self):
        """Proof size in bytes by component."""
        return {
            "commitments (mult, h0, h1)": sum(len(c.to_bytes()) for c in
                                              (self.com_mult, self.com_h0, self.com_h1)),
            "sumchecks + evaluations": (np.asarray(self.rounds).size + np.asarray(self.mult_rounds).size
                                        + 5 * 2) * 8,
            "opening X(z)": _sz(self.open_X),
            "opening h0(z)": _sz(self.open_h0),
            "opening h1(z)": _sz(self.open_h1),
            "opening mult(z')": _sz(self.open_mult),
        }

    @property
    def size_bytes(self):
        return sum(self.sizes().values())


# ------------------------------------------------------------ small helpers
def allowed_values(bits):
    """Field encodings of v_j = j - 2^(bits-1), j = 0..2^bits - 1."""
    return from_int(np.arange(1 << bits, dtype=np.int64) - (1 << (bits - 1)))


def _eq_point(a, b):
    """eq(a, b) = prod_j (a_j b_j + (1 - a_j)(1 - b_j)) for a, b in E^k."""
    one = e_from_ints(1)
    acc = one
    for j in range(a.shape[0]):
        ab = e_mul(a[j], b[j])
        term = e_sub(e_add(e_add(ab, ab), one), e_add(a[j], b[j]))
        acc = e_mul(acc, term)
    return acc


def _interp4(h, r):
    """Degree-3 polynomial with values h[0..3] at 0, 1, 2, 3, evaluated at r."""
    r1 = e_sub(r, e_from_ints(1))
    r2 = e_sub(r, e_from_ints(2))
    r3 = e_sub(r, e_from_ints(3))
    l0 = e_neg(e_mul_base(e_mul(e_mul(r1, r2), r3), np.uint64(_INV6)))
    l1 = e_mul_base(e_mul(e_mul(r, r2), r3), np.uint64(_INV2))
    l2 = e_neg(e_mul_base(e_mul(e_mul(r, r1), r3), np.uint64(_INV2)))
    l3 = e_mul_base(e_mul(e_mul(r, r1), r2), np.uint64(_INV6))
    acc = e_mul(h[0], l0)
    for hv, lv in ((h[1], l1), (h[2], l2), (h[3], l3)):
        acc = e_add(acc, e_mul(hv, lv))
    return acc


def _check_e(v, shape, what):
    """v (already canonical): an exact uint64 ndarray of that shape with entries < p."""
    if type(v) is not np.ndarray or v.shape != shape or v.dtype != np.uint64 \
            or bool((v >= np.uint64(P)).any()):
        raise VerificationError("range proof: malformed %s" % what)
    return v


# ------------------------------------------------- degree-3 sumcheck (local)
def _prove_cubic(h, eqt, A, lam, claim, transcript, label):
    """Sumcheck of sum_x [h(x) + lam * eq(x) * (h(x) * A(x) - 1)] = claim.
    h, eqt, A: E tables of length 2^k.  Variable 0 is folded first.
    Returns (msgs E[k, 4], z E[k], h(z), A(z))."""
    k = h.shape[0].bit_length() - 1
    transcript.absorb(label + "/k", k)
    transcript.absorb(label + "/claim", claim)
    msgs = np.zeros((k, 4, 2), dtype=np.uint64)
    zs = np.zeros((k, 2), dtype=np.uint64)
    one = e_from_ints(1)[None, :]
    lam_ = lam[None, :]
    for j in range(k):
        h0, h1 = h[0::2], h[1::2]
        q0, q1 = eqt[0::2], eqt[1::2]
        a0, a1 = A[0::2], A[1::2]
        dh, dq, da = e_sub(h1, h0), e_sub(q1, q0), e_sub(a1, a0)
        ht, qt, at = h0, q0, a0
        for t in range(4):
            if t:
                ht, qt, at = e_add(ht, dh), e_add(qt, dq), e_add(at, da)
            zc = e_mul(qt, e_sub(e_mul(ht, at), one))
            msgs[j, t] = e_add(e_sum(ht, 0), e_mul(lam, e_sum(zc, 0)))
        transcript.absorb(label + "/round", msgs[j])
        r = transcript.challenge_ext()
        zs[j] = r
        r_ = r[None, :]
        h = e_add(h0, e_mul(dh, r_))
        eqt = e_add(q0, e_mul(dq, r_))
        A = e_add(a0, e_mul(da, r_))
    return msgs, zs, h[0], A[0]


def _verify_cubic(msgs, claim, k, transcript, label):
    msgs = _check_e(msgs, (k, 4, 2), "round messages")
    transcript.absorb(label + "/k", k)
    transcript.absorb(label + "/claim", claim)
    zs = np.zeros((k, 2), dtype=np.uint64)
    for j in range(k):
        g = msgs[j]
        if not e_eq(e_add(g[0], g[1]), claim):
            raise VerificationError("range proof: sumcheck round %d failed" % j)
        transcript.absorb(label + "/round", g)
        r = transcript.challenge_ext()
        zs[j] = r
        claim = _interp4(g, r)
    return zs, claim


# ------------------------------------------------------------------ protocol
MAX_SHIFT = 1 << 40      # |shift| cap: far below p / 2, so X + shift never wraps for small X


def _check_shift(shift, exc):
    if type(shift) is not int or abs(shift) > MAX_SHIFT:
        raise exc("range proof: shift must be a plain int with |shift| <= 2^40")
    return shift


def _absorb_head(transcript, com_X, bits, shift=0):
    transcript.absorb("range/domain", DOMAIN)
    transcript.absorb("range/bits", int(bits))
    transcript.absorb("range/shift", int(shift))
    transcript.absorb("range/com_X", com_X.to_bytes())


def prove_range(state, transcript, bits=8, params=None, allow_out_of_range=False, _cheat=None,
                shift=0):
    """Prover.  state: pcs.ligero ProverState of the committed table X.
    shift (public int): prove the range of X + shift instead (see the module docstring).
    params: PCS parameters of the three helper commitments; default (None): the table's
    queries and blow-up with the default row split, which is what the verifier requires.
    allow_out_of_range=True is for tests only: it lets a cheating prover run
    the protocol on an out-of-range table (the verifier then rejects).
    _cheat (tests only) selects what the cheating prover does with the bad
    entries: None = honest h and multiplicities (the sum S is then wrong for
    the zero-check sumcheck); "fake_h" = pretend the bad entries are 0 in h
    and in the multiplicities (sum identity holds, h * (alpha - X) = 1 does
    not); "fake_S" = send S = sum_x h[x] (zero-check holds, the multiplicity
    identity does not)."""
    if not isinstance(state, ligero.ProverState):
        raise ValueError("range proof needs the plain ligero backend (see module docstring)")
    if type(bits) is not int or not 1 <= bits <= MAX_BITS:
        raise ValueError("unsupported bit width (1 <= bits <= %d)" % MAX_BITS)
    com_X = state.commitment
    if params is None:
        # the verifier rebuilds the helper commitments with the TABLE's queries and
        # blow-up and the default row split: commit them that way
        params = ligero.PCSParams(blowup=int(com_X.blowup), queries=int(com_X.queries))
    shift = _check_shift(shift, ValueError)
    X = np.ascontiguousarray(state.M).reshape(-1)            # canonical uint64
    if shift:
        X = add(X, np.uint64(shift % P))                     # the virtual table X + shift
    N, m = X.shape[0], com_X.m
    nv = 1 << bits
    half = 1 << (bits - 1)
    # index of each entry in the table of allowed values (X + half mod p)
    shifted = X + np.uint64(half)
    shifted = np.where(X >= np.uint64(P - half), shifted - np.uint64(P), shifted)
    in_range = shifted < np.uint64(nv)
    if not bool(in_range.all()) and not allow_out_of_range:
        raise ValueError("table has %d entries outside [-2^%d, 2^%d)"
                         % (int((~in_range).sum()), bits - 1, bits - 1))
    mult = np.bincount(shifted[in_range].astype(np.int64), minlength=nv).astype(np.uint64)

    if _cheat == "fake_h":
        mult[half] += np.uint64(int((~in_range).sum()))

    _absorb_head(transcript, com_X, bits, shift)
    com_m, st_m = ligero.commit(mult, params)
    transcript.absorb("range/com_mult", com_m.to_bytes())
    alpha = transcript.challenge_ext()
    if alpha_is_pole(alpha, bits):
        raise ValueError("exceptional challenge: alpha is a table value (probability 2^b/|E|)")

    # h[x] = 1 / (alpha - X[x]), inverting each distinct value once
    Xh = X
    if _cheat == "fake_h":
        Xh = np.where(in_range, X, np.uint64(0))
    vals, back = np.unique(Xh, return_inverse=True)
    inv_vals = e_inv(e_sub(alpha[None, :], e_from_base(vals)))
    h = np.ascontiguousarray(inv_vals[back.reshape(-1)])
    tvals = e_inv(e_sub(alpha[None, :], e_from_base(allowed_values(bits))))   # E[2^b]
    S = e_sum(e_mul_base(tvals, mult), 0)
    if _cheat == "fake_S":
        S = e_sum(h, 0)
    com_h0, st_h0 = ligero.commit(np.ascontiguousarray(h[:, 0]), params)
    com_h1, st_h1 = ligero.commit(np.ascontiguousarray(h[:, 1]), params)
    transcript.absorb("range/com_h0", com_h0.to_bytes())
    transcript.absorb("range/com_h1", com_h1.to_bytes())
    transcript.absorb("range/S", S)
    rho = transcript.challenge_ext_vec(m)
    lam = transcript.challenge_ext()

    A = e_sub(alpha[None, :], e_from_base(X))
    msgs, z, _hz, _az = _prove_cubic(h, eq_table(rho), A, lam, S, transcript, "range/zerocheck")
    Xz, open_X = ligero.open(state, z, transcript)
    h0z, open_h0 = ligero.open(st_h0, z, transcript)
    h1z, open_h1 = ligero.open(st_h1, z, transcript)
    transcript.absorb("range/evals", np.stack([Xz, h0z, h1z]))

    mmsgs, zp, my, _ = prove_product_sumcheck(mult, tvals, S, transcript, label="range/mult")
    transcript.absorb("range/mult_y", my)
    my2, open_m = ligero.open(st_m, zp, transcript)
    return RangeProof(bits, com_m, com_h0, com_h1, S, msgs, np.asarray(Xz), np.asarray(h0z),
                      np.asarray(h1z), open_X, open_h0, open_h1, mmsgs, np.asarray(my2), open_m)


def alpha_is_pole(alpha, bits):
    """True iff alpha (E element) equals one of the 2^bits public table values v_j,
    i.e. alpha lies in F_p and its centred value is in [-2^(bits-1), 2^(bits-1))."""
    a0, a1 = int(np.asarray(alpha)[0]), int(np.asarray(alpha)[1])
    if a1 != 0:
        return False
    c = a0 if a0 <= P // 2 else a0 - P
    return -(1 << (bits - 1)) <= c < (1 << (bits - 1))


def verify_range(com_X, proof, transcript, bits=8, min_queries=None, min_blowup=None,
                 strict=True, shift=0):
    """Verifier.  com_X: plain ligero Commitment of the table.  Raises
    VerificationError unless every committed entry x satisfies
    x + shift in [-2^(bits-1), 2^(bits-1))  (``shift``: the verifier's public int, default 0).

    OBJECTS.  ``com_X`` and ``proof`` are first rebuilt by zkprobe.canon.canon (exact
    builtin types, plain arrays, genuine classes of this package): every later read sees
    one fixed, honestly typed value.  The three HELPER commitments (com_mult, com_h0,
    com_h1) are never used as received: each is REBUILT from its 32-byte root and the
    verifier's own values (size from com_X.m resp. ``bits``, the default row split, and
    the table's queries and blow-up); a helper that declares anything else is rejected
    (ligero.pinned_commitment).  This holds in both modes below.

    PCS PARAMETERS OF THE TABLE.  STRICT MODE (the default; also whenever min_queries /
    min_blowup is given; used by CommittedTensor.verify_range): the table commitment
    must have at least ``min_queries`` column queries and blow-up ``min_blowup``
    (defaults: the scheme defaults 241 and 4), and the minimums are passed to every
    opening check.
    ``strict=False`` with no minimums: the table commitment's own (canonical)
    parameters are accepted as they are, so the CALLER must have pinned them (i.e. com_X
    is an object the caller rebuilt from her own parameters); a bare non-strict call on a
    prover-supplied commitment is NOT safe."""
    com_X, proof = vcanon_all(com_X, proof, what="range proof")
    if type(com_X) is not ligero.Commitment:
        raise VerificationError("range proof needs the plain ligero backend")
    if type(proof) is not RangeProof:
        raise VerificationError("range proof: malformed proof object")
    if type(bits) is not int or not 1 <= bits <= MAX_BITS:
        raise VerificationError("range proof: unsupported bit width")
    if type(proof.bits) is not int or proof.bits != bits:
        raise VerificationError("range proof: wrong bit width")
    if not ligero.well_formed(com_X):
        raise VerificationError("range proof: malformed table commitment")
    shift = _check_shift(shift, VerificationError)
    strict = bool(strict) or min_queries is not None or min_blowup is not None
    m = com_X.m
    if strict:
        min_queries = int(ligero.DEFAULT_QUERIES if min_queries is None else min_queries)
        min_blowup = int(ligero.DEFAULT_BLOWUP if min_blowup is None else min_blowup)
        if not ligero.check_params(com_X, min_queries, min_blowup):
            raise VerificationError("range proof: table commitment uses weaker PCS parameters "
                                    "than required")
    else:
        min_queries, min_blowup = com_X.queries, com_X.blowup
    kw = {"min_queries": min_queries, "min_blowup": min_blowup}
    if (1 << m) + (1 << bits) >= (1 << 62):
        raise VerificationError("range proof: table too large")

    # helper commitments: only their roots are the prover's
    hp = ligero.PCSParams(blowup=com_X.blowup, queries=com_X.queries)
    c_h0 = ligero.pinned_commitment(proof.com_h0, m, hp, "range proof: helper commitment h0")
    c_h1 = ligero.pinned_commitment(proof.com_h1, m, hp, "range proof: helper commitment h1")
    cm = ligero.pinned_commitment(proof.com_mult, bits, hp, "range proof: multiplicity commitment")
    S = _check_e(proof.S, (2,), "S")
    Xz = _check_e(proof.Xz, (2,), "X(z)")
    h0z = _check_e(proof.h0z, (2,), "h0(z)")
    h1z = _check_e(proof.h1z, (2,), "h1(z)")
    my = _check_e(proof.mult_y, (2,), "mult(z')")

    _absorb_head(transcript, com_X, bits, shift)
    transcript.absorb("range/com_mult", cm.to_bytes())
    alpha = transcript.challenge_ext()
    if alpha_is_pole(alpha, bits):         # the public side's poles: never invert 0
        raise VerificationError("range proof: exceptional challenge (alpha is a table value)")
    transcript.absorb("range/com_h0", c_h0.to_bytes())
    transcript.absorb("range/com_h1", c_h1.to_bytes())
    transcript.absorb("range/S", S)
    rho = transcript.challenge_ext_vec(m)
    lam = transcript.challenge_ext()

    z, final = _verify_cubic(proof.rounds, S, m, transcript, "range/zerocheck")
    hz = e_add(h0z, e_mul(h1z, _W))
    Xz_s = e_add(Xz, e_from_ints(shift))          # (X + shift)~(z) = X~(z) + shift
    zc = e_sub(e_mul(hz, e_sub(alpha, Xz_s)), e_from_ints(1))
    expect = e_add(hz, e_mul(lam, e_mul(_eq_point(rho, z), zc)))
    if not e_eq(final, expect):
        raise VerificationError("range proof: final zero-check/LogUp identity fails "
                                "(some committed entry is out of range, or h is wrong)")
    if not ligero.verify(com_X, z, Xz, proof.open_X, transcript, **kw):
        raise VerificationError("range proof: opening of X(z) does not verify")
    if not ligero.verify(c_h0, z, h0z, proof.open_h0, transcript, **kw):
        raise VerificationError("range proof: opening of h0(z) does not verify")
    if not ligero.verify(c_h1, z, h1z, proof.open_h1, transcript, **kw):
        raise VerificationError("range proof: opening of h1(z) does not verify")
    transcript.absorb("range/evals", np.stack([Xz, h0z, h1z]))

    tvals = e_inv(e_sub(alpha[None, :], e_from_base(allowed_values(bits))))
    zp, mfinal = verify_product_sumcheck(proof.mult_rounds, S, bits, transcript, label="range/mult")
    if not e_eq(mfinal, e_mul(my, to_np(mle_eval(tvals, zp, base=False)))):
        raise VerificationError("range proof: multiplicity sum identity fails")
    transcript.absorb("range/mult_y", my)
    if not ligero.verify(cm, zp, my, proof.open_mult, transcript, **kw):
        raise VerificationError("range proof: opening of mult(z') does not verify")
    return True
