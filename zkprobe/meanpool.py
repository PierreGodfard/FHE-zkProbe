"""Mean pooling with proven rounding (committed-activation mode).

Sum pooling makes the pooled activations grow with the token count T, so the
worst-case score d * w_bound * T * 2^7 stops fitting the ciphertext budget.
Here Bob commits (plain ligero backend, zkprobe/committed.py) to
    X    [T, d]  per-token activations, 8-bit signed,
    xbar [d]     the mean-pooled vector, 8-bit signed,
    rem  [d]     the rounding remainder,
with the INTEGER relation, for every feature i,
    T * xbar[i] + rem[i] = sum_{t < T} X[t, i],      rem[i] in [-floor(T/2), floor((T-1)/2)],
i.e. EXACTLY the T residues of round-to-nearest (ties up): the honest prover computes
xbar = floor((2 s + T) / (2 T)), and since the interval holds one representative of every
residue class mod T, xbar is the ONLY value the verifier accepts for the committed X.
For T = 1 the interval is {0}: xbar is the single token.

PROTOCOL (one transcript; prove_meanpool / verify_meanpool mirror each other)
  0. context (REQUIRED for the verifier: a ProbeContext built by mean_context, i.e.
     pooling "none", T = T_max = 1, 8-bit activations, layer id ending in
     "|meanpool:T=<T>"; the verifier checks all four against what she verifies), then
     domain, T, d, bit widths and the two remainder shifts, then the three commitments.
  1. Relation.  rho in E^m (2^m = padded d) is drawn; Bob sends
     yx = xbar~(rho), yr = rem~(rho).  The sum side s~(rho), s[i] = sum_{t<T}
     X[t, i], must equal T * yx + yr: this claim is reduced by the masked
     pooling sumcheck (pooling.py, mask [t < T] evaluated by the verifier) to
     X~(rho, r_t) = y'.  All three evaluations are opened against the
     commitments (X at (rho, r_t); xbar and rem at rho).
  2. Ranges (rangeproof.py, LogUp): X and xbar in 8 bits; rem by TWO shifted range
     proofs of width b = rem_bits(T) (2^b >= T) on the SAME commitment:
        rem + c_lo in [-2^(b-1), 2^(b-1))   with c_lo = -2^(b-1) + floor(T/2)
                                            <=>  rem >= -floor(T/2),
        rem + c_hi in [-2^(b-1), 2^(b-1))   with c_hi = 2^(b-1) - 1 - floor((T-1)/2)
                                            <=>  rem <= floor((T-1)/2)
     (each proof also bounds the other side by 2^b - 1 further away, which is implied by
     the other one because 2^b >= T).  When T is a power of two (>= 2) the two shifts
     are both 0 and ONE proof is made.  The range proofs cover the whole PADDED tables
     (padding entries of rem are 0, which is in the interval).
  3. Probe.  prove_probe runs on xbar; its claim xbar~(r) = y is discharged by
     a second opening of the commitment to xbar.

FIELD VERSUS INTEGERS.  Step 1 shows that the multilinear polynomials of the
tables T*xbar + rem and s agree at a random point, hence (Schwartz-Zippel,
error m / |E|) T*xbar[i] + rem[i] = s[i] MODULO p for every padded index i.
Step 2 makes all entries small integers (centred representatives):
|T*xbar[i]| <= T*2^7, |rem[i]| <= T, |s[i]| <= T*2^7
(rows t >= T of X are masked out, rows t < T are range-checked), so
|T*xbar[i] + rem[i] - s[i]| <= 257 * T < p whenever T <= 2^32
(true up to T < 2^55).  The SUPPORTED cap is lower: T_MAX = 2^MAX_BITS = 2^24,
derived from the range-proof backend (rangeproof.MAX_BITS): the remainder needs
rem_bits(T) bits and rem_bits(2^24 + 1) = 25 exceeds what verify_range accepts.
verify_meanpool checks T against this cap before building any table.
A multiple of p of absolute value < p is 0: the relation holds over Z.

ROUNDING.  Until the re-review of 15 December (evening) only ONE unshifted range proof
of width b was made, which bounds rem to [-2^(b-1), 2^(b-1)) instead of the T honest
residues: a prover could round "the wrong way" (xbar +- 1) on most coordinates when T is
not a power of two, and on EVERY coordinate for T = 1 (reproduced in
tests/test_hardening.py).  The second, shifted proof closes this: slack(T) now reports 0
cheatable residues for every T.  Cost: one more LogUp range proof on a table of d entries
(none when T is a power of two >= 2).

NOT zero-knowledge: plain ligero backend, several openings per commitment,
unmasked sumchecks (same limitations as committed.py / rangeproof.py).
"""
from dataclasses import dataclass

import numpy as np

from . import pooling
from .claims import EvalClaim
from .committed import CommittedTensor
from .pcs import ligero
from .errors import VerificationError, vcanon
from .field import P, to_np, from_int, e_add, e_mul
from .mle import mle_eval, pad_pow2, log2_exact
from .probe import prove_probe, verify_probe, _verify_probe_nocontext, ProbeContext
from .rangeproof import prove_range, verify_range, MAX_BITS as _RANGE_MAX_BITS

DOMAIN = b"zkprobe/meanpool/v2-exact-rounding"
ACT_BITS = 8
# supported token count: the remainder range proof needs rem_bits(T) <= rangeproof.MAX_BITS
T_MAX = 1 << _RANGE_MAX_BITS
# (the algebraic limit 257 T < p allows far more: T < 2^55)


def rem_bits(T):
    """Smallest b >= 1 with 2^b >= T (equivalently: [-T/2, T/2) inside [-2^(b-1), 2^(b-1)))."""
    T = int(T)
    if T < 1:
        raise ValueError("T must be positive")
    return max(1, 1 + ((T + 1) // 2 - 1).bit_length())


def rem_interval(T):
    """(lo, hi): the honest remainders, lo = -floor(T/2) <= rem <= hi = floor((T-1)/2)
    (T consecutive integers: one per residue class mod T)."""
    T = int(T)
    if T < 1:
        raise ValueError("T must be positive")
    return -(T // 2), (T - 1) // 2


def rem_shifts(T):
    """(b, c_lo, c_hi): rem + c_lo and rem + c_hi both in [-2^(b-1), 2^(b-1)) is
    equivalent to rem in rem_interval(T).  c_lo == c_hi (== 0) iff T = 2^b."""
    b = rem_bits(T)
    lo, hi = rem_interval(T)
    half = 1 << (b - 1)
    return b, -half - lo, half - 1 - hi


def mean_round(X, T=None):
    """Honest rounding.  Returns (xbar, rem) int64 with T*xbar + rem = sum_t X[t]
    and rem in [-T/2, T/2) (round to nearest, ties up)."""
    X = np.asarray(X).astype(np.int64)
    T = int(X.shape[0] if T is None else T)
    s = X[:T].sum(axis=0)
    xbar = (2 * s + T) // (2 * T)
    return xbar, s - T * xbar


def slack(T, two_sided=True):
    """Rounding-slack report for T tokens.  two_sided=True (what verify_meanpool
    enforces): the proven remainder interval is exactly the honest one, no residue admits
    a wrong rounding.  two_sided=False: the figures of the old single range proof
    (rem in [-2^(b-1), 2^(b-1))), kept for the documentation of the finding."""
    b = rem_bits(T)
    h_lo, h_hi = rem_interval(T)                              # honest range of rem
    lo, hi = (h_lo, h_hi) if two_sided else (-(1 << (b - 1)), (1 << (b - 1)) - 1)
    up = max(0, h_hi - (lo + T) + 1)      # honest residues allowing xbar + 1
    down = max(0, (hi - T) - h_lo + 1)    # honest residues allowing xbar - 1
    return {"bits": b, "max_abs_dev": max(-lo, hi) / T, "cheatable_residues": up + down,
            "cheatable_fraction": (up + down) / T}


def _mean_layer_suffix(T):
    return "|meanpool:T=%d" % int(T)


def mean_context(pc, params, nonce, T, **kw):
    """ProbeContext for a mean-pooled run: the probe proof sees one 8-bit
    vector, so the integer bounds are those of pooling "none" (independent of
    T).  T is bound through the layer id and again in the meanpool transcript."""
    kw.setdefault("layer_id", "")
    kw["layer_id"] = kw["layer_id"] + _mean_layer_suffix(T)
    return ProbeContext.build(pc, params, nonce, T=1, T_max=1, pooling="none",
                              quant_bits=ACT_BITS, **kw)


def _sz(o):
    sb = o.size_bytes
    return int(sb() if callable(sb) else sb)


@dataclass
class MeanPoolProof:
    com_X: object
    com_xbar: object
    com_rem: object
    yx: object           # E scalar xbar~(rho)
    yr: object           # E scalar rem~(rho)
    pool: object         # pooling.PoolProof
    open_X: object       # CommittedOpening at (rho, r_t)
    open_xbar: object    # at rho
    open_rem: object     # at rho
    range_X: object
    range_xbar: object
    range_rem: object
    probe: object        # ProbeProof
    open_probe: object   # CommittedOpening of xbar at the probe point
    range_rem_hi: object = None   # second (upper-side) range proof of rem; None iff T = 2^b

    def sizes(self):
        return {"commitments": sum(len(c.to_bytes()) for c in (self.com_X, self.com_xbar, self.com_rem)),
                "relation (pool sumcheck + 3 openings)": 32 + _sz(self.pool) + _sz(self.open_X)
                + _sz(self.open_xbar) + _sz(self.open_rem),
                "range X": _sz(self.range_X), "range xbar": _sz(self.range_xbar),
                "range rem": _sz(self.range_rem),
                "range rem (upper side)": 0 if self.range_rem_hi is None else _sz(self.range_rem_hi),
                "probe proof + opening": _sz(self.probe) + _sz(self.open_probe)}

    @property
    def size_bytes(self):
        return sum(self.sizes().values())


def _head(tr, context, T, d, bits_r):
    if context is not None:
        context.absorb(tr)
    _, c_lo, c_hi = rem_shifts(T)
    tr.absorb("meanpool/domain", DOMAIN)
    tr.absorb("meanpool/shape", (int(T), int(d)))
    tr.absorb("meanpool/bits", (ACT_BITS, ACT_BITS, int(bits_r)))
    tr.absorb("meanpool/rem_shifts", (int(c_lo), int(c_hi)))


def _bind(tr, tens):
    for name, t in tens:
        tr.absorb("meanpool/commit", name.encode())
        t.bind(tr)


def _rhs(T, yx, yr):
    return e_add(e_mul(np.array([int(T) % P, 0], dtype=np.uint64), yx), yr)


def commit_meanpool(X, xbar=None, rem=None, pcs_params=None):
    """Bob: commit to X, xbar, rem.  xbar / rem default to the honest rounding
    (pass other values only to test a cheating prover).  pcs_params: PCS
    parameters (default: the scheme defaults, which is what verify_meanpool
    requires unless it is given the same pcs_params)."""
    X = np.asarray(X).astype(np.int64)
    hx, hr = mean_round(X)
    xbar = hx if xbar is None else np.asarray(xbar).astype(np.int64)
    rem = hr if rem is None else np.asarray(rem).astype(np.int64)
    return {"X": X, "xbar": xbar, "rem": rem,
            "tX": CommittedTensor.commit(X, params=pcs_params, poly_id="X"),
            "tx": CommittedTensor.commit(xbar, params=pcs_params, poly_id="xbar"),
            "tr": CommittedTensor.commit(rem, params=pcs_params, poly_id="rem")}


def prove_meanpool(pc, A, st, ct_out, transcript, context=None, X_used=None, cheat=False):
    """Bob.  st = commit_meanpool(X); ct_out = lwe.eval_probe(A, pc.b, st["xbar"]).
    X_used / cheat are for tests (a prover deviating after committing)."""
    X, xbar, rem = st["X"], st["xbar"], st["rem"]
    T, d = X.shape
    if T > T_MAX:
        raise ValueError("T exceeds T_MAX")
    br = rem_bits(T)
    tr = transcript
    _head(tr, context, T, d, br)
    _bind(tr, (("X", st["tX"]), ("xbar", st["tx"]), ("rem", st["tr"])))
    m = log2_exact(pad_pow2(np.zeros(d, dtype=np.int64)).shape[0])
    # 1. relation
    rho = np.asarray(to_np(tr.challenge_ext_vec(m)))
    yx = np.asarray(to_np(mle_eval(pad_pow2(from_int(xbar)), rho, base=True)))
    yr = np.asarray(to_np(mle_eval(pad_pow2(from_int(rem)), rho, base=True)))
    tr.absorb("meanpool/yx", yx)
    tr.absorb("meanpool/yr", yr)
    claim_s = EvalClaim("X", rho, _rhs(T, yx, yr))
    Xu = X if X_used is None else np.asarray(X_used).astype(np.int64)
    pproof, claim_X = pooling.prove_pooled_claim(Xu, claim_s, tr, poly_id="X", n_tokens=T)
    open_X = st["tX"].discharge(claim_X)
    open_x = st["tx"].discharge(EvalClaim("xbar", rho, yx))
    open_r = st["tr"].discharge(EvalClaim("rem", rho, yr))
    # 2. ranges
    # helper commitments: the table's queries / blow-up, default row split
    # (what the strict verifier requires)
    def _hp(t):
        c = t.state.commitment
        return ligero.PCSParams(blowup=int(c.blowup), queries=int(c.queries))
    rX = prove_range(st["tX"].state, tr, bits=ACT_BITS, params=_hp(st["tX"]), allow_out_of_range=cheat)
    rx = prove_range(st["tx"].state, tr, bits=ACT_BITS, params=_hp(st["tx"]), allow_out_of_range=cheat)
    # rem: lower side, then (unless T = 2^b, where both shifts are 0) upper side
    _, c_lo, c_hi = rem_shifts(T)
    rr = prove_range(st["tr"].state, tr, bits=br, params=_hp(st["tr"]), allow_out_of_range=cheat,
                     shift=c_lo)
    rr_hi = None
    if c_hi != c_lo:
        rr_hi = prove_range(st["tr"].state, tr, bits=br, params=_hp(st["tr"]),
                            allow_out_of_range=cheat, shift=c_hi)
    # 3. probe on xbar
    pproof2, claim_p = prove_probe(pc, A, xbar, ct_out, tr, poly_id="xbar", context=context)
    open_p = st["tx"].discharge(claim_p)
    return MeanPoolProof(st["tX"].commitment, st["tx"].commitment, st["tr"].commitment, yx, yr,
                         pproof, open_X, open_x, open_r, rX, rx, rr, pproof2, open_p, rr_hi)


def _check_e(v, what):
    """v (already canonical): exact uint64 ndarray of shape (2,) with entries < p."""
    if type(v) is not np.ndarray or v.shape != (2,) or v.dtype != np.uint64 \
            or bool((v >= np.uint64(P)).any()):
        raise VerificationError("malformed " + what)
    return v


def check_mean_context(context, pc, T):
    """The ProbeContext of a mean-pooled run must say what is being verified: the probe
    sees ONE vector (pooling "none", T = T_max = 1) of ACT_BITS-bit entries, and the
    token count T is bound through the layer id (mean_context builds exactly this)."""
    if type(context) is not ProbeContext:
        raise VerificationError("meanpool: a ProbeContext is required (use mean_context)")
    context.check(pc)
    if context.pooling != "none" or context.T != 1 or context.T_max != 1:
        raise VerificationError("meanpool: the context must have pooling 'none' and T = T_max = 1")
    if context.quant_bits != ACT_BITS:
        raise VerificationError("meanpool: the context's quant_bits is %d, the proof covers "
                                "%d-bit activations" % (context.quant_bits, ACT_BITS))
    if type(context.layer_id) is not str or not context.layer_id.endswith(_mean_layer_suffix(T)):
        raise VerificationError("meanpool: the context is not bound to T = %d tokens "
                                "(layer id must end in %r)" % (T, _mean_layer_suffix(T)))


def verify_meanpool(pc, A, ct_out, proof, T, d, transcript, context, pcs_params=None):
    """Alice.  T, d are HER public values (not taken from the proof).  ``context`` is
    REQUIRED: the ProbeContext of this run as built by mean_context(pc, params, nonce, T);
    its pooling mode, bit width and token count are checked against T (check_mean_context).
    Raises VerificationError; on success the ciphertext ct_out encrypts <w, xbar> with
    xbar[i] = round-to-nearest (ties up) of the mean of the committed X over the T tokens.

    The PCS parameters of the three commitments in the proof are fixed by
    Alice: exactly the scheme defaults (241 queries, blow-up 4, default
    layout for the public shape) unless ``pcs_params`` is given (tests with
    smaller values; Bob must have used the same in commit_meanpool).  The commitments
    are rebuilt from their 32-byte roots; the proof is rebuilt by zkprobe.canon.canon."""
    if type(T) is not int or type(d) is not int:
        raise VerificationError("meanpool: T and d must be plain ints")
    if type(context) is not ProbeContext:
        raise VerificationError("meanpool: a ProbeContext is required (use mean_context)")
    context = vcanon(context, "context")
    check_mean_context(context, pc, T)
    return _verify_meanpool(pc, A, ct_out, proof, T, d, transcript, context, pcs_params)


def _verify_meanpool_nocontext(pc, A, ct_out, proof, T, d, transcript, pcs_params=None):
    """NOT A PUBLIC ENTRY POINT (tests only): no nonce, no statement binding beyond the
    meanpool transcript, no integer-bound check; the proof can be replayed."""
    return _verify_meanpool(pc, A, ct_out, proof, T, d, transcript, None, pcs_params)


def _verify_meanpool(pc, A, ct_out, proof, T, d, transcript, context, pcs_params):
    if type(T) is not int or type(d) is not int:
        raise VerificationError("meanpool: T and d must be plain ints")
    if not (1 <= T <= T_MAX):
        raise VerificationError("meanpool: T out of range")
    if d < 1 or d != pc.d:
        raise VerificationError("meanpool: d out of range or different from the probe dimension")
    proof = vcanon(proof, "meanpool proof")
    if type(proof) is not MeanPoolProof:
        raise VerificationError("meanpool: malformed proof")
    br, c_lo, c_hi = rem_shifts(T)
    tr = transcript
    pp = pcs_params if pcs_params is not None else ligero.PCSParams()
    # the commitments travel inside the proof: only their roots are used
    kw = {"pcs_params": pp}
    vX = CommittedTensor.for_verifier(proof.com_X, T, d, poly_id="X", **kw)
    vx = CommittedTensor.for_verifier(proof.com_xbar, 1, d, poly_id="xbar", **kw)
    vr = CommittedTensor.for_verifier(proof.com_rem, 1, d, poly_id="rem", **kw)
    cX, cx, cr = vX.commitment, vx.commitment, vr.commitment
    if any(type(c) is not ligero.Commitment for c in (cX, cx, cr)):
        raise VerificationError("meanpool: the commitments must be plain Ligero commitments")
    fl = {"min_queries": pp.queries, "min_blowup": pp.blowup}
    _head(tr, context, T, d, br)
    _bind(tr, (("X", vX), ("xbar", vx), ("rem", vr)))
    Tp, dp = vX.padded_shape
    m = log2_exact(dp)
    rho = np.asarray(to_np(tr.challenge_ext_vec(m)))
    yx, yr = _check_e(proof.yx, "yx"), _check_e(proof.yr, "yr")
    tr.absorb("meanpool/yx", yx)
    tr.absorb("meanpool/yr", yr)
    claim_s = EvalClaim("X", rho, _rhs(T, yx, yr))
    claim_X = pooling.verify_pooled_claim(Tp, dp, claim_s, proof.pool, tr, poly_id="X", n_tokens=T)
    vX.verify(claim_X, proof.open_X)
    vx.verify(EvalClaim("xbar", rho, yx), proof.open_xbar)
    vr.verify(EvalClaim("rem", rho, yr), proof.open_rem)
    verify_range(cX, proof.range_X, tr, bits=ACT_BITS, strict=True, **fl)
    verify_range(cx, proof.range_xbar, tr, bits=ACT_BITS, strict=True, **fl)
    # rem in [-floor(T/2), floor((T-1)/2)] exactly: lower side, then upper side
    verify_range(cr, proof.range_rem, tr, bits=br, strict=True, shift=c_lo, **fl)
    if c_hi != c_lo:
        if proof.range_rem_hi is None:
            raise VerificationError("meanpool: missing the upper-side range proof of the remainder")
        verify_range(cr, proof.range_rem_hi, tr, bits=br, strict=True, shift=c_hi, **fl)
    elif proof.range_rem_hi is not None:
        raise VerificationError("meanpool: unexpected second range proof of the remainder")
    if context is None:
        claim_p = _verify_probe_nocontext(pc, A, ct_out, proof.probe, tr, poly_id="xbar")
    else:
        claim_p = verify_probe(pc, A, ct_out, proof.probe, tr, context, poly_id="xbar")
    vx.verify(claim_p, proof.open_probe)
    return True
