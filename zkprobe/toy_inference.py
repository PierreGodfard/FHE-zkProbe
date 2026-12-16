"""Composition demo: the probe proof attached to a VIRTUAL hidden layer of a
small GKR-style proof of inference.

WHAT THIS DEMONSTRATES (and what it does not; review finding D3).  It is an
INTERFACE demonstration: the evaluation claim the probe proof ends in can be
consumed by a layer-by-layer inference proof, in either order, inside one
transcript, and a probe ciphertext computed from another hidden vector fails
(up to proof error).  It is NOT a private proof of inference: the sumchecks
are transparent and the proof SENDS evaluations of the hidden layer
(y_p = h1~(r_p) and y_o = h1~(r_j), plus the round messages of the hidden
sumchecks), which are linear functions of h1.
"Virtual" below means only that h1 is never committed or opened as a table.
The two linear layers have no non-linearity, no activation range proof and
no fixed-one input; nothing here is a proof for the model evaluated in the
benchmarks.

Model (integers embedded in the Goldilocks field, sizes are powers of two)
--------------------------------------------------------------------------
    h0  in Z^{k0}        Bob's private input         COMMITTED (Ligero PCS)
    W1  in Z^{k1 x k0}   private weights             COMMITTED
    W2  in Z^{k2 x k1}   private weights             COMMITTED
    h1  = W1 h0          hidden layer, PROBED        VIRTUAL: never committed
                                                     or opened as a table; three
                                                     evaluations of it ARE sent
    out = W2 h1          public output

Table layouts (variable 0 = least significant index bit, see mle.py):
    W1 flat index = j * k0 + k  -> W1~(k-variables, j-variables)
    W2 flat index = i * k1 + j  -> W2~(j-variables, i-variables)

Protocol (ONE Fiat-Shamir transcript; verifier mirrors every step)
------------------------------------------------------------------
 1. absorb the domain, the order, the shapes, a nonce, the three commitments
    and the public output.  This fixes h1 = W1 h0 BEFORE the probe protocol
    draws its batching challenge (required by probe.py).
 2. PROBE: prove_probe on x = h1.  Result: claim A   h1~(r_p) = y_p.
 3. OUTPUT LAYER: r_o random over the output index;
        out~(r_o) = sum_j W2~(j, r_o) * h1[j]
    is a degree-2 product sumcheck over j ending at r_j with
    claim B   h1~(r_j) = y_o   and a claim W2~(r_j, r_o) = w2, which is opened
    against the commitment to W2.
    (Steps 2 and 3 can run in either order: order="probe_first" or
    "output_first".  The only constraint is that EVERY claim on h1 exists
    before step 4 draws alpha, beta.)
 4. MERGE + hidden-layer reduction: alpha, beta random,
        E(j) = alpha * eq(r_p, j) + beta * eq(r_j, j)
        sum_{j,k} E(j) * W1[j,k] * h0[k] = alpha * y_p + beta * y_o .
    The cubic sum is run as two phases of the degree-2 sumcheck (the usual
    two-phase GKR trick):
      phase "input"  over k:  sum_k G(k) h0[k],  G(k) = sum_j E(j) W1[j,k]
                              -> point t, claims h0~(t) = a and G~(t) = g
      phase "hidden" over j:  sum_j E(j) W1~(t, j) = g
                              -> point s, claim W1~(t, s) = w1; the verifier
                                 computes E(s) itself.
    W1~(t, s) and h0~(t) are opened against the commitments.
After step 4 no claim on h1 is left: both were reduced to openings of
committed polynomials.  h1 itself was never committed or revealed as a table;
its evaluations y_p and y_o were sent in the clear.

Why a wrong probe is caught: the commitments define h1* = W1 h0.  If Bob's
ciphertext/probe proof used another vector x != h1*, claim A is (w.h.p.) false
for h1*, so alpha*y_p + beta*y_o differs from the true cubic sum except with
probability ~1/|E|, and the sumcheck + openings of step 4 reject.

NOT covered by this toy (what a real network adds)
--------------------------------------------------
* No non-linearity and no quantisation: a real layer is
  h_{l+1} = round(act(W h_l) / scale), which needs range-checked rounding
  (a committed remainder with a range proof) and lookup arguments for the
  activation at each layer.  Those add committed auxiliary tables; the claim
  flow (probe claim merged into the layer's claims) is unchanged.
* No range proof on h0, W1, W2 (so nothing proves that h1 is small: the
  ciphertext is proven to be the F_p-linear image of W1 h0, but that Alice's
  decryption equals the integer <w, W1 h0> additionally needs |h1| bounded).
* Not zero-knowledge: plain sumcheck messages, the scalars y_p, y_o, w2, a, g,
  w1 and the non-hiding Ligero openings leak linear functions of the witness.
* The PCS openings are not batched; the verifier's O(d*n) work inside
  verify_probe is inherited.
* The probe sub-proof runs without a ProbeContext (probe._verify_probe_nocontext);
  the statement binding, including the verifier's nonce, is done here in step 1.
  No integer-bound check of the score is made (see the range-proof item above).

VERIFIER INPUTS.  verify_composition REQUIRES Alice's own fresh nonce (>= 16 bytes) and
refuses a statement that does not carry exactly it.  The statement and the proof are
rebuilt by zkprobe.canon.canon; the three commitments are rebuilt from their 32-byte
roots and Alice's PCS parameters.
"""
import time
from contextlib import contextmanager
from dataclasses import dataclass, field as _dc_field

import numpy as np

from . import pcs
from .errors import VerificationError, vcanon_all
from .field import (P, mul, fsum, from_int, e_add, e_sub, e_mul, e_mul_base, e_eq,
                    e_inv, e_sum, e_from_base)
from .mle import eq_table, mle_eval, log2_exact
from .probe import prove_probe, _verify_probe_nocontext, MIN_NONCE_BYTES
from .sumcheck import prove_product_sumcheck, verify_product_sumcheck

DOMAIN = b"zkprobe/toy-inference/v1"
ORDERS = ("probe_first", "output_first")
H1_ID = "h1"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _comb_rows(M, coef):
    """sum_i coef[i] * M[i, :]  (M base [R, C], coef E[R]) -> E[C]."""
    return np.stack([fsum(mul(M, coef[:, c][:, None]), axis=0) for c in range(2)], axis=-1)


def _comb_cols(M, coef):
    """sum_k coef[k] * M[:, k]  (M base [R, C], coef E[C]) -> E[R]."""
    return np.stack([fsum(mul(M, coef[:, c][None, :]), axis=1) for c in range(2)], axis=-1)


def _eq_eval(r, s):
    """eq(r, s) for two points of E^k (O(2^k); fine for a prototype verifier)."""
    return mle_eval(eq_table(np.asarray(r)), np.asarray(s), base=False)


def _lin(alpha, a, beta, b):
    return e_add(e_mul(a, alpha), e_mul(b, beta))


def _check_e(v, name):
    """v (already canonical): exact uint64 ndarray of shape (2,) with entries < p."""
    if type(v) is not np.ndarray or v.shape != (2,) or v.dtype != np.uint64 \
            or bool((v >= np.uint64(P)).any()):
        raise VerificationError("malformed field element %s" % name)
    return v


@contextmanager
def _stage(name):
    try:
        yield
    except VerificationError as e:
        raise VerificationError("[%s] %s" % (name, e)) from None


def _require_pcs_params(com, m, pcs_params, name):
    """The commitment object arrives with the statement, i.e. from the prover:
    its security parameters (queries, blow-up) and its layout (m, m1, m2) must
    be the ones the VERIFIER expects, never the ones it declares.  Default:
    exactly the scheme defaults (pcs.PCSParams(): 241 queries, blow-up 4,
    m1 = m // 2).  Returns the PCSParams that were enforced and a FRESH
    Commitment built from them and the 32-byte root (ligero.pinned_commitment);
    the caller must use only that one."""
    pp = pcs_params if pcs_params is not None else pcs.PCSParams()
    try:
        return pp, pcs.ligero.pinned_commitment(com, m, pp, "commitment to %s" % name)
    except VerificationError as e:
        raise VerificationError("[statement] %s" % e) from None


def _pcs_check(com, point, value, opening, transcript, name, pp=None):
    kw = {} if pp is None else {"min_queries": pp.queries, "min_blowup": pp.blowup}
    if not pcs.verify(com, point, value, opening, transcript, **kw):
        raise VerificationError("PCS opening of %s rejected" % name)


# --------------------------------------------------------------------------
# statement / witness
# --------------------------------------------------------------------------
@dataclass
class Statement:
    """Public: shapes, the three commitments and the output vector."""
    k0: int
    k1: int
    k2: int
    com_h0: object
    com_W1: object
    com_W2: object
    out: object                 # int64[k2]
    nonce: bytes = b""


@dataclass
class Witness:
    h0: object                  # int64[k0]
    W1: object                  # int64[k1, k0]
    W2: object                  # int64[k2, k1]
    h1: object                  # int64[k1] = W1 h0  (virtual)
    st_h0: object
    st_W1: object
    st_W2: object


def forward(h0, W1, W2):
    h0 = np.asarray(h0).astype(np.int64)
    W1 = np.asarray(W1).astype(np.int64)
    W2 = np.asarray(W2).astype(np.int64)
    h1 = W1 @ h0
    return h1, W2 @ h1


def commit_model(h0, W1, W2, nonce=b"", pcs_params=None, claimed_out=None):
    """Bob: run the network and commit to h0, W1, W2 (NOT to h1).
    ``claimed_out`` lets a test publish a wrong output."""
    h0 = np.asarray(h0).astype(np.int64)
    W1 = np.asarray(W1).astype(np.int64)
    W2 = np.asarray(W2).astype(np.int64)
    k1, k0 = W1.shape
    k2 = W2.shape[0]
    if h0.shape != (k0,) or W2.shape != (k2, k1):
        raise ValueError("shape mismatch")
    for k in (k0, k1, k2):
        log2_exact(k)
    h1, out = forward(h0, W1, W2)
    com_h0, st_h0 = pcs.commit(from_int(h0), pcs_params)
    com_W1, st_W1 = pcs.commit(from_int(W1.reshape(-1)), pcs_params)
    com_W2, st_W2 = pcs.commit(from_int(W2.reshape(-1)), pcs_params)
    if claimed_out is not None:
        out = np.asarray(claimed_out).astype(np.int64)
    stmt = Statement(k0, k1, k2, com_h0, com_W1, com_W2, out, bytes(nonce))
    return stmt, Witness(h0, W1, W2, h1, st_h0, st_W1, st_W2)


def _absorb_statement(tr, stmt, order):
    if order not in ORDERS:
        raise ValueError("order must be one of %r" % (ORDERS,))
    tr.absorb("toy/domain", DOMAIN)
    tr.absorb("toy/order", order)
    tr.absorb("toy/shape", (stmt.k0, stmt.k1, stmt.k2))
    tr.absorb("toy/nonce", stmt.nonce)
    tr.absorb("toy/com_h0", stmt.com_h0.to_bytes())
    tr.absorb("toy/com_W1", stmt.com_W1.to_bytes())
    tr.absorb("toy/com_W2", stmt.com_W2.to_bytes())
    tr.absorb("toy/out", from_int(np.asarray(stmt.out).astype(np.int64)))


# --------------------------------------------------------------------------
# proof object
# --------------------------------------------------------------------------
@dataclass
class CompositionProof:
    probe: object        # ProbeProof (rounds, y_p)
    out_rounds: object   # E[log k1, 3]
    y_out: object        # claim B value h1~(r_j)
    w2_val: object       # W2~(r_j, r_o)
    w2_open: object
    in_rounds: object    # merge phase over k: E[log k0, 3]
    h0_val: object       # h0~(t)
    g_val: object        # G~(t) = sum_j E(j) W1~(t, j)
    hid_rounds: object   # merge phase over j: E[log k1, 3]
    w1_val: object       # W1~(t, s)
    w1_open: object
    h0_open: object
    timings: dict = _dc_field(default_factory=dict)   # prover-side info, not part of the proof

    def size_breakdown(self):
        sc = sum(np.asarray(a).size * 8 for a in (self.out_rounds, self.in_rounds, self.hid_rounds,
                                                  self.y_out, self.w2_val, self.h0_val,
                                                  self.g_val, self.w1_val))
        return {"probe": self.probe.size_bytes, "layer_sumchecks": sc,
                "open_W2": self.w2_open.size_bytes(), "open_W1": self.w1_open.size_bytes(),
                "open_h0": self.h0_open.size_bytes()}

    @property
    def size_bytes(self):
        return sum(self.size_breakdown().values())


# --------------------------------------------------------------------------
# prover
# --------------------------------------------------------------------------
def prove_composition(stmt, wit, pc, A, ct, transcript, order="probe_first", probe_vector=None,
                      adaptive_cheat=False):
    """Bob.  ``ct`` = lwe.eval_probe(A, pc.b, h1).

    TEST HOOKS (cheating provers; never used by an honest Bob):
    ``probe_vector``: run the probe sub-proof on that vector instead of
    h1 = W1 h0 (the probe sumcheck is then internally consistent, but its
    claim is false for the committed network).
    ``adaptive_cheat``: additionally, do not stop at the first inconsistency:
    in the merge, replace h0 by a fake table h0' (one entry shifted by an
    extension-field amount) chosen so that the merged sum is exactly the
    false claim.  Every sumcheck round and both final product checks then
    pass; the only thing left to catch the cheat is the opening of the
    COMMITTED h0 at the final point."""
    tm = {}
    l0, l1, l2 = log2_exact(stmt.k0), log2_exact(stmt.k1), log2_exact(stmt.k2)
    h0f = from_int(wit.h0)
    h1f = from_int(wit.h1)
    W1f = from_int(wit.W1)
    W2f = from_int(wit.W2)
    outf = from_int(np.asarray(stmt.out).astype(np.int64))
    x_probe = wit.h1 if probe_vector is None else np.asarray(probe_vector).astype(np.int64)
    _absorb_statement(transcript, stmt, order)
    res = {}

    def run_probe():
        t0 = time.perf_counter()
        res["probe"], res["claim_a"] = prove_probe(pc, A, x_probe, ct, transcript, H1_ID)
        tm["probe"] = time.perf_counter() - t0

    def run_output():
        t0 = time.perf_counter()
        r_o = transcript.challenge_ext_vec(l2)
        claim = mle_eval(outf, r_o, base=True)
        g = _comb_rows(W2f, eq_table(r_o))                       # W2~(j, r_o), E[k1]
        msgs, r_j, y_o, w2v = prove_product_sumcheck(h1f, g, claim, transcript, label="toy/out")
        transcript.absorb("toy/out/y", y_o)
        transcript.absorb("toy/out/w2", w2v)
        _v, op = pcs.open(wit.st_W2, np.concatenate([r_j, r_o], axis=0), transcript)
        res.update(out_rounds=msgs, r_j=r_j, y_out=y_o, w2_val=w2v, w2_open=op)
        tm["output_layer"] = time.perf_counter() - t0

    for step in ((run_probe, run_output) if order == "probe_first" else (run_output, run_probe)):
        step()
    claim_a = res["claim_a"]

    # ---- merge the two claims on the virtual layer, reduce to h0 and W1 ----
    t0 = time.perf_counter()
    alpha = transcript.challenge_ext()
    beta = transcript.challenge_ext()
    Ej = _lin(alpha[None, :], eq_table(np.asarray(claim_a.point)),
              beta[None, :], eq_table(res["r_j"]))                # E[k1]
    merged = _lin(alpha, np.asarray(claim_a.value), beta, res["y_out"])
    G = _comb_rows(W1f, Ej)                                       # E[k0]
    f_in = h0f
    if adaptive_cheat:
        gap = e_sub(merged, e_sum(e_mul_base(G, h0f), 0))        # 0 for an honest witness
        f_in = e_from_base(h0f)
        f_in[0] = e_add(f_in[0], e_mul(gap, e_inv(G[0])))
    in_rounds, t, h0v, gv = prove_product_sumcheck(f_in, G, merged, transcript, label="toy/merge/input")
    transcript.absorb("toy/merge/h0", h0v)
    transcript.absorb("toy/merge/g", gv)
    F = _comb_cols(W1f, eq_table(t))                              # W1~(t, j), E[k1]
    hid_rounds, s, w1v, _e_s = prove_product_sumcheck(F, Ej, gv, transcript, label="toy/merge/hidden")
    transcript.absorb("toy/merge/w1", w1v)
    tm["merge_sumchecks"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    _v, w1_open = pcs.open(wit.st_W1, np.concatenate([t, s], axis=0), transcript)
    _v, h0_open = pcs.open(wit.st_h0, t, transcript)
    tm["open_W1_h0"] = time.perf_counter() - t0
    return CompositionProof(probe=res["probe"], out_rounds=res["out_rounds"], y_out=res["y_out"],
                            w2_val=res["w2_val"], w2_open=res["w2_open"], in_rounds=in_rounds,
                            h0_val=h0v, g_val=gv, hid_rounds=hid_rounds, w1_val=w1v,
                            w1_open=w1_open, h0_open=h0_open, timings=tm)


# --------------------------------------------------------------------------
# verifier
# --------------------------------------------------------------------------
OUT_BOUND = 1 << 62          # default public bound on |out_i| (< p / 2: no wrap modulo p)


def verify_composition(stmt, pc, A, ct, proof, transcript, nonce, order="probe_first",
                       pcs_params=None, out_bound=None):
    """Alice.  Raises VerificationError (message prefixed by the failing
    stage) or returns True.  Needs only public data: the statement, her probe
    ciphertext pc / matrix A, Bob's output ciphertext ct and the proof.

    ``nonce``: ALICE'S OWN fresh nonce, REQUIRED (bytes, at least 16): the statement
    must carry exactly it, which is what makes the proof fresh.

    The three commitments in the statement come from Bob.  Their PCS
    parameters are FIXED BY ALICE: exactly pcs.PCSParams() (241 queries,
    blow-up 4, default row/column split) unless ``pcs_params`` is given (tests
    with smaller values; Bob must then have used the same in commit_model).
    A statement declaring anything else is rejected before any opening.
    ``out_bound``: public bound B on the output, |out_i| <= B, at most
    OUT_BOUND = 2^62 (the default), so that the integers are determined by
    their residues modulo p."""
    if type(nonce) is not bytes or len(nonce) < MIN_NONCE_BYTES:
        raise VerificationError("[statement] the verifier's own nonce (bytes, >= %d) is required"
                                % MIN_NONCE_BYTES)
    return _verify_composition(stmt, pc, A, ct, proof, transcript, nonce, order, pcs_params,
                               out_bound)


def _verify_composition_nononce(stmt, pc, A, ct, proof, transcript, order="probe_first",
                                pcs_params=None, out_bound=None):
    """NOT A PUBLIC ENTRY POINT (tests only): the nonce of BOB's statement is used, so
    the proof is only bound to it; an old (statement, ciphertext, proof) verifies again."""
    return _verify_composition(stmt, pc, A, ct, proof, transcript, None, order, pcs_params,
                               out_bound)


def _verify_composition(stmt, pc, A, ct, proof, transcript, nonce, order, pcs_params, out_bound):
    try:
        stmt, proof = vcanon_all(stmt, proof, what="statement or proof")
    except VerificationError as e:
        raise VerificationError("[statement] %s" % e) from None
    if type(stmt) is not Statement or type(proof) is not CompositionProof:
        raise VerificationError("[statement] malformed statement or proof object")
    for k in (stmt.k0, stmt.k1, stmt.k2):
        if type(k) is not int or k < 1:
            raise VerificationError("[statement] malformed shape")
    try:
        l0, l1, l2 = log2_exact(stmt.k0), log2_exact(stmt.k1), log2_exact(stmt.k2)
    except ValueError:
        raise VerificationError("[statement] shapes are not powers of two") from None
    if type(stmt.nonce) is not bytes:
        raise VerificationError("[statement] malformed nonce")
    if nonce is not None and stmt.nonce != nonce:
        raise VerificationError("[statement] nonce is not the verifier's nonce")
    bound = OUT_BOUND if out_bound is None else int(out_bound)
    if not 0 <= bound <= OUT_BOUND:
        raise ValueError("out_bound must be in [0, 2^62]")
    out = stmt.out
    if type(out) is not np.ndarray or out.shape != (stmt.k2,) or out.dtype != np.dtype(np.int64):
        raise VerificationError("[statement] malformed public output")
    if int(out.min()) < -bound or int(out.max()) > bound:
        raise VerificationError("[statement] public output outside the public bound")
    pp, coms = None, []
    for com, m, name in ((stmt.com_h0, l0, "h0"), (stmt.com_W1, l0 + l1, "W1"),
                         (stmt.com_W2, l1 + l2, "W2")):
        pp, c = _require_pcs_params(com, m, pcs_params, name)
        coms.append(c)
    # verifier-side copy: nothing below reads Bob's objects again
    stmt = Statement(stmt.k0, stmt.k1, stmt.k2, coms[0], coms[1], coms[2], out, stmt.nonce)
    if pc.d != stmt.k1:
        raise VerificationError("[statement] probe dimension != hidden width")
    outf = from_int(out.astype(np.int64))
    y_out = _check_e(proof.y_out, "y_out")
    w2v = _check_e(proof.w2_val, "w2_val")
    h0v = _check_e(proof.h0_val, "h0_val")
    gv = _check_e(proof.g_val, "g_val")
    w1v = _check_e(proof.w1_val, "w1_val")
    _absorb_statement(transcript, stmt, order)
    res = {}

    def run_probe():
        with _stage("probe"):
            res["claim_a"] = _verify_probe_nocontext(pc, A, ct, proof.probe, transcript, H1_ID)

    def run_output():
        with _stage("output layer"):
            r_o = transcript.challenge_ext_vec(l2)
            claim = mle_eval(outf, r_o, base=True)
            r_j, final = verify_product_sumcheck(proof.out_rounds, claim, l1, transcript,
                                                 label="toy/out")
            if not e_eq(final, e_mul(y_out, w2v)):
                raise VerificationError("final claim != h1~(r_j) * W2~(r_j, r_o)")
            transcript.absorb("toy/out/y", y_out)
            transcript.absorb("toy/out/w2", w2v)
            _pcs_check(stmt.com_W2, np.concatenate([r_j, r_o], axis=0), w2v, proof.w2_open,
                       transcript, "W2", pp)
            res["r_j"] = r_j

    for step in ((run_probe, run_output) if order == "probe_first" else (run_output, run_probe)):
        step()
    claim_a = res["claim_a"]
    r_p, y_p, r_j = np.asarray(claim_a.point), np.asarray(claim_a.value), res["r_j"]

    with _stage("merge (hidden-layer reduction)"):
        alpha = transcript.challenge_ext()
        beta = transcript.challenge_ext()
        merged = _lin(alpha, y_p, beta, y_out)
        t, final1 = verify_product_sumcheck(proof.in_rounds, merged, l0, transcript,
                                            label="toy/merge/input")
        if not e_eq(final1, e_mul(h0v, gv)):
            raise VerificationError("input phase: final claim != h0~(t) * G~(t)")
        transcript.absorb("toy/merge/h0", h0v)
        transcript.absorb("toy/merge/g", gv)
        s, final2 = verify_product_sumcheck(proof.hid_rounds, gv, l1, transcript,
                                            label="toy/merge/hidden")
        e_s = _lin(alpha, _eq_eval(r_p, s), beta, _eq_eval(r_j, s))
        if not e_eq(final2, e_mul(w1v, e_s)):
            raise VerificationError("hidden phase: final claim != W1~(t, s) * E(s)")
        transcript.absorb("toy/merge/w1", w1v)
        _pcs_check(stmt.com_W1, np.concatenate([t, s], axis=0), w1v, proof.w1_open, transcript, "W1", pp)
        _pcs_check(stmt.com_h0, t, h0v, proof.h0_open, transcript, "h0", pp)
    return True
