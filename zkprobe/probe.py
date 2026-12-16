"""Proof that an LWE ciphertext is the homomorphic evaluation of the encrypted
linear probe on the (virtual) activation vector x.

Statement.  Public: A (uint64[d, n], expanded from a seed), b (uint64[d]),
output ciphertext (a_out, b_out).  Witness: x in F_p^d with
    a_out[k] = sum_i x[i] * A[i, k]   for all k < n,
    b_out    = sum_i x[i] * b[i].

Protocol (identical order on both sides):
  a. absorb domain separator, (d, n), poly_id (the label of the activation
     polynomial the claim is about), seed, b, a_out, b_out.  The caller must
     ALREADY have absorbed whatever binds x (see inference_stub.py) and, on the
     public path, the ProbeContext (mode, nonce, T, T_max, widths): the full
     header is then fixed before the first challenge.
  b. gamma = challenge; g_k = gamma^k, k = 0..n.
  c. c[i] = sum_{k<n} g_k A[i,k] + g_n b[i];  v = sum_{k<n} g_k a_out[k] + g_n b_out.
     The n+1 linear relations are batched into  sum_i x[i] c[i] = v.
  d. product sumcheck with f = x, g = c (both zero-padded to 2^m), ending in a
     point r in E^m, y = x~(r) and a final claim F.
  e. the verifier recomputes c~(r) itself and checks F == y * c~(r).
  f. output EvalClaim(poly_id, r, y).

SOUNDNESS CAVEAT.  x is a virtual polynomial: it is never committed here.  The
probe proof is ONLY sound together with a proof that discharges the returned
claim x~(r) = y against the true activations (the proof of inference; a GKR
style inference proof consumes it as one more claim on that layer), and only
if x was bound in the transcript BEFORE this protocol starts.  The probe proof
also does not show that x is small/correctly quantised: that, too, is the
inference proof's job.
"""
import hashlib
import struct
from dataclasses import dataclass, fields

import numpy as np

from .claims import EvalClaim
from .errors import VerificationError, vcanon
from . import field as _field
from .field import (P, xp_of, to_np, add, mul, fsum, from_int, e_add, e_mul,
                    e_mul_base, e_sum, e_powers, e_eq)
from .mle import pad_pow2, mle_eval, log2_exact
from .sumcheck import prove_product_sumcheck, verify_product_sumcheck

from . import lwe as _lwe

DOMAIN = b"zkprobe/linear/v1"
CONTEXT_VERSION = "zkprobe/probe-context/v1"
MIN_NONCE_BYTES = 16


def hash_b(b):
    """SHA-256 of Alice's b vector (canonical little-endian uint64 words)."""
    host = np.ascontiguousarray(np.asarray(to_np(b))).astype("<u8")
    h = hashlib.sha256(b"zkprobe/b/v1")
    h.update(int(host.shape[0]).to_bytes(8, "little"))
    h.update(host.tobytes())
    return h.digest()


def _enc_field(name, v):
    nm = name.encode()
    if v is None:
        tag, raw = b"N", b""
    elif isinstance(v, bool):
        raise TypeError("booleans are not allowed in a ProbeContext")
    elif isinstance(v, int):
        tag, raw = b"I", int(v).to_bytes(40, "little", signed=True)
    elif isinstance(v, float):
        tag, raw = b"F", struct.pack("<d", v)
    elif isinstance(v, str):
        tag, raw = b"S", v.encode("utf-8")
    elif isinstance(v, (bytes, bytearray)):
        tag, raw = b"B", bytes(v)
    else:
        raise TypeError("unsupported ProbeContext field type for %s: %r" % (name, type(v)))
    return (len(nm).to_bytes(2, "little") + nm + tag
            + len(raw).to_bytes(8, "little") + raw)


@dataclass(frozen=True)
class ProbeContext:
    """The full public statement of one probe run.  It is absorbed into the
    transcript FIRST (``absorb``; before the activation binding and before any
    challenge) by prover and verifier, so a proof made under one context
    fails under any other (replay across nonces, layers, T, models, ...).

    Alice chooses a fresh ``nonce`` (>= 16 bytes) per run.  Use
    ``ProbeContext.build(pc, params, nonce=..., ...)``."""
    n: int
    d: int
    delta_bits: int
    seed: bytes
    b_hash: bytes
    nonce: bytes
    T: int = 1                    # number of real (unpadded) tokens
    T_max: int = 1                # public cap on T used for the integer bounds
    model_id: str = ""            # model / weight-commitment identifier
    layer_id: str = ""            # layer or hook id
    quant_bits: int = 8           # signed activation bit width
    quant_clip: float = 0.0
    quant_scale: float = 1.0
    pooling: str = "none"         # "none" or "sum"
    w_bound: int = 127            # public bound on |w[i]|
    error_bound: int = 20         # public bound on the LWE errors |e[i]|
    prover_id: object = None      # optional identities (str or None)
    verifier_id: object = None
    p: int = P
    version: str = CONTEXT_VERSION

    @classmethod
    def build(cls, pc, params, nonce, **kw):
        """Context for Alice's ProbeCiphertext ``pc`` and her LweParams."""
        if params.n != pc.n or params.delta_bits != pc.delta_bits:
            raise ValueError("LWE parameters do not match the probe ciphertext")
        kw.setdefault("error_bound", params.error_bound)
        if "T" in kw:
            kw.setdefault("T_max", kw["T"])
        return cls(n=int(pc.n), d=int(pc.d), delta_bits=int(pc.delta_bits),
                   seed=bytes(pc.seed), b_hash=hash_b(pc.b), nonce=bytes(nonce), **kw)

    @property
    def delta(self):
        return 1 << self.delta_bits

    def to_bytes(self):
        """Canonical encoding: fixed field order, each field as
        (name, type tag, length, value); plus the explicit Delta."""
        out = [b"zkprobe/ProbeContext\x00"]
        for f in fields(self):
            out.append(_enc_field(f.name, getattr(self, f.name)))
        out.append(_enc_field("delta", self.delta))
        return b"".join(out)

    def digest(self):
        return hashlib.sha256(self.to_bytes()).digest()

    def absorb(self, transcript):
        """Absorb the context.  Call this at the very start of the transcript
        (before binding the activations); prove_probe / verify_probe absorb it
        again when given ``context=``."""
        transcript.absorb("probe/context", self.to_bytes())

    def bounds(self):
        """Public integer-bound report (see lwe.integer_bounds); the entry
        ``score_max`` is what the sign bootstrap needs."""
        # exact integers only: error_bound never goes through a float
        prm = _lwe.LweParams(n=self.n, sigma=0.0, delta_bits=self.delta_bits, tail=1.0)
        return _lwe.integer_bounds(self.d, prm, act_bits=self.quant_bits, T=self.T,
                                   T_max=self.T_max, w_bound=self.w_bound,
                                   pooling=self.pooling, error_bound=self.error_bound)

    @property
    def score_max(self):
        return self.bounds()["score_max"]

    def check(self, pc=None):
        """Refuse inconsistent or out-of-range statements (VerificationError)."""
        if self.version != CONTEXT_VERSION:
            raise VerificationError("context: unsupported protocol version")
        if self.p != P:
            raise VerificationError("context: wrong field modulus")
        if type(self.nonce) is not bytes or len(self.nonce) < MIN_NONCE_BYTES:
            raise VerificationError("context: nonce missing or shorter than %d bytes" % MIN_NONCE_BYTES)
        if type(self.seed) is not bytes or type(self.b_hash) is not bytes or type(self.pooling) is not str:
            raise VerificationError("context: malformed seed, b_hash or pooling field")
        if self.pooling not in ("none", "sum"):
            raise VerificationError("context: unknown pooling mode %r" % (self.pooling,))
        for nm, lo in (("n", 1), ("d", 1), ("delta_bits", 1), ("T", 1), ("T_max", 1),
                       ("quant_bits", 1), ("w_bound", 0), ("error_bound", 0)):
            v = getattr(self, nm)
            if type(v) is not int:
                raise VerificationError("context: %s must be a Python integer" % nm)
            if v < lo:
                raise VerificationError("context: %s = %d is out of range" % (nm, v))
        if self.quant_bits > 62:
            raise VerificationError("context: quant_bits too large")
        if not (1 <= self.delta_bits < 63) or self.n < 1 or self.d < 1:
            raise VerificationError("context: bad LWE shape parameters")
        if pc is not None:
            if (pc.n != self.n or pc.d != self.d or pc.delta_bits != self.delta_bits
                    or bytes(pc.seed) != self.seed or hash_b(pc.b) != self.b_hash):
                raise VerificationError("context does not match the probe ciphertext")
        try:
            nb = self.bounds()
        except (ValueError, TypeError, OverflowError) as e:
            raise VerificationError("context: %s" % e)
        if not nb["ok"]:
            raise VerificationError("context: integer bounds violated: " + "; ".join(nb["reasons"]))
        return nb


def check_probe_bounds(context, pc=None):
    """Companion of verify_probe: the public bound check, usable by both sides.
    Returns the bound dict (with ``score_max``) or raises VerificationError."""
    return context.check(pc)


def to_host(a):
    """A genuine CuPy array -> a NumPy copy on the host; anything else is returned
    unchanged (and then has to pass zkprobe.canon.canon like every other object)."""
    cp = _field._cp
    if cp is not None and type(a) is cp.ndarray:
        return cp.asnumpy(a)
    return a


def canon_ct(ct_out, n):
    """Parse the output ciphertext the prover sent: returns (a_out uint64[n],
    b_out uint64[()]) as fresh host arrays with entries < p, or VerificationError.
    The object is unpacked ONCE and each half is rebuilt by zkprobe.canon.canon."""
    if type(ct_out) is not tuple and type(ct_out) is not list:
        # e.g. a named tuple of this package: rebuilt as a whole (no GPU arrays in that case)
        ct_out = vcanon(ct_out, "output ciphertext")
        if not isinstance(ct_out, tuple):
            raise VerificationError("malformed output ciphertext")
    if len(ct_out) != 2:
        raise VerificationError("malformed output ciphertext")
    a_out, b_out = ct_out[0], ct_out[1]
    a_host = vcanon(to_host(a_out), "output ciphertext")
    b_host = vcanon(to_host(b_out), "output ciphertext")
    if type(b_host) is np.uint64:
        b_host = np.asarray(b_host)
    if type(a_host) is not np.ndarray or type(b_host) is not np.ndarray:
        raise VerificationError("malformed output ciphertext")
    if a_host.shape != (n,) or a_host.dtype != np.uint64 or b_host.dtype != np.uint64 \
            or b_host.size != 1:
        raise VerificationError("malformed output ciphertext")
    b_host = b_host.reshape(())
    if bool((a_host >= np.uint64(P)).any()) or int(b_host) >= P:
        raise VerificationError("non-canonical output ciphertext")
    return a_host, b_host


@dataclass
class ProbeProof:
    rounds: object   # numpy E[m, 3]: round polynomials at 0, 1, 2
    y: object        # numpy E scalar: claimed x~(r)

    def to_bytes(self):
        return (np.ascontiguousarray(to_np(self.rounds)).astype("<u8").tobytes()
                + np.ascontiguousarray(to_np(self.y)).astype("<u8").tobytes())

    @property
    def size_bytes(self):
        return len(self.to_bytes())


def batch_columns(A, b, g, chunk_rows=512):
    """c[i] = sum_{k<n} g[k] * A[i, k] + g[n] * b[i]  as an E[d] array.
    Done in row chunks so that no d x n x 2 E-array is ever materialised."""
    xp = xp_of(A)
    d, n = A.shape
    g = xp.asarray(g)
    g0 = g[:n, 0][None, :]
    g1 = g[:n, 1][None, :]
    c = xp.zeros((d, 2), dtype=xp.uint64)
    for s in range(0, d, chunk_rows):
        blk = A[s:s + chunk_rows]
        c[s:s + chunk_rows, 0] = fsum(mul(blk, g0), axis=1)
        c[s:s + chunk_rows, 1] = fsum(mul(blk, g1), axis=1)
    return e_add(c, e_mul_base(g[n][None, :], xp.asarray(b)))


def _setup(pc, A, ct_out, transcript, chunk_rows, context=None, poly_id="activations"):
    xp = xp_of(A)
    if context is not None:
        context.check(pc)             # statement consistency + integer bounds
        context.absorb(transcript)    # full statement, before anything else here
    b_pub = np.asarray(to_np(pc.b))
    if b_pub.shape != (pc.d,) or b_pub.dtype != np.uint64 or bool((b_pub >= np.uint64(P)).any()):
        raise VerificationError("malformed or non-canonical probe ciphertext b")
    d, n = A.shape
    if d != pc.d or n != pc.n:
        raise VerificationError("matrix shape does not match the probe ciphertext")
    a_host, b_host = canon_ct(ct_out, n)
    transcript.absorb("domain", DOMAIN)
    transcript.absorb("shape", (d, n))
    if type(poly_id) is not str:
        raise VerificationError("poly_id must be a str")
    transcript.absorb("poly_id", poly_id)          # the claim's label is part of the header
    transcript.absorb("seed", pc.seed)
    transcript.absorb("b", pc.b)
    transcript.absorb("a_out", a_host)
    transcript.absorb("b_out", b_host)
    gamma = transcript.challenge_ext()
    g = e_powers(xp.asarray(gamma), n + 1)           # E[n + 1]
    c = batch_columns(A, pc.b, g, chunk_rows)        # E[d]
    v = e_add(e_sum(e_mul_base(g[:n], xp.asarray(a_host)), 0),
              e_mul_base(g[n], xp.asarray(b_host)))
    return pad_pow2(c, axis=0), to_np(v)


def prove_probe(pc, A, x_int, ct_out, transcript, poly_id="activations", chunk_rows=512,
                context=None):
    """Bob.  Returns (ProbeProof, EvalClaim(poly_id, r, y = x~(r))).
    ``context``: the ProbeContext of this run.  The public verifier (verify_probe)
    REQUIRES it; without it the proof only verifies with the test-only
    _verify_probe_nocontext (no nonce, replayable, no bound check)."""
    xp = xp_of(A)
    x_arr = xp.asarray(x_int)
    if x_arr.ndim != 1 or x_arr.dtype.kind not in "iu":
        raise ValueError("x_int must be a 1-d array of an integer dtype")
    c, v = _setup(pc, A, ct_out, transcript, chunk_rows, context, poly_id)
    x = pad_pow2(from_int(x_arr), axis=0)
    if x.shape[0] != c.shape[0]:
        raise ValueError("activation vector has the wrong length")
    msgs, r, y, _c_r = prove_product_sumcheck(x, c, v, transcript, label="probe/sumcheck")
    transcript.absorb("probe/y", y)
    return ProbeProof(rounds=msgs, y=y), EvalClaim(poly_id, r, y)


def verify_probe(pc, A, ct_out, proof, transcript, context, poly_id="activations",
                 chunk_rows=512, expected_matrix_digest=None):
    """Alice.  Returns the EvalClaim x~(r) = y that still has to be discharged
    by the proof of inference; raises VerificationError on failure.

    ``context`` (the run's ProbeContext) is REQUIRED: the verifier first checks that
    it matches the ciphertext, REFUSES parameter sets whose worst-case score or noise
    could wrap (check_probe_bounds), and absorbs it (statement binding, Alice's nonce).
    There is no context-free public entry point; compositions that bind the statement
    themselves (toy_inference.py) and tests use ``_verify_probe_nocontext``.
    Every prover message (rounds, then y) is absorbed before the next
    challenge is drawn; y is absorbed below before the claim is returned.
    ``proof`` and ``ct_out`` are rebuilt by zkprobe.canon.canon before use.

    THE MATRIX.  Only pc.seed is absorbed, so the matrix must be the expansion
    of that seed.  ``A=None`` (safe): the verifier expands A from pc.seed
    herself.  A passed ``A`` is a TRUSTED CACHE of that expansion; with
    ``expected_matrix_digest`` (lwe.matrix_digest of the expansion, computed
    once by the verifier) the given A is checked against the digest and
    refused if it has non-canonical entries (>= p)."""
    if type(context) is not ProbeContext:
        raise VerificationError("verify_probe needs the run's ProbeContext (context-free "
                                "verification is not a public entry point)")
    return _verify_probe(pc, A, ct_out, proof, transcript, poly_id, chunk_rows,
                         vcanon(context, "context"), expected_matrix_digest)


def _verify_probe_nocontext(pc, A, ct_out, proof, transcript, poly_id="activations",
                            chunk_rows=512, expected_matrix_digest=None):
    """NOT A PUBLIC ENTRY POINT.  verify_probe without a ProbeContext: no statement
    binding beyond (d, n, seed, b, ct), no nonce (the proof can be replayed) and NO
    integer-bound check.  Only for callers that bind the full statement and a fresh
    nonce in the transcript themselves before calling (toy_inference.py) and for
    tests that exercise the bare sumcheck."""
    return _verify_probe(pc, A, ct_out, proof, transcript, poly_id, chunk_rows, None,
                         expected_matrix_digest)


def _verify_probe(pc, A, ct_out, proof, transcript, poly_id, chunk_rows, context,
                  expected_matrix_digest):
    proof = vcanon(proof, "probe proof")
    if type(proof) is not ProbeProof:
        raise VerificationError("malformed probe proof")
    if A is None:
        A = _lwe.expand_matrix(bytes(pc.seed), int(pc.d), int(pc.n))
    elif expected_matrix_digest is not None:
        host = np.asarray(to_np(A))
        if host.ndim != 2 or host.dtype != np.uint64:
            raise VerificationError("probe matrix must be uint64[d, n]")
        if bool((host >= np.uint64(P)).any()):
            raise VerificationError("non-canonical probe matrix entry")
        if _lwe.matrix_digest(host) != bytes(expected_matrix_digest):
            raise VerificationError("probe matrix does not match the expected digest")
    c, v = _setup(pc, A, ct_out, transcript, chunk_rows, context, poly_id)
    m = log2_exact(c.shape[0])
    y = proof.y
    if type(y) is not np.ndarray or y.shape != (2,) or y.dtype != np.uint64 \
            or bool((y >= np.uint64(P)).any()):
        raise VerificationError("malformed y")
    r, final = verify_product_sumcheck(proof.rounds, v, m, transcript, label="probe/sumcheck")
    # O(d * n) verifier work (computing c above) + O(d) here.  This can later be
    # delegated to the prover using a one-time commitment to [A | b].
    c_r = to_np(mle_eval(c, xp_of(c).asarray(r), base=False))
    if not e_eq(final, e_mul(y, c_r)):
        raise VerificationError("probe: final sumcheck claim != y * c~(r)")
    transcript.absorb("probe/y", y)
    return EvalClaim(poly_id, r, y)


def _pow2ceil(v):
    return 1 << max(0, int(v) - 1).bit_length()


def run_padded_tokens(context):
    """Padded token count used by prove_run / verify_run: next power of two of T_max."""
    return _pow2ceil(context.T_max)


def prove_run(context, pc, X, ct_out, discharger, transcript, A=None, poly_id="activations"):
    """Bob, one full run on the safe path (matches verify_run).  X is the
    quantised tensor behind ``discharger``: int[d] for pooling "none",
    int[rows, d] with T <= rows and rows padding to run_padded_tokens(context)
    for pooling "sum".  Returns (probe_proof, pool_proof or None, opening, claim)."""
    from . import pooling as _pool
    context.check(pc)
    context.absorb(transcript)
    discharger.bind(transcript)
    if A is None:
        A = _lwe.expand_matrix(bytes(pc.seed), int(pc.d), int(pc.n))
    pool_proof = None
    if context.pooling == "sum":
        if X.ndim != 2 or _pow2ceil(X.shape[0]) != run_padded_tokens(context):
            raise ValueError("tensor rows do not pad to the context's padded token count")
        x = _pool.pool_sum(X, context.T)
        proof, claim = prove_probe(pc, A, x, ct_out, transcript, poly_id, context=context)
        pool_proof, claim = _pool.prove_pooled_claim(X, claim, transcript, poly_id,
                                                     n_tokens=context.T, context=context)
    else:
        if X.ndim != 1:
            raise ValueError("pooling 'none' takes one activation vector int[d] (T = 1)")
        proof, claim = prove_probe(pc, A, X, ct_out, transcript, poly_id, context=context)
    return proof, pool_proof, discharger.discharge(claim), claim


def verify_run(context, pc, ct_out, probe_proof, pool_proof, discharger, opening, transcript,
               A=None, expected_matrix_digest=None, poly_id="activations"):
    """Alice, the ONE safe entry point for a full run: context check and
    integer bounds, activation binding with the context's range and shape,
    probe verification (A expanded from the seed unless a cache + digest is
    given), pooling with exactly context.T tokens, and the discharge.
    ``discharger`` is a verifier-side ClaimDischarger offering
    ``require_context`` (TransparentActivations does).  Returns the final
    EvalClaim; raises VerificationError otherwise."""
    from . import pooling as _pool
    if type(context) is not ProbeContext:
        raise VerificationError("verify_run needs the run's ProbeContext")
    context = vcanon(context, "context")
    context.check(pc)
    if not hasattr(discharger, "require_context"):
        raise VerificationError("discharger cannot enforce the context's range and shape")
    discharger.require_context(context)
    context.absorb(transcript)
    discharger.bind(transcript)
    claim = verify_probe(pc, A, ct_out, probe_proof, transcript, context, poly_id,
                         expected_matrix_digest=expected_matrix_digest)
    if context.pooling == "sum":
        if pool_proof is None:
            raise VerificationError("context requires a pooling proof")
        claim = _pool.verify_pooled_claim(run_padded_tokens(context), _pow2ceil(context.d), claim,
                                          pool_proof, transcript, poly_id, context=context)
    elif pool_proof is not None:
        raise VerificationError("pooling proof given but the context says no pooling")
    discharger.verify(claim, opening)
    return claim
