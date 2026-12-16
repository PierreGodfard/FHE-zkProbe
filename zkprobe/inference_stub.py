"""Stand-in for the zero-knowledge proof of inference.

The probe proof ends in an evaluation claim on the MLE of the activation
tensor.  A real system discharges it inside a GKR/sumcheck inference proof.
``ClaimDischarger`` is the plug-in interface; ``TransparentActivations`` is a
PLACEHOLDER that simply reveals the tensor: NOT zero-knowledge, NOT succinct.
"""
import abc
import hashlib

import numpy as np

from .claims import EvalClaim
from .errors import VerificationError, vcanon
from .field import to_np, from_int, e_eq
from .mle import mle_eval, pad_pow2


class ClaimDischarger(abc.ABC):
    @abc.abstractmethod
    def bind(self, transcript):
        """Absorb the binding to the activations into the transcript.  Must be
        called (by prover and verifier) BEFORE the probe proof starts."""

    @abc.abstractmethod
    def discharge(self, claim):
        """Prover: produce an opening for ``claim``."""

    @abc.abstractmethod
    def verify(self, claim, opening):
        """Verifier: accept or raise VerificationError."""


CANONICAL_DTYPE = "<i8"      # openings are int64, little-endian, C order


def _tensor_hash(t):
    """SHA-256 over an explicit header (domain, dtype string, byte order,
    ndim, shape) followed by the little-endian int64 bytes in C order."""
    t = np.ascontiguousarray(np.asarray(to_np(t)).astype(CANONICAL_DTYPE))
    h = hashlib.sha256()
    h.update(b"zkprobe/activations/v2\x00")
    dt = CANONICAL_DTYPE.encode()
    h.update(len(dt).to_bytes(4, "little") + dt)
    h.update(b"byteorder=little;order=C\x00")
    h.update(len(t.shape).to_bytes(4, "little"))
    for s in t.shape:
        h.update(int(s).to_bytes(8, "little"))
    h.update(t.tobytes())
    return h.digest()


class TransparentActivations(ClaimDischarger):
    """PLACEHOLDER ONLY: binds the quantised activation tensor by its SHA-256
    hash and discharges claims by revealing the whole tensor.

    The tensor is flattened in C order after zero-padding every axis to a
    power of two; for X[T, d] the flat index is t * 2^m + i, so the first m
    MLE variables address i (see mle.py)."""

    def __init__(self, tensor=None, commitment=None, poly_id="activations",
                 shape=None, bits=None):
        """Prover: pass ``tensor``.  Verifier: prefer ``for_verifier(commitment, context)``.

        ``commitment`` (verifier side) must be exactly 32 ``bytes`` (a subclass of bytes
        can lie in ``==``: VerificationError).  ``shape`` (tuple) and ``bits`` (signed bit
        width: every entry must lie in [-2^(bits-1), 2^(bits-1) - 1]) are the verifier's
        PUBLIC expectations.  A verifier-side object with neither a context nor ``bits``
        REFUSES every opening (the range would be unchecked)."""
        self.tensor = None if tensor is None else np.asarray(to_np(tensor)).astype(np.int64)
        if tensor is None:
            if commitment is None:
                raise ValueError("need a tensor (prover) or a commitment (verifier)")
            if type(commitment) is not bytes or len(commitment) != 32:
                raise VerificationError("activation commitment must be exactly 32 bytes")
            self.commitment = commitment
        else:
            self.commitment = _tensor_hash(self.tensor)
        self.poly_id = poly_id
        self.shape = None if shape is None else tuple(int(v) for v in shape)
        if bits is not None and (isinstance(bits, (bool, np.bool_))
                                 or not isinstance(bits, (int, np.integer)) or not 1 <= bits <= 62):
            raise VerificationError("bits must be an integer in [1, 62]")
        self.bits = None if bits is None else int(bits)
        self.context = None
        self._range_unchecked = False       # set only by _for_verifier_nocontext (tests)
        if self.tensor is not None:
            self._check_declared(self.tensor, ValueError)

    @classmethod
    def for_verifier(cls, commitment, context, poly_id="activations", shape=None, bits=None):
        """Alice.  ``context`` (the run's ProbeContext) is REQUIRED: verify() refuses any
        opened tensor outside the context's quant_bits range or with a shape other than
        the context's (d, padded token count)."""
        from .probe import ProbeContext
        if type(context) is not ProbeContext:
            raise VerificationError("for_verifier needs the run's ProbeContext")
        obj = cls(tensor=None, commitment=commitment, poly_id=poly_id, shape=shape, bits=bits)
        return obj.require_context(context)

    @classmethod
    def _for_verifier_nocontext(cls, commitment, poly_id="activations", shape=None, bits=None):
        """TESTS ONLY (legacy, context-free path).  With ``bits=None`` the activation range
        is NOT checked at all: never use this to verify a real run."""
        obj = cls(tensor=None, commitment=commitment, poly_id=poly_id, shape=shape, bits=bits)
        obj._range_unchecked = bits is None
        return obj

    def require_context(self, context):
        """Tie this verifier-side discharger to a ProbeContext (idempotent)."""
        qb = context.quant_bits
        if isinstance(qb, bool) or not isinstance(qb, int) or not (1 <= qb <= 62):
            raise VerificationError("context: bad quant_bits")
        if self.bits is not None and self.bits > qb:
            raise VerificationError("declared bits exceed the context's quant_bits")
        # a STRICTER local width is kept, never widened to the context's (finding E7)
        self.bits = qb if self.bits is None else self.bits
        self.context = context
        return self

    def _check_context(self, t):
        ctx = self.context
        if ctx is None:
            return
        if ctx.pooling == "sum":
            cap = 1 << max(0, int(ctx.T_max) - 1).bit_length()
            if t.ndim != 2 or t.shape[1] != ctx.d or not (ctx.T <= t.shape[0] <= cap):
                raise VerificationError("tensor shape %r does not match the context"
                                        % (tuple(t.shape),))
        elif tuple(t.shape) not in ((ctx.d,), (1, ctx.d)):
            raise VerificationError("tensor shape %r does not match the context"
                                    % (tuple(t.shape),))

    def _check_declared(self, t, exc):
        if self.shape is not None and tuple(t.shape) != self.shape:
            raise exc("tensor shape %r != declared shape %r" % (tuple(t.shape), self.shape))
        if self.bits is not None and t.size:
            lo, hi = -(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1
            if int(t.min()) < lo or int(t.max()) > hi:
                raise exc("tensor entry outside the declared %d-bit range" % self.bits)

    def bind(self, transcript):
        # x MUST be fixed before the probe protocol draws gamma.  The probe
        # proof batches n + 1 linear relations with powers of gamma; if the
        # prover could still choose x after seeing gamma, it could pick any x
        # satisfying the single batched equation sum_i x[i] c[i] = v (one
        # linear constraint, trivially solvable) for a wrong ciphertext, and
        # the batched check would be unsound.
        transcript.absorb("activations/commitment", self.commitment)
        return self.commitment

    def discharge(self, claim):
        # NOT zero-knowledge, NOT succinct: reveals the activations.
        if self.tensor is None:
            raise ValueError("verifier-side discharger cannot discharge")
        return self.tensor

    def verify(self, claim, opening):
        from .probe import to_host
        claim = vcanon(claim, "claim")
        if type(claim) is not EvalClaim:
            raise VerificationError("malformed claim")
        if claim.poly_id != self.poly_id:
            raise VerificationError("claim is about %r, expected %r" % (claim.poly_id, self.poly_id))
        if type(self.commitment) is not bytes or len(self.commitment) != 32:
            raise VerificationError("activation commitment must be exactly 32 bytes")
        if self.bits is None and not self._range_unchecked:
            raise VerificationError("no activation range to check: build the verifier-side object "
                                    "with for_verifier(commitment, context) or give bits=")
        # the opening is the revealed tensor: an exact int64 ndarray (floats, bools,
        # objects, unsigned values, array subclasses and foreign byte orders are refused)
        opening = vcanon(to_host(opening), "opening")
        if type(opening) is not np.ndarray or opening.dtype != np.dtype(np.int64):
            raise VerificationError("opening dtype %s is not int64"
                                    % getattr(opening, "dtype", type(opening).__name__))
        self._check_declared(opening, VerificationError)
        self._check_context(opening)
        if _tensor_hash(opening) != self.commitment:
            raise VerificationError("opening does not match the bound commitment")
        t = opening
        for ax in range(t.ndim):
            t = pad_pow2(t, axis=ax)
        flat = from_int(t.reshape(-1))
        point, value = claim.point, claim.value
        if type(point) is not np.ndarray or point.dtype != np.uint64 or point.ndim != 2 \
                or point.shape[1] != 2 or type(value) is not np.ndarray or value.dtype != np.uint64 \
                or value.shape != (2,):
            raise VerificationError("malformed claim")
        if flat.shape[0] != (1 << point.shape[0]):
            raise VerificationError("claim point has the wrong number of variables")
        if not e_eq(mle_eval(flat, point, base=True), value):
            raise VerificationError("activation MLE does not match the claimed value")
        return True
