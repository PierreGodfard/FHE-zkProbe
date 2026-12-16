"""Committed-activation mode: a ClaimDischarger backed by zkprobe/pcs.

Replaces inference_stub.TransparentActivations (which reveals the tensor): Bob
commits to the quantised activation tensor X[T, d] with the Ligero-style
multilinear commitment of zkprobe/pcs, the commitment is absorbed into the
main transcript BEFORE the probe proof starts (bind), and the final evaluation
claim X~(point) = value of the probe (+ pooling) proof is discharged by one
opening of that commitment (discharge / verify).

INDEX / VARIABLE ORDER (checked, no conversion needed).
  pooling.py:   X padded to [2^s, 2^m], flat index t * 2^m + i, claim point
                (r_0..r_{m-1}, rt_0..rt_{s-1}): variables 0..m-1 address the
                feature i, variables m..m+s-1 the token t, variable 0 = LSB.
  pcs:          CommittedActivations.pad_table pads to [T_pad, d_pad] and
                flattens in C order (index t * d_pad + i); ligero uses
                eq_table with variable 0 = LSB of the table index.
  Both agree, so the claim point is passed to the PCS unchanged.
  tests/test_committed.py::test_variable_order fails if this is ever broken
  (non-symmetric tensor, T != d).
For an un-pooled claim (a single vector x[d]) commit it as a tensor of shape
[1, d]: T_pad = 1 adds no variable.

Backends: zk=False -> pcs/ligero.py (NOT hiding: an opening leaks linear
functions of the table; any number of openings).  zk=True -> pcs/ligero_zk.py
(masked, honest-verifier ZK for ONE opening per commitment).

LIMITATION: the range proof (rangeproof.py) needs a second opening of X at a
different point.  With the masked backend only one opening is zero-knowledge,
so the range proof is only offered on the plain backend; combining both in
zero knowledge needs the two claims batched into one opening (not done here).

The transcript handed to bind() is remembered and the opening is made on that
same transcript, so prover and verifier must call bind / (probe, pooling) /
discharge resp. verify in the same order on their own transcripts.

VERIFIER SIDE (CommittedTensor.for_verifier).  The only thing taken from Bob is the
32-byte Merkle root.  The commitment object Alice verifies against is REBUILT from that
root, HER shape (T, d) and HER PCS parameters (exactly ``pcs_params``; by default
exactly 241 queries, blow-up 4, the default row split); a commitment object that
declares anything else is refused.  Claims and openings are rebuilt by
zkprobe.canon.canon before use.
"""
from dataclasses import dataclass

import numpy as np

from .claims import EvalClaim
from .errors import VerificationError, vcanon, vcanon_all
from .field import P, to_np
from .inference_stub import ClaimDischarger
from .pcs.activations import CommittedActivations
from .pcs import ligero, ligero_zk
from .pcs.ligero import DEFAULT_QUERIES, DEFAULT_BLOWUP, PCSParams


@dataclass
class CommittedOpening:
    value: object    # numpy E scalar: the opened value X~(point)
    proof: object    # pcs OpeningProof / ZKOpeningProof

    @property
    def size_bytes(self):
        sb = self.proof.size_bytes
        return 16 + int(sb() if callable(sb) else sb)


class CommittedTensor(ClaimDischarger):
    """ClaimDischarger for an integer tensor X[T, d] committed with zkprobe/pcs."""

    def __init__(self, ca, poly_id="activations", min_queries=DEFAULT_QUERIES,
                 min_blowup=DEFAULT_BLOWUP):
        self.ca = ca
        self.poly_id = poly_id
        # The commitment object comes from the prover: the verifier must not
        # accept weaker PCS parameters (fewer column queries / higher rate).
        self.min_queries, self.min_blowup = int(min_queries), int(min_blowup)
        self._transcript = None

    # ---- construction
    @classmethod
    def commit(cls, X, zk=False, params=None, poly_id="activations"):
        """Prover.  X: signed integer array [T, d] (or [d] for a single vector)."""
        X = np.asarray(to_np(X))
        if X.ndim == 1:
            X = X[None, :]
        return cls(CommittedActivations.commit(X.astype(np.int64), params=params, zk=zk), poly_id)

    @classmethod
    def for_verifier(cls, commitment, T, d, poly_id="activations", min_queries=DEFAULT_QUERIES,
                     min_blowup=DEFAULT_BLOWUP, pcs_params=None, zk=None):
        """Alice.  ``commitment``: what Bob sent, a commitment object or just its 32-byte
        root.  ``T``, ``d``: HER public shape (never Bob's).  The commitment is rebuilt
        from the root, the shape and her PCS parameters: exactly ``pcs_params`` if given,
        else exactly PCSParams(queries=min_queries, blowup=min_blowup) with the default
        row split.  A commitment object declaring other values is a VerificationError.
        ``zk``: backend when only a root is given (default: plain)."""
        if pcs_params is None:
            pcs_params = PCSParams(blowup=int(min_blowup), queries=int(min_queries))
        ca = CommittedActivations.from_commitment(commitment, T, d, params=pcs_params, zk=zk)
        return cls(ca, poly_id, min_queries=pcs_params.queries, min_blowup=pcs_params.blowup)

    def public(self):
        """What Bob sends to Alice: (commitment, T, d)."""
        return self.commitment, self.ca.T, self.ca.d

    @property
    def commitment(self):
        return self.ca.commitment

    @property
    def is_zk(self):
        return isinstance(self.ca.commitment, ligero_zk.ZKCommitment)

    @property
    def padded_shape(self):
        return self.ca.T_pad, self.ca.d_pad

    @property
    def state(self):
        """Prover state of the PCS (None on the verifier side)."""
        return self.ca._state

    # ---- ClaimDischarger protocol
    def bind(self, transcript):
        # Must happen before the probe proof draws gamma (see inference_stub.py).
        self.ca.bind(transcript)
        self._transcript = transcript
        return self.commitment

    def _tr(self, transcript):
        tr = transcript if transcript is not None else self._transcript
        if tr is None:
            raise ValueError("bind(transcript) must be called first")
        return tr

    def _point(self, claim):
        if claim.poly_id != self.poly_id:
            raise VerificationError("claim is about %r, expected %r" % (claim.poly_id, self.poly_id))
        point = np.asarray(to_np(claim.point), dtype=np.uint64).reshape(-1, 2)
        if point.shape[0] != self.ca.n_vars:
            raise VerificationError("claim point has %d variables, commitment has %d"
                                    % (point.shape[0], self.ca.n_vars))
        return point

    def discharge(self, claim, transcript=None):
        """Prover: open the commitment at claim.point.  Returns a CommittedOpening."""
        tr = self._tr(transcript)
        point = self._point(claim)
        tr.absorb("committed/claim", claim.to_bytes())
        value, proof = self.ca.discharge(point, tr)
        return CommittedOpening(np.asarray(value, dtype=np.uint64), proof)

    def verify(self, claim, opening, transcript=None):
        """Verifier: the opening must verify against the bound commitment AND
        its value must equal the claim value.  Raises VerificationError."""
        tr = self._tr(transcript)
        claim, opening = vcanon_all(claim, opening, what="claim or opening")
        if type(claim) is not EvalClaim or type(opening) is not CommittedOpening:
            raise VerificationError("malformed opening")
        point = self._point(claim)
        value, cval = opening.value, claim.value
        for v in (value, cval):
            if type(v) is not np.ndarray or v.shape != (2,) or v.dtype != np.uint64 \
                    or bool((v >= np.uint64(P)).any()):
                raise VerificationError("malformed opening value")
        if not np.array_equal(value, cval):
            raise VerificationError("opened value != claimed value")
        # for_verifier built this commitment itself; a commitment handed to the plain
        # constructor is checked here with exact types (never int(field) then the raw field)
        com = vcanon(self.commitment, "commitment")
        if not ligero.check_params(com, self.min_queries, self.min_blowup):
            raise VerificationError("commitment uses weaker PCS parameters than required")
        tr.absorb("committed/claim", claim.to_bytes())
        if not self.ca.verify(point, value, opening.proof, tr, min_queries=self.min_queries,
                              min_blowup=self.min_blowup):
            raise VerificationError("commitment opening does not verify")
        return True

    def verify_range(self, proof, transcript=None, bits=8):
        """Verifier: range proof (rangeproof.py) for THIS commitment under this
        verifier's own minimum PCS parameters (never the ones the commitment
        or the proof declares).  Plain backend only."""
        from .rangeproof import verify_range as _verify_range
        return _verify_range(self.commitment, proof, self._tr(transcript), bits=bits,
                             min_queries=self.min_queries, min_blowup=self.min_blowup)
