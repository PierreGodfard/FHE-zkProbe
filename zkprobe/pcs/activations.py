"""CommittedActivations: PCS wrapper for an integer activation tensor X[T, d].

Replaces "reveal the whole tensor": the prover commits to X once, binds the
commitment into the transcript, and later discharges a single multilinear
evaluation claim X~(r) = value produced by the sum-check protocols.

Layout: T and d are zero-padded to powers of two (T_pad, d_pad); the table
index is t * d_pad + i, so the first log2(d_pad) coordinates of a claim point
address i and the remaining log2(T_pad) address t (variable 0 = LSB).
Default backend ligero.py is NOT zero-knowledge (see its docstring).  With
zk=True the masked variant ligero_zk.py is used: one opening per commitment.

VERIFIER SIDE.  from_commitment(commitment, T, d, params=...) with the verifier's own
PCSParams REBUILDS the commitment from its 32-byte root and the verifier's values (size
from (T, d), row split, blow-up, queries): nothing else the prover's object declares is
used.  Without ``params`` (legacy) the canonicalised object is kept with the parameters it
declares and verify() only enforces the floors it is given (ligero.check_params).
"""
import numpy as np

from . import _gl as g
from . import ligero
from . import ligero_zk
from ..canon import canon, CanonError
from ..errors import VerificationError, vcanon

U64 = np.uint64


def _pad_pow2(n):
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _pos_int(v, name):
    """The verifier's own shape value as an exact positive int (ONE conversion; only the
    result is used afterwards)."""
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise VerificationError("activation commitment: %s must be an integer" % name)
    v = int(v)
    if type(v) is not int or not 1 <= v < (1 << 40):
        raise VerificationError("activation commitment: %s out of range" % name)
    return v


class CommittedActivations:
    def __init__(self, commitment, T, d, state=None):
        self.commitment = commitment
        self.T, self.d = int(T), int(d)
        self.T_pad, self.d_pad = _pad_pow2(self.T), _pad_pow2(self.d)
        self.n_vars = (self.T_pad.bit_length() - 1) + (self.d_pad.bit_length() - 1)
        self._state = state
        self._pinned = None          # the verifier's PCSParams when rebuilt by from_commitment

    # ---- prover side
    @classmethod
    def commit(cls, X, params=None, zk=False):
        """X: integer array [T, d] (signed ints, or canonical uint64 field elements)."""
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must have shape [T, d]")
        T, d = X.shape
        table = cls.pad_table(X)
        com, state = (ligero_zk if zk else ligero).commit(table, params)
        return cls(com, T, d, state)

    @property
    def _backend(self):
        return ligero_zk if isinstance(self.commitment, ligero_zk.ZKCommitment) else ligero

    @staticmethod
    def pad_table(X):
        X = np.asarray(X)
        T, d = X.shape
        out = np.zeros((_pad_pow2(T), _pad_pow2(d)), dtype=U64)
        out[:T, :d] = g.from_signed(X)
        return out.reshape(-1)

    # ---- verifier side
    @classmethod
    def from_commitment(cls, commitment, T, d, params=None, zk=None):
        """Verifier.  ``commitment``: what the prover sent (a commitment object, or the
        bare 32-byte root when ``params`` is given).  T, d: the VERIFIER's public shape.
        ``params`` (the verifier's PCSParams): the commitment is rebuilt from the root and
        the verifier's own values; a declared field that differs is a VerificationError.
        ``zk``: backend when only a root is given (default: the type of the object,
        plain for a bare root)."""
        T, d = _pos_int(T, "T"), _pos_int(d, "d")
        commitment = vcanon(commitment, "activation commitment")
        if params is not None:
            m = (_pad_pow2(T).bit_length() - 1) + (_pad_pow2(d).bit_length() - 1)
            if zk is None:
                zk = type(commitment) is ligero_zk.ZKCommitment
            backend = ligero_zk if zk else ligero
            commitment = backend.pinned_commitment(commitment, m, params, "activation commitment")
            obj = cls(commitment, T, d, None)
            obj._pinned = params
            return obj
        elif type(commitment) not in (ligero.Commitment, ligero_zk.ZKCommitment):
            raise VerificationError("activation commitment: not a Ligero commitment object")
        return cls(commitment, T, d, None)

    def public(self):
        """Verifier-side view (no prover state)."""
        return CommittedActivations(self.commitment, self.T, self.d, None)

    # ---- protocol
    def bind(self, transcript):
        """Absorb the commitment (and the claimed shape) into the transcript."""
        transcript.absorb(b"pcs/activations/commitment", self.commitment.to_bytes())
        transcript.absorb(b"pcs/activations/shape", np.array([self.T, self.d], dtype=U64))

    def discharge(self, claim_point, transcript):
        """Prover: open X~ at claim_point (shape (n_vars, 2)).  Returns (value, opening)."""
        if self._state is None:
            raise ValueError("no prover state: this is a verifier-side object")
        return self._backend.open(self._state, claim_point, transcript)

    def verify(self, claim_point, value, opening, transcript, min_queries=None, min_blowup=None):
        """Verifier: check that X~(claim_point) = value against the commitment.  Returns
        bool.  min_queries / min_blowup: floors passed to the backend (see
        ligero.check_params).  Without them: the verifier's parameters if this object was
        rebuilt by from_commitment(params=...), otherwise the backend's default policy
        (241 queries, blow-up 4)."""
        if min_queries is None and min_blowup is None and self._pinned is not None:
            min_queries, min_blowup = self._pinned.queries, self._pinned.blowup
        try:
            com = canon(self.commitment)
        except CanonError:
            return False
        if type(com) not in (ligero.Commitment, ligero_zk.ZKCommitment) or com.m != self.n_vars:
            return False
        backend = ligero_zk if type(com) is ligero_zk.ZKCommitment else ligero
        return backend.verify(com, claim_point, value, opening, transcript,
                              min_queries=min_queries, min_blowup=min_blowup)
