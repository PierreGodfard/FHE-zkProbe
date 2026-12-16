"""Deferred comparison: the two parties' entry points, with Bob's proof wired in.

    alice = AliceSession(sk, pk, model_id, layer_id)          # the auditor, holds the secret key
    kproof = alice.prove_key(w)             # once per key: her key is well formed (keyproof.py)
    bob   = BobSession(pk, kproof, expected_params, model_id, layer_id)
                                            # the model owner; REFUSES a key whose proof fails

    nonce = alice.new_nonce()               # Alice -> Bob, once per audit period (16 bytes)
    sub   = bob.phase1(X, nonce, sizes)     # Bob, alone, at inference time:
                                            #   one ciphertext per score + the proof of proof.py
    h     = alice.accept(sub)               # Alice verifies the proof on what SHE received
    msg   = alice.garble(h, thresholds)     # later, message 1: one garbled circuit per decision
    reply = bob.evaluate(msg)               # message 2: one 16-byte label per decision
    bits  = alice.decode(msg, reply)        # 1 = some score of the decision reached its threshold,
                                            # 0 = none did, -1 = Bob refused or cheated

WHAT TIES THE PROOF TO THE GARBLING.  AliceSession.garble takes no ciphertexts
and no "the proofs were verified" flag.  It takes a receipt of accept() and
garbles for the copy of the ciphertexts that accept() verified and stored in
the session's private table.  A receipt that this session did not issue, or
one that was already used, is refused.  (protocol.Alice.garble_unverified,
which checks no proof, exists for the tests of the garbled-circuit layer and
for the forgery demonstrations only.)

WHAT THE PROOF IS BOUND TO.  Every score has a QueryContext, built by each
party from ITS OWN values and absorbed by the proof before any challenge:
the digest of Alice's public key (parameters, seed, bodies), the model and
layer identifiers, Alice's nonce, the number of the score under that nonce,
and the place of the score in its declared decision (first score, position,
size).  Consequences, all tested in tests/test_deferred_e2e.py:
  * a proof made for one nonce, index, key, model, layer or decision layout
    does not verify for another;
  * Alice accepts each index of a nonce once, and each CIPHERTEXT once in the
    life of the session (whatever the nonce): a ciphertext that Bob proves
    again under a later nonce is refused;
  * Alice names ciphertexts by the hash of what she received.
Everything Alice receives is first rebuilt with zkprobe.canon.canon; every
size, parameter and context used in verification is hers; any failure leaves
the session unchanged (nothing of a refused submission can be garbled).

THE ACTIVATIONS ARE VIRTUAL, as everywhere in this repository: the proof ends
in one evaluation claim per score on the activation polynomial, and the PROOF
OF INFERENCE must (a) bind that polynomial before the proof starts, (b) show
that it is the 8-bit quantised activation vector of this query, (c) discharge
the claim.  No proof of inference exists here.  An ActivationStandIn takes its
place; three are provided, and NONE of them proves that x is the activation of
the model:
  CommittedStandIn    (default; what tests/test_deferred_proof.py uses) Bob
                      commits to the table [x | mask] with the hiding PCS
                      ligero_zk and opens it once.  Zero-knowledge.  It binds
                      x before the challenges; it does NOT show the range.
  TransparentStandIn  inference_stub.TransparentActivations: x is bound by a
                      hash and REVEALED to Alice, who checks the 8-bit range.
                      Not zero-knowledge (proof mode mask_x=False).
  RevealedTableStandIn  the same for the masked table [x | mask]: revealed,
                      range checked.  Not zero-knowledge.  It lets the
                      benchmark run the zero-knowledge proof mode (mask_x=True)
                      on thousands of scores with a stand-in that costs
                      little and is easy to time apart.
THE 8-BIT RANGE OF x IS THEREFORE AN ASSUMPTION of this module whenever the
default stand-in is used (tests/test_deferred_e2e.py::
test_KNOWN_LIMITATION_range_of_x_is_not_proven).  Alice's decoding is exact
only for x in range (keys.bounds).

ALICE'S KEY.  Bob's privacy rests on her public key being well formed.
BobSession (through protocol.Bob) verifies her zero-knowledge proof of that
(keyproof.py) before anything else and keeps the copy of the key that the
verifier returns; without a valid proof there is no BobSession.  The proof
bounds RANGES (errors in [-32, 31] under the default six-bit policy, weights
8-bit, the same offset D on every wire), not distributions: Bob's worst-case
reasoning uses the proven error bound (keyproof.proven_bounds), and an Alice
who sets every error at that bound gets a larger carry leak than an honest
one (docs/DEFERRED.md 7.2, 7.4).

NOT COVERED HERE: that Alice garbles the comparison circuit (a cheating
garbler's reply per declared decision is one of three outcomes of a function
she chose of all 32 T mask bits of the decision, outside a small exceptional
event: docs/DEFERRED.md 7.3), and Alice's view of the ciphertexts
(docs/DEFERRED.md 7.2: two channels have stated figures, the joint view has
no proof).

One Submission may hold several proofs: the T scores are cut, in order, into
chunks of ``proof_batch`` scores (the last one shorter), one proof per chunk.
The cut is public and fixed by each party's own ``proof_batch``; a decision
(a group of scores) may span chunks.

STATE.  The replay tables (Alice: nonces, accepted indices, names of accepted
ciphertexts; Bob: ciphertexts for which he evaluated a circuit) live in the
session objects.  A deployment has to keep them across restarts.  The protocol
decides bits for the scores Bob submits; that he submits one for every
inference he ran is not something it can show.
"""
import hashlib
import threading
import time
from dataclasses import dataclass

import numpy as np

from ..canon import canon, CanonError
from ..claims import EvalClaim
from ..committed import CommittedTensor
from ..errors import VerificationError, vcanon_all
from ..field import P, e_eq
from ..inference_stub import ClaimDischarger, TransparentActivations
from ..mle import mle_eval
from ..pcs.activations import CommittedActivations
from ..pcs.ligero import PCSParams
from ..transcript import Transcript
from . import keyproof as _keyproof
from . import proof as dproof
from . import protocol as PR
from .keys import EncParams
from .protocol import ProtocolError
from .relation import build_relation

U64 = np.uint64
VERSION = b"zkprobe/deferred-session/v1"
NONCE_BYTES = 16
MAX_INDEX = 1 << 48          # query indices under one nonce
MAX_SCORES = 1 << 20         # scores in one submission
MAX_ID_BYTES = 256           # model / layer identifiers


# ------------------------------------------------------------------ contexts
def _field(tag, raw):
    return tag + len(raw).to_bytes(8, "little") + raw


def _check_ids(model_id, layer_id):
    for name, v in (("model_id", model_id), ("layer_id", layer_id)):
        if type(v) is not str or not 1 <= len(v.encode()) <= MAX_ID_BYTES:
            raise ValueError("%s must be a non-empty str of at most %d bytes" % (name, MAX_ID_BYTES))


@dataclass(frozen=True)
class QueryContext:
    """The public statement of ONE score.  proof.py absorbs to_bytes() and
    nothing else about it; each party builds the object from its own values."""
    pk_digest: bytes      # keys.PublicKey.digest(): parameters, seed and bodies of Alice's key
    model_id: str
    layer_id: str
    nonce: bytes          # issued by Alice (AliceSession.new_nonce)
    index: int            # number of this score under the nonce
    decision: int         # index (under the nonce) of the first score of its decision
    position: int         # position of this score in its decision
    size: int             # number of scores of its decision

    def to_bytes(self):
        return b"".join([
            VERSION + b"/context\x00",
            _field(b"pk", self.pk_digest),
            _field(b"model", self.model_id.encode()),
            _field(b"layer", self.layer_id.encode()),
            _field(b"nonce", self.nonce),
            _field(b"index", int(self.index).to_bytes(8, "little")),
            _field(b"decision", int(self.decision).to_bytes(8, "little")),
            _field(b"position", int(self.position).to_bytes(8, "little")),
            _field(b"size", int(self.size).to_bytes(8, "little")),
        ])


def query_contexts(pk_digest, model_id, layer_id, nonce, first_index, sizes):
    """The contexts (as bytes) of the scores first_index .. first_index + T - 1
    of a nonce, T = sum(sizes), for the decision layout ``sizes``."""
    sizes = [int(v) for v in np.asarray(sizes).tolist()]
    out = []
    start = int(first_index)
    for size in sizes:
        for pos in range(size):
            out.append(QueryContext(pk_digest, model_id, layer_id, nonce, start + pos, start, pos,
                                    size).to_bytes())
        start += size
    return out


def poly_id(nonce, index):
    """Name of the activation polynomial of a score (for the proof of inference)."""
    return "deferred/act/%s/%d" % (nonce.hex(), int(index))


# ------------------------------------- stand-ins for the proof of inference
def _pow2ceil(v):
    return 1 << max(0, int(v) - 1).bit_length()


class ActivationStandIn:
    """Where the proof of inference plugs in (see the module docstring).
    ``mask_x`` is the proof mode it goes with (proof.DeferredParams.mask_x)."""
    name = ""
    mask_x = True
    zero_knowledge = False
    checks_range = False

    def prover(self, x, x_mask, pid):
        """Bob: (ClaimDischarger, what he sends so that Alice can build hers)."""
        raise NotImplementedError

    def verifier(self, public, d, pid, act_bits):
        """Alice: her ClaimDischarger, from canonical ``public`` and HER d, pid, act_bits."""
        raise NotImplementedError

    def public_bytes(self, public):
        return len(public)

    def opening_bytes(self, opening):
        raise NotImplementedError


class CommittedStandIn(ActivationStandIn):
    """Hiding commitment (ligero_zk) to the table [x | mask], opened once.
    Zero-knowledge; binds x before the proof's challenges; does NOT show that
    x is in the 8-bit range or that it is the activation of the model."""
    name = "committed"
    mask_x = True
    zero_knowledge = True
    checks_range = False

    def __init__(self, queries=None, blowup=None):
        dflt = PCSParams()
        self.pcs = PCSParams(blowup=dflt.blowup if blowup is None else int(blowup),
                             queries=dflt.queries if queries is None else int(queries))

    def prover(self, x, x_mask, pid):
        tab = dproof.masked_activation_table(x, x_mask)
        dis = CommittedTensor(CommittedActivations.commit(tab, params=self.pcs, zk=True), pid)
        return dis, dis.commitment.root

    def verifier(self, public, d, pid, act_bits):
        # the commitment Alice verifies against is rebuilt from the 32-byte root, HER
        # shape (2, d) and HER PCS parameters (committed.CommittedTensor.for_verifier)
        return CommittedTensor.for_verifier(public, 2, d, pid, pcs_params=self.pcs, zk=True)

    def opening_bytes(self, opening):
        return int(opening.size_bytes)


class TransparentStandIn(ActivationStandIn):
    """inference_stub.TransparentActivations: x is bound by its SHA-256 hash
    and revealed; Alice checks the signed act_bits range.  NOT zero-knowledge
    (and the proof then runs with mask_x=False)."""
    name = "transparent"
    mask_x = False
    zero_knowledge = False
    checks_range = True

    def prover(self, x, x_mask, pid):
        dis = TransparentActivations(tensor=np.asarray(x).astype(np.int64), poly_id=pid)
        return dis, dis.commitment

    def verifier(self, public, d, pid, act_bits):
        return TransparentActivations(tensor=None, commitment=public, poly_id=pid, shape=(d,),
                                      bits=act_bits)

    def opening_bytes(self, opening):
        return 8 * int(np.asarray(opening).size)


def _table_hash(table):
    t = np.ascontiguousarray(table).astype("<u8")
    h = hashlib.sha256(VERSION + b"/revealed-table\x00")
    h.update(int(t.shape[0]).to_bytes(8, "little") + int(t.shape[1]).to_bytes(8, "little"))
    h.update(t.tobytes())
    return h.digest()


class RevealedTable(ClaimDischarger):
    """Binds the masked activation table [x | mask] (uint64 (2, d)) by its
    SHA-256 hash and discharges the claim by REVEALING the table.  The
    verifier checks the hash, the signed range of the x half and the
    evaluation.  NOT zero-knowledge: a harness that plays the proof of
    inference."""

    def __init__(self, table=None, commitment=None, poly_id="activations", d=None, act_bits=8):
        self.table = None
        if table is not None:
            self.table = np.ascontiguousarray(table, dtype=U64)
            if self.table.ndim != 2 or self.table.shape[0] != 2:
                raise ValueError("the masked activation table has shape (2, d)")
            self.commitment = _table_hash(self.table)
            self.d = int(self.table.shape[1])
        else:
            if type(commitment) is not bytes or len(commitment) != 32:
                raise VerificationError("activation binding must be exactly 32 bytes")
            if type(d) is not int or d < 1 or type(act_bits) is not int or not 2 <= act_bits <= 16:
                raise VerificationError("the verifier must give its own d and act_bits")
            self.commitment = commitment
            self.d = d
        self.poly_id = poly_id
        self.act_bits = act_bits

    def bind(self, transcript):
        transcript.absorb("deferred/revealed-table", self.commitment)
        return self.commitment

    def discharge(self, claim):
        if self.table is None:
            raise ValueError("verifier-side discharger cannot discharge")
        return self.table

    def verify(self, claim, opening):
        claim, t = vcanon_all(claim, opening, what="claim or opening")
        if type(claim) is not EvalClaim or type(claim.poly_id) is not str or claim.poly_id != self.poly_id:
            raise VerificationError("claim is not about %r" % self.poly_id)
        if type(t) is not np.ndarray or t.dtype != U64 or t.shape != (2, self.d) \
                or bool((t >= U64(P)).any()):
            raise VerificationError("malformed activation table")
        if _table_hash(t) != self.commitment:
            raise VerificationError("activation table does not match the bound hash")
        lo = 1 << (self.act_bits - 1)                 # x in [-lo, lo) as field elements
        if bool(((t[0] >= U64(lo)) & (t[0] < U64(P - lo))).any()):
            raise VerificationError("activation outside the signed %d-bit range" % self.act_bits)
        d_pad = _pow2ceil(self.d)
        flat = np.zeros((2, d_pad), dtype=U64)
        flat[:, :self.d] = t
        point, value = claim.point, claim.value
        if type(point) is not np.ndarray or point.dtype != U64 \
                or point.shape != (d_pad.bit_length(), 2) or type(value) is not np.ndarray \
                or value.dtype != U64 or value.shape != (2,):
            raise VerificationError("malformed claim")
        if not e_eq(mle_eval(flat.reshape(-1), point, base=True), value):
            raise VerificationError("activation table does not match the claimed value")
        return True


class RevealedTableStandIn(ActivationStandIn):
    """RevealedTable for every score: the table [x | mask] is revealed and its
    range checked.  NOT zero-knowledge; for measurements of the zero-knowledge
    proof mode at scale (the cost of this stand-in is no part of the route)."""
    name = "revealed-table"
    mask_x = True
    zero_knowledge = False
    checks_range = True

    def prover(self, x, x_mask, pid):
        dis = RevealedTable(table=dproof.masked_activation_table(x, x_mask), poly_id=pid)
        return dis, dis.commitment

    def verifier(self, public, d, pid, act_bits):
        return RevealedTable(commitment=public, poly_id=pid, d=d, act_bits=act_bits)

    def opening_bytes(self, opening):
        return 8 * int(np.asarray(opening).size)


def _proof_params(standin, proof_params):
    prm = proof_params or dproof.DeferredParams(mask_x=standin.mask_x)
    if type(prm) is not dproof.DeferredParams:
        raise ValueError("proof_params must be proof.DeferredParams")
    if prm.mask_x is not standin.mask_x:
        raise ValueError("the stand-in %r goes with mask_x=%s" % (standin.name, standin.mask_x))
    return prm


def _proof_batch(v):
    if type(v) is not int or not 1 <= v <= dproof.MAX_QUERIES_BATCH:
        raise ValueError("proof_batch must be an int between 1 and %d" % dproof.MAX_QUERIES_BATCH)
    return v


# ------------------------------------------------------------------ messages
@dataclass
class ProofChunk:
    """One proof for up to ``proof_batch`` consecutive scores of a submission."""
    bindings: list        # per score: what binds its activations (stand-in for the proof of inference)
    proof: object         # proof.DeferredProof
    openings: list        # per score: the discharge of its evaluation claim (stand-in)


@dataclass
class Submission:
    """Bob's Phase-1 message for T scores (sent at inference time)."""
    nonce: bytes          # the nonce of Alice this submission answers
    first_index: int      # number of its first score under that nonce
    sizes: object         # int64 (n_decisions,): scores per declared decision (consecutive)
    a: object             # uint64 (T, n)       mask vectors of the T ciphertexts
    b: object             # uint64 (T, 1 + C)   bodies
    chunks: list          # ProofChunk: scores cut in order into chunks of proof_batch

    def __len__(self):
        return int(np.asarray(self.a).shape[0])

    def ciphertext_bytes(self):
        return 8 * (int(np.asarray(self.a).size) + int(np.asarray(self.b).size))

    def proof_bytes(self):
        """Bytes of the relation proofs (without the stand-in for the proof of inference)."""
        return sum(ch.proof.size_bytes() for ch in self.chunks)

    def header_bytes(self):
        return len(self.nonce) + 8 + 4 * int(np.asarray(self.sizes).size)


@dataclass(frozen=True)
class VerifiedBatch:
    """Receipt of AliceSession.accept.  It only NAMES an entry of that
    session's private table: the ciphertexts that are garbled are the copy
    stored there, never anything carried by this object."""
    handle_id: bytes
    n_scores: int
    n_decisions: int


class _Entry:
    """Alice's private record of an accepted submission."""
    __slots__ = ("a", "b", "ids", "sizes", "claims", "state")

    def __init__(self, a, b, ids, sizes, claims):
        self.a, self.b, self.ids, self.sizes, self.claims = a, b, ids, sizes, claims
        self.state = "verified"


# ------------------------------------------------------------------------ Bob
class BobSession:
    """The model owner: ciphertexts, their proof, and the evaluation of
    Alice's garbled circuits.

    pk               Alice's public key
    key_proof        her proof that it is well formed (keyproof.KeyProof,
                     REQUIRED: verified here, VerificationError otherwise;
                     the key used from then on is the canonical copy the
                     verifier returns, masks re-derived from the seed)
    expected_params  the EncParams Bob agreed to (REQUIRED: n and m decide how
                     well the re-randomiser hides his activations)
    model_id, layer_id   public identifiers, bound into every proof
    expected_d       Bob's activation dimension.  Pass it: the key's d is then
                     compared with it before anything whose size depends on d
                     is checked or allocated (None: the key's own d is used)
    key_proof_params, key_proof_backend   Bob's keyproof.KeyProofParams and the
                     backend of keyproof.verify_key (None / "native" / "gpu")
    proof_batch      scores per proof (public; Alice must use the same value)
    standin          ActivationStandIn (default CommittedStandIn)
    xp, backend      xp=cupy: the linear step on the GPU; backend "gpu" /
                     "native" / None: backend of proof.prove_deferred_batch
    self_check       re-derive every ciphertext from the witness with the
                     proof's own relation routine before proving (slow in
                     numpy; the tests keep it on)
    """

    def __init__(self, pk, key_proof, expected_params, model_id, layer_id, proof_params=None,
                 proof_batch=256, standin=None, xp=np, backend=None, rng=None, self_check=False,
                 key_proof_params=None, key_proof_backend=None, expected_d=None):
        if type(expected_params) is not EncParams:
            raise ValueError("expected_params (keys.EncParams) is required")
        _check_ids(model_id, layer_id)
        t = time.perf_counter()
        self.bob = PR.Bob(pk, key_proof, expected_params, key_proof_params=key_proof_params, rng=rng,
                          xp=xp, key_proof_backend=key_proof_backend, expected_d=expected_d)
        self.key_check_s = time.perf_counter() - t       # receive the key, expand the seed, verify the proof
        self.pk = self.bob.pk
        self.pk_digest = self.bob.pk_digest
        self.model_id, self.layer_id = model_id, layer_id
        self.standin = standin or CommittedStandIn()
        self.proof_params = _proof_params(self.standin, proof_params)
        self.proof_batch = _proof_batch(proof_batch)
        self.backend = backend
        self.self_check = bool(self_check)
        t = time.perf_counter()
        self.rel = build_relation(self.pk)           # from Bob's own canonical copy of the key
        self.key = dproof.prepare(self.rel)
        self.prepare_s = time.perf_counter() - t
        self._next = {}                              # nonce -> next free query index
        self._lock = threading.Lock()                # index reservation is atomic within the process

    # ---- Phase 1 (non-interactive, at inference time)
    def phase1(self, X, nonce, sizes=None, stats=None):
        """One ciphertext per row of X (T, d) (signed 8-bit activations) and
        the proof(s) that they are well formed, bound to ``nonce`` and to the
        next T query indices under it.  ``sizes`` declares the decisions
        (consecutive rows; default: one decision per score): in Phase 2 Bob
        evaluates a circuit only if it covers exactly one declared decision.
        Bob keeps (r, mu) per ciphertext until Phase 2.  Returns a Submission.
        ``stats`` (a dict) receives timings and sizes."""
        if type(nonce) is not bytes or len(nonce) < NONCE_BYTES:
            raise ValueError("the nonce must be at least %d bytes" % NONCE_BYTES)
        xb = self.bob.bounds["x_bound"]
        # exact integers checked on the source dtype before any narrowing (protocol.exact_int_array)
        X = PR.exact_int_array(X, -xb, xb - 1, "activations out of range")
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2:
            raise ValueError("activations must be a (T, d) array")
        T = int(X.shape[0])
        if not 1 <= T <= MAX_SCORES:
            raise ValueError("number of scores out of range")
        with self._lock:                             # reserve the indices before any work
            first = self._next.get(nonce, 0)
            if first + T > MAX_INDEX:
                raise ValueError("query indices exhausted under this nonce")
            self._next[nonce] = first + T
        t = time.perf_counter()
        cts, wit = self.bob.phase1(X, sizes, chunk=self.proof_batch)
        ct_s = time.perf_counter() - t
        if stats is not None:
            stats.update({"scores": T, "ciphertext_s": ct_s, "ciphertext_bytes_each": cts.bytes_each(),
                          "bob_stored_bytes_each": self.bob.stored_bytes_each()})
        return self._prove(cts.a, cts.b, wit, nonce, first, sizes, stats=stats)

    def _prove(self, a, b, wit, nonce, first, sizes=None, stats=None, bound_x=None, unsafe=False):
        """Proofs for ciphertexts (a, b) with witness ``wit`` (protocol.WitnessBatch).
        ``bound_x`` (default wit.x): the activations the stand-in binds.
        ``unsafe``: skip the honest prover's own checks (cheating-prover tests)."""
        T = int(a.shape[0])
        sizes = np.ones(T, dtype=np.int64) if sizes is None else PR.exact_int_array(
            sizes, 1, T, "decision sizes do not match the number of scores")
        if sizes.ndim != 1 or int(sizes.sum()) != T:
            raise ValueError("decision sizes do not match the number of scores")
        ctxs = query_contexts(self.pk_digest, self.model_id, self.layer_id, nonce, first, sizes)
        if len(ctxs) != T:
            raise ValueError("decision sizes do not match the number of scores")
        outs = np.concatenate([np.asarray(a), np.asarray(b)], axis=1)
        bound_x = wit.x if bound_x is None else bound_x
        mask_x = self.proof_params.mask_x
        chunks, rows = [], []
        for s in range(0, T, self.proof_batch):
            e = min(T, s + self.proof_batch)
            t0 = time.perf_counter()
            xs = [wit.x[i] for i in range(s, e)]
            tails = [self.rel.tail(wit.u[i], wit.R[i], wit.Rlow[i], wit.mu[i], wit.nu[i]) for i in range(s, e)]
            masks = [dproof.new_x_mask(self.key) for _ in range(s, e)] if mask_x else None
            pids = [poly_id(nonce, first + i) for i in range(s, e)]
            t1 = time.perf_counter()
            pairs = [self.standin.prover(bound_x[i], masks[i - s] if mask_x else None, pids[i - s])
                     for i in range(s, e)]
            dis = [p[0] for p in pairs]
            t2 = time.perf_counter()
            tp = {}
            proof, _, openings, _ = dproof.prove_deferred_run(
                self.key, ctxs[s:e], xs, tails, dis, Transcript(VERSION), outs=outs[s:e], x_masks=masks,
                params=self.proof_params, poly_ids=pids, backend=self.backend, timings=tp,
                check_witness=self.self_check, _unsafe=unsafe)
            t3 = time.perf_counter()
            chunks.append(ProofChunk([p[1] for p in pairs], proof, list(openings)))
            inner = sum(tp.values())
            rows.append({"Q": e - s, "pack_s": t1 - t0, "proof_s": inner, "proof_phases": tp,
                         "standin_s": (t2 - t1) + (t3 - t2 - inner),
                         "proof_bytes": proof.size_bytes(),
                         "standin_bytes": sum(self.standin.public_bytes(p[1]) for p in pairs)
                         + sum(self.standin.opening_bytes(o) for o in openings)})
        if stats is not None:
            stats["chunks"] = rows
        return Submission(nonce=nonce, first_index=int(first), sizes=sizes, a=np.asarray(a),
                          b=np.asarray(b), chunks=chunks)

    # ---- Phase 2 (second message)
    def evaluate(self, msg):
        """Evaluate Alice's garbled circuits (protocol.Bob.phase2): one circuit
        per ciphertext, ever, and only for decisions exactly as declared."""
        return self.bob.phase2(msg)

    def stored_bytes_each(self):
        return self.bob.stored_bytes_each()


# ---------------------------------------------------------------------- Alice
class AliceSession:
    """The auditor.  Verifies Bob's submissions and garbles ONLY for batches
    she accepted in this object.

    sk, pk           her keys (keys.keygen)
    model_id, layer_id   the identifiers she audits (bound into every proof)
    proof_params     HER proof.DeferredParams (never read from a proof)
    proof_batch      HER number of scores per proof
    standin          HER ActivationStandIn
    verify_backend   None (numpy) or "native" (C helper for the batching vectors)
    """

    def __init__(self, sk, pk, model_id, layer_id, proof_params=None, proof_batch=256, standin=None,
                 verify_backend=None, rng=None):
        _check_ids(model_id, layer_id)
        self.alice = PR.Alice(sk, pk, rng=rng)
        self.pk = pk
        self.pk_digest = self.alice.pk_digest
        self.model_id, self.layer_id = model_id, layer_id
        self.standin = standin or CommittedStandIn()
        self.proof_params = _proof_params(self.standin, proof_params)
        self.proof_batch = _proof_batch(proof_batch)
        self.verify_backend = verify_backend
        t = time.perf_counter()
        self.rel = build_relation(pk)                # HER relation, from HER key
        self.key = dproof.prepare(self.rel)
        self.prepare_s = time.perf_counter() - t
        self._nonces = {}        # nonce -> set of accepted query indices
        self._seen = set()       # names of all ciphertexts ever accepted (any nonce)
        self._verified = {}      # handle id -> _Entry
        self._pending = {}       # garbling session string -> protocol.AliceState
        # every check-and-mark of the tables above is atomic within the process (one lock;
        # the expensive verification runs outside it and the checks are repeated under it).
        # Keeping the tables across restarts is the application's job.
        self._lock = threading.Lock()

    @property
    def public_key(self):
        return self.pk

    def prove_key(self, w, params=None, backend=None, threads=1, timings=None):
        """Alice's one-time zero-knowledge proof that her public key is well
        formed (keyproof.prove_key), to publish with the key.  ``w``: the
        integer probe the key encrypts.  BobSession refuses a key without it."""
        return _keyproof.prove_key(self.alice.sk, self.pk, w, params=params, backend=backend,
                                   threads=threads, timings=timings)

    def new_nonce(self):
        """A fresh 16-byte nonce for an audit period.  Bob's submissions name
        it; Alice accepts every query index under it once."""
        nonce = self.alice.rand.bytes(NONCE_BYTES)
        with self._lock:
            if nonce in self._nonces:
                raise ProtocolError("nonce collision")
            self._nonces[nonce] = set()
        return nonce

    # ---- verification (no state change)
    def _verify(self, submission, backend, stats):
        t0 = time.perf_counter()
        try:
            sub = canon(submission)          # Bob's message: exact types, one fixed value per field
        except CanonError as exc:
            raise ProtocolError("submission is not a plain message: %s" % exc)
        if type(sub) is not Submission:
            raise ProtocolError("malformed submission")
        nonce, first, sizes, chunks = sub.nonce, sub.first_index, sub.sizes, sub.chunks
        if type(nonce) is not bytes or nonce not in self._nonces:
            raise ProtocolError("unknown nonce: not issued by this session")
        if type(first) is not int or not 0 <= first < MAX_INDEX:
            raise ProtocolError("malformed query index")
        a, b, ids = self.alice.check_ciphertext_arrays(sub.a, sub.b)     # names of what SHE holds
        T = int(a.shape[0])
        if T > MAX_SCORES or first + T > MAX_INDEX:
            raise ProtocolError("too many scores")
        if (type(sizes) is not np.ndarray or sizes.dtype != np.int64 or sizes.ndim != 1 or sizes.size < 1
                or bool((sizes < 1).any()) or bool((sizes > T).any()) or int(sizes.sum()) != T):
            raise ProtocolError("decision sizes do not match the ciphertexts")
        used = self._nonces[nonce]
        if any(i in used for i in range(first, first + T)):
            raise ProtocolError("replay: a query index was already accepted under this nonce")
        if any(cid in self._seen for cid in ids):
            raise ProtocolError("replay: a ciphertext was already accepted in this session")
        n_chunks = -(-T // self.proof_batch)
        if type(chunks) is not list or len(chunks) != n_chunks:
            raise ProtocolError("the submission must hold %d proof(s) for %d score(s)" % (n_chunks, T))
        ctxs = query_contexts(self.pk_digest, self.model_id, self.layer_id, nonce, first, sizes)
        outs = np.concatenate([a, b], axis=1)
        d, act_bits = self.pk.d, self.pk.params.act_bits
        t1 = time.perf_counter()
        claims, rows = [], []
        for j, ch in enumerate(chunks):
            s = j * self.proof_batch
            e = min(T, s + self.proof_batch)
            if (type(ch) is not ProofChunk or type(ch.bindings) is not list or len(ch.bindings) != e - s
                    or type(ch.openings) is not list or len(ch.openings) != e - s):
                raise ProtocolError("malformed proof chunk")
            tc = time.perf_counter()
            pids = [poly_id(nonce, first + i) for i in range(s, e)]
            vdis = [self.standin.verifier(ch.bindings[i - s], d, pids[i - s], act_bits) for i in range(s, e)]
            tv = {}
            claims += dproof.verify_deferred_run(
                self.key, ctxs[s:e], outs[s:e], ch.proof, vdis, ch.openings, Transcript(VERSION),
                params=self.proof_params, poly_ids=pids, backend=backend, timings=tv)
            total = time.perf_counter() - tc
            inner = sum(tv.values())
            rows.append({"Q": e - s, "verify_s": inner, "verify_phases": tv, "standin_s": total - inner})
        if stats is not None:
            stats.update({"scores": T, "receive_s": t1 - t0, "chunks": rows})
        return nonce, first, _Entry(a, b, ids, sizes, claims)

    def _verify_closed(self, submission, backend, stats):
        try:
            return self._verify(submission, backend, stats)
        except (ProtocolError, VerificationError):
            raise
        except Exception as exc:             # fail closed on anything a malformed message triggers
            raise VerificationError("malformed submission (%s)" % type(exc).__name__)

    def verify_only(self, submission, backend=None, stats=None):
        """Run every check of accept() WITHOUT accepting: nothing is recorded
        and nothing can be garbled afterwards (measurements, dry runs).
        Raises as accept(); returns the number of scores."""
        _, _, entry = self._verify_closed(submission, backend, stats)
        return len(entry.ids)

    # ---- Phase 1, Alice's side
    def accept(self, submission, stats=None):
        """Verify Bob's submission: the proof(s) of proof.py for the ciphertexts
        Alice received, under HER contexts (key digest, model, layer, nonce,
        query indices, decision layout), parameters and stand-in.  On success
        the ciphertexts are stored and a receipt is returned; garble() works
        only with such a receipt.  Raises ProtocolError (malformed message,
        unknown nonce, replay) or VerificationError (the proof or the
        discharge of an activation claim fails); the session is then
        unchanged."""
        nonce, first, entry = self._verify_closed(submission, self.verify_backend, stats)
        hid = self.alice.rand.bytes(16)
        T = len(entry.ids)
        with self._lock:                 # the replay checks again, and the marks, in one step
            used = self._nonces[nonce]
            if any(i in used for i in range(first, first + T)):
                raise ProtocolError("replay: a query index was already accepted under this nonce")
            if any(cid in self._seen for cid in entry.ids):
                raise ProtocolError("replay: a ciphertext was already accepted in this session")
            if hid in self._verified:
                raise ProtocolError("handle collision")
            used.update(range(first, first + T))
            self._seen.update(entry.ids)
            self._verified[hid] = entry
        return VerifiedBatch(hid, T, int(entry.sizes.size))

    def claims(self, handle):
        """The evaluation claims on the activation polynomials of an accepted
        batch (what a real proof of inference would have to discharge)."""
        return list(self._entry(handle).claims)

    def _entry(self, handle):
        hid = handle.handle_id if type(handle) is VerifiedBatch else None
        if type(hid) is not bytes or hid not in self._verified:
            raise ProtocolError("refusing to garble: no proof was verified in this session for this batch")
        return self._verified[hid]

    # ---- Phase 2, message 1
    def garble(self, handles, thresholds):
        """One garbled circuit per declared decision of the accepted batch(es).

        handles    : a receipt of accept(), or a list of receipts (one message
                     for all of them, in that order)
        thresholds : int scalar, or one int per score in that order; score i
                     is compared as  <w, x_i> >= thresholds[i]
        A batch is garbled once.  Returns the GarbledBatch (message 1)."""
        hs = [handles] if type(handles) is VerifiedBatch else handles
        if type(hs) not in (list, tuple) or len(hs) < 1:
            raise ProtocolError("refusing to garble: expected a receipt of accept()")
        with self._lock:                 # claim the batches atomically
            entries = [self._entry(h) for h in hs]
            if len({id(en) for en in entries}) != len(entries):
                raise ProtocolError("a batch is named twice")
            if any(en.state != "verified" for en in entries):
                raise ProtocolError("this batch was already garbled")
            for en in entries:
                en.state = "garbling"
        try:
            return self._garble_claimed(entries, thresholds)
        except BaseException:
            with self._lock:             # nothing was sent: the batches can be garbled again
                for en in entries:
                    if en.state == "garbling":
                        en.state = "verified"
            raise

    def _garble_claimed(self, entries, thresholds):
        if len(entries) == 1:
            a, b, ids, sizes = entries[0].a, entries[0].b, entries[0].ids, entries[0].sizes
        else:
            a = np.concatenate([en.a for en in entries])
            b = np.concatenate([en.b for en in entries])
            ids = [c for en in entries for c in en.ids]
            sizes = np.concatenate([en.sizes for en in entries])
        msg, state = self.alice.garble_checked(a, b, ids, thresholds, sizes)
        with self._lock:
            for en in entries:
                en.state = "garbled"
                en.a = en.b = None           # single use: the ciphertexts are not needed again
            self._pending[msg.session] = state
        return msg

    def garble_stats(self, msg):
        """Timing and carry statistics of a garbling that is not decoded yet."""
        sid = msg.session if type(msg) is PR.GarbledBatch else msg
        if type(sid) is not bytes or sid not in self._pending:
            raise ProtocolError("unknown garbling, or already decoded")
        return dict(self._pending[sid].stats)

    # ---- Phase 2, after Bob's reply
    def decode(self, msg, reply):
        """Decisions (n,) for the garbling ``msg`` (the GarbledBatch returned by
        garble, or its 16-byte session string): 1 = some score of the decision
        reached its threshold, 0 = none did, -1 = Bob aborted or returned an
        invalid label.  A garbling is decoded once."""
        sid = msg.session if type(msg) is PR.GarbledBatch else msg
        with self._lock:
            state = self._pending.pop(sid, None) if type(sid) is bytes else None
        if state is None:
            raise ProtocolError("unknown garbling, or already decoded")
        return self.alice.decode(state, reply)


def standin_bytes(standin, submission):
    """Bytes of the stand-in for the proof of inference in a submission
    (bindings and openings); not part of the route's own cost."""
    return sum(standin.public_bytes(p) for ch in submission.chunks for p in ch.bindings) \
        + sum(standin.opening_bytes(o) for ch in submission.chunks for o in ch.openings)
