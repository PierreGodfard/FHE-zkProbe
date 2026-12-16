"""Deferred comparison: the encryption and garbled-circuit layer (see docs/DEFERRED.md).

    Phase 0  Alice   keys.keygen(w)                      -> PublicKey (published once)
                     keyproof.prove_key(sk, pk, w)       -> the proof that the key is well formed
             Bob     Bob(pk, key_proof, expected_params) -> verifies it; no proof, no Bob
    Phase 1  Bob     Bob.phase1(X)                       -> one packed ciphertext per score
    Phase 2  Alice   (garbles)                           -> GarbledBatch        (message 1)
             Bob     Bob.phase2(msg)                     -> BobReply            (message 2)
             Alice   Alice.decode(state, reply)          -> one bit per decision

THIS MODULE DOES NOT PRODUCE OR VERIFY BOB'S PROOF that a ciphertext has the
form of relation.py with bit masks and the bound activations.  Without that
proof NOTHING here stops Bob from choosing the score (tests/test_deferred.py
shows the forgery).  The two parties therefore talk through session.py:

    session.BobSession.phase1     ciphertexts + the proof of proof.py
    session.AliceSession.accept   verifies the proof on the ciphertexts SHE received
    session.AliceSession.garble   garbles ONLY for a batch she accepted

Alice.garble_unverified below garbles for any ciphertext, with no proof.  It
is there for the tests of this layer and for the forgery demonstrations; a
deployment never calls it.

All arithmetic is numpy; Bob's linear step also runs on CuPy (xp=cupy).
"""
import hashlib
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from ..canon import canon, CanonError
from ..field import P, add, sub, mul, from_int, to_np
from . import gc
from . import keyproof as _keyproof
from .keys import (WIRES, CHUNKS, CHUNK_BITS, C, SLOTS, DELTA, AUTH_GUARD, MASK32, CHUNK_MASK,
                   U64, EncParams, LimbMatrix, bounds, dot_small_right, receive_public_key)
from .relation import MU_BITS, NU_BITS

LABEL_BYTES = 16
CT_ID_BYTES = 32


class ProtocolError(Exception):
    """A message is malformed or a party refuses to continue."""


# ------------------------------------------------------------------ randomness
class Rand:
    """Random bits from os.urandom (default) or from a numpy Generator (tests)."""

    def __init__(self, rng=None):
        self.rng = rng

    def bytes(self, k):
        return os.urandom(k) if self.rng is None else self.rng.bytes(k)

    def bits(self, shape):
        count = int(np.prod(shape))
        raw = np.frombuffer(self.bytes((count + 7) // 8), dtype=np.uint8)
        return np.unpackbits(raw)[:count].reshape(shape)

    def words(self, shape, bits=32):
        """Uniform integers in [0, 2^bits), bits <= 32, as uint64."""
        count = int(np.prod(shape))
        w = np.frombuffer(self.bytes(4 * count), dtype="<u4").astype(U64).reshape(shape)
        return w & U64((1 << bits) - 1)

    def below_delta(self, shape):
        """Uniform integers in [0, DELTA) = [0, 2^32 - 1): rejection of 2^32 - 1."""
        w = self.words(shape, 32)
        bad = w == U64(MASK32)
        while bool(bad.any()):
            w[bad] = self.words((int(bad.sum()),), 32)
            bad = w == U64(MASK32)
        return w


def _bits_of(v, nbits):
    """uint64 array (...,) -> uint8 bits (..., nbits), least significant first."""
    return ((v[..., None] >> np.arange(nbits, dtype=U64)) & U64(1)).astype(np.uint8)


# -------------------------------------------------------------------- messages
def exact_int_array(v, lo, hi, what, err=ValueError):
    """int64 copy of ``v`` whose entries are integers in [lo, hi], checked
    BEFORE any narrowing: integer arrays by their Python-integer extrema in
    the source dtype (a uint64 2^64 - 1 is refused, never read as -1); float
    arrays only if every entry is finite and integral (1.9 is refused, never
    truncated to 1); bool, object and other dtypes are refused.  Raises
    ``err``.  A scalar gives a 0-d array."""
    a = np.asarray(v)
    kind = a.dtype.kind
    if kind == "f":
        if a.size and not bool(np.isfinite(a).all() and (a == np.floor(a)).all()):
            raise err("%s: non-integral or non-finite value" % what)
    elif kind not in "iu":
        raise err("%s: an integer array is required" % what)
    if a.size and (int(a.min()) < lo or int(a.max()) > hi):
        raise err("%s out of range" % what)
    return a.astype(np.int64)


def ciphertext_ids(pk_digest, a, b):
    """32-byte identifier of each ciphertext (hash of the key digest and the ciphertext)."""
    a = np.ascontiguousarray(to_np(a)).astype("<u8")
    b = np.ascontiguousarray(to_np(b)).astype("<u8")
    out = []
    for i in range(a.shape[0]):
        h = hashlib.sha256(b"zkprobe/deferred/ct/v1")
        h.update(pk_digest)
        h.update(a[i].tobytes())
        h.update(b[i].tobytes())
        out.append(h.digest())
    return out


@dataclass
class CiphertextBatch:
    """Bob's Phase-1 output for T scores: a (T, n), b (T, 1 + C), all in F_p."""
    a: object
    b: object
    ids: list

    def __len__(self):
        return int(self.a.shape[0])

    def bytes_each(self):
        return 8 * (int(self.a.shape[1]) + int(self.b.shape[1]))

    def take(self, sel):
        sel = np.asarray(sel)
        return CiphertextBatch(self.a[sel], self.b[sel], [self.ids[int(i)] for i in sel])


@dataclass
class WitnessBatch:
    """Bob's witness of the relation for T scores (input of the proof)."""
    x: object       # int64 (T, d)
    u: object       # uint8 (T, m)
    R: object       # uint8 (T, 32)
    Rlow: object    # uint8 (T, 32)
    mu: object      # uint8 (T, C, 30)
    nu: object      # uint8 (T, C, 32)

    def one(self, i):
        return self.x[i], self.u[i], self.R[i], self.Rlow[i], self.mu[i], self.nu[i]


@dataclass
class GarbledBatch:
    """Alice's Phase-2 message."""
    session: bytes
    ct_ids: list          # the N ciphertexts, in circuit order
    sizes: object         # int64 (n_decisions,): comparisons per decision (consecutive)
    rows: object          # uint64 (N, 32, 2, 2)   translation tables
    T0: object            # uint64 (N, 2)          first borrow gate (one row)
    TG: object            # uint64 (N, 30, 2)      half-gate rows
    TE: object            # uint64 (N, 30, 2)
    tree_TG: object       # uint64 (n_tree_gates, 2)
    tree_TE: object
    out_hashes: object    # uint64 (n_decisions, 2, 4): full SHA-256 output commitments, sorted

    def payload_bytes(self):
        """Garbled material only (session, tables, output commitments):
        2000 N + 32 (N - g) + 64 g + 16 bytes for N scores in g decisions."""
        words = sum(int(np.asarray(v).size) for v in
                    (self.rows, self.T0, self.TG, self.TE, self.tree_TG, self.tree_TE, self.out_hashes))
        return len(self.session) + 8 * words

    def reference_bytes(self):
        """Naming the ciphertexts (32-byte ids) and the group sizes; an index
        into a shared log would do instead of the ids."""
        return CT_ID_BYTES * len(self.ct_ids) + 4 * int(np.asarray(self.sizes).size)


@dataclass
class BobReply:
    labels: object        # uint64 (n_decisions, 2); zeros where aborted
    ok: object            # bool (n_decisions,): False = Bob aborted this decision

    def payload_bytes(self):
        """Packed logical size: 16 B per decision and one abort bit each."""
        n = int(np.asarray(self.ok).size)
        return LABEL_BYTES * n + (n + 7) // 8


@dataclass
class AliceState:
    """What Alice keeps between her message and Bob's reply (single use)."""
    root0: object
    delta: object
    n_decisions: int
    stats: dict = field(default_factory=dict)
    used: bool = False


# ------------------------------------------------------------------------ Bob
class Bob:
    """The model owner.  Holds the public key and, per ciphertext, the mask
    bits he must keep until Phase 2: r (32 bits) and the 128 pads mu_k.

    BOB REFUSES A PUBLIC KEY WITHOUT A VERIFIED PROOF OF ITS FORM.  His privacy
    rests on the key being exactly as keys.py prescribes (docs/DEFERRED.md
    7.4): with a malformed key Alice reads his scores.  The constructor runs
    keyproof.verify_key and keeps the canonical copy it returns.

    pk               Alice's public key
    key_proof        her keyproof.KeyProof for it (REQUIRED)
    expected_params  the keys.EncParams Bob agreed to (REQUIRED: n and m decide
                     how well the re-randomiser hides his activations)
    key_proof_params Bob's keyproof.KeyProofParams (default: the module's)
    expected_d       his activation dimension (checked if given)
    key_proof_backend  None / "native" / "gpu": backend of verify_key
    Raises VerificationError if the key or its proof is refused.

    self.bounds are the public worst-case bounds of keys.bounds with the noise
    figures replaced by what the key proof establishes against a cheating
    Alice (keyproof.proven_bounds: errors up to 32, not key generation's
    clipping bound of 20)."""

    def __init__(self, pk, key_proof, expected_params, key_proof_params=None, expected_d=None,
                 rng=None, xp=np, key_proof_backend=None):
        if type(expected_params) is not EncParams:
            raise ValueError("expected_params (keys.EncParams) is required")
        # the key comes from Alice: canonical copy, masks re-derived from the seed, checks, PROOF
        pk = _keyproof.verify_key(pk, key_proof, expected_params, params=key_proof_params,
                                  expected_d=expected_d, backend=key_proof_backend)
        self._setup(pk, rng, xp, _keyproof.proven_bounds(pk.d, pk.params, key_proof_params))

    @classmethod
    def _without_key_proof(cls, pk, expected_params=None, rng=None, xp=np):
        """TESTS ONLY: a Bob for a public key WITHOUT a proof of its form
        (keys.receive_public_key alone: types, shapes, canonical values).
        For keys that cannot have a proof (worst-case error tests) and for the
        demonstration of what a malformed key reveals.  Raises ValueError."""
        self = object.__new__(cls)
        self._setup(receive_public_key(pk, expected_params), rng, xp, None)
        return self

    def _setup(self, pk, rng, xp, proven):
        self.pk = pk
        self.xp = xp
        self.rand = Rand(rng)
        self.pk_digest = pk.digest()
        self.key_proven = proven is not None
        self.bounds = bounds(pk.d, pk.params)
        if proven is not None:               # what holds for ANY key that passes the proof
            if not (proven["noise_ok"] and proven["score_ok"]) or proven["score_max"] != self.bounds["score_max"]:
                raise ValueError("proven bounds do not fit the comparison")
            self.bounds.update(noise_max=proven["noise_max"], error_bound=proven["error_bound"])
        self._limbs = None
        self._field = None       # uint64 matrices on the GPU (kernel path)
        self.kernel_rows = 4     # on the GPU: batches up to this size use kernels.matvec_t
        self.store = {}          # ct id -> (r uint64 scalar, mu uint32 (C,)); dropped once used
        self.group = {}          # ct id -> (group number, position in the group, group size)
        self.n_groups = 0
        self.used = set()        # ct ids for which a garbled circuit was evaluated (replay record, kept)
        # check-and-mark of self.used / self.store is atomic within the process.  Persisting
        # self.used across restarts (before a reply is released) is the application's job.
        self._lock = threading.Lock()

    def _matrices(self):
        if self._limbs is None:
            xp = self.xp
            self._limbs = (LimbMatrix(xp.asarray(self.pk.masks())),
                           LimbMatrix(xp.asarray(np.asarray(self.pk.bodies))))
        return self._limbs

    def _linear(self, W):
        """W (T, d + m + 32) small integers -> (W @ masks, W @ bodies) mod p, on the host.
        numpy: float64 BLAS on 32-bit limbs (exact, see keys.LimbMatrix).
        CuPy: the same for batches; for a few scores the exact field kernel
        zkprobe/cuda kernels.matvec_t (one launch per matrix, no limb products)."""
        xp = self.xp
        if xp is not np and W.shape[0] <= self.kernel_rows:
            from ..cuda import kernels
            if self._field is None:
                self._field = (xp.asarray(self.pk.masks()), xp.asarray(np.asarray(self.pk.bodies)))
            Ag, Bg = self._field
            a = np.empty((W.shape[0], self.pk.n), dtype=U64)
            b = np.empty((W.shape[0], SLOTS), dtype=U64)
            for i in range(W.shape[0]):
                xf = from_int(xp.asarray(W[i]))
                a[i] = to_np(kernels.matvec_t(Ag, xf))
                b[i] = to_np(kernels.matvec_t(Bg, xf))
            return a, b
        LA, LB = self._matrices()
        Wd = xp.asarray(W)
        return to_np(LA.dot(Wd)), to_np(LB.dot(Wd))

    # ---- Phase 1 (non-interactive, at inference time)
    def phase1(self, X, sizes=None, chunk=512, keep_witness=True):
        """One packed ciphertext per row of X (T, d) (signed activations).
        Returns (CiphertextBatch, WitnessBatch or None) and records (r, mu).

        ``sizes`` declares the DECISIONS these scores belong to (consecutive
        rows; default: one decision per score).  In Phase 2 Bob evaluates a
        circuit only if it covers exactly one declared decision: Alice cannot
        ask for the bit of a single token of an any-token decision."""
        pk = self.pk
        xp = self.xp
        xb = self.bounds["x_bound"]
        X = exact_int_array(X, -xb, xb - 1, "activations out of range or of the wrong length")
        if X.ndim == 1:
            X = X[None, :]
        if X.ndim != 2:
            raise ValueError("activations out of range or of the wrong length")
        T, d = X.shape
        if T < 1:
            raise ValueError("no scores")
        sizes = np.ones(T, dtype=np.int64) if sizes is None else exact_int_array(
            sizes, 1, T, "decision sizes do not match the number of scores")
        if sizes.ndim != 1 or int(sizes.sum()) != T:
            raise ValueError("decision sizes do not match the number of scores")
        if d != pk.d:
            raise ValueError("activations out of range or of the wrong length")
        m = pk.m
        rd = self.rand
        u = rd.bits((T, m))
        r = rd.words((T,), 32)
        rlow = rd.below_delta((T,))
        mu = rd.words((T, C), CHUNK_BITS)
        nu = rd.below_delta((T, C))
        R = _bits_of(r, WIRES)
        a_out = np.empty((T, pk.n), dtype=U64)
        b_out = np.empty((T, SLOTS), dtype=U64)
        for s in range(0, T, chunk):
            W = np.concatenate([X[s:s + chunk], u[s:s + chunk].astype(np.int64),
                                R[s:s + chunk].astype(np.int64)], axis=1)
            a_out[s:s + chunk], b_out[s:s + chunk] = self._linear(W)
        # masks: slot 0 gets DELTA * r + rlow, slot k gets 4 * DELTA * mu_k + nu_k
        b_out[:, 0] = add(b_out[:, 0], add(mul(r, U64(DELTA)), rlow))
        b_out[:, 1:] = add(b_out[:, 1:], add(mul(mu * U64(AUTH_GUARD), U64(DELTA)), nu))
        ids = ciphertext_ids(self.pk_digest, a_out, b_out)
        gpos = np.arange(T) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        gsize = np.repeat(sizes, sizes)
        with self._lock:
            gnum = np.repeat(np.arange(sizes.size), sizes) + self.n_groups
            self.n_groups += int(sizes.size)
            for i, cid in enumerate(ids):
                if cid in self.store or cid in self.used:
                    raise ValueError("ciphertext name collision")
                self.store[cid] = (int(r[i]), mu[i].astype(np.uint32))
                self.group[cid] = (int(gnum[i]), int(gpos[i]), int(gsize[i]))
        wit = None
        if keep_witness:
            wit = WitnessBatch(x=X, u=u, R=R, Rlow=_bits_of(rlow, WIRES),
                               mu=_bits_of(mu, MU_BITS), nu=_bits_of(nu, NU_BITS))
        return CiphertextBatch(a_out, b_out, ids), wit

    def stored_bytes_each(self):
        """PACKED logical size of the secret state per ciphertext until Phase
        2: r (4 B) and the 128 pads of 30 bits (480 B) = 484 B.  A PRF seed
        per ciphertext would do instead.  What this implementation actually
        holds is larger: held_bytes_each()."""
        return 4 + (C * CHUNK_BITS + 7) // 8

    @staticmethod
    def held_bytes_each():
        """Array and key bytes this implementation holds per pending
        ciphertext (Python object overhead not counted): r as an 8-byte
        integer, mu as uint32 (C,) = 512 B, the 32-byte name (key of two
        dicts) and the group record (3 integers): 8 + 512 + 32 + 24 = 576 B.
        After Phase 2 only the 32-byte name stays (replay record)."""
        return 8 + 4 * C + CT_ID_BYTES + 3 * 8

    # ---- Phase 2 (second message)
    def phase2(self, msg):
        """Evaluate Alice's garbled circuits.  Refuses (ProtocolError, nothing
        evaluated) if the message is malformed, names an unknown ciphertext, or
        names a ciphertext for which a circuit was already evaluated: ONE
        garbled circuit per ciphertext, ever."""
        try:
            msg = canon(msg)             # Alice's message: exact types, one fixed value per field
        except CanonError as exc:
            raise ProtocolError("garbled batch is not a plain message: %s" % exc)
        if type(msg) is not GarbledBatch:
            raise ProtocolError("malformed garbled batch")
        arrays = (msg.rows, msg.T0, msg.TG, msg.TE, msg.tree_TG, msg.tree_TE, msg.out_hashes)
        sizes = msg.sizes
        if (type(msg.session) is not bytes or len(msg.session) != 16 or type(msg.ct_ids) is not list
                or type(sizes) is not np.ndarray or sizes.dtype != np.int64 or sizes.ndim != 1
                or any(type(v) is not np.ndarray or v.dtype != U64 for v in arrays)):
            raise ProtocolError("malformed garbled batch")
        N = len(msg.ct_ids)
        nd = int(sizes.size)
        if (nd < 1 or N < 1 or bool((sizes < 1).any()) or bool((sizes > N).any()) or int(sizes.sum()) != N
                or msg.rows.shape != (N, WIRES, 2, 2) or msg.T0.shape != (N, 2)
                or msg.TG.shape != (N, WIRES - 2, 2) or msg.TE.shape != (N, WIRES - 2, 2)
                or msg.tree_TG.shape != (N - nd, 2) or msg.tree_TE.shape != (N - nd, 2)
                or msg.out_hashes.shape != (nd, 2, gc.OUT_WORDS)):
            raise ProtocolError("malformed garbled batch")
        ids = msg.ct_ids
        if any(type(c) is not bytes or len(c) != CT_ID_BYTES for c in ids):
            raise ProtocolError("malformed ciphertext name")
        if len(set(ids)) != N:
            raise ProtocolError("a ciphertext is named twice in one batch")
        with self._lock:                         # check and mark atomically
            for cid in ids:
                if cid in self.used:
                    raise ProtocolError("a garbled circuit was already evaluated for this ciphertext")
                if cid not in self.store:
                    raise ProtocolError("unknown ciphertext")
            pos = 0
            for size in sizes.tolist():          # each circuit = exactly one declared decision
                g0 = self.group[ids[pos]]
                if g0[1] != 0 or g0[2] != size or any(
                        self.group[ids[pos + j]] != (g0[0], j, size) for j in range(size)):
                    raise ProtocolError("a circuit does not cover exactly one declared decision")
                pos += size
            self.used.update(ids)                # before anything is evaluated
            # the masks are needed once: take them out of the store (the replay record stays in used)
            mu = np.stack([self.store.pop(cid)[1] for cid in ids]).astype(U64)    # (N, C)
            for cid in ids:
                self.group.pop(cid, None)
        M = ((U64(1 << CHUNK_BITS) - mu) & U64(CHUNK_MASK)).reshape(N, WIRES, CHUNKS)
        idx = np.arange(N, dtype=U64)
        session = msg.session
        X = gc.translate_eval(session, msg.rows, M, idx)
        leaf = gc.eval_compare(session, X, msg.T0, msg.TG, msg.TE, idx)
        root = gc.eval_tree(session, leaf, msg.tree_TG, msg.tree_TE, sizes)
        ok = gc.output_check(session, root, msg.out_hashes, np.arange(nd, dtype=U64))
        labels = np.where(ok[:, None], root, U64(0))
        return BobReply(labels=labels, ok=ok)

    def forget(self, ids):
        """Drop the stored masks of ciphertexts that will never be queried.
        They are recorded as used: a later garbled circuit for them is refused
        as a replay, not as an unknown ciphertext.  (phase2 drops the masks of
        the ciphertexts it evaluated by itself.)"""
        with self._lock:
            for cid in ids:
                if self.store.pop(cid, None) is not None:
                    self.used.add(cid)
                self.group.pop(cid, None)


# ---------------------------------------------------------------------- Alice
class Alice:
    """The auditor.  Holds the secret key (S, D)."""

    def __init__(self, sk, pk, rng=None):
        self.sk = sk
        self.pk = pk
        self.rand = Rand(rng)
        self.pk_digest = pk.digest()
        self.bounds = bounds(pk.d, pk.params)

    def phases(self, cts):
        """b - a S for every slot: uint64 (N, 1 + C).  Internal: ``cts`` must be
        a canonical, size-checked batch (check_ciphertext_arrays)."""
        return sub(np.asarray(cts.b), dot_small_right(np.asarray(cts.a), self.sk.S))

    def decode_slots(self, cts, thresholds):
        """Alice's garbler input u_A (N,) and her wire keys K0, K1 (N, 32, 4).
        Also returns the carries she observes in the authentication slots.
        Internal: called by garble_checked() on the canonical batch.

        What she reads besides the payloads (docs/DEFERRED.md 7.2): in slot k
        the integer 4 DELTA h + 2 DELTA + nu + eta (h = R_t D_c + mu_k < 2^31)
        is reduced modulo p j = [h >= 2^30] times, so v = 4 y + 2 + carry
        with carry = floor((nu + eta - j) / DELTA): the observation is
        l = nu + eta - j, and j depends on R_t (given y and D_c, j = R_t [y <
        D_c]).  The payload y is uniform before l is seen but NOT independent
        of l (j depends on y); keys.leakage_bounds bounds what the low parts
        tell her about (x, u, R) GIVEN the payloads and the key, not jointly
        with her other observations.  Slot 0 likewise carries the quotient of
        the reduction of DELTA (G s + r)."""
        G = self.pk.params.guard
        ph = self.phases(cts)
        t = np.clip(np.asarray(thresholds, dtype=np.int64), -self.bounds["t_max"], self.bounds["t_max"])
        z = (ph[:, 0] // U64(DELTA)) & U64(MASK32)
        uA = ((z.astype(np.int64) - G * t + G // 2) & np.int64(MASK32)).astype(U64)
        v = (add(ph[:, 1:], U64(2 * DELTA)) // U64(DELTA)) & U64(MASK32)
        low2 = (v & U64(3)).astype(np.int64)
        if bool((low2 == 0).any()):
            # impossible for a ciphertext that satisfies the proven relation under an honest key
            raise ProtocolError("authentication slot outside the decodable range")
        y = (v >> U64(2)) & U64(CHUNK_MASK)
        K0 = ((U64(1 << CHUNK_BITS) - y) & U64(CHUNK_MASK)).reshape(-1, WIRES, CHUNKS)
        K1 = (K0 + np.asarray(self.sk.D, dtype=U64)[None, None, :]) & U64(CHUNK_MASK)
        return uA, K0, K1, low2 - 2

    # ---- Phase 2, message 1
    def check_ciphertext_arrays(self, a, b):
        """Shape / range checks for ciphertext arrays that are ALREADY canonical
        copies owned by Alice (zkprobe/canon.py), and the NAMES of the
        ciphertexts, computed by her from what she holds (never taken from
        Bob).  Returns (a, b, ids); raises ProtocolError.  No proof is
        checked here."""
        if (type(a) is not np.ndarray or type(b) is not np.ndarray or a.dtype != U64 or b.dtype != U64
                or a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != self.pk.n or b.shape != (a.shape[0], SLOTS)
                or bool((a >= U64(P)).any()) or bool((b >= U64(P)).any())):
            raise ProtocolError("malformed ciphertext batch")
        ids = ciphertext_ids(self.pk_digest, a, b)       # Alice names what SHE holds
        if len(set(ids)) != len(ids):
            raise ProtocolError("the same ciphertext appears twice")
        return a, b, ids

    def garble_checked(self, a, b, ids, thresholds, sizes=None):
        """Garble one circuit per decision for ciphertexts (a, b, ids) that came
        out of check_ciphertext_arrays.

        NO PROOF IS CHECKED HERE.  The only caller outside the tests is
        session.AliceSession.garble, which passes the copy of a batch whose
        proof Alice verified herself.

        thresholds : int (N,) or scalar; comparison i tests  <w, x_i> >= thresholds[i]
        sizes      : comparisons per decision (consecutive); default: one each.
                     A decision over several comparisons is their OR.
        Returns (GarbledBatch, AliceState)."""
        N = int(a.shape[0])
        sizes = np.ones(N, dtype=np.int64) if sizes is None else exact_int_array(
            sizes, 1, N, "group sizes do not match the ciphertexts", ProtocolError)
        if sizes.ndim != 1 or int(sizes.sum()) != N:
            raise ProtocolError("group sizes do not match the ciphertexts")
        # thresholds: exact integers (any magnitude below 2^63; decode_slots clamps to +-t_max)
        thresholds = exact_int_array(thresholds, -(1 << 63) + 1, (1 << 63) - 1, "thresholds", ProtocolError)
        try:
            thresholds = np.broadcast_to(thresholds, (N,))
        except ValueError:
            raise ProtocolError("thresholds do not match the ciphertexts")
        t0 = time.perf_counter()
        uA, K0, K1, carries = self.decode_slots(CiphertextBatch(a, b, ids), thresholds)
        t1 = time.perf_counter()
        h0 = gc.HASH_CALLS[0]
        rb = self.rand.bytes
        session = rb(16)
        delta = gc.random_offset(rb)
        X0 = gc.random_labels(rb, (N, WIRES))
        idx = np.arange(N, dtype=U64)
        rows = gc.translate_garble(session, delta, K0, K1, X0, idx)
        T0, TG, TE, msb0 = gc.garble_compare(session, delta, X0, uA, idx)
        tTG, tTE, root0 = gc.garble_tree(session, delta, msb0, sizes)
        hashes = gc.output_hashes(session, delta, root0, np.arange(sizes.size, dtype=U64))
        t2 = time.perf_counter()
        msg = GarbledBatch(session=session, ct_ids=list(ids), sizes=sizes, rows=rows, T0=T0, TG=TG, TE=TE,
                           tree_TG=tTG, tree_TE=tTE, out_hashes=hashes)
        stats = {"decrypt_s": t1 - t0, "garble_s": t2 - t1, "hashes": gc.HASH_CALLS[0] - h0,
                 "auth_slots": int(carries.size), "auth_carries": int((carries != 0).sum()),
                 "auth_carries_pos": int((carries > 0).sum()), "auth_carries_neg": int((carries < 0).sum())}
        return msg, AliceState(root0=root0, delta=delta, n_decisions=int(sizes.size), stats=stats)

    def garble_unverified(self, cts, thresholds, sizes=None):
        """TESTS AND FORGERY DEMONSTRATIONS ONLY: garble for a ciphertext batch
        with NO proof that the ciphertexts are well formed.  With unproven
        ciphertexts Bob chooses the bit (tests/test_deferred.py).  The two
        parties use session.AliceSession.accept / garble instead.
        Returns (GarbledBatch, AliceState)."""
        tc = time.perf_counter()
        try:
            cts = canon(cts)
        except CanonError as exc:
            raise ProtocolError("ciphertext batch is not a plain message: %s" % exc)
        if type(cts) is not CiphertextBatch:
            raise ProtocolError("malformed ciphertext batch")
        tid = time.perf_counter()
        a, b, ids = self.check_ciphertext_arrays(cts.a, cts.b)
        t0 = time.perf_counter()
        msg, state = self.garble_checked(a, b, ids, thresholds, sizes)
        state.stats.update({"canon_s": tid - tc, "ids_s": t0 - tid})
        return msg, state

    # ---- Phase 2, after Bob's reply
    def decode(self, state, reply):
        """Decisions (n,): 1 = some score of the decision reached its threshold,
        0 = none did, -1 = Bob aborted or returned an invalid label."""
        if state.used:
            raise ProtocolError("this garbling was already decoded")
        state.used = True
        n = state.n_decisions
        try:
            reply = canon(reply)         # Bob's reply: exact types, one fixed value per field
        except CanonError:
            return np.full(n, -1, dtype=np.int64)
        if type(reply) is not BobReply:
            return np.full(n, -1, dtype=np.int64)
        labels, ok = reply.labels, reply.ok
        if (type(labels) is not np.ndarray or type(ok) is not np.ndarray or labels.dtype != U64
                or ok.dtype != np.bool_ or labels.shape != (n, 2) or ok.shape != (n,)):
            return np.full(n, -1, dtype=np.int64)
        is0 = (labels == state.root0).all(axis=1) & ok       # AND of the msb's is 0: something fired
        is1 = (labels == (state.root0 ^ state.delta)).all(axis=1) & ok
        return np.where(is0, 1, np.where(is1, 0, -1)).astype(np.int64)


# ----------------------------------------------------------------- references
def plain_decisions(scores, thresholds, sizes=None):
    """The rule in the clear: OR over each group of [score >= threshold]."""
    scores = np.asarray(scores, dtype=np.int64)
    fired = scores >= np.broadcast_to(np.asarray(thresholds, dtype=np.int64), scores.shape)
    if sizes is None:
        return fired.astype(np.int64)
    off = np.r_[0, np.cumsum(sizes)]
    return np.array([int(fired[off[i]:off[i + 1]].any()) for i in range(len(sizes))], dtype=np.int64)


def slot_noise(sk, pk, wit):
    """Exact noise of every slot of every ciphertext (needs the kept key
    errors and Bob's witness: test / statistics only).  int64 (T, 1 + C)."""
    if sk.errors is None:
        raise ValueError("keygen(..., keep_errors=True) is required")
    W = np.concatenate([wit.x, wit.u.astype(np.int64), wit.R.astype(np.int64)], axis=1)
    # float64 BLAS; exact because every partial sum is below 2^53 in magnitude
    if float(np.abs(W).sum(axis=1).max()) * float(np.abs(sk.errors).max()) >= float(1 << 53):
        return W @ sk.errors
    return np.rint(W.astype(np.float64) @ sk.errors.astype(np.float64)).astype(np.int64)


def auth_shifts(sk, pk, wit):
    """The exact shift H_k = eta_k - j_k that Alice's observation l_k = nu_k +
    H_k carries in every authentication slot (test / statistics only: needs
    the kept key errors and Bob's witness).  int64 (T, C)."""
    eta = slot_noise(sk, pk, wit)[:, 1:]
    mu = (wit.mu.astype(np.int64) << np.arange(MU_BITS, dtype=np.int64)).sum(axis=-1)       # (T, C)
    Rt = np.repeat(wit.R.astype(np.int64), CHUNKS, axis=1)                                     # (T, C)
    Dc = np.tile(np.asarray(sk.D, dtype=np.int64), WIRES)[None, :]
    j = ((Rt * Dc + mu) >= (1 << CHUNK_BITS)).astype(np.int64)
    return eta - j


def shift_leak_bits(H):
    """Exact I(H ; H + nu) in bits, nu uniform on [0, DELTA), for the empirical
    distribution of the integer samples H (one slot, the samples drawn from
    whatever prior produced them): sum_i H_b(F(i)) / DELTA over the span of H.
    A plug-in figure for that prior, not a bound over priors.

    The formula is exact only when max(H) - min(H) <= DELTA (the two edges
    of the convolution do not overlap; the same span condition as
    keys.leakage_bounds): a nonempty integer array violating it is refused
    (ValueError), as are non-integer arrays.  Extremes are checked on the
    source dtype before any conversion."""
    H = np.asarray(H)
    if H.dtype.kind not in "iu" or H.size == 0:
        raise ValueError("shift_leak_bits: a nonempty integer array is required")
    lo, hi = int(H.min()), int(H.max())
    if hi - lo > DELTA:
        raise ValueError("shift_leak_bits: span max - min exceeds DELTA, the formula does not apply")
    if hi == lo:
        return 0.0
    if hi < (1 << 63):
        H = np.sort(H.reshape(-1).astype(np.int64))
    else:                                                    # uint64 beyond int64: shift exactly first
        H = np.sort((H.reshape(-1) - np.uint64(lo)).astype(np.int64))
    vals, counts = np.unique(H, return_counts=True)
    F = np.cumsum(counts)[:-1] / H.size                      # F(i) = P(H <= i), constant on [vals[k], vals[k+1])
    run = np.diff(vals).astype(np.float64)
    hb = -(F * np.log2(F) + (1 - F) * np.log2(1 - F))
    return float((run * hb).sum() / DELTA)


def run_unverified(alice, bob, cts, thresholds, sizes=None):
    """Phase 2 end to end (both messages) for ciphertexts WITHOUT a proof:
    tests of this layer only.  Returns (decisions, msg, reply, state)."""
    msg, state = alice.garble_unverified(cts, thresholds, sizes)
    reply = bob.phase2(msg)
    return alice.decode(state, reply), msg, reply, state
