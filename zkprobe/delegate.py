"""Delegation of the probe verifier's O(d*n) work  c~(r)  to the prover.

In probe.py Alice recomputes c[i] = sum_k gamma^k A[i,k] + gamma^n b[i] and
c~(r) herself (O(d*n) field multiplications per proof).  Here the PUBLIC
matrix M = [A | b] is committed ONCE (Ligero commitment of pcs/ligero.py) and
Bob supplies c~(r) = eq(r)^T M g, g_k = gamma^k, with an opening.

Layout.  Table index = k * D + i  (D = d padded, k < N1 = (n + 1) padded,
zero padding), entry M[i, k].  The Ligero matrix has R = 2^m1 rows = HIGH
bits of the table index and K = 2^m2 columns = LOW bits.  We require
m1 <= log2(N1), so row index = the m1 high bits kh of k, and column index
= (kl, i) with k = kh * 2^s + kl, s = log2(N1) - m1.  Because gamma^k is a
tensor in the bits of k,
    value = w_row^T Mat w_col,   w_row[kh] = gamma^(kh * 2^s),
                                 w_col[kl * D + i] = gamma^kl * eq(r, i)
(the weights on padded entries are irrelevant: the table is 0 there).

Opening (non-ZK, M is public): u = w_row^T Mat, u_prox = rho^T Mat, t opened
encoded columns with Merkle paths; exactly ligero.open with the row weights
eq(r_hi) replaced by w_row and the column weights eq(r_lo) by w_col.

Orientations (t = queries, field mults, bytes; E element = 16 bytes):
  * m1 = log2(N1)  ("u = c"): u is the vector c itself (length D).
      proof ~ 32*D + 8*t*N1 bytes; verifier ~ 4*t*N1 mults + RS-encoding of
      2 E-rows of length D (NTT size 4*D) + O(D).
  * transposed (rows = i, weights eq(r) on the commitment side, verifier
      applies g in O(n)): proof ~ 32*N1 + 8*t*D bytes, verifier ~ 4*t*D
      mults.  Worse whenever D > N1 (our case); NOT implemented.
  * smaller m1 (default: default_m1(), R ~ sqrt(4*D*N1/t) rows): proof ~ 32*K + 8*t*R bytes with
      K = D*N1/R; verifier ~ 4*t*R mults + NTTs of size 4*K + O(K).
    Minimum proof size is near R ~ sqrt(4*D*N1/t).
Without delegation: 2*d*n mults per proof and no extra proof bytes.

Soundness of the opening: that of pcs/ligero.py (rate 1/4): error
<= (3/4)^t with the Ligero bound (t = 241 -> ~100 bits), ~163 bits with the
unique-decoding (5/8)^t estimate; plus Fiat-Shamir in the ROM.  The
generalisation to arbitrary PUBLIC row/column weights fixed before rho and
the queries does not change that analysis (the evaluation row is still one
fixed linear combination of the committed rows).  Prototype-level, see the
caveats in pcs/ligero.py.

WHO OWNS THE COMMITMENT.  The commitment to [A | b] is public data that ALICE must
compute (or recompute) herself.  verify_delegation_setup(pc, A, com) does that
(O(d*n), once per probe) and returns a VerifiedDelegation HANDLE bound to
(seed, d, n, hash of b, blow-up, queries, row split m1, root).  verify_probe_delegated
takes that handle, never a commitment object: it checks that the handle is for THIS
probe ciphertext (seed, d, n and the hash of b) and builds the commitment it verifies
against from the handle's own fields.  There is no process-global registry and Bob's
setup_delegation (the prover-side commitment) registers nothing: until the re-review of
15 December (evening) it added its own output to a global set, so a prover-side call in
the same process whitelisted a commitment to ANY matrix, and the registry key omitted
the seed, (d, n) and the blow-up.

Fiat-Shamir order: commitment (delegate/commitment) FIRST, then exactly the
transcript of probe.prove_probe (context, statement, gamma, sumcheck), then
the claimed c~(r), then the final check, then y (as in probe.py), then the
opening challenges (rho after the weights are fixed; queries after u, u_prox).
A caller who absorbs the commitment with ``absorb_commitment`` and then runs
the plain probe.verify_probe gets the same r and the same EvalClaim.
"""
import time
from dataclasses import dataclass

import numpy as np

from .claims import EvalClaim
from .errors import VerificationError, vcanon, vcanon_all
from .field import (P, to_np, e_add, e_mul, e_mul_base, e_sum, e_powers, e_eq, e_pow)
from .mle import eq_table
from .sumcheck import verify_product_sumcheck
from .probe import prove_probe, ProbeProof, ProbeContext, DOMAIN, canon_ct, hash_b
from .pcs import ligero as L
from .pcs import _gl as g

U64 = np.uint64


def _log2(n):
    return int(n).bit_length() - 1


def _pow2_ceil(n):
    return 1 << max(0, int(n - 1).bit_length())


def shape_of(d, n):
    """(D, N1): padded numbers of rows of M and of columns of [A | b]."""
    return _pow2_ceil(d), _pow2_ceil(n + 1)


def default_m1(d, n, queries=L.DEFAULT_QUERIES):
    """log2 of the number of Ligero rows R that roughly minimises the opening
    size 32*K + 8*t*R bytes (K = D*N1/R): R ~ sqrt(4*D*N1/t), rounded down to a
    power of two and capped at N1.  8 for (4096, 1024), 10 for (16384, 2560)."""
    D, N1 = shape_of(d, n)
    R = max(1.0, (4.0 * D * N1 / max(1, queries)) ** 0.5)
    return max(0, min(_log2(int(R)), _log2(N1)))


def matrix_table(A, b):
    """The committed table: index k * D + i holds [A | b][i, k], zero padded."""
    A = np.asarray(to_np(A)); b = np.asarray(to_np(b))
    d, n = A.shape
    D, N1 = shape_of(d, n)
    T = np.zeros((N1, D), dtype=U64)
    T[:n, :d] = A.T
    T[n, :d] = b
    return T.reshape(-1)


def commit_chunked(v, params, chunk_elems=1 << 24):
    """Same commitment (same root, same ProverState) as ligero.commit, but the
    rows are Reed-Solomon encoded in chunks so that the peak memory is about
    (1 + blowup) * table size instead of many times the encoded matrix."""
    import hashlib
    v = np.asarray(v)
    if v.dtype != U64 or v.ndim != 1 or not g.is_canonical(v):
        raise ValueError("table must be a canonical uint64 vector")
    m = _log2(v.shape[0])
    if v.shape[0] != 1 << m:
        raise ValueError("table length must be a power of two")
    m1 = m // 2 if params.m1 is None else params.m1
    m2 = m - m1
    M = np.ascontiguousarray(v.reshape(1 << m1, 1 << m2))
    N = params.blowup << m2
    enc_t = np.empty((N, 1 << m1), dtype="<u8")
    step = max(1, chunk_elems // N)
    for s in range(0, 1 << m1, step):
        enc_t[:, s:s + step] = g.rs_encode(M[s:s + step], params.blowup).T
    leaves = [hashlib.sha256(b"\x00" + row.tobytes()).digest() for row in enc_t]
    layers = L._merkle_layers(leaves)
    com = L.Commitment(layers[-1][0], m, m1, m2, params.blowup, params.queries)
    return com, L.ProverState(com, M, enc_t, layers)


@dataclass
class DelegationKey:
    """Result of the one-time setup.  ``com`` is public (part of the statement);
    ``state`` is the prover's opening state (Alice can drop it)."""
    com: object
    state: object
    d: int
    n: int
    setup_seconds: float = 0.0


def setup_delegation(A, b, m1=None, queries=L.DEFAULT_QUERIES, keep_state=True):
    """BOB (prover side): one-time O(d*n) commitment to M = [A | b], with the opening
    state.  Deterministic: Alice obtains the same root from the public data.  This
    registers NOTHING on the verifier side: Alice gets her handle only from
    verify_delegation_setup."""
    t0 = time.perf_counter()
    d, n = np.asarray(to_np(A)).shape
    D, N1 = shape_of(d, n)
    if m1 is None:
        m1 = default_m1(d, n, queries)
    if not 0 <= m1 <= _log2(N1):
        raise ValueError("m1 must be at most log2(padded n + 1)")
    com, st = commit_chunked(matrix_table(A, b), L.PCSParams(queries=queries, m1=m1))
    return DelegationKey(com, st if keep_state else None, int(d), int(n),
                         time.perf_counter() - t0)


_HANDLE_KEY = object()       # only verify_delegation_setup holds it


class VerifiedDelegation:
    """Alice's handle: "I recomputed, in verify_delegation_setup, the Ligero root of
    [expand(seed) | b] for these exact values".  Bound to (seed, d, n, hash of b, blow-up,
    queries, m1, root).  It is HER object: it is never sent by, or taken from, the prover.
    The constructor refuses direct calls (a guard rail against building one from a
    commitment somebody sent; not a security boundary inside one Python process)."""
    __slots__ = ("seed", "d", "n", "b_hash", "blowup", "queries", "m1", "root")

    def __init__(self, _key, seed, d, n, b_hash, blowup, queries, m1, root):
        if _key is not _HANDLE_KEY:
            raise TypeError("a VerifiedDelegation is obtained from verify_delegation_setup only")
        for name, val in (("seed", seed), ("d", d), ("n", n), ("b_hash", b_hash),
                          ("blowup", blowup), ("queries", queries), ("m1", m1), ("root", root)):
            object.__setattr__(self, name, val)

    def __setattr__(self, name, value):
        raise AttributeError("VerifiedDelegation is immutable")

    def commitment(self):
        """The commitment object the verifier checks openings against (built here)."""
        D, N1 = shape_of(self.d, self.n)
        m = _log2(D) + _log2(N1)
        return L.Commitment(self.root, m, self.m1, m - self.m1, self.blowup, self.queries)

    def matches(self, pc):
        """True iff the handle was made for this probe ciphertext (seed, d, n, b)."""
        # pc is the verifier's own object: plain conversions of her own values
        return (bytes(pc.seed) == self.seed and int(pc.d) == self.d and int(pc.n) == self.n
                and hash_b(pc.b) == self.b_hash)


def verify_delegation_setup(pc, A=None, com=None, blowup=L.DEFAULT_BLOWUP,
                            queries=L.DEFAULT_QUERIES):
    """ALICE, ONCE per probe (O(d*n)): recompute the root of the commitment to
    [expand(pc.seed) | pc.b] from the public data and return her VerifiedDelegation
    handle for verify_probe_delegated.

    ``com``: Bob's commitment (object or 32-byte root) to compare with; from an object
    only the root and the row split m1 (a performance parameter, range-checked) are
    read, everything else must equal Alice's own values.  ``com=None``: Alice just
    computes the commitment with the default row split.  ``A``: optional cache of the
    expansion of pc.seed (it is compared with the expansion).  blowup / queries: ALICE's
    PCS parameters (scheme defaults).  Raises VerificationError on any mismatch."""
    from . import lwe
    seed, d, n = bytes(pc.seed), int(pc.d), int(pc.n)       # Alice's own statement
    if d < 1 or n < 1:
        raise VerificationError("delegate: malformed probe ciphertext")
    if type(blowup) is not int or type(queries) is not int:
        raise VerificationError("delegate: PCS parameters must be plain ints")
    A_own = np.asarray(to_np(lwe.expand_matrix(seed, d, n)))
    if A is not None:
        A_np = np.asarray(to_np(A))
        if A_np.shape != (d, n):
            raise VerificationError("delegate: A does not have the shape of the probe")
        if not np.array_equal(A_np, A_own):
            raise VerificationError("delegate: A is not the expansion of the probe seed")
    b_pub = np.asarray(to_np(pc.b))
    if b_pub.shape != (d,) or b_pub.dtype != U64 or bool((b_pub >= U64(P)).any()):
        raise VerificationError("malformed or non-canonical probe ciphertext b")
    if com is None:
        m1 = default_m1(d, n, queries)
        want_root = None
    else:
        c = _rebuild(com, d, n, queries, blowup)
        m1, want_root = c.m1, c.root
    mine, _ = commit_chunked(matrix_table(A_own, b_pub),
                             L.PCSParams(queries=queries, blowup=blowup, m1=m1))
    if not L.well_formed(mine):
        raise VerificationError("delegate: PCS parameters out of range")
    if want_root is not None and mine.root != want_root:
        raise VerificationError("delegate: commitment is not a commitment to [A | b]")
    return VerifiedDelegation(_HANDLE_KEY, seed, d, n, hash_b(b_pub), blowup, queries, m1,
                              mine.root)


def _rebuild(com, d, n, queries, blowup):
    """The verifier never uses a commitment object as received: it is first rebuilt by
    zkprobe.canon.canon; the root must be 32 raw bytes, the row split a plain int in
    range, and everything else (size, blow-up, queries) is the verifier's own value
    (a declared field that differs is refused).  ``com`` may also be the bare root."""
    D, N1 = shape_of(d, n)
    m = _log2(D) + _log2(N1)
    com = vcanon(com, "delegation commitment")
    if type(com) is bytes:
        if len(com) != 32:
            raise VerificationError("delegate: malformed commitment root")
        return L.Commitment(com, m, default_m1(d, n, queries),
                            m - default_m1(d, n, queries), int(blowup), int(queries))
    if type(com) is not L.Commitment:
        raise VerificationError("delegate: malformed commitment")
    root, m1 = com.root, com.m1
    declared = (com.m, com.m2, com.blowup, com.queries)
    if type(root) is not bytes or len(root) != 32:
        raise VerificationError("delegate: malformed commitment root")
    if type(m1) is not int or not 0 <= m1 <= _log2(N1):
        raise VerificationError("delegate: commitment shape does not match (d, n)")
    queries, blowup = int(queries), int(blowup)
    if any(type(f) is not int for f in declared) or declared[:2] != (m, m - m1):
        raise VerificationError("delegate: commitment shape does not match (d, n)")
    if declared[2:] != (blowup, queries):
        raise VerificationError("delegate: commitment declares PCS parameters (queries=%d, blowup=%d), "
                                "verifier requires (%d, %d)" % (declared[3], declared[2], queries, blowup))
    return L.Commitment(root, m, m1, m - m1, blowup, queries)


def absorb_commitment(transcript, com):
    transcript.absorb("delegate/commitment", com.to_bytes())


def _weights(com, d, n, gamma, r):
    """(w_row E[R], w_col E[K]) with value = w_row^T Mat w_col = c~(r)."""
    D, N1 = shape_of(d, n)
    s = _log2(N1) - com.m1
    if s < 0 or com.m != _log2(D) + _log2(N1):
        raise VerificationError("delegate: commitment shape does not match (d, n)")
    gamma = np.asarray(gamma, dtype=U64)
    w_row = e_powers(e_pow(gamma, 1 << s), 1 << com.m1)
    gl = e_powers(gamma, 1 << s)
    eq = eq_table(np.asarray(r, dtype=U64))
    w_col = e_mul(gl[:, None, :], eq[None, :, :]).reshape(-1, 2)
    return np.ascontiguousarray(w_row), np.ascontiguousarray(w_col)


def _absorb_open(transcript, com, c_r):
    transcript.absorb("delegate/open/commitment", com.to_bytes())
    transcript.absorb("delegate/open/value", np.ascontiguousarray(c_r, dtype=U64))


def _absorb_rows(transcript, u, u_prox):
    transcript.absorb("delegate/open/u", np.ascontiguousarray(u, dtype=U64).reshape(-1))
    transcript.absorb("delegate/open/u_prox", np.ascontiguousarray(u_prox, dtype=U64).reshape(-1))


def open_bilinear(state, w_row, w_col, value, transcript):
    """Ligero opening of value = w_row^T Mat w_col (public weights, already
    bound by the transcript)."""
    com = state.commitment
    _absorb_open(transcript, com, value)
    rho = L._draw_rho(transcript, 1 << com.m1)
    u = g.ext_combine_rows(w_row, state.M)
    u_prox = g.ext_combine_rows(rho, state.M)
    _absorb_rows(transcript, u, u_prox)
    idx = L._draw_indices(transcript, com.queries, com.n_cols)
    columns = np.ascontiguousarray(state.enc_t[idx]).astype(U64)
    paths = [L._merkle_path(state.layers, j) for j in idx]
    return L.OpeningProof(u, u_prox, columns, paths)


def verify_bilinear(com, w_row, w_col, value, proof, transcript):
    """Raises VerificationError unless value = w_row^T Mat w_col for the
    committed Mat (up to the soundness error of the opening).  ``com`` must be the
    VERIFIER's commitment object (VerifiedDelegation.commitment()); ``value`` and
    ``proof`` are rebuilt by zkprobe.canon.canon and the Merkle paths are checked by an
    index loop over the verifier's own number of opened columns."""
    com, value, proof = vcanon_all(com, value, proof, what="delegation opening")
    if not L.well_formed(com) or type(proof) is not L.OpeningProof:
        raise VerificationError("delegate: malformed opening")
    R, K, N = 1 << com.m1, 1 << com.m2, com.n_cols
    n_open = min(com.queries, N)
    value = L._u64_array(value, (2,))
    u, u_prox = L._u64_array(proof.u, (K, 2)), L._u64_array(proof.u_prox, (K, 2))
    cols = L._u64_array(proof.columns, (n_open, R))
    if value is None or u is None or u_prox is None or cols is None:
        raise VerificationError("delegate: malformed opening")
    _absorb_open(transcript, com, value)
    rho = L._draw_rho(transcript, R)
    _absorb_rows(transcript, u, u_prox)
    idx = L._draw_indices(transcript, com.queries, N)
    if len(idx) != n_open:
        raise VerificationError("delegate: malformed opening")
    if not np.array_equal(g.edot(u, w_col), value):
        raise VerificationError("delegate: claimed c~(r) != <u, w_col>")
    depth = _log2(N)
    if not L.check_paths(com.root, idx, [L._leaf_hash(cols[i]) for i in range(n_open)],
                         proof.paths, depth):
        raise VerificationError("delegate: bad Merkle path")
    idx_a = np.asarray(idx, dtype=np.int64)
    enc_u = g.rs_encode_ext(u, com.blowup)[idx_a]
    enc_p = g.rs_encode_ext(u_prox, com.blowup)[idx_a]
    for c in range(2):
        if not np.array_equal(g.dot(cols, w_row[None, :, c], axis=1), enc_u[:, c]):
            raise VerificationError("delegate: evaluation row inconsistent with the commitment")
        if not np.array_equal(g.dot(cols, rho[None, :, c], axis=1), enc_p[:, c]):
            raise VerificationError("delegate: proximity row inconsistent with the commitment")


@dataclass
class DelegatedProbeProof:
    rounds: object      # E[m, 3] sumcheck messages (as ProbeProof)
    y: object           # E: claimed x~(r)
    c_r: object         # E: claimed c~(r)
    opening: object     # ligero.OpeningProof of c_r

    @property
    def probe_proof(self):
        return ProbeProof(rounds=self.rounds, y=self.y)

    @property
    def size_bytes(self):
        return self.probe_proof.size_bytes + 16 + self.opening.size_bytes()


class _Tap:
    """Transcript wrapper recording the first challenge (gamma)."""
    def __init__(self, t):
        self._t = t
        self.first = None

    def absorb(self, label, data):
        self._t.absorb(label, data)

    def challenge_ext(self):
        c = self._t.challenge_ext()
        if self.first is None:
            self.first = np.array(c, dtype=U64)
        return c

    def challenge_ext_vec(self, k):
        if k == 0:
            return np.zeros((0, 2), dtype=U64)
        return np.stack([self.challenge_ext() for _ in range(k)], axis=0)


def prove_probe_delegated(pc, A, x_int, ct_out, key, transcript, poly_id="activations",
                          chunk_rows=512, context=None, timings=None):
    """Bob.  Returns (DelegatedProbeProof, EvalClaim).  ``key`` is the
    DelegationKey of the setup (with its prover state)."""
    if key.state is None:
        raise ValueError("delegation key has no prover state")
    absorb_commitment(transcript, key.com)
    tap = _Tap(transcript)
    proof, claim = prove_probe(pc, A, x_int, ct_out, tap, poly_id=poly_id,
                               chunk_rows=chunk_rows, context=context)
    t0 = time.perf_counter()
    w_row, w_col = _weights(key.com, key.d, key.n, tap.first, claim.point)
    u = g.ext_combine_rows(w_row, key.state.M)
    c_r = g.edot(u, w_col)
    opening = open_bilinear(key.state, w_row, w_col, c_r, transcript)
    if timings is not None:
        timings["opening_seconds"] = time.perf_counter() - t0
    return DelegatedProbeProof(proof.rounds, proof.y, c_r, opening), claim


def verify_probe_delegated(pc, ct_out, proof, handle, transcript, context,
                           poly_id="activations"):
    """Alice, without A and without any O(d*n) work.

    ``handle``: HER VerifiedDelegation from verify_delegation_setup (never a commitment
    object, never anything received from Bob); it must be for THIS pc (seed, d, n, hash
    of b), and the commitment, queries and blow-up used below are the handle's.
    ``context``: the run's ProbeContext, REQUIRED (statement binding, nonce, bounds).
    ``proof`` and ``ct_out`` are rebuilt by zkprobe.canon.canon.
    Returns the EvalClaim x~(r) = y; raises VerificationError on failure."""
    if type(context) is not ProbeContext:
        raise VerificationError("verify_probe_delegated needs the run's ProbeContext")
    return _verify_probe_delegated(pc, ct_out, proof, handle, transcript,
                                   vcanon(context, "context"), poly_id)


def _verify_probe_delegated_nocontext(pc, ct_out, proof, handle, transcript,
                                      poly_id="activations"):
    """NOT A PUBLIC ENTRY POINT (tests only): no ProbeContext, hence no nonce (the proof
    can be replayed) and no integer-bound check."""
    return _verify_probe_delegated(pc, ct_out, proof, handle, transcript, None, poly_id)


def _verify_probe_delegated(pc, ct_out, proof, handle, transcript, context, poly_id):
    if type(handle) is not VerifiedDelegation:
        raise VerificationError("delegate: a VerifiedDelegation handle is required "
                                "(call verify_delegation_setup(pc, A, com) once)")
    if not handle.matches(pc):
        raise VerificationError("delegate: the handle was verified for another probe ciphertext "
                                "(seed, d, n or b differ)")
    d, n = handle.d, handle.n
    com = handle.commitment()
    if not L.well_formed(com) or com.blowup < 2 or com.queries < 1:
        raise VerificationError("delegate: malformed handle")
    proof = vcanon(proof, "delegated probe proof")
    if type(proof) is not DelegatedProbeProof:
        raise VerificationError("malformed proof")
    absorb_commitment(transcript, com)
    # --- the statement part of probe._setup, without c -------------------
    if context is not None:
        context.check(pc)
        context.absorb(transcript)
    b_pub = np.asarray(to_np(pc.b))
    if b_pub.shape != (d,) or b_pub.dtype != U64 or bool((b_pub >= U64(P)).any()):
        raise VerificationError("malformed or non-canonical probe ciphertext b")
    a_host, b_host = canon_ct(ct_out, n)
    transcript.absorb("domain", DOMAIN)
    transcript.absorb("shape", (d, n))
    if type(poly_id) is not str:
        raise VerificationError("poly_id must be a str")
    transcript.absorb("poly_id", poly_id)          # as probe._setup (header binds the label)
    transcript.absorb("seed", pc.seed)
    transcript.absorb("b", pc.b)
    transcript.absorb("a_out", a_host)
    transcript.absorb("b_out", b_host)
    gamma = transcript.challenge_ext()
    gp = e_powers(np.asarray(gamma), n + 1)
    v = to_np(e_add(e_sum(e_mul_base(gp[:n], a_host), 0), e_mul_base(gp[n], b_host)))
    # --- sumcheck and final check ----------------------------------------
    D, _ = shape_of(d, n)
    m = _log2(D)
    y, c_r = proof.y, proof.c_r
    for z in (y, c_r):
        if type(z) is not np.ndarray or z.shape != (2,) or z.dtype != U64 or bool((z >= U64(P)).any()):
            raise VerificationError("malformed y or c~(r)")
    r, final = verify_product_sumcheck(proof.rounds, v, m, transcript, label="probe/sumcheck")
    if not e_eq(final, e_mul(y, c_r)):
        raise VerificationError("probe: final sumcheck claim != y * c~(r)")
    transcript.absorb("probe/y", y)
    # --- opening of c~(r) instead of recomputing it ----------------------
    w_row, w_col = _weights(com, d, n, gamma, r)
    verify_bilinear(com, w_row, w_col, c_r, proof.opening, transcript)
    return EvalClaim(poly_id, r, y)
