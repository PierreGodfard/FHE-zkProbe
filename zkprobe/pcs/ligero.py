"""Ligero/Brakedown-style multilinear polynomial commitment over Goldilocks.

Scheme
------
A table v of length 2^m (base field) is arranged as a matrix M with 2^m1 rows
and 2^m2 columns: column index = LOW m2 bits of the table index, row index =
HIGH m1 bits.  Each row is Reed-Solomon encoded at rate 1/4 (the row is the
coefficient vector of a polynomial of degree < 2^m2, the codeword is its
evaluations on the subgroup of order N = 4 * 2^m2).  Every encoded column is
hashed with sha256 (little-endian bytes) and a Merkle tree is built over the
N column hashes.  The commitment is the Merkle root plus (m, m1, m2, blowup, t).

Opening at r in E^m (r_lo = first m2 coordinates, r_hi = last m1):
  value = eq(r_hi)^T M eq(r_lo).  The proof holds
    u      = eq(r_hi)^T M            (evaluation row, E^{2^m2})
    u_prox = rho^T M                 (proximity row, rho in E^{2^m1} from the
                                      transcript after commitment + point)
    t opened encoded columns (indices from the transcript after u, u_prox and
    the value are absorbed) with their Merkle paths.
The verifier checks the paths, re-encodes u and u_prox, checks at every opened
column j that enc(u)[j] = eq(r_hi)^T col_j and enc(u_prox)[j] = rho^T col_j,
and that value = <u, eq(r_lo)>.

Soundness estimate (prototype-level, not a proof for this exact code)
---------------------------------------------------------------------
Rate rho = K/N = 1/4.  The Reed-Solomon code of dimension K and length N has
minimum distance d = N - K + 1 (relative distance 3/4 + 1/N); two distinct
messages agree on at most K - 1 columns.  The figures below use the rounded
relative distance 3/4.
Ligero analysis (Ames-Hazay-Ishai-Venkitasubramaniam; the lemma numbers and
constants have NOT been checked against the paper) with proximity parameter
e < d/3, i.e. e/N ~ 1/4:
  * if the committed matrix is more than e-far from the interleaved code, a
    random combination is e-far from the code except with an additive
    probability eps_field (of order d/|E| for one combination, |E| = p^2 ~
    2^128), and then each uniformly random column query catches the cheat
    with prob. > e/N ~ 1/4;
  * if it is e-close, a wrong evaluation row differs from the combination of
    the decoded rows in >= d positions of which <= e are corrupted columns, so
    each query catches it with prob. >= (d - e)/N ~ 1/2.
  error <= eps_field + (1 - e/N)^t  ~  eps_field + (3/4)^t.
The SAMPLING term (3/4)^t is 0.415 bits per query, ~100 bits at the default
t = 241; the additive field term eps_field is positive and stays in the bound
(see "What the query exponents do NOT include" below for its size here).
With the unique-decoding proximity-gap results (BCIKS20, e < d/2) the
sampling factor would be about 5/8 per query (0.678 bits/query, ~163 bits at
t = 241), again plus that theorem's own additive term.  If t >= N all N
columns are opened (no sampling error).  Queries are sampled with replacement.
Status of these figures (review):
  * A concrete attack built during a review against this scheme succeeds with
    probability about (5/8)^t: for K = N/4 and N divisible by 8, the smaller
    side of a balanced split agrees on at most 5N/8 - 1 columns, so at finite N
    the attack's per-query factor is slightly BELOW 5/8.  Asymptotically, no
    analysis of this scheme at rate 1/4 can claim much more than ~0.678 bits per
    query; this is an upper limit on what can be proven, not an exact
    finite-N value and not itself a proven bound.
  * The "proven" figure ((3/4)^t plus eps_field) depends on which proximity
    lemma is cited (the Ligero lemmas with e < d/3 above, or a proximity-gap
    theorem with a different radius and a different additive term).
  * Both figures are for the interactive protocol.  After Fiat-Shamir (sha256
    as a random oracle) a prover with a budget of 2^h hash evaluations can
    re-sample the query seed: heuristically this reduces the QUERY term by up
    to h bits (e.g. a 2^60-hash prover turns the ~2^-100 sampling term into
    ~2^-40), while the field terms depend on their own challenges.  This is a
    heuristic accounting for the last challenge, not a multi-round Fiat-Shamir
    theorem for this protocol.  Grinding (a proof of work bound to the query
    seed) would raise the cost of each retry and so offset part of that
    reduction of the query term; it is not implemented.
  * All of this presupposes that the VERIFIER fixes t and the blow-up (check_params,
    verify(..., min_queries=, min_blowup=)): a commitment object declaring its own
    weaker parameters must be rejected, never trusted.  The public verify() entry
    points (here and in ligero_zk.py) therefore default to the scheme's own
    parameters (DEFAULT_QUERIES, DEFAULT_BLOWUP) as minimums; weaker settings (tests)
    must be requested explicitly with min_queries= / min_blowup=.

What the query exponents do NOT include (review, finding A10)
  * They are the column-sampling term only.  A full bound adds field terms: for the
    proximity test with a random combination of R rows, a conservative allowance of
    order ((R + 1) N + 1) / |E| (R rows, N codeword length; |E| = p^2 ~ 2^128) for
    the challenge rho and the evaluation/proximity composition, as in the
    simultaneous-agreement argument of Ben-Sasson et al. (ECCC TR20-083, Thm 4.1):
    take the two words u + rho^T M and the evaluation row over common positions,
    reveal rho one coordinate at a time, and argue that either at most N values of
    each coordinate give proximity or the decoded line exists.  For the sizes used
    here (R <= 2^20, N <= 2^22) this is below 2^-85 and is NOT negligible next to
    2^-100; it is not added to the figures above.
  * The per-query factors above use the rounded relative distance 3/4 (the
    exact minimum distance is N - K + 1, see above).
  * Each opening is a separate event: two openings at equal error cost one bit
    under a union bound, before any activation discharge.  Proof-level figures in
    this repository are per opening unless stated otherwise.
  * The masked variant (ligero_zk.py) has two mask rows, one for the evaluation
    combination and one for the proximity combination: its proximity argument
    is about the joint word (data rows plus mask rows) and needs the same
    joint-decoding reasoning; it is ASSUMED to carry over, not proven here.
  * Extraction (that an accepting prover's oracle words define a committed
    table) and the Merkle hashing are covered only by the random-oracle
    heuristic; no reduction is given.

NOT provided
------------
* The opening is NOT zero-knowledge: u and u_prox are linear functions of M
  and every opened column reveals 2^m1 entries of the *encoding* of M (linear
  functions of each row).  Standard fix (Ligero): (a) append one uniformly
  random masking row per revealed combination (one for the evaluation row --
  constrained so that its contribution to the evaluation is known/zero -- and
  one for the proximity row) and send u + mask; (b) pad every row with t
  random field elements before encoding (and evaluate off the systematic
  domain) so that t opened columns are jointly uniform; (c) salt each column
  hash.  Not implemented in this module; an optional masked variant with
  exactly these three changes lives in ligero_zk.py (one opening per
  commitment, less tested).
* No batching of several points/tables into one opening, no recursion on the
  rows (proof is O(2^m2 + t * 2^m1) field elements).
* The soundness analysis above is the textbook one; it has not been adapted
  line by line to this exact transcript.
"""
import hashlib
from dataclasses import dataclass

import numpy as np

from . import _gl as g
from ..canon import canon_all
from ..errors import VerificationError, vcanon

U64 = np.uint64
DEFAULT_QUERIES = 241
DEFAULT_BLOWUP = 4


@dataclass(frozen=True)
class PCSParams:
    blowup: int = DEFAULT_BLOWUP       # 1/rate
    queries: int = DEFAULT_QUERIES     # t
    m1: int | None = None              # log2(#rows); default m // 2

    def soundness_bits(self, proven=True):
        """Bits from the (3/4)^t Ligero bound (proven=True) or the 5/8
        unique-decoding-radius estimate (proven=False), for blowup 4."""
        import math
        delta = 1.0 - 1.0 / self.blowup
        per = (1 - delta / 3) if proven else max(1 - delta / 2, 1 - delta / 2)
        return -self.queries * math.log2(per)


@dataclass(frozen=True)
class Commitment:
    root: bytes
    m: int
    m1: int
    m2: int
    blowup: int
    queries: int

    def to_bytes(self):
        return self.root + bytes([self.m, self.m1, self.m2, self.blowup]) + int(self.queries).to_bytes(4, "little")

    @property
    def n_cols(self):
        return self.blowup << self.m2


@dataclass
class ProverState:
    commitment: Commitment
    M: np.ndarray          # (2^m1, 2^m2) base field
    enc_t: np.ndarray      # (N, 2^m1): encoded matrix, transposed (row j = column j)
    layers: list           # Merkle layers, layers[0] = leaf hashes


@dataclass
class OpeningProof:
    u: np.ndarray          # (2^m2, 2)
    u_prox: np.ndarray     # (2^m2, 2)
    columns: np.ndarray    # (t, 2^m1) opened encoded columns
    paths: list            # t lists of sibling hashes (leaf to root)

    def size_bytes(self):
        return (self.u.size + self.u_prox.size + self.columns.size) * 8 + sum(len(h) for p in self.paths for h in p)

    def to_bytes(self):
        return (self.u.astype("<u8").tobytes() + self.u_prox.astype("<u8").tobytes()
                + self.columns.astype("<u8").tobytes() + b"".join(h for p in self.paths for h in p))


# ------------------------------------------------------------------ Merkle
def _leaf_hash(col):
    return hashlib.sha256(b"\x00" + np.ascontiguousarray(col, dtype="<u8").tobytes()).digest()


def _node_hash(l, r):
    return hashlib.sha256(b"\x01" + l + r).digest()


def _merkle_layers(leaves):
    layers = [leaves]
    while len(layers[-1]) > 1:
        cur = layers[-1]
        layers.append([_node_hash(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)])
    return layers


def _merkle_path(layers, idx):
    path = []
    for layer in layers[:-1]:
        path.append(layer[idx ^ 1])
        idx >>= 1
    return path


def _merkle_check(root, idx, leaf, path, depth):
    """Verifier.  ``path`` must be an exact list of exactly ``depth`` 32-byte ``bytes``
    values; the loop runs over the verifier's own ``depth``, never over the object."""
    if type(path) is not list or len(path) != depth:
        return False
    h = leaf
    for lvl in range(depth):
        sib = path[lvl]
        if type(sib) is not bytes or len(sib) != 32:
            return False
        h = _node_hash(sib, h) if idx & 1 else _node_hash(h, sib)
        idx >>= 1
    return h == root


def check_paths(root, idx, leaves, paths, depth):
    """Verifier: Merkle check of ``len(idx)`` openings by an INDEX loop over the verifier's
    own count.  ``paths`` must be an exact list of exactly that many paths (a list whose
    ``len()`` and iteration disagree cannot shorten the loop: nothing here iterates it).
    ``leaves[i]`` is the leaf hash of opening i."""
    n = len(idx)
    if type(paths) is not list or len(paths) != n or len(leaves) != n:
        return False
    for i in range(n):
        if not _merkle_check(root, idx[i], leaves[i], paths[i], depth):
            return False
    return True


# ------------------------------------------------------------- Fiat-Shamir
def _draw_rho(transcript, n):
    return np.stack([np.asarray(transcript.challenge_ext(), dtype=U64) for _ in range(n)])


def _draw_indices(transcript, t, n_cols):
    if t >= n_cols:
        return list(range(n_cols))
    return [int(transcript.challenge_ext()[0]) % n_cols for _ in range(t)]


def _absorb_statement(transcript, com, r):
    transcript.absorb(b"pcs/commitment", com.to_bytes())
    transcript.absorb(b"pcs/point", np.ascontiguousarray(r, dtype=U64).reshape(-1))


def _absorb_rows(transcript, u, u_prox, value):
    transcript.absorb(b"pcs/u", np.ascontiguousarray(u, dtype=U64).reshape(-1))
    transcript.absorb(b"pcs/u_prox", np.ascontiguousarray(u_prox, dtype=U64).reshape(-1))
    transcript.absorb(b"pcs/value", np.ascontiguousarray(value, dtype=U64).reshape(-1))


# ------------------------------------------------------------------ scheme
def commit(v, params=None):
    """Commit to a base-field table of length 2^m.  Returns (Commitment, ProverState)."""
    params = params or PCSParams()
    v = np.asarray(v)
    v = g.from_signed(v) if v.dtype != U64 else v
    if not g.is_canonical(v):
        raise ValueError("table entries must be canonical field elements")
    n = v.shape[0]
    if v.ndim != 1 or n == 0 or n & (n - 1):
        raise ValueError("table length must be a power of two")
    m = n.bit_length() - 1
    m1 = m // 2 if params.m1 is None else params.m1
    if not 0 <= m1 <= m:
        raise ValueError("bad m1")
    m2 = m - m1
    M = np.ascontiguousarray(v.reshape(1 << m1, 1 << m2))
    enc = g.rs_encode(M, params.blowup)                 # (R, N)
    enc_t = np.ascontiguousarray(enc.T, dtype="<u8")     # (N, R)
    leaves = [hashlib.sha256(b"\x00" + row.tobytes()).digest() for row in enc_t]
    layers = _merkle_layers(leaves)
    com = Commitment(layers[-1][0], m, m1, m2, params.blowup, params.queries)
    return com, ProverState(com, M, enc_t, layers)


def evaluate(v, r):
    """Reference MLE evaluation of a base table at r in E^m (direct)."""
    return g.edot_base(g.eq_table(r), g.from_signed(v) if np.asarray(v).dtype != U64 else v)


def open(state, r, transcript):
    """Open at r (shape (m, 2)).  Returns (value as E scalar (2,), OpeningProof)."""
    com = state.commitment
    r = np.asarray(r, dtype=U64).reshape(-1, 2)
    if r.shape[0] != com.m:
        raise ValueError("point has wrong number of variables")
    _absorb_statement(transcript, com, r)
    eq_lo = g.eq_table(r[:com.m2])
    eq_hi = g.eq_table(r[com.m2:])
    rho = _draw_rho(transcript, 1 << com.m1)
    u = g.ext_combine_rows(eq_hi, state.M)
    u_prox = g.ext_combine_rows(rho, state.M)
    value = g.edot(u, eq_lo)
    _absorb_rows(transcript, u, u_prox, value)
    idx = _draw_indices(transcript, com.queries, com.n_cols)
    columns = np.ascontiguousarray(state.enc_t[idx]).astype(U64)
    paths = [_merkle_path(state.layers, j) for j in idx]
    return value, OpeningProof(u, u_prox, columns, paths)


# --- verifier policy ---------------------------------------------------------
# The number of column queries and the blow-up are SECURITY parameters.  They
# travel inside the commitment object, which the prover supplies, so the
# verifier must never accept them on trust (review finding, 2026-12-15: a
# commitment with queries=0 made verify accept any value).  check_params
# rejects degenerate values always; a caller that knows the parameters it
# expects should pass min_queries / min_blowup (or call set_verifier_policy
# once).  The process-wide DEFAULT minimums are the scheme defaults (241 queries,
# blow-up 4): a verify() call that does not state its parameters gets the secure
# setting, never the degenerate floor (review finding A10).
VERIFIER_MIN_QUERIES = DEFAULT_QUERIES
VERIFIER_MIN_BLOWUP = DEFAULT_BLOWUP


def set_verifier_policy(min_queries=None, min_blowup=None):
    """Set the process-wide minimum parameters every verify() call enforces."""
    global VERIFIER_MIN_QUERIES, VERIFIER_MIN_BLOWUP
    if min_queries is not None:
        VERIFIER_MIN_QUERIES = max(1, int(min_queries))
    if min_blowup is not None:
        VERIFIER_MIN_BLOWUP = max(2, int(min_blowup))


MAX_LOG_SIZE = 40      # sanity cap on m1, m2 (a table of 2^40 rows or columns is never verified)


def _plain_nonneg(v, cap):
    return type(v) is int and 0 <= v <= cap


def well_formed(com, cls=None):
    """True iff ``com`` is exactly a Commitment (or ``cls``) whose every field has its exact
    builtin type and a sane value: 32-byte ``bytes`` root, plain non-negative ints with
    m1 + m2 == m, blow-up a power of two >= 2, queries >= 1.  Subclasses of int / bytes
    are refused here (their arithmetic value may differ from what int() or == report)."""
    if type(com) is not (Commitment if cls is None else cls):
        return False
    root = com.root
    if type(root) is not bytes or len(root) != 32:
        return False
    if not (_plain_nonneg(com.m, 2 * MAX_LOG_SIZE) and _plain_nonneg(com.m1, MAX_LOG_SIZE)
            and _plain_nonneg(com.m2, MAX_LOG_SIZE) and com.m1 + com.m2 == com.m):
        return False
    if type(com.blowup) is not int or com.blowup < 2 or com.blowup > 64 or com.blowup & (com.blowup - 1):
        return False
    return type(com.queries) is int and 1 <= com.queries < (1 << 32)


def check_params(com, min_queries=None, min_blowup=None):
    """True iff the commitment is well formed (exact types, see well_formed) and its
    parameters meet the verifier's policy."""
    q = VERIFIER_MIN_QUERIES if min_queries is None else max(1, int(min_queries))
    b = VERIFIER_MIN_BLOWUP if min_blowup is None else max(2, int(min_blowup))
    cls = type(com)
    if cls is not Commitment:
        # the masked variant shares this policy check (ligero_zk.ZKCommitment)
        from . import ligero_zk as _zk
        if cls is not _zk.ZKCommitment:
            return False
    return well_formed(com, cls) and com.queries >= q and com.blowup >= b


def pinned_commitment(com, m, params=None, name="commitment"):
    """Verifier side: the ONLY thing taken from the prover is the 32-byte root.

    ``com`` is what the prover sent: a Commitment object or the bare root.  Returns a NEW
    Commitment built from that root and the verifier's own values: size ``m`` and
    ``params`` (PCSParams; default the scheme defaults: 241 queries, blow-up 4, row split
    m // 2).  If a Commitment object is given, every field it declares must be a plain int
    equal to the verifier's value, otherwise VerificationError (a prover that used other
    parameters could not open against the rebuilt commitment anyway)."""
    pp = params if params is not None else PCSParams()
    if type(m) is not int or not 0 <= m <= 2 * MAX_LOG_SIZE:
        raise VerificationError("%s: bad table size" % name)
    m1 = m // 2 if pp.m1 is None else pp.m1
    for v in (m1, pp.blowup, pp.queries):
        if type(v) is not int:
            raise VerificationError("%s: the verifier's PCS parameters are not plain ints" % name)
    mine = Commitment(bytes(32), m, m1, m - m1, pp.blowup, pp.queries)
    if not well_formed(mine):
        raise VerificationError("%s: the verifier's PCS parameters are out of range" % name)
    com = vcanon(com, name)
    if type(com) is bytes:
        root = com
    elif type(com) is Commitment:
        root = com.root
        got = (com.m, com.m1, com.m2, com.blowup, com.queries)
        want = (m, m1, m - m1, pp.blowup, pp.queries)
        if any(type(x) is not int for x in got) or got != want:
            raise VerificationError("%s: declares (m, m1, m2, blowup, queries) = %r, the verifier "
                                    "requires %r" % (name, got, want))
    else:
        raise VerificationError("%s: not a plain Ligero commitment" % name)
    if type(root) is not bytes or len(root) != 32:
        raise VerificationError("%s: root is not 32 bytes" % name)
    return Commitment(root, m, m1, m - m1, pp.blowup, pp.queries)


def verify(com, r, value, proof, transcript, min_queries=None, min_blowup=None):
    """Check an opening.  Returns bool (never raises on malformed proofs).

    Everything received is first rebuilt by zkprobe.canon.canon (exact builtin types, plain
    arrays, genuine classes of this package): an object that misreports itself (int / list /
    bytes subclasses, attributes that change between reads) is rejected.
    min_queries / min_blowup: the security parameters the verifier requires;
    see check_params.  Without them the process policy applies, by default the
    scheme defaults (241 queries, blow-up 4): a weaker commitment is refused.
    """
    try:
        com, r, value, proof = canon_all(com, r, value, proof)
        if type(com) is not Commitment or type(proof) is not OpeningProof:
            return False
        if not check_params(com, min_queries, min_blowup):
            return False
        return _verify(com, r, value, proof, transcript)
    except Exception:
        return False


def _u64_array(a, shape):
    """Exact ndarray of dtype uint64 with the given shape and canonical entries, or None."""
    if type(a) is not np.ndarray or a.dtype != U64 or a.shape != shape or not g.is_canonical(a):
        return None
    return a


def _verify(com, r, value, proof, transcript):
    """com, proof: canonical objects (see verify)."""
    R, K, N = 1 << com.m1, 1 << com.m2, com.n_cols
    r = np.asarray(r, dtype=U64).reshape(-1, 2)
    if r.shape[0] != com.m or com.m1 + com.m2 != com.m:
        return False
    n_open = min(com.queries, N)
    value = _u64_array(np.asarray(value), (2,))
    u, u_prox = _u64_array(proof.u, (K, 2)), _u64_array(proof.u_prox, (K, 2))
    cols = _u64_array(proof.columns, (n_open, R))
    if value is None or u is None or u_prox is None or cols is None or not g.is_canonical(r):
        return False
    _absorb_statement(transcript, com, r)
    eq_lo = g.eq_table(r[:com.m2])
    eq_hi = g.eq_table(r[com.m2:])
    rho = _draw_rho(transcript, R)
    _absorb_rows(transcript, u, u_prox, value)
    idx = _draw_indices(transcript, com.queries, N)
    if len(idx) != n_open:
        return False
    # value = <u, eq(r_lo)>
    if not np.array_equal(g.edot(u, eq_lo), value):
        return False
    # Merkle paths: index loop over the verifier's own n_open
    depth = N.bit_length() - 1
    if not check_paths(com.root, idx, [_leaf_hash(cols[i]) for i in range(n_open)], proof.paths, depth):
        return False
    # column consistency
    idx_a = np.asarray(idx, dtype=np.int64)
    enc_u = g.rs_encode_ext(u, com.blowup)[idx_a]            # (t, 2)
    enc_p = g.rs_encode_ext(u_prox, com.blowup)[idx_a]
    for c in range(2):
        if not np.array_equal(g.dot(cols, eq_hi[None, :, c], axis=1), enc_u[:, c]):
            return False
        if not np.array_equal(g.dot(cols, rho[None, :, c], axis=1), enc_p[:, c]):
            return False
    return True
