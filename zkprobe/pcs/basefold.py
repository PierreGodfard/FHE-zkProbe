"""BaseFold-style multilinear polynomial commitment over Goldilocks (sumcheck + FRI folding).

Opening size is polylogarithmic in the table (a few hundred kB at 2^24 entries, see
bench/basefold.md) where the Ligero PCS of ligero.py grows like sqrt(table) * queries.

API
---
    params = Params.for_security(100)                 # the VERIFIER chooses and pins these
    com, state = commit(table, params)                # table: uint64[2^k], canonical, k >= 1
    proof = open_linear(state, W, claim, tr)          # proves  sum_x W[x] * table[x] == claim
    ok = verify_linear(com, claim, proof, tr2, w_eval, params, k=k)   # w_eval(r) = W~(r), by the verifier
    value, proof = open_point(state, z, tr)           # the special case W = eq(z, .)
    ok = verify_point(com, z, value, proof, tr2, params, k=k)
    proof_size_bytes(proof) == len(to_bytes(proof))   # from_bytes(data, k, params) parses it back

The table is the evaluation table of a multilinear f on {0,1}^k, variable 0 = least significant
index bit (zkprobe/mle.py).  W is an extension-field table uint64[2^k, 2].  open_linear does NOT
absorb W: the caller must have absorbed whatever determines W into the transcript before calling
(open_point / verify_point absorb the point z themselves).  The prover does not check the claim.

GPU kernel hooks
----------------
The prover's heavy steps are five small pure functions.  NumPy inputs always run the reference
implementation (`*_ref`).  CuPy inputs run GPU_HOOKS[name] if one is registered, else a default
built from the existing kernels of zkprobe/cuda plus generic CuPy array operations.  A replacement
must return, for CuPy inputs, exactly the values the reference returns for the same NumPy inputs
(all outputs are canonical field elements / SHA-256 digests, so "exactly" means bit for bit).
Register with  basefold.GPU_HOOKS["fold_codeword"] = fn ; validate with
`python3 tests/test_basefold.py --hooks your.module` (check_hooks: random and edge-case inputs
against the reference, then whole proofs against the NumPy prover).  The verifier never calls a
hook.  Notation: p = 2^64 - 2^32 + 1, w_N = 7^((p-1)/N) (primitive N-th root of unity),
E = F_p[X]/(X^2 - 7) stored as a trailing axis of length 2.

  (1) rs_encode(table, log_blowup) -> codeword
        table uint64[n], n = 2^k.  codeword uint64[N], N = n << log_blowup,
        codeword[j] = sum_{i<n} table[i] * w_N^(i*j) mod p.
        Domain: the subgroup of order N (no coset shift), natural order (index j <-> point w_N^j).
  (2) merkle_layers(cols) -> tree
        cols uint64[L, M], C-contiguous, M a power of two.  Leaf j is COLUMN j:
        leaf_hash[j] = SHA256(0x00 || le64(cols[0, j]) || ... || le64(cols[L-1, j])),
        node = SHA256(0x01 || left || right).  tree uint8[2M - 1, 32]: rows [0, M) are the leaf
        hashes, the next M/2 rows the first internal level, ..., the last row is the root.
  (3) fold_codeword(codeword, r, arity_log) -> folded
        codeword uint64[N] (base) or uint64[N, 2] (E) on the subgroup of order N, natural order;
        r uint64[arity_log, 2] (host NumPy array).  Returns uint64[N >> arity_log, 2]: apply, for
        l = 0 .. arity_log-1, with n the current length and a = c[j], b = c[j + n/2] (j < n/2),
            c'[j] = ( (a + b) + r_l * ( (a - b) * w_n^(-j) - (a + b) ) ) / 2 .
  (4) sumcheck_round(f, W) -> host NumPy uint64[3, 2]
        f uint64[n] (base) or uint64[n, 2] (E), W uint64[n, 2], n even.  Returns h(0), h(1), h(2),
        h(t) = sum_{j<n/2} (f[2j] + t (f[2j+1] - f[2j])) * (W[2j] + t (W[2j+1] - W[2j])).
  (5) fold_table(f, r) -> uint64[n/2, 2]
        out[j] = f[2j] + r * (f[2j+1] - f[2j]);  f as in (4), r a host NumPy E scalar uint64[2].

Construction (evaluation basis throughout, no basis change)
----------------------------------------------------------
* Commit.  The message is the table itself read as the coefficients of P_0(Y) = sum_i f[i] Y^i.
  c_0 = rs_encode(f, log_blowup) on D_0 = <w_N0>, N0 = 2^(k + log_blowup) (rate rho =
  2^-log_blowup).  Merkle tree over c_0 with leaf j = the 2^s values {c_0[j + t * N0/2^s]},
  s = arity_log: exactly the points that fold onto index j of the next domain, so one Merkle path
  serves a whole fold step.  Commitment = (root, k, params).
* Open (sum_x W[x] f[x] = claim).  Sumcheck on the product, one variable per round starting with
  variable 0, degree 2 (three values h(0), h(1), h(2) per round).  After the round challenge r the
  message folds as m'[j] = (1 - r) m[2j] + r m[2j+1], i.e. m' is the table of f(r, .), and W folds
  the same way.  With P(Y) = Ev(Y^2) + Y Od(Y^2), Ev(y^2) = (c(y) + c(-y))/2 and
  Od(y^2) = (c(y) - c(-y))/(2y), the codeword folds consistently:
  c'(y^2) = (1 - r) Ev(y^2) + r Od(y^2) = rs_encode(m') on the squared domain.  After every
  arity_log rounds the prover commits to the folded codeword (extension-field values, leaves
  grouped as above) and absorbs its root.  Committing stops as soon as the message has at most
  2^final_log entries (and always after at least one fold step): that final MESSAGE is sent in
  clear and absorbed, then the sumcheck finishes its remaining rounds on it.
* Verify.  Replays the sumcheck (h(0) + h(1) = current claim, next claim = h(r)), computes
  f(r) = MLE(final message)(remaining challenges) and W~(r) = w_eval(r) itself and checks
  last claim = f(r) * W~(r).  Then `queries` leaf indices of c_0 are drawn from the transcript
  (after every root, the final message and every sumcheck message have been absorbed).  For each,
  the opened leaf of oracle i is folded with the challenges of that step and must equal the value
  opened in oracle i+1 at the corresponding position; the fold of the last oracle must equal the
  verifier's own encoding of the final message.  Sending the final message (not its codeword)
  makes the low-degree condition on the last word hold by construction.
* Verifier hygiene.  verify_linear / verify_point first rebuild the commitment, the claim and
  the proof with zkprobe.canon (exact builtin types, plain NumPy arrays, genuine classes of this
  package: an object cannot misreport its type, length or content, and is read once), compare the
  commitment's parameter echo with the verifier's own Params and then use only the verifier's
  copy.  Every size (rounds, oracles, leaves, path lengths) is derived from (k, verifier Params,
  transcript); every field element must be canonical; any exception is a rejection.
* Proof layout.  Queries that fall in the same leaf share the leaf, and the Merkle paths of one
  oracle are sent as one multiproof (a sibling hash is omitted when it can be recomputed from
  other opened leaves).  All counts are functions of (k, params, query positions), which the
  verifier derives itself; the serialisation still carries two u32 counts per oracle so that it
  can be parsed without the transcript (they are checked against the derived counts).

Soundness (interactive protocol; a conservative estimate, not a machine-checked proof)
-------------------------------------------------------------------------------------
Let rho = 2^-log_blowup, |E| = p^2 ~ 2^128, N0 = 2^(k + log_blowup), a = (1 + rho)/2.
soundness_bits() reports, for ONE opening of the interactive protocol with fixed Merkle
oracles (collision resistance of SHA-256 assumed) and ideal public coins,

    eps <= 2k/|E|  +  N0/|E|  +  a^queries        (regime "unique", the default)

as the probability that a verifier accepts a false claim  sum_x W[x] f[x] = claim  where f is
the message the committed word decodes to.  The argument, run BACKWARDS from a high fraction of
accepting query paths (a forward statement "the fold of a delta-close word is delta-close" is
FALSE in general: a word with one error in each of many pairs keeps every error when folded
onto a domain of half the size, so the error FRACTION can double):
  1. give every folded coordinate the weight = fraction of the original query paths through
     it that survive all consistency checks so far (a fold averages the two parent weights; a
     mismatch with the next committed oracle zeroes the weight; inside an arity group the
     implicit binary folds are used, and a query consumes a whole initial leaf);
  2. each folded coordinate is affine in the fresh challenge; for the word fixed BEFORE that
     challenge, either at most n' challenges (n' the folded length) make the fold
     (weighted-)a-close to the code, or there is a common decoded affine line (the unique-
     decoding proximity gap: Ben-Sasson, Carmon, Ishai, Kopparty, Saraf, "Proximity gaps for
     Reed-Solomon codes", Theorem 4.1, error n'/|E|); in the second case at most n' further
     challenges make an inconsistent coordinate agree by accident (two different affine maps
     meet once).  One n'/|E| term per fold; the folded lengths sum to N0 - 2^(log_blowup + fv)
     < N0 (fv: variables of the final message), so N0/|E| is conservative;
  3. outside those challenges, agreement of a surviving folded position with the decoded word
     implies agreement of both parents; pulling back from the final message (which the
     verifier re-encodes itself) gives high weighted agreement at every layer and a decoded
     message consistent with every fold; uniqueness at the initial word forces base-field
     coefficients (conjugation); a false running sum then survives some degree-2 sumcheck
     round: at most 2k/|E|;
  4. otherwise a random query path succeeds with probability <= a; queries are independent
     (with replacement): a^queries.  Query positions are the low bits of a challenge uniform in
     [0, p) and the leaf count L divides p - 1, so the per-draw bias is below 1/p (a + 1/p per
     query; negligible).
Remarks a reader should know:
  * The bound is an UPPER bound on the error of the interactive protocol, not a measured
    acceptance probability, and not a bound for the non-interactive (Fiat-Shamir) proof: see
    the Fiat-Shamir item below.
  * The query term is tight up to the finite grid.  With f, f' whose encodings agree on a
    rho-fraction of the leaves (for an initial leaf of A elements and A dividing the message
    length K, two distinct messages share at most K/A - 1 whole leaves), a prover committing to
    enc(f) on about half of the other leaves and enc(f') on the rest, and continuing for f',
    passes each query with probability close to (1 + rho)/2 (floor / ceiling when the number of
    remaining leaves is odd); tests/test_basefold.py runs this attack and measures the rate.
    This is an asymptotic obstruction for "the commitment binds to one polynomial", not an
    exact finite-size optimum.
  * Field-size term: N0/|E| is 2^-105 at k = 20, log_blowup = 3 and 2^-99 at k = 26.  With
    the default 121 queries the bound computed by soundness_bits is 100.4 bits at k = 20, 99.7
    at k = 24, 99.2 at k = 25 and 98.5 at k = 26.  Params.for_security(100, k=...) adds queries
    until THIS formula reaches 100 bits; it raises when the field terms alone exceed 2^-100
    (from k + log_blowup = 28 on).  That is a limit of the conservative formula, not of the
    field: with the exact folded length N0 - 2^(log_blowup + fv) the k = 25, log_blowup = 3
    bound reaches 100 bits at 139 queries (2^100 ((2^28 - 8192 + 50)/p^2 + (9/16)^139) =
    0.99999 < 1).  For_security(100) without k fixes only the query term.
  * Regime "johnson": delta = 1 - sqrt(rho) (the Johnson radius; a proof needs delta strictly
    below it).  Per-query factor sqrt(rho).  Two caveats: (a) the proven proximity-gap error in
    this regime is eps_J = d^2 / ((2 min(eta, sqrt(rho)/20))^7 |E|) per fold (same paper, eq.
    (1.2); d the code dimension, eta the distance to the Johnson radius) instead of n/|E|.  At
    rho = 1/8 the factor (2 min(..))^7 is at most 2^-33.7, so for the first fold of a k = 26
    table (d = 2^25) eps_J >= 2^-44.25 (about 2^-44), and >= 2^-56.25 at k = 20.  The query count of this regime
    therefore does NOT give 100 proven bits with a 128-bit field; it is the count one would use
    if the field were large enough.
    (b) beyond the unique-decoding radius the committed word may be close to several codewords
    and an accepted opening only shows that ONE of them satisfies the claim: two openings of the
    same commitment may be answered with different polynomials unless the caller batches them
    into one opening.
  * Regime "conjectured": delta = 1 - rho, per-query factor rho.  This assumes that proximity
    gaps hold up to capacity (conjectured in Remark 1.1 of the same paper and used by some
    deployed STARKs).  It is unproven; do not rely on it.  Caveat (b) applies as well.
  * Fiat-Shamir: all of the above is for the interactive protocol.  The non-interactive proof
    additionally needs a random-oracle reduction for the SHA-256 transcript, binding of the
    Merkle roots, and a budget for the prover's alternative transcripts (it may retry any
    prefix before the last query phase): a prover who evaluates the hash T times gains up to a
    factor ~T on the query term (2^60 hashes leave ~40 of 100 bits).  No grinding is used.
  * Binding rests on the collision resistance of SHA-256 (Merkle trees with distinct leaf and
    node prefixes).

NOT provided
------------
* NOT zero-knowledge: the sumcheck messages, the final message and every opened leaf are linear
  functions of the table.  No hiding mode is implemented.
* No batching of several tables or several claims into one opening (each opening is a full
  FRI run); no grinding; hashes are not truncated.
"""
import hashlib
import math
from dataclasses import dataclass

import numpy as np

from .. import field as F
from ..canon import canon_all
from ..field import P, to_np, xp_of

U64 = np.uint64
_P = U64(P)
_GEN = 7
_INV2 = U64((P + 1) // 2)
MAX_LOG_DOMAIN = 32          # p - 1 = 2^32 * (2^32 - 1)
MAX_ARITY_LOG = 5
MAX_FINAL_LOG = 16
MAX_QUERIES = 1 << 12
_E_BITS = 2 * math.log2(P)   # log2 |E|
REGIMES = ("unique", "johnson", "conjectured")


# ----------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------
def bits_per_query(log_blowup, regime="unique"):
    """-log2(1 - delta) for the regime's proximity parameter delta (see the module docstring)."""
    rho = 2.0 ** -int(log_blowup)
    if regime == "unique":          # delta = (1 - rho) / 2
        return -math.log2((1 + rho) / 2)
    if regime == "johnson":         # delta = 1 - sqrt(rho)
        return int(log_blowup) / 2
    if regime == "conjectured":     # delta = 1 - rho
        return float(int(log_blowup))
    raise ValueError("unknown regime %r (expected one of %s)" % (regime, ", ".join(REGIMES)))


def queries_for(bits=100, log_blowup=3, regime="unique"):
    """Smallest number of queries with (1 - delta)^queries <= 2^-bits."""
    return int(math.ceil(bits / bits_per_query(log_blowup, regime) - 1e-9))


@dataclass(frozen=True)
class Params:
    """Parameters of the scheme.  They are SECURITY parameters: the verifier constructs them
    itself and passes them to verify_*; nothing is ever read from the proof."""
    log_blowup: int = 3     # Reed-Solomon rate 2^-log_blowup
    queries: int = 121      # FRI queries; 121 = 100 bits in the "unique" regime at log_blowup 3
    arity_log: int = 3      # variables folded per committed oracle (leaf = 2^arity_log values)
    final_log: int = 10     # stop committing once the message has <= 2^final_log entries

    @staticmethod
    def for_security(bits=100, log_blowup=3, regime="unique", arity_log=3, final_log=10, k=None):
        """Parameters whose QUERY-PHASE error (1 - delta)^queries is at most 2^-bits.

        regime "unique" (default, provable, conservative): delta = (1 - rho)/2, the
            unique-decoding radius; per-query factor (1 + rho)/2.  Tight for a binding commitment.
        regime "johnson": delta = 1 - sqrt(rho); per-query factor sqrt(rho).  Not a proven
            100 bits over a 128-bit field at large sizes, and the opening only binds to a list.
        regime "conjectured": delta = 1 - rho; per-query factor rho.  Unproven conjecture.
        The field-size terms (sumcheck, commit phase) do not depend on `queries`.  Pass k (the
        number of variables) to get, in the "unique" regime, the smallest query count whose TOTAL
        bound soundness_bits(k, params)["total"] reaches `bits`; ValueError if no count can
        (k + log_blowup too large for the 128-bit extension field).
        """
        q = queries_for(bits, log_blowup, regime)
        params = Params(log_blowup=int(log_blowup), queries=q, arity_log=int(arity_log), final_log=int(final_log))
        if k is None:
            return params
        if regime != "unique":
            raise ValueError("a proven total bound exists only in the 'unique' regime")
        field_terms = 2.0 ** -(_E_BITS - math.log2(2 * k)) + 2.0 ** -(_E_BITS - (k + int(log_blowup)))
        if field_terms >= 2.0 ** -bits:
            raise ValueError("the field-size terms alone exceed 2^-%s at k=%d, log_blowup=%d" % (bits, k, log_blowup))
        while soundness_bits(k, params)["total"] < bits:
            q += 1
            if q > MAX_QUERIES:
                raise ValueError("no admissible query count reaches %s bits" % bits)
            params = Params(log_blowup=int(log_blowup), queries=q, arity_log=int(arity_log), final_log=int(final_log))
        return params

    @staticmethod
    def recommended(bits=100, k=None):
        """The size-optimal provable choice measured in bench/basefold.md: "unique" regime,
        log_blowup 3, arity_log 4, final_log 10 (7 to 12% smaller openings than arity_log 3 for
        k >= 20).  k as in for_security."""
        return Params.for_security(bits, 3, "unique", arity_log=4, final_log=10, k=k)

    def to_bytes(self):
        return bytes([self.log_blowup, self.arity_log, self.final_log]) + int(self.queries).to_bytes(4, "little")


def _valid_params(params):
    """True iff params is a Params whose four fields are exact Python ints in range."""
    if type(params) is not Params:
        return False
    vals = (params.log_blowup, params.queries, params.arity_log, params.final_log)
    if any(type(v) is not int for v in vals):
        return False
    return (1 <= vals[0] <= 8 and 1 <= vals[1] <= MAX_QUERIES
            and 1 <= vals[2] <= MAX_ARITY_LOG and 0 <= vals[3] <= MAX_FINAL_LOG)


def _valid_k(k, params):
    return type(k) is int and 1 <= k <= MAX_LOG_DOMAIN - params.log_blowup


def soundness_bits(k, params, regime="unique"):
    """Soundness of one opening of a 2^k table, in bits, split by term (interactive protocol).

    Returns {"query", "sumcheck", "commit", "total"}.  "commit" and "total" are figures of the
    interactive argument only in the "unique" regime and are None otherwise (see the module
    docstring).  They are floating-point approximations (read them as "about"), not
    outward-rounded, and they cover this opening only: Fiat-Shamir and the composition with
    the protocol that uses the opening are not included."""
    query = params.queries * bits_per_query(params.log_blowup, regime)
    sumcheck = _E_BITS - math.log2(2 * k)
    if regime != "unique":
        return {"query": query, "sumcheck": sumcheck, "commit": None, "total": None}
    commit = _E_BITS - (k + params.log_blowup)
    total = -math.log2(2.0 ** -query + 2.0 ** -sumcheck + 2.0 ** -commit)
    return {"query": query, "sumcheck": sumcheck, "commit": commit, "total": total}


def _schedule(k, params):
    """(steps, final_vars): steps[i] = number of variables folded between oracle i and oracle
    i + 1 (or the final message); the final message has 2^final_vars entries."""
    v, steps = k, []
    while v > params.final_log or not steps:
        s = min(params.arity_log, v)
        steps.append(s)
        v -= s
    return steps, v


# ----------------------------------------------------------------------------
# field helpers
# ----------------------------------------------------------------------------
def _root(n):
    """w_n = 7^((p-1)/n), a primitive n-th root of unity (n a power of two <= 2^32)."""
    return pow(_GEN, (P - 1) // n, P)


def _powers(root, count, xp=np, chunk=1 << 22):
    """uint64[count] = root^0 .. root^(count-1) (log-depth doubling, chunked above `chunk`)."""
    base = xp.ones(1, dtype=xp.uint64)
    step = root % P
    top = min(count, chunk)
    while base.shape[0] < top:
        base = xp.concatenate([base, F.mul(base, U64(step))])
        step = step * step % P
    if count <= chunk:
        return base[:count]
    out = xp.empty(count, dtype=xp.uint64)       # count and chunk are powers of two here
    shift, cur = pow(root, chunk, P), 1
    for s in range(0, count, chunk):
        out[s:s + chunk] = base if cur == 1 else F.mul(base, U64(cur))
        cur = cur * shift % P
    return out


def _bitrev(bits):
    idx = np.arange(1 << bits, dtype=np.int64)
    rev = np.zeros_like(idx)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def _interp3(h, r):
    """Value at r of the degree-2 polynomial with values h[0], h[1], h[2] at 0, 1, 2 (host E)."""
    one = np.array([1, 0], dtype=U64)
    two = np.array([2, 0], dtype=U64)
    rm1 = F.e_sub(r, one)
    rm2 = F.e_sub(r, two)
    l0 = F.e_mul_base(F.e_mul(rm1, rm2), _INV2)
    l1 = F.e_neg(F.e_mul(r, rm2))
    l2 = F.e_mul_base(F.e_mul(r, rm1), _INV2)
    return F.e_add(F.e_add(F.e_mul(h[0], l0), F.e_mul(h[1], l1)), F.e_mul(h[2], l2))


def _mle_eval_ext(v, r):
    """MLE of the E table v (uint64[2^m, 2]) at r (uint64[m, 2]); variable 0 = LSB."""
    for j in range(r.shape[0]):
        lo, hi = v[0::2], v[1::2]
        v = F.e_add(lo, F.e_mul(F.e_sub(hi, lo), r[j][None, :]))
    return v[0]


def _eq_eval(z, r):
    """eq(z, r) = prod_j (z_j r_j + (1 - z_j)(1 - r_j)) for z, r in E^k (host)."""
    one = np.array([1, 0], dtype=U64)
    acc = one.copy()
    for j in range(z.shape[0]):
        zr = F.e_mul(z[j], r[j])
        term = F.e_add(F.e_add(zr, zr), F.e_sub(one, F.e_add(z[j], r[j])))   # 2 z r + 1 - z - r
        acc = F.e_mul(acc, term)
    return acc


def _felts(a, shape):
    """`a` if it is a plain host uint64 array of exactly this shape with canonical entries, else None."""
    if type(a) is not np.ndarray or a.dtype != U64 or a.shape != tuple(shape):
        return None
    if a.size and bool((a >= _P).any()):
        return None
    return a


# ----------------------------------------------------------------------------
# hook (1): Reed-Solomon encoding
# ----------------------------------------------------------------------------
def _ntt_stages(a, tw_half, start=1):
    """Radix-2 butterflies on a bit-reversed input, from span `start` up; tw_half = w_n^0..w_n^(n/2-1)."""
    n = a.shape[0]
    h = start
    while h < n:
        tw = tw_half[::n // (2 * h)]
        a = a.reshape(n // (2 * h), 2, h)
        u = a[:, 0, :]
        v = F.mul(a[:, 1, :], tw[None, :])
        a = np.stack([F.add(u, v), F.sub(u, v)], axis=1).reshape(n)
        h *= 2
    return a


def rs_encode_ref(table, log_blowup):
    """NumPy reference of hook (1)."""
    table = np.ascontiguousarray(table, dtype=U64)
    n = table.shape[0]
    k = n.bit_length() - 1
    if table.ndim != 1 or n != 1 << k:
        raise ValueError("table length must be a power of two")
    N = n << log_blowup
    # Bit-reversed zero-padded input: coefficient i sits at rev_k(i) << log_blowup, so after the
    # first log_blowup butterfly stages every block of 2^log_blowup entries is constant.
    work = np.repeat(table[_bitrev(k)], 1 << log_blowup)
    return _ntt_stages(work, _powers(_root(N), max(N // 2, 1)), start=1 << log_blowup)


def _rs_encode_cupy(table, log_blowup):
    """Default CuPy path: the rs_prepare / ntt_stage kernels of zkprobe/cuda with a twiddle
    table built on the device (the kernels' own table builder is a host loop of N steps)."""
    from ..cuda import kernels as K
    cp = xp_of(table)
    table = cp.ascontiguousarray(table, dtype=cp.uint64)
    n = table.shape[0]
    bits = n.bit_length() - 1 + log_blowup
    N = 1 << bits
    work = cp.empty((1, N), dtype=cp.uint64)
    K._launch("rs_prepare", K._grid(N), table, work, N, n, bits)
    powers = _powers(_root(N), max(N // 2, 1), cp)
    K._ntt_stages(work, powers, N)
    del powers
    return work.reshape(N)


def rs_encode(table, log_blowup):
    """Hook (1): uint64[n] -> uint64[n << log_blowup], codeword[j] = sum_i table[i] w_N^(ij)."""
    if xp_of(table) is np:
        return rs_encode_ref(table, log_blowup)
    return GPU_HOOKS.get("rs_encode", _rs_encode_cupy)(table, log_blowup)


def _rs_encode_ext_host(msg, log_blowup):
    """Verifier-side encoding of a host E message uint64[n, 2] (F_p-linear, so per coordinate)."""
    return np.stack([rs_encode_ref(msg[:, 0], log_blowup), rs_encode_ref(msg[:, 1], log_blowup)], axis=-1)


# ----------------------------------------------------------------------------
# hook (2): Merkle tree
# ----------------------------------------------------------------------------
def _leaf_hash(words):
    return hashlib.sha256(b"\x00" + np.ascontiguousarray(words, dtype="<u8").tobytes()).digest()


def _node_hash(left, right):
    return hashlib.sha256(b"\x01" + left + right).digest()


def merkle_layers_ref(cols):
    """NumPy reference of hook (2)."""
    cols = np.asarray(cols)
    if cols.ndim != 2 or cols.dtype != U64:
        raise ValueError("expected a uint64 matrix")
    L, M = cols.shape
    if M < 1 or M & (M - 1):
        raise ValueError("number of leaves must be a power of two")
    data = np.ascontiguousarray(cols.T, dtype="<u8").tobytes()
    width = 8 * L
    sha = hashlib.sha256
    level = b"".join(sha(b"\x00" + data[i * width:(i + 1) * width]).digest() for i in range(M))
    parts = [level]
    count = M
    while count > 1:
        count //= 2
        level = b"".join(sha(b"\x01" + level[64 * i:64 * i + 64]).digest() for i in range(count))
        parts.append(level)
    return np.frombuffer(b"".join(parts), dtype=np.uint8).reshape(2 * M - 1, 32)


def _merkle_layers_cupy(cols):
    """Default CuPy path: the hash_columns / merkle_level kernels of zkprobe/cuda/sha256.cuh."""
    from ..cuda import pcs_gpu as G
    cp = xp_of(cols)
    cols = cp.ascontiguousarray(cols, dtype=cp.uint64)
    L, M = cols.shape
    tree = cp.empty((2 * M - 1, 32), dtype=cp.uint8)
    G._launch_hash("hash_columns", M, cols, tree[:M], L, M)
    first, count = 0, M
    while count > 1:
        nxt, pairs = first + count, count // 2
        G._launch_hash("merkle_level", pairs, tree[first:nxt], tree[nxt:nxt + pairs], pairs)
        first, count = nxt, pairs
    return tree


def merkle_layers(cols):
    """Hook (2): uint64[L, M] (leaf j = column j) -> uint8[2M - 1, 32], leaves first, root last."""
    if xp_of(cols) is np:
        return merkle_layers_ref(cols)
    return GPU_HOOKS.get("merkle_layers", _merkle_layers_cupy)(cols)


def _leaf_cols(code, s):
    """The hook-(2) input for a codeword whose leaves group 2^s values: leaf j holds
    code[j + t * M] for t < 2^s (M = N >> s); E values contribute their two coordinates in order."""
    xp = xp_of(code)
    M = code.shape[0] >> s
    if code.ndim == 1:
        return xp.ascontiguousarray(code).reshape(1 << s, M)
    return xp.ascontiguousarray(code.reshape(1 << s, M, 2).transpose(0, 2, 1)).reshape(2 << s, M)


def _tree_root(tree):
    return np.ascontiguousarray(to_np(tree[-1]), dtype=np.uint8).tobytes()


def _multiproof_nodes(leaves, depth):
    """For sorted unique leaf indices: per level (leaves upward) the sorted indices of the sibling
    nodes a Merkle multiproof must supply, i.e. those not recomputable from the opened leaves."""
    out, cur = [], np.asarray(leaves, dtype=np.int64)
    for _ in range(depth):
        sib = cur ^ 1
        out.append(sib[~np.isin(sib, cur)])
        cur = np.unique(cur >> 1)
    return out


def _multiproof_root(leaves, hashes, path, depth):
    """Root implied by the leaf hashes (sorted unique indices `leaves`) and the multiproof `path`
    (bytes, 32 per hash, in the order of _multiproof_nodes); None unless `path` is consumed exactly."""
    idx = [int(i) for i in leaves]
    cur, pos = list(hashes), 0
    for _ in range(depth):
        nidx, nxt, i, n = [], [], 0, len(idx)
        while i < n:
            a = idx[i]
            if a & 1 == 0 and i + 1 < n and idx[i + 1] == a + 1:
                left, right = cur[i], cur[i + 1]
                i += 2
            else:
                if pos + 32 > len(path):
                    return None
                sib = path[pos:pos + 32]
                pos += 32
                left, right = (cur[i], sib) if a & 1 == 0 else (sib, cur[i])
                i += 1
            nidx.append(a >> 1)
            nxt.append(_node_hash(left, right))
        idx, cur = nidx, nxt
    if pos != len(path) or len(cur) != 1 or idx != [0]:
        return None
    return cur[0]


# ----------------------------------------------------------------------------
# hook (3): codeword folding
# ----------------------------------------------------------------------------
def _fold_cosets(L, r, x, zinv):
    """Fold whole cosets.  L: uint64[2^s, n] (base) or uint64[2^s, n, 2] (E); column j holds the
    values at the points y_j * zeta^t, t < 2^s, zeta = the primitive 2^s-th root w^(N/2^s).
    r: host uint64[s, 2].  x: uint64[n] = 1 / y_j.  zinv: uint64[max(2^(s-1), 1)] = zeta^(-u).
    Returns uint64[n, 2], the value of the s-fold folded word at y_j^(2^s).  Used by the prover
    (on chunks of a codeword) and by the verifier (on the opened leaves)."""
    xp = xp_of(L)
    for l in range(r.shape[0]):
        half = L.shape[0] // 2
        a, b = L[:half], L[half:]
        tin = F.mul(zinv[::1 << l][:half, None], x[None, :])       # 1 / (point of a[t, j])
        rl = xp.asarray(r[l])[None, None, :]
        if L.ndim == 2:
            sm = F.add(a, b)
            d = F.mul(F.sub(a, b), tin)
            L = F.e_add(F.e_from_base(sm), F.e_mul_base(rl, F.sub(d, sm)))
        else:
            sm = F.e_add(a, b)
            d = F.e_mul_base(F.e_sub(a, b), tin)
            L = F.e_add(sm, F.e_mul(F.e_sub(d, sm), rl))
        L = F.mul(L, _INV2)
        x = F.sqr(x)
    return L[0]


def _zeta_inv(N, s, xp=np):
    """uint64[max(2^(s-1), 1)]: (w_N^(N/2^s))^(-u)."""
    zi = pow(_root(1 << s), P - 2, P)
    return xp.asarray(np.array([pow(zi, u, P) for u in range(max(1 << (s - 1), 1))], dtype=U64))


def _fold_codeword_generic(code, r, arity_log, chunk=None):
    """Hook (3) with array operations only (NumPy or CuPy), in chunks of `chunk` output entries."""
    xp = xp_of(code)
    s = int(arity_log)
    r = np.ascontiguousarray(to_np(r), dtype=U64).reshape(s, 2)
    N = code.shape[0]
    M = N >> s
    if s < 1 or N & (N - 1) or M < 1:
        raise ValueError("codeword length must be a power of two >= 2^arity_log")
    if chunk is None:
        chunk = (1 << 15) if xp is np else (1 << 21)
    C = min(M, chunk)
    winv = pow(_root(N), P - 2, P)
    xs = _powers(winv, C, xp)
    zinv = _zeta_inv(N, s, xp)
    view = code.reshape((1 << s, M) + code.shape[1:])
    out = xp.empty((M, 2), dtype=xp.uint64)
    for j0 in range(0, M, C):
        x = xs if j0 == 0 else F.mul(xs, U64(pow(winv, j0, P)))
        out[j0:j0 + C] = _fold_cosets(view[:, j0:j0 + C], r, x, zinv)
    return out


def fold_codeword_ref(codeword, r, arity_log):
    """NumPy reference of hook (3)."""
    return _fold_codeword_generic(np.asarray(codeword), r, arity_log)


def fold_codeword(codeword, r, arity_log):
    """Hook (3): fold arity_log variables of a codeword (uint64[N] or uint64[N, 2]) -> uint64[N >> arity_log, 2]."""
    if xp_of(codeword) is np:
        return fold_codeword_ref(codeword, r, arity_log)
    return GPU_HOOKS.get("fold_codeword", _fold_codeword_generic)(codeword, r, arity_log)


# ----------------------------------------------------------------------------
# hooks (4), (5): sumcheck round and table fold
# ----------------------------------------------------------------------------
def sumcheck_round_ref(f, W):
    """NumPy reference of hook (4)."""
    f, W = np.asarray(f), np.asarray(W)
    f0, f1 = f[0::2], f[1::2]
    g0, g1 = W[0::2], W[1::2]
    g2 = F.e_sub(F.e_add(g1, g1), g0)
    if f.ndim == 1:
        f2 = F.sub(F.add(f1, f1), f0)
        h = [F.e_sum(F.e_mul_base(g, v), 0) for g, v in ((g0, f0), (g1, f1), (g2, f2))]
    else:
        f2 = F.e_sub(F.e_add(f1, f1), f0)
        h = [F.e_sum(F.e_mul(g, v), 0) for g, v in ((g0, f0), (g1, f1), (g2, f2))]
    return np.stack(h, axis=0)


def _sumcheck_round_cupy(f, W):
    from ..cuda import kernels as K
    cp = xp_of(W)
    f, W = cp.ascontiguousarray(f), cp.ascontiguousarray(W)
    out = K.sumcheck_round_base_ext(f, W) if f.ndim == 1 else K.sumcheck_round_ext_ext(f, W)
    return cp.asnumpy(out)


def sumcheck_round(f, W):
    """Hook (4): the round polynomial of sum_x f[x] W[x] in variable 0 as host uint64[3, 2] = h(0), h(1), h(2)."""
    if xp_of(f) is np and xp_of(W) is np:
        return sumcheck_round_ref(f, W)
    return np.ascontiguousarray(to_np(GPU_HOOKS.get("sumcheck_round", _sumcheck_round_cupy)(f, W)), dtype=U64)


def fold_table_ref(f, r):
    """NumPy reference of hook (5)."""
    f = np.asarray(f)
    r = np.asarray(r, dtype=U64).reshape(1, 2)
    f0, f1 = f[0::2], f[1::2]
    if f.ndim == 1:
        return F.e_add(F.e_from_base(f0), F.e_mul_base(r, F.sub(f1, f0)))
    return F.e_add(f0, F.e_mul(F.e_sub(f1, f0), r))


def _fold_table_cupy(f, r):
    from ..cuda import kernels as K
    cp = xp_of(f)
    f = cp.ascontiguousarray(f)
    r = cp.asarray(np.ascontiguousarray(r, dtype=U64).reshape(2))
    return K.fold_base(f, r) if f.ndim == 1 else K.fold_ext(f, r)


def fold_table(f, r):
    """Hook (5): out[j] = f[2j] + r (f[2j+1] - f[2j]) as uint64[n/2, 2]."""
    if xp_of(f) is np:
        return fold_table_ref(f, r)
    return GPU_HOOKS.get("fold_table", _fold_table_cupy)(f, r)


# Replacement GPU implementations, consulted for CuPy inputs only:  GPU_HOOKS["rs_encode"] = fn.
HOOK_NAMES = ("rs_encode", "merkle_layers", "fold_codeword", "sumcheck_round", "fold_table")
GPU_HOOKS = {}
REFERENCE_HOOKS = {"rs_encode": rs_encode_ref, "merkle_layers": merkle_layers_ref,
                   "fold_codeword": fold_codeword_ref, "sumcheck_round": sumcheck_round_ref,
                   "fold_table": fold_table_ref}
_HOST_BELOW = 1 << 8     # sumcheck tables at most this long are finished on the host


# ----------------------------------------------------------------------------
# data types
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Commitment:
    root: bytes        # Merkle root of the first oracle
    k: int             # number of variables
    params: Params     # echo of the parameters used; the verifier compares it with its own

    def to_bytes(self):
        return bytes(self.root) + bytes([int(self.k)]) + self.params.to_bytes()


@dataclass
class ProverState:
    commitment: Commitment
    table: object      # uint64[2^k], NumPy or CuPy (a reference to the caller's array, not a copy)
    codeword: object   # uint64[2^(k + log_blowup)]
    tree: object       # uint8[2M - 1, 32], hook (2) layout

    @property
    def xp(self):
        return xp_of(self.codeword)


@dataclass
class OpeningProof:
    sumcheck: np.ndarray   # uint64[k, 3, 2]: h(0), h(1), h(2) of every round
    roots: list            # Merkle roots of oracles 1 .. t-1 (32 bytes each); oracle 0 is the commitment
    final: np.ndarray      # uint64[2^final_vars, 2]: the final message
    leaves: list           # per oracle: uint64[n_i, 2^s_i] (oracle 0, base) or uint64[n_i, 2^s_i, 2], sorted by leaf index
    paths: list            # per oracle: uint8[h_i, 32], the Merkle multiproof


def proof_size_bytes(proof):
    """Serialised size: 8 bytes per base element, 16 per extension element, 32 per hash, plus two
    u32 counts per oracle.  Equals len(to_bytes(proof))."""
    leaves, paths = proof.leaves, proof.paths
    if len(leaves) != len(paths):
        raise ValueError("malformed proof")
    size = 8 * proof.sumcheck.size + 32 * len(proof.roots) + 8 * proof.final.size
    for i in range(len(leaves)):
        size += 8 + 8 * leaves[i].size + paths[i].size
    return int(size)


def to_bytes(proof):
    leaves, paths, roots = proof.leaves, proof.paths, proof.roots
    if len(leaves) != len(paths):
        raise ValueError("malformed proof")
    parts = [np.ascontiguousarray(proof.sumcheck, dtype="<u8").tobytes(),
             b"".join(bytes(roots[i]) for i in range(len(roots))),
             np.ascontiguousarray(proof.final, dtype="<u8").tobytes()]
    for i in range(len(leaves)):
        parts.append(len(leaves[i]).to_bytes(4, "little") + len(paths[i]).to_bytes(4, "little"))
        parts.append(np.ascontiguousarray(leaves[i], dtype="<u8").tobytes())
        parts.append(np.ascontiguousarray(paths[i], dtype=np.uint8).tobytes())
    return b"".join(parts)


def from_bytes(data, k, params):
    """Parse to_bytes output for a 2^k table under `params` (the verifier's).  Raises ValueError
    on a malformed string; the result still has to pass verify_*."""
    if not _valid_params(params) or not _valid_k(k, params):
        raise ValueError("bad parameters")
    if type(data) not in (bytes, bytearray, memoryview):
        raise ValueError("expected bytes")
    data = bytes(data)
    steps, fv = _schedule(k, params)
    pos = 0

    def take(nbytes):
        nonlocal pos
        if nbytes < 0 or pos + nbytes > len(data):
            raise ValueError("truncated proof")
        out = data[pos:pos + nbytes]
        pos += nbytes
        return out

    def words(shape):
        count = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(take(8 * count), dtype="<u8").astype(U64).reshape(shape)

    sumcheck = words((k, 3, 2))
    roots = [take(32) for _ in range(len(steps) - 1)]
    final = words((1 << fv, 2))
    leaves, paths = [], []
    for i, s in enumerate(steps):
        n_leaves = int.from_bytes(take(4), "little")
        n_hashes = int.from_bytes(take(4), "little")
        if n_leaves > params.queries:
            raise ValueError("too many leaves")
        leaves.append(words((n_leaves, 1 << s) if i == 0 else (n_leaves, 1 << s, 2)))
        paths.append(np.frombuffer(take(32 * n_hashes), dtype=np.uint8).reshape(n_hashes, 32).copy())
    if pos != len(data):
        raise ValueError("trailing bytes")
    return OpeningProof(sumcheck, roots, final, leaves, paths)


# ----------------------------------------------------------------------------
# transcript and query plan (shared by prover, verifier and the size calculator)
# ----------------------------------------------------------------------------
def _absorb_statement(tr, com, claim):
    tr.absorb(b"basefold/commitment", com.to_bytes())
    tr.absorb(b"basefold/claim", claim)


def _draw_queries(tr, queries, log_leaves):
    """`queries` leaf indices of the first oracle, uniform in [0, 2^log_leaves) up to a relative
    bias < 2^-32 (low bits of a challenge uniform in [0, p)); sampled with replacement."""
    tr.absorb(b"basefold/queries", int(queries))
    mask = (1 << log_leaves) - 1
    return np.array([int(tr.challenge_ext()[0]) & mask for _ in range(queries)], dtype=np.int64)


def _query_plan(k, params, idx0):
    """For query leaf indices idx0 of oracle 0: per oracle (U, rows, pos, log_leaves, s) where U are
    the sorted distinct leaves to open, and for i >= 1 the value folded out of leaf number n of
    oracle i-1 must equal opened_leaves_i[rows[n], pos[n]].  Also returns the positions in the
    final domain (size 2^(final_vars + log_blowup)) of the values folded out of the last oracle."""
    steps, _ = _schedule(k, params)
    logn = k + params.log_blowup
    plan, pts = [], None
    for i, s in enumerate(steps):
        logm = logn - s
        if i == 0:
            U, rows, pos = np.unique(np.asarray(idx0, dtype=np.int64)), None, None
        else:
            J = pts & ((1 << logm) - 1)
            pos = pts >> logm
            U = np.unique(J)
            rows = np.searchsorted(U, J)
        plan.append((U, rows, pos, logm, s))
        pts, logn = U, logm
    return plan, pts


def proof_size_for_queries(k, params, idx0):
    """Exact serialised size of an opening of a 2^k table whose query leaf indices are idx0
    (the size depends on the query positions only through shared leaves and shared path nodes)."""
    steps, fv = _schedule(k, params)
    plan, _ = _query_plan(k, params, idx0)
    size = 48 * k + 32 * (len(steps) - 1) + 16 * (1 << fv)
    for i, (U, _, _, logm, s) in enumerate(plan):
        hashes = sum(len(m) for m in _multiproof_nodes(U, logm))
        size += 8 + len(U) * (8 if i == 0 else 16) * (1 << s) + 32 * hashes
    return int(size)


def proof_size_bound(k, params):
    """Upper bound on the serialised size (no leaf shared, no path node shared)."""
    steps, fv = _schedule(k, params)
    size = 48 * k + 32 * (len(steps) - 1) + 16 * (1 << fv)
    logn = k + params.log_blowup
    for i, s in enumerate(steps):
        logn -= s
        size += 8 + params.queries * ((8 if i == 0 else 16) * (1 << s) + 32 * logn)
    return int(size)


def expected_proof_size(k, params, trials=64, seed=0):
    """Mean / min / max of proof_size_for_queries over `trials` uniformly random query sets."""
    rng = np.random.default_rng(seed)
    steps, _ = _schedule(k, params)
    top = 1 << (k + params.log_blowup - steps[0])
    sizes = [proof_size_for_queries(k, params, rng.integers(0, top, size=params.queries)) for _ in range(trials)]
    return {"mean": float(np.mean(sizes)), "min": int(min(sizes)), "max": int(max(sizes)),
            "bound": proof_size_bound(k, params)}


# ----------------------------------------------------------------------------
# prover
# ----------------------------------------------------------------------------
def commit(table, params=None, xp=np):
    """Commit to a canonical uint64 table of length 2^k (k >= 1).  Returns (Commitment, ProverState).
    With xp = cupy the encoding and the tree are computed and kept on the GPU."""
    params = Params() if params is None else params
    if not _valid_params(params):
        raise ValueError("invalid parameters")
    if xp is np:
        table = np.ascontiguousarray(to_np(table))
    else:
        table = xp.ascontiguousarray(xp.asarray(table))
    if table.ndim != 1 or table.dtype != xp.uint64:
        raise ValueError("table must be a 1-D uint64 array")
    n = int(table.shape[0])
    k = n.bit_length() - 1
    if n != 1 << k or not _valid_k(k, params):
        raise ValueError("table length must be 2^k with 1 <= k <= %d" % (MAX_LOG_DOMAIN - params.log_blowup))
    if bool((table >= _P).any()):
        raise ValueError("table entries must be canonical field elements")
    steps, _ = _schedule(k, params)
    code = rs_encode(table, params.log_blowup)
    tree = merkle_layers(_leaf_cols(code, steps[0]))
    com = Commitment(_tree_root(tree), k, params)
    return com, ProverState(com, table, code, tree)


def inner_product(table, W):
    """sum_x W[x] * table[x] as a host E scalar (table base or E, W an E table, length >= 2)."""
    h = sumcheck_round(table, W)
    return F.e_add(h[0], h[1])


def open_linear(state, W, claim, tr):
    """Prove sum_x W[x] * table[x] == claim for the committed table.  W: uint64[2^k, 2] (NumPy or
    CuPy, moved to the state's device if needed); claim: E scalar.  Returns an OpeningProof (host
    arrays).  The caller must already have absorbed what determines W into `tr`."""
    com = state.commitment
    params, k = com.params, int(com.k)
    xp = state.xp
    steps, fv = _schedule(k, params)
    W = np.ascontiguousarray(to_np(W)) if xp is np else xp.asarray(W)
    if W.shape != (1 << k, 2) or W.dtype != xp.uint64:
        raise ValueError("W must be a uint64 array of shape (2^k, 2)")
    claim = np.ascontiguousarray(to_np(claim), dtype=U64).reshape(2)
    _absorb_statement(tr, com, claim)

    box = {"f": state.table, "g": W, "j": 0}
    msgs = np.zeros((k, 3, 2), dtype=U64)
    rs = np.zeros((k, 2), dtype=U64)

    def rounds(count):
        for _ in range(count):
            f, g = box["f"], box["g"]
            if xp is not np and f.shape[0] <= _HOST_BELOW:
                f, g = to_np(f), to_np(g)
            msg = np.ascontiguousarray(sumcheck_round(f, g), dtype=U64)
            msgs[box["j"]] = msg
            tr.absorb(b"basefold/round", msg)
            r = tr.challenge_ext()
            rs[box["j"]] = r
            box["f"], box["g"] = fold_table(f, r), fold_table(g, r)
            box["j"] += 1

    codes, trees, roots = [state.codeword], [state.tree], []
    final = None
    for i, s in enumerate(steps):
        rounds(s)
        j = box["j"]
        if i + 1 < len(steps):
            code = fold_codeword(codes[-1], rs[j - s:j], s)
            tree = merkle_layers(_leaf_cols(code, steps[i + 1]))
            root = _tree_root(tree)
            roots.append(root)
            tr.absorb(b"basefold/root", root)
            codes.append(code)
            trees.append(tree)
        else:
            final = np.ascontiguousarray(to_np(box["f"]), dtype=U64)
            tr.absorb(b"basefold/final", final)
    rounds(fv)

    idx0 = _draw_queries(tr, params.queries, k + params.log_blowup - steps[0])
    plan, _ = _query_plan(k, params, idx0)
    leaves, paths = [], []
    for (U, _, _, logm, s), code, tree in zip(plan, codes, trees):
        M = 1 << logm
        idx = U[:, None] + (np.arange(1 << s, dtype=np.int64) * M)[None, :]
        leaves.append(np.ascontiguousarray(to_np(code[xp.asarray(idx)]), dtype=U64))
        flat, off = [], 0
        for lvl, nodes in enumerate(_multiproof_nodes(U, logm)):
            flat.append(off + nodes)
            off += M >> lvl
        flat = np.concatenate(flat) if flat else np.zeros(0, dtype=np.int64)
        if flat.size:
            pth = np.ascontiguousarray(to_np(tree[xp.asarray(flat)]), dtype=np.uint8).reshape(-1, 32)
        else:
            pth = np.zeros((0, 32), dtype=np.uint8)
        paths.append(pth)
    return OpeningProof(msgs, roots, final, leaves, paths)


def open_point(state, z, tr):
    """Open the committed multilinear at z (uint64[k, 2]).  Returns (value, proof): value = f~(z)
    as a host E scalar, proof an OpeningProof for W = eq(z, .).  Absorbs z."""
    from ..mle import eq_table
    k = int(state.commitment.k)
    z = np.ascontiguousarray(to_np(z), dtype=U64)
    if z.shape != (k, 2) or bool((z >= _P).any()):
        raise ValueError("point must be a canonical uint64 array of shape (k, 2)")
    tr.absorb(b"basefold/point", z)
    W = eq_table(state.xp.asarray(z))
    value = inner_product(state.table, W)
    return value, open_linear(state, W, value, tr)


# ----------------------------------------------------------------------------
# verifier (host NumPy only; never calls a hook)
# ----------------------------------------------------------------------------
# Every object the prover supplies (commitment, claim / point / value, proof) is first rebuilt by
# zkprobe.canon as a deep copy made of exact builtin types, plain NumPy arrays and genuine classes
# of this package, so that a value is read once and cannot misreport its type, length or content.
# The commitment is then rebuilt from its root, its k and the VERIFIER's Params.
def verify_linear(com, claim, proof, tr, w_eval, params, *, k):
    """Check an opening of sum_x W[x] f[x] == claim.  w_eval: callable taking the sumcheck point
    r (host uint64[k, 2]) and returning W~(r) as an E scalar; the verifier computes it from the
    structure of W.  params: the verifier's own Params.  k: the number of variables the
    VERIFIER expects (required; a commitment with another k is rejected, the size is never
    taken from the commitment object alone).  Returns bool; never raises.
    Binding is the caller's job: this function cannot see what W means.  Before calling, the
    transcript tr must have absorbed the run context, the commitment and everything that
    determines W (or a description of its derivation) and the claim; the integrated verifiers
    (chain_c, pbsproof_c) derive all of them from their own transcript."""
    try:
        if type(k) is not int:
            return False
        com, claim, proof, params = canon_all(com, claim, proof, params)
        if type(com) is not Commitment or com.k != k:
            return False
        return _verify(com, claim, proof, tr, w_eval, params) is True
    except Exception:
        return False


def verify_point(com, z, value, proof, tr, params, *, k):
    """Check an opening f~(z) == value produced by open_point (k: the verifier's expected number
    of variables, required).  Returns bool; never raises."""
    try:
        if type(k) is not int:
            return False
        com, z, value, proof, params = canon_all(com, z, value, proof, params)
        if type(com) is not Commitment or type(com.k) is not int or com.k != k or not 1 <= com.k <= MAX_LOG_DOMAIN:
            return False
        z = _felts(z, (com.k, 2))
        if z is None:
            return False
        tr.absorb(b"basefold/point", z)
        return _verify(com, value, proof, tr, lambda r: _eq_eval(z, r), params) is True
    except Exception:
        return False


def _verify(com, claim, proof, tr, w_eval, params):
    """Inputs are canonical objects (see above).  Returns True or False."""
    # --- parameters and shapes: everything is derived from the verifier's params and com.k ---
    if not _valid_params(params):
        return False
    if type(com) is not Commitment or type(proof) is not OpeningProof:
        return False
    root, k, echo = com.root, com.k, com.params
    if type(root) is not bytes or len(root) != 32:
        return False
    if not _valid_k(k, params):
        return False
    if not _valid_params(echo) or echo != params:       # the prover's echo must match ...
        return False
    com = Commitment(root, k, params)                    # ... and only the verifier's copy is used
    b = params.log_blowup
    steps, fv = _schedule(k, params)
    t = len(steps)
    roots, leaves, paths = proof.roots, proof.leaves, proof.paths
    claim = _felts(claim, (2,))
    sc = _felts(proof.sumcheck, (k, 3, 2))
    final = _felts(proof.final, (1 << fv, 2))
    if claim is None or sc is None or final is None:
        return False
    if type(roots) is not list or type(leaves) is not list or type(paths) is not list:
        return False
    if len(roots) != t - 1 or len(leaves) != t or len(paths) != t:
        return False
    all_roots = [root]
    for i in range(t - 1):
        r = roots[i]
        if type(r) is not bytes or len(r) != 32:
            return False
        all_roots.append(r)

    # --- sumcheck replay, interleaved with the oracle roots ---
    _absorb_statement(tr, com, claim)
    rs = np.zeros((k, 2), dtype=U64)
    cur, j = claim, 0

    def rounds(count, cur, j):
        for _ in range(count):
            h = sc[j]
            if not np.array_equal(F.e_add(h[0], h[1]), cur):
                return None, j
            tr.absorb(b"basefold/round", h)
            r = tr.challenge_ext()
            rs[j] = r
            cur = _interp3(h, r)
            j += 1
        return cur, j

    for i in range(t):
        cur, j = rounds(steps[i], cur, j)
        if cur is None:
            return False
        if i + 1 < t:
            tr.absorb(b"basefold/root", all_roots[i + 1])
        else:
            tr.absorb(b"basefold/final", final)
    cur, j = rounds(fv, cur, j)
    if cur is None or j != k:
        return False
    f_r = _mle_eval_ext(final, rs[k - fv:])
    w_r = _felts(np.array(to_np(w_eval(rs.copy())), dtype=U64).reshape(-1), (2,))
    if w_r is None or not np.array_equal(cur, F.e_mul(f_r, w_r)):
        return False

    # --- query phase ---
    idx0 = _draw_queries(tr, params.queries, k + b - steps[0])
    plan, final_pts = _query_plan(k, params, idx0)
    if len(plan) != t:
        return False
    prev, rpos, logn = None, 0, k + b
    for i in range(t):
        U, rows, pos, logm, s = plan[i]
        lv = _felts(leaves[i], (len(U), 1 << s) if i == 0 else (len(U), 1 << s, 2))
        pth = paths[i]
        if lv is None or type(pth) is not np.ndarray or pth.dtype != np.uint8:
            return False
        if pth.shape != (sum(len(m) for m in _multiproof_nodes(U, logm)), 32):
            return False
        # the value folded out of the previous oracle is the one opened here
        if i > 0 and not np.array_equal(lv[rows, pos], prev):
            return False
        hashes = [_leaf_hash(lv[n]) for n in range(len(U))]
        if _multiproof_root(U, hashes, pth.tobytes(), logm) != all_roots[i]:
            return False
        winv = pow(_root(1 << logn), P - 2, P)
        x = np.array([pow(winv, int(u), P) for u in U], dtype=U64)
        prev = _fold_cosets(np.swapaxes(lv, 0, 1), rs[rpos:rpos + s], x, _zeta_inv(1 << logn, s))
        rpos += s
        logn = logm
    # the fold of the last oracle is the encoding of the final message
    enc = _rs_encode_ext_host(final, b)
    return bool(np.array_equal(enc[final_pts], prev))
