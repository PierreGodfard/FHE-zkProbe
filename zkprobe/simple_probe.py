"""Simple zk-probe (the BASELINE of the FHE probe): Bob knows the probe weights.

Three modes.  In all of them the weights w (integers in [-128, 128]) and the
integer constant c (bias and threshold folded: the threshold is theta = -c)
are public, and the activations are Bob's private witness, a VIRTUAL polynomial:
the proof ends in ONE evaluation claim on it (an EvalClaim, the interface of
probe.py), which the proof of inference must discharge.

  (a) score mode                  prove_score  / verify_score   reveals s = <w, x> + c
  (b) decision bit, transparent   prove_bit    / verify_bit     COST BASELINE, hides nothing
  (c) decision bit, zero-knowledge prove_bit_zk / verify_bit_zk reveals [s >= 0] and nothing else

(a) SCORE MODE
Public statement: w, c, the claimed score s.
Proof: one product sumcheck of  sum_i x_i * w_i = s - c  over the activation
vector x.  The verifier evaluates the multilinear extension of w herself in
O(d) and is left with an EvalClaim x~(r) = y on the activation polynomial:
EXACTLY the interface of probe.py, so pooling.py and the proof of inference
plug in unchanged.  The only differences from probe.py are that the
coefficient vector is w itself (no batching of a d x n LWE matrix) and that
the output is the integer score (no ciphertext).  Optional token pooling
uses the existing layer.

(b) TRANSPARENT DECISION-BIT MODE.  Public: w, c, the bound 2^k on |s|, the
bit z = [s >= 0].  Bob commits (Ligero, default parameters) to the k bits of
m, where s = m if z = 1 and s = -1 - m if z = 0 (0 <= m < 2^k); the commitment
is absorbed before any challenge.  Then (1) the product sumcheck
sum_i x_i w_i = v as in score mode, whose claim v is NOT a public input: the
verifier reads it off the first round message (v = h(0) + h(1)); (2) ONE
batched degree-3 sumcheck over the committed table b, for random tau, alpha:
    sum_j [ eq(tau, j) b_j (b_j - 1) + alpha * b_j * 2^j ] = alpha * M(v, z),
with M = v + c if z = 1 and -1 - c - v if z = 0 (the bit check and the linear
functional "v is what the committed bits say given z"), ending in ONE opening
of the commitment.  Since 2^k < P/2 the field equations pin the integer m.

WHAT LEAKS IN (a) AND (b): everything.  The sumcheck is transparent: the round
messages and y = x~(r) are linear functions of Bob's activations.  In (b) the
first round message sums to v = s - c, so the verifier LEARNS THE SCORE, and
at this table size (32 entries for k = 30) the Ligero opening opens every
column, i.e. it reveals the whole bit table.  Mode (b) is kept as a cost
baseline with the structure (commitment + bit check + sumcheck + opening) of
the real thing; mode (c) is the real thing.
PADDING in (b).  The entries j >= k of the committed bit table are forced to
zero by a third batched term (beta * b_j * [j >= k]), so the table is unique.

HEADER (modes a and b).  Before any challenge both sides absorb the domain
(mode), the width d, the PADDED row count, the actual token prefix n_tokens,
poly_id, act_bits and, in mode (b), k and the commitment; then w, c and the
public output.  An unpadded [3, d] tensor on the prover side and T = 4,
n_tokens = 3 on the verifier side give the same header.  The NONCE / run
context is NOT part of these transparent APIs: the caller absorbs it (with
the binding of x) before calling.  Mode (b) needs d >= 2 (refused otherwise).

WHAT BINDS THE ACTIVATIONS.  The BARE APIs of every mode (prove_score /
verify_score, prove_bit / verify_bit, prove_bit_zk / verify_bit_zk) commit to
nothing: their challenges depend on the activations ONLY through whatever the
caller absorbed into the transcript before calling (a binding commitment to the
activation polynomial, as in zkprobe/probe.py).  Without that, the returned
EvalClaim is about a witness the prover is still free to choose.  The
wrappers prove_bit_zk_committed / verify_bit_zk_committed are the exception:
they commit to the masked table through the MaskedActivations stand-in (a
hiding commitment that binds X and the mask but proves neither their origin
nor their range), bind it before the proof and open it at the final claim.
The bare APIs also take the run context from the caller.  The integer
statement also assumes the range of x that the caller enforces elsewhere:
signed ``act_bits``-bit activations (default 8), from which the verifier
derives the public bound  |s| <= d * tokens * 128 * 2^(act_bits-1) + |c|
(score_bound).  verify_score rejects a claimed score that is not a plain int
inside that range (so s + p, which has the same residue, is rejected) and
absorbs the canonical integer.

VERIFIER ENTRY (all modes).  Proofs are Python objects, so every verifier
here first rebuilds what the prover handed over as a deep copy made of exact
builtin types, plain numpy arrays and genuine classes of this package
(zkprobe/canon.py), and requires the expected class.  A list whose len() lies
(which made the PCS verifiers skip every Merkle path), an int subclass, an
object array are rejected before any check reads them.  verify_bit also
checks that score_bound(d, c, tokens, act_bits) + 2^k < p, the condition of
its integer argument, and _check_w tests the weight range without abs()
(abs(-2^63) overflows).

(c) ZERO-KNOWLEDGE DECISION-BIT MODE  (prove_bit_zk / verify_bit_zk)
====================================================================
Statement.  Public: w (|w_i| <= 128), c (|c| <= 2^60), the number T of
activation vectors (tokens: each gets its own bit and all are proven
together), act_bits, a context string chosen by Alice (at least 16 bytes:
nonce, model, layer), the commitment parameters, and the bits z_0..z_{T-1}.
Claim, for the table X[T, d] behind the returned evaluation claim (t is the
token index, theta = -c the threshold):
    z_t = [ <w, X_t> + c >= 0 ]  =  [ <w, X_t> >= theta ]    for every t < T,
PROVIDED the entries of X are signed act_bits-bit integers (a precondition,
see LIMITS).  Alice learns the T bits and nothing else about the scores or
about X.  Supported sizes: 1 <= d <= 2^24, 1 <= T <= 2^16, act_bits <= 32, and
at least two padded activation cells (d = T = 1 is refused: one cell cannot
be masked).

Encoding, and the integer-range argument.  Smax = d * 128 * 2^(act_bits-1) + |c|
(score_bound) bounds |S_t| for S_t = <w, X_t> + c: the verifier checks
|w_i| <= 128 herself, and |X_ti| <= 2^(act_bits-1) is the precondition.  Let
K = bitlength(Smax), so Smax < 2^K; K <= 62 because score_bound refuses
Smax >= 2^62 (d = 4096, 8-bit activations, |c| < 2^26: K = 27).  Then
0 < S_t + 2^K < 2^(K+1), and bit K of S_t + 2^K is [S_t >= 0].  Bob commits to
the K LOW bits b_t0..b_t,K-1 of S_t + 2^K; the top bit is the public z_t.
The proof establishes, in F_p,
  (i)  b (b - 1) = 0 for every cell of the bit half of the committed table
       (padding cells included; the mask half R' is unconstrained), so every
       such cell is 0 or 1 (a field has no zero divisors);
  (ii) sum_{j<K} 2^j b_tj = <w, X_t> + c + (1 - z_t) 2^K     for every t < T.
By (i), M_t = sum_j 2^j b_tj is an INTEGER in [0, 2^K), equal to its field
image because 2^K <= 2^62 < p.  The integer D_t = M_t - (1 - z_t) 2^K - S_t
has |D_t| <= 2^K + |S_t| < 2^(K+1) <= 2^63 < p, and (ii) says p divides D_t,
hence D_t = 0:  S_t = M_t >= 0 if z_t = 1,  S_t = M_t - 2^K < 0 if z_t = 0.
No wrap mod p is possible: the integers involved are the K committed bits
(range-checked by (i)), the public bit, and S_t (bounded by Smax), and every
combination that is compared has absolute value below 2^63 < p =
2^64 - 2^32 + 1.  The score is never a number supplied by the prover (the
forgery found in score mode was a score checked only mod p).

Two tables.  d', T', nb are d, T, K rounded up to powers of two (nb >= 2).
  A^ = [X | R]      2 T' d' cells, index e T' d' + t d' + i.  THE MASKED
                    ACTIVATION POLYNOMIAL: X zero padded, R uniform in F_p.
                    Virtual: not committed here.  The caller binds it before
                    the proof and discharges the one claim on it; R is the
                    caller's randomness, fresh, used for this claim only.
  B^ = [bits | R']  2 T' nb cells, index e T' nb + t nb + j: bits zero
                    padded, R' uniform.  Committed here (pcs/ligero_zk.py).
The second halves only mask ONE evaluation of each table (the argument of
zkproof.py: R -> R~(r') is an F_p-linear map onto E unless every coordinate of
the half's point r' lies in F_p; the eq(r', .) entries sum to 1 and their
partial sums are the coordinates of r', so a rank-1 map forces all of them into
F_p.  Then (1 - r_e) X~(r') + r_e R~(r') is uniform when r_e != 0).  The mask
half of A^ has log d' + log T' >= 1 variables (d = T = 1 is refused: with one
cell the map has rank 1 and y would determine x), that of B^ has
log nb + log T' >= 1 (nb >= 2).  They have weight zero in the sum.

One sumcheck.  Challenges sigma (token batching), tau, alpha, beta, rho, all
drawn after the two commitments below and after Q.  Put omega_t =
eq(sigma, t) for t < T and 0 on padding rows; lin(j, t) = -2^j omega_t on the
K T real bit cells and beta on the padding cells.  The verifier computes
C = sum_{t<T} omega_t (-c - (1 - z_t) 2^K), and the claim is
    sum_{(i,t,e)} A^(i,t,e) w_i omega_t (1 - e)
  + sum_{(j,t,e)} (1 - e) [ lin(j,t) B^(j,t,e)
                            + alpha eq(tau,(j,t)) B^(j,t,e) (B^(j,t,e) - 1) ]  =  C:
(ii) batched over the tokens by eq(sigma, .), (i) batched over the cells by
eq(tau, .), and "the padding cells sum to zero" by beta, which with (i) makes
each of them zero (they carry no power of two in (ii): this fixes the table
uniquely, it is not needed for soundness).  The two sums live on
cubes of nA = log d' + log T' + 1 and nB = log nb + log T' + 1 variables;
both are embedded in one cube of n = max(nA, nB) variables, each as a
function of its first variables only, scaled by 2^-(n-nA) resp. 2^-(n-nB).
Rounds 0..nB-1 have degree 3, the others degree 2.  The inner product
<w, X_t> never exists as a value in the proof: it is one summand of a single
sum whose total is the public C.
Masking (Chiesa-Forbes-Spooner / Libra, the approach of zkproof.py): before
any challenge Bob commits (hiding) to
    q(z) = q_0 + sum_j sum_{e=1..deg_j} a_je z_j^e,     q_0, a_je uniform in E,
and sends Q = sum of q over the cube; the sumcheck runs on the sum above plus
rho q, with claim C + rho Q.  Final check (r = the round challenges):
    last claim = 2^-(n-nA) y w~(r_i) omega~(r_t) (1 - r_e)
               + 2^-(n-nB) (1 - r_e') [ lin~(r) yb + alpha eq(tau, r) yb (yb - 1) ]
               + rho q(r),
with y = A^~(r_0..r_{nA-1}) and yb = B^~(r_0..r_{nB-1}).  Each part reads its
own coordinates of r: (r_i, r_t, r_e) = the first log d', next log T', last
of the first nA challenges for the activation part, and the first log nb,
next log T', last of the first nB challenges for the bit part (so omega~ is
evaluated at two different points).  yb and q(r) are proven by one hiding
opening each; y is the value of the returned EvalClaim.
Fiat-Shamir order: [caller: binding of A^], statement (domain, sizes, PCS
parameters, w, c, context, bits), commitment to B^, commitment to q, Q, then
sigma, tau, alpha, beta, rho, the claim C + rho Q (a derived public value),
the rounds, then y, yb, q(r), then the two openings.

EVERYTHING THE PROOF REVEALS, and why it is simulatable from (w, c, T,
context, bits) alone (honest verifier, random-oracle model):
  1. two Merkle roots (B^ and q): salted hashes of columns of codewords whose
     rows are padded with fresh randomness (ligero_zk.py);
  2. Q: uniform in E (q_0 is uniform and enters Q with the factor 2^n);
  3. the round messages: round j has deg_j + 1 coefficients; one is fixed by
     h(0) + h(1) = the current claim, the other deg_j are shifted by
     rho 2^(n-j-1) a_je.  For rho != 0 they are uniform given everything
     sent before (q -> (Q, free coefficients of all rounds) is a triangular
     bijection, as in zkproof.py); the claim of round 0 is the public
     C + rho Q;
  4. y: uniform in E (the half R of A^);
  5. yb: uniform in E (the half R' of B^);
  6. q(r): the unique value satisfying the final check given 3, 4 and 5;
  7. the two opening proofs: simulatable from the opened values yb and q(r)
     by the masked-Ligero argument (one opening per commitment);
  8. the sizes and the number of rounds: functions of (d, T, c, act_bits,
     PCS parameters) only.
Nothing else is sent: no evaluation of X, of the bits or of <w, X_t> appears
unmasked.  (With the stand-in below, ZKBitCommittedProof adds a third root
and a third opening of the same kind: the hiding commitment to A^, opened
once at the claim point, which reveals y and nothing more.)  For items 2 to 6, tests/test_simple_probe.py runs this simulator
and then, for two different activation tables with the same bits, solves for
the prover randomness under which the honest prover code outputs exactly the
simulated view: randomness -> view is a bijection for every witness, so these
items are IDENTICALLY distributed whatever X is.  Items 1 and 7 rest on the
textbook argument for the backend (ligero_zk.py docstring), which has not
been proven for that code.  EXCEPTIONAL SET (complete for the sumcheck
layer): rho = 0, r_e = 0 or r_e' = 0 (1/|E| = 2^-128 each), every coordinate
of the A^ mask-half point in F_p (p^-(nA - 1)), every coordinate of the B^
mask-half point in F_p (p^-(nB - 1)); in total at most 2/p + 3/|E|, about
2^-63.  The argument needs R, R' and q FRESH and independent of everything
else: R' and q are drawn inside prove_bit_zk (os.urandom); R is the caller's
(MaskedActivations draws it fresh, binds it once and opens it once; a
caller-supplied mask is the caller's responsibility, and only an all-zero
mask is detected).

Soundness (an estimate; no proof for this exact code).  A^ is fixed by the
caller's binding, B^ and q by their commitments, all before any challenge;
Q is absorbed BEFORE rho (reordering this breaks soundness).  Errors:
batching (2 log T' + log nb + 2) / |E|, sumcheck (3 nB + 2 (n - nB)) / |E|,
1 / |E| for rho, and two masked-Ligero openings at the VERIFIER's parameters
(the estimates of pcs/ligero.py, plus 1 / |E| each for their own challenge),
under Fiat-Shamir in the random-oracle model without grinding.  Hiding costs no soundness beyond the term for rho
and the second opening.  The verifier derives every size from (len(w), T, c,
act_bits, her PCS parameters), canonicalises the proof object first (see
VERIFIER ENTRY), rebuilds both commitments from a 32-byte root and her own
values, and rejects any element that is not a canonical uint64.

LIMITS of mode (c)
  * The range of X is a PRECONDITION and is not proven here: if the table
    behind the claim is not made of signed act_bits-bit integers, (ii) holds
    only mod p and an accepted bit can be wrong (demonstrated in
    tests/test_simple_probe.py, test_zk_limit_activation_range_is_a_precondition).
    In the full protocol the bound comes from the proof of inference; a
    zero-knowledge range proof of a committed table is not built
    (rangeproof.py is transparent).
  * Nothing here binds A^.  The caller must absorb a binding to BOTH halves
    before calling and must have the returned claim discharged in zero
    knowledge.  verify_bit_zk accepting means nothing until then (a prover
    can shift a lie into y: see test_zk_flipped_bit_rejected), and the
    module cannot check that the mask half R is uniform, fresh and used
    once: with R = 0 the value y would reveal X~(r) (the prover refuses an
    all-zero mask, no more).  poly_id is absorbed into the transcript
    (header "zkbit/poly_id") but is only a label: nothing checks that it
    names the polynomial that is actually committed or discharged.
    MaskedActivations is a stand-in that binds and discharges with a hiding
    commitment, and prove_bit_zk_committed / verify_bit_zk_committed wrap
    bind, prove, discharge in the only safe order.
  * act_bits is Alice's input: K is derived from HER value, so the range
    guarantee she gets from the proof of inference must be at least as
    strict as the act_bits she passes here.
  * Zero knowledge is honest-verifier, in the random-oracle model, for one
    proof per mask (R, R', q are one-time).  Alice still learns one bit per
    token about a half-space she chose (she picks w and c); with T > 1 she
    learns T separate bits, not an OR of them.
  * No token pooling in this mode (it would be a change of the public weight
    omega_t to the prefix mask, as in zkproof.py; not built).
  * Size: the proof is two masked-Ligero openings of about 115 kB each at 241
    queries (mostly Merkle paths) plus under 1 kB; merging the two
    commitments into one would save about half and is not done.
"""
from dataclasses import dataclass

import numpy as np

from .canon import canon, CanonError
from .claims import EvalClaim
from .errors import VerificationError
from .field import P, xp_of, to_np, from_int, e_from_base, e_mul, e_eq
from .mle import pad_pow2, log2_exact, mle_eval
from .sumcheck import prove_product_sumcheck, verify_product_sumcheck
from . import pooling

DOMAIN = b"zkprobe/simple-probe/score/v1"


@dataclass
class SimpleProof:
    rounds: object   # numpy E[m, 3]
    y: object        # numpy E scalar: claimed x~(r)
    pool: object = None   # pooling.PoolProof or None

    def to_bytes(self):
        out = (np.ascontiguousarray(to_np(self.rounds)).astype("<u8").tobytes()
               + np.ascontiguousarray(to_np(self.y)).astype("<u8").tobytes())
        if self.pool is not None:
            out += (np.ascontiguousarray(to_np(self.pool.rounds)).astype("<u8").tobytes()
                    + np.ascontiguousarray(to_np(self.pool.y)).astype("<u8").tobytes())
        return out

    @property
    def size_bytes(self):
        return len(self.to_bytes())


def plain_score(w, c, x):
    """The plaintext rule: s = <w, x> + c (python int); decision = s >= 0."""
    return int(np.dot(np.asarray(to_np(w), dtype=np.int64),
                      np.asarray(to_np(x), dtype=np.int64))) + int(c)


def _check_w(w):
    """Public weights: a non-empty vector of integers in [-128, 128].  The
    range is tested WITHOUT abs(): abs(-2^63) overflows back to -2^63."""
    wh = np.asarray(to_np(w))
    if wh.ndim != 1 or wh.size == 0 or wh.dtype.kind != "i":
        raise VerificationError("weights must be a non-empty vector of integers in [-128, 128]")
    w64 = wh.astype(np.int64)
    if int(w64.min()) < -128 or int(w64.max()) > 128:
        raise VerificationError("weights must be a non-empty vector of integers in [-128, 128]")
    return wh


def _canon_proof(obj, cls, what="proof"):
    """Verifier entry gate: a deep copy of a prover-supplied object made only
    of exact builtin types, plain numpy arrays and genuine classes of this
    package (zkprobe/canon.py), of exactly the expected class.  A list whose
    len() lies, an int subclass, an object array ... are rejected here, before
    any check reads them."""
    try:
        out = canon(obj)
    except CanonError as exc:
        raise VerificationError("%s is not a canonical object: %s" % (what, exc))
    if type(out) is not cls:
        raise VerificationError("%s is not a %s" % (what, cls.__name__))
    return out


C_MAX = 1 << 60          # |c| above this is rejected (far below P/2)
BOUND_MAX = 1 << 62      # the public score bound must stay below P/2
ACT_BITS = 8


def _plain_int(v, name, strict=False):
    """Canonical python int, or VerificationError.  strict: only type int
    (values sent by the prover); otherwise numpy integers are accepted too
    (the verifier's own public parameters).  bool and floats are rejected."""
    ok = type(v) is int if strict else (
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)))
    if not ok:
        raise VerificationError("%s must be a plain integer" % name)
    return int(v)


def score_bound(d, c, tokens=1, act_bits=ACT_BITS):
    """Public bound B with |<w, x> + c| <= B for signed 8-bit w and signed
    act_bits-bit x summed over ``tokens`` rows.  Raises if not far below P/2."""
    c = _plain_int(c, "c")
    tokens = _plain_int(tokens, "token count")
    act_bits = _plain_int(act_bits, "act_bits")
    if abs(c) > C_MAX:
        raise VerificationError("constant c outside the public range")
    if tokens < 1 or not 1 <= act_bits <= 32:
        raise VerificationError("bad token count or activation bit width")
    b = int(d) * tokens * 128 * (1 << (act_bits - 1)) + abs(c)
    if b >= BOUND_MAX or 2 * b >= P - 1:
        raise VerificationError("public score bound too large for the field")
    return b


def _pow2ceil(v):
    return 1 << max(0, int(v) - 1).bit_length()


def _header(transcript, wh, rows, n_tok, poly_id, act_bits):
    """Common header of the transparent modes, absorbed before any challenge: width d,
    the PADDED row count (1 without pooling), the actual token prefix, the label of the
    activation polynomial and the activation bit width the bound is computed from.  A
    prover passing an unpadded [3, d] tensor and a verifier passing T = 4, n_tokens = 3
    absorb the same header (review finding A3)."""
    if type(poly_id) is not str:
        raise VerificationError("poly_id must be a str")
    transcript.absorb("header", (int(wh.shape[0]), _pow2ceil(rows), int(n_tok), int(act_bits)))
    transcript.absorb("poly_id", poly_id)


def _absorb(transcript, wh, c, s, rows, n_tok, poly_id, act_bits):
    transcript.absorb("domain", DOMAIN)
    _header(transcript, wh, rows, n_tok, poly_id, act_bits)
    transcript.absorb("w", wh.astype(np.int64).astype(np.uint64))
    transcript.absorb("c", int(c))
    transcript.absorb("s", int(s))


def _prover_rows(X, n_tokens):
    """(padded-row source, actual prefix) of the prover's statement."""
    if X is None:
        return 1, 1
    nt = X.shape[0] if n_tokens is None else n_tokens
    if isinstance(nt, (bool, np.bool_)) or not isinstance(nt, (int, np.integer)) \
            or not 0 < int(nt) <= X.shape[0]:
        raise ValueError("n_tokens must be an integer in [1, rows]")
    return X.shape[0], int(nt)


def _verifier_rows(T, n_tokens):
    if T is None:
        if n_tokens is not None:
            raise VerificationError("n_tokens given without a padded token count T")
        return 1, 1
    return T, (T if n_tokens is None else n_tokens)


def prove_score(w, c, x_int, transcript, X=None, n_tokens=None, poly_id="activations",
                sumcheck=prove_product_sumcheck, pool_prove=None, act_bits=ACT_BITS):
    """Bob.  x_int: int vector [d] (already pooled), or pass X [T, d] (then
    x = sum of the first n_tokens rows, default all rows of X, and the claim is
    reduced to X by the existing pooling layer; X may be unpadded: the verifier
    passes the padded count T and n_tokens).  act_bits must be the verifier's.
    Returns (s, SimpleProof, EvalClaim)."""
    wh = _check_w(w)
    xp = xp_of(X if X is not None else x_int)
    rows, n_tok = _prover_rows(X, n_tokens)
    if X is not None:
        x_int = pooling.pool_sum(X, n_tok)
    s = plain_score(wh, c, x_int)
    _absorb(transcript, wh, c, s, rows, n_tok, poly_id, act_bits)
    x = pad_pow2(from_int(xp.asarray(x_int)), axis=0)
    g = e_from_base(pad_pow2(from_int(xp.asarray(wh.astype(np.int64))), axis=0))
    claim = np.array([(s - int(c)) % P, 0], dtype=np.uint64)
    msgs, r, y, _ = sumcheck(x, g, claim, transcript, label="simple/sumcheck")
    transcript.absorb("simple/y", y)
    ec = EvalClaim(poly_id, r, y)
    pool = None
    if X is not None:
        pool, ec = (pool_prove or pooling.prove_pooled_claim)(
            X, ec, transcript, poly_id=poly_id, n_tokens=n_tok)
    return s, SimpleProof(rounds=msgs, y=y, pool=pool), ec


def verify_score(w, c, s, proof, transcript, T=None, n_tokens=None, poly_id="activations",
                 act_bits=ACT_BITS):
    """Alice.  T: padded token count if the proof includes pooling (else None).
    Returns the EvalClaim left for the proof of inference; raises on failure.
    The claimed score must be a plain int in [-B, B], B = score_bound(...)."""
    proof = _canon_proof(proof, SimpleProof)
    if proof.pool is not None and type(proof.pool) is not pooling.PoolProof:
        raise VerificationError("malformed pooling proof")
    wh = _check_w(w)
    c = _plain_int(c, "c")
    if T is not None:
        T = _plain_int(T, "T")
    if n_tokens is not None:
        n_tokens = _plain_int(n_tokens, "n_tokens")
    tokens = 1 if T is None else (T if n_tokens is None else n_tokens)
    bound = score_bound(wh.shape[0], c, tokens, act_bits)
    s = _plain_int(s, "claimed score", strict=True)
    if not -bound <= s <= bound:
        raise VerificationError("claimed score outside the public range")
    _absorb(transcript, wh, c, s, *_verifier_rows(T, n_tokens), poly_id, act_bits)
    wf = pad_pow2(from_int(wh.astype(np.int64)), axis=0)
    m = log2_exact(wf.shape[0])
    y = np.asarray(to_np(proof.y))
    if y.shape != (2,) or y.dtype != np.uint64 or bool((y >= np.uint64(P)).any()):
        raise VerificationError("malformed y")
    claim = np.array([(s - c) % P, 0], dtype=np.uint64)
    r, final = verify_product_sumcheck(proof.rounds, claim, m, transcript,
                                       label="simple/sumcheck")
    w_r = to_np(mle_eval(wf, r, base=True))          # O(d), by the verifier
    if not e_eq(final, e_mul(y, w_r)):
        raise VerificationError("simple probe: final sumcheck claim != y * w~(r)")
    transcript.absorb("simple/y", y)
    ec = EvalClaim(poly_id, r, y)
    if T is not None:
        if proof.pool is None:
            raise VerificationError("missing pooling proof")
        ec = pooling.verify_pooled_claim(T, wf.shape[0], ec, proof.pool, transcript,
                                         poly_id=poly_id, n_tokens=n_tokens)
    elif proof.pool is not None:
        raise VerificationError("unexpected pooling proof")
    return ec


# ---------------------------------------------------------------- decision bit
from .field import e_add, e_sub, e_mul_base, e_from_ints   # noqa: E402
from .mle import eq_table                                  # noqa: E402
from .pcs import ligero                                    # noqa: E402
from . import sc_helpers as _gc                             # noqa: E402

DOMAIN_BIT = b"zkprobe/simple-probe/bit/v1"
K_DEFAULT = 30


@dataclass
class BitProof:
    com: object      # ligero.Commitment to the padded bit table
    rounds: object   # E[m, 3]   inner-product sumcheck (first message sums to v)
    y: object        # E scalar  x~(r)
    brounds: object  # E[mb, 4]  batched bit check + linear functional
    yb: object       # E scalar  b~(rb)
    opening: object  # ligero.OpeningProof at rb
    pool: object = None

    def to_bytes(self):
        out = (self.com.to_bytes()
               + np.ascontiguousarray(self.rounds).astype("<u8").tobytes()
               + np.ascontiguousarray(self.y).astype("<u8").tobytes()
               + np.ascontiguousarray(self.brounds).astype("<u8").tobytes()
               + np.ascontiguousarray(self.yb).astype("<u8").tobytes()
               + self.opening.to_bytes())
        if self.pool is not None:
            out += (np.ascontiguousarray(to_np(self.pool.rounds)).astype("<u8").tobytes()
                    + np.ascontiguousarray(to_np(self.pool.y)).astype("<u8").tobytes())
        return out

    @property
    def size_bytes(self):
        return len(self.to_bytes())


def plain_decision(w, c, x):
    return 1 if plain_score(w, c, x) >= 0 else 0


def _bit_size(k):
    if not 1 <= int(k) <= 62:
        raise VerificationError("k must be in [1, 62]")
    n = 2
    while n < k:
        n *= 2
    return n


def _pow_weights(k, n):
    out = np.zeros((n, 2), dtype=np.uint64)
    out[:k, 0] = np.array([1 << j for j in range(k)], dtype=np.uint64)
    return out


def _absorb_bit(transcript, wh, c, k, z, rows, n_tok, poly_id, act_bits, com):
    transcript.absorb("domain", DOMAIN_BIT)
    _header(transcript, wh, rows, n_tok, poly_id, act_bits)
    transcript.absorb("k", int(k))
    transcript.absorb("w", wh.astype(np.int64).astype(np.uint64))
    transcript.absorb("c", int(c))
    transcript.absorb("z", int(z))
    transcript.absorb("com", com.to_bytes())


def _lin_target(v, c, z):
    """E value that sum_j 2^j m_j must equal, given the sumcheck claim v (E)."""
    if z == 1:
        return e_add(v, e_from_ints(int(c) % P))
    return e_sub(e_from_ints((-1 - int(c)) % P), v)


def _bit_weights(k, n, alpha, beta):
    """E table alpha * 2^j (j < k), beta (padding j >= k): one linear form
    carrying both "the bits encode M" and "the padding is zero"."""
    out = np.zeros((n, 2), dtype=np.uint64)
    out[:k] = to_np(e_mul(_pow_weights(k, n)[:k], np.asarray(alpha)[None, :]))
    out[k:] = np.asarray(to_np(beta), dtype=np.uint64)[None, :]
    return out


def _bit_comp():
    one = e_from_ints(1)

    def comp(t):
        eq, b, wt = t
        return e_add(e_mul(eq, e_mul(b, e_sub(b, one[None, :]))), e_mul(b, wt))
    return comp


def prove_bit(w, c, x_int, transcript, k=K_DEFAULT, X=None, n_tokens=None,
              poly_id="activations", _bits=None, _z=None,
              sumcheck=prove_product_sumcheck, pool_prove=None, act_bits=ACT_BITS):
    """Bob.  Returns (z, BitProof, EvalClaim).  _bits/_z: test hooks for a
    cheating prover (override the committed table / the claimed bit).
    sumcheck / pool_prove: as in prove_score (the GPU kernel prover passes
    gpu._sumcheck_k and gpu.prove_pooled_claim_gpu with x or X on the
    device; the proof bytes are the same)."""
    wh = _check_w(w)
    if wh.shape[0] < 2:
        raise ValueError("the transparent bit mode needs d >= 2 (pad w and x with a zero)")
    xp = xp_of(X if X is not None else x_int)
    rows, n_tok = _prover_rows(X, n_tokens)
    if X is not None:
        x_int = pooling.pool_sum(X, n_tok)
    s = plain_score(wh, c, x_int)
    if not -(1 << k) <= s < (1 << k):
        raise ValueError("score outside the public bound 2^k")
    z = 1 if s >= 0 else 0
    m_int = s if z else -1 - s
    n = _bit_size(k)
    bits = np.zeros(n, dtype=np.uint64)
    bits[:k] = [(m_int >> j) & 1 for j in range(k)]
    if _bits is not None:
        bits = np.asarray(_bits, dtype=np.uint64)
    if _z is not None:
        z = int(_z)
    com, state = ligero.commit(bits)
    _absorb_bit(transcript, wh, c, k, z, rows, n_tok, poly_id, act_bits, com)
    x = pad_pow2(from_int(xp.asarray(x_int)), axis=0)
    g = e_from_base(pad_pow2(from_int(xp.asarray(wh.astype(np.int64))), axis=0))
    v = np.array([(s - int(c)) % P, 0], dtype=np.uint64)
    msgs, r, y, _ = sumcheck(x, g, v, transcript, label="bit/sumcheck")
    transcript.absorb("bit/y", y)
    mb = log2_exact(n)
    tau = transcript.challenge_ext_vec(mb)
    alpha = transcript.challenge_ext()
    beta = transcript.challenge_ext()
    claim = e_mul(alpha, _lin_target(v, c, z))
    tables = [eq_table(np.asarray(tau)), e_from_base(bits), _bit_weights(k, n, alpha, beta)]
    bmsgs, rb, finals = _gc.prove_sumcheck(tables, _bit_comp(), 3, claim,
                                           transcript, "bit/check")
    yb = np.asarray(finals[1], dtype=np.uint64)
    transcript.absorb("bit/yb", yb)
    val, opening = ligero.open(state, rb, transcript)
    ec = EvalClaim(poly_id, r, y)
    pool = None
    if X is not None:
        pool, ec = (pool_prove or pooling.prove_pooled_claim)(
            X, ec, transcript, poly_id=poly_id, n_tokens=n_tok)
    return z, BitProof(com, msgs, y, bmsgs, yb, opening, pool), ec


def verify_bit(w, c, z, proof, transcript, k=K_DEFAULT, T=None, n_tokens=None,
               poly_id="activations", act_bits=ACT_BITS):
    """Alice.  Accepts iff the committed bits are bits, encode m with
    s = m (z = 1) or s = -1 - m (z = 0), and <w, x> + c = s for the x behind the
    returned EvalClaim.  Raises VerificationError otherwise.
    Integer argument: |s| <= B = score_bound(d, c, tokens, act_bits) for signed
    act_bits-bit activations summed over ``tokens`` rows, 0 <= m < 2^k, and the
    field relation is s = m or s = -1 - m (mod p); it is an integer equality
    because B + 2^k < p, which is checked here (B < 2^62, k <= 62)."""
    proof = _canon_proof(proof, BitProof)
    if type(proof.opening) is not ligero.OpeningProof or (
            proof.pool is not None and type(proof.pool) is not pooling.PoolProof):
        raise VerificationError("malformed opening or pooling proof")
    wh = _check_w(w)
    z = _plain_int(z, "z", strict=True)
    if z not in (0, 1):
        raise VerificationError("z must be a bit")
    c = _plain_int(c, "c")
    k = _plain_int(k, "k")
    if abs(c) > C_MAX:
        raise VerificationError("constant c outside the public range")
    if T is not None:
        T = _plain_int(T, "T")
    if n_tokens is not None:
        n_tokens = _plain_int(n_tokens, "n_tokens")
    tokens = 1 if T is None else (T if n_tokens is None else n_tokens)
    n = _bit_size(k)
    if score_bound(wh.shape[0], c, tokens, act_bits) + (1 << k) >= P:
        raise VerificationError("score bound + 2^k does not fit in the field")
    mb = log2_exact(n)
    if wh.shape[0] < 2:
        raise VerificationError("dimension too small (the bit mode needs d >= 2)")
    # the verifier's own commitment (root from the proof, every parameter hers): only
    # this object is used below (review finding E4)
    com = _gc.check_commitment(proof.com, n, name="bit commitment")
    _absorb_bit(transcript, wh, c, k, z, *_verifier_rows(T, n_tokens), poly_id, act_bits, com)
    wf = pad_pow2(from_int(wh.astype(np.int64)), axis=0)
    m = log2_exact(wf.shape[0])
    y = _gc.canon_e(np.asarray(to_np(proof.y)), (2,))
    yb = _gc.canon_e(np.asarray(proof.yb), (2,))
    rounds = _gc.canon_e(np.asarray(to_np(proof.rounds)), (m, 3, 2))
    if m == 0:
        raise VerificationError("dimension too small")
    v = e_add(rounds[0, 0], rounds[0, 1])      # the claim, read off round 0
    r, final = verify_product_sumcheck(rounds, v, m, transcript, label="bit/sumcheck")
    w_r = to_np(mle_eval(wf, r, base=True))
    if not e_eq(final, e_mul(y, w_r)):
        raise VerificationError("simple probe (bit): final sumcheck claim != y * w~(r)")
    transcript.absorb("bit/y", y)
    tau = np.asarray(transcript.challenge_ext_vec(mb))
    alpha = transcript.challenge_ext()
    beta = transcript.challenge_ext()
    claim = e_mul(alpha, _lin_target(v, c, z))
    rb, bfinal = _gc.verify_sumcheck(proof.brounds, 3, claim, mb, transcript, "bit/check")
    eq_r = to_np(mle_eval(eq_table(tau), rb, base=False))
    p_r = to_np(mle_eval(_bit_weights(k, n, alpha, beta), rb, base=False))
    one = e_from_ints(1)
    expect = e_add(e_mul(eq_r, e_mul(yb, e_sub(yb, one))), e_mul(yb, p_r))
    if not e_eq(bfinal, expect):
        raise VerificationError("simple probe (bit): bit-check final claim mismatch")
    transcript.absorb("bit/yb", yb)
    if not ligero.verify(com, rb, yb, proof.opening, transcript,
                         min_queries=com.queries, min_blowup=com.blowup):
        raise VerificationError("simple probe (bit): commitment opening rejected")
    ec = EvalClaim(poly_id, r, y)
    if T is not None:
        if proof.pool is None:
            raise VerificationError("missing pooling proof")
        ec = pooling.verify_pooled_claim(T, wf.shape[0], ec, proof.pool, transcript,
                                         poly_id=poly_id, n_tokens=n_tokens)
    elif proof.pool is not None:
        raise VerificationError("unexpected pooling proof")
    return ec


# ------------------------------------------------ zero-knowledge decision bit
# Specification, list of revealed values and the integer-range argument: see
# the section "ZERO-KNOWLEDGE DECISION-BIT MODE" of the module docstring.
from .field import add, sub, mul, e_sum                    # noqa: E402
from .pooling import prefix_mask_eval                      # noqa: E402
from .pcs import ligero_zk as _zk                          # noqa: E402
from .pcs.ligero import PCSParams                          # noqa: E402
from . import zkproof as _zp                               # noqa: E402

DOMAIN_ZK = b"zkprobe/simple-probe/bit-zk/v1"
MIN_CONTEXT_BYTES = 16
ZK_POLY_ID = "activations/masked"
_INV2 = (P + 1) // 2
_a, _ea, _es, _em, _esc, _einv = _zp._a, _zp._ea, _zp._es, _zp._em, _zp._esc, _zp._einv
_ONE = (1, 0)


def _t(a):
    """E scalar -> (c0, c1) python ints.  Accepts a uint64 array of two
    entries (numpy or cupy) or a tuple of two ints; a tuple is NOT passed
    through numpy (np.asarray of ints on both sides of 2^63 is float64)."""
    if type(a) is tuple:
        if len(a) != 2 or type(a[0]) is not int or type(a[1]) is not int:
            raise ValueError("not an extension-field scalar")
        return (a[0] % P, a[1] % P)
    a = np.asarray(to_np(a))
    if a.dtype != np.uint64 or a.size != 2:
        raise ValueError("not an extension-field scalar")
    a = a.reshape(2)
    return (int(a[0]), int(a[1]))


def _pow2_ge(n):
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def _zk_pcs_params(pcs_params):
    """The verifier's own PCS parameters (default: the scheme defaults, 241
    queries at rate 1/4).  Only plain ints and the default row split."""
    p = pcs_params or PCSParams()
    if (type(p.blowup) is not int or type(p.queries) is not int or p.m1 is not None
            or p.blowup not in (2, 4, 8, 16) or not 1 <= p.queries <= (1 << 16)):
        raise VerificationError("unsupported PCS parameters")
    return p


def _zk_dims(d, T):
    """(d, T, d', T', log d', log T') for 1 <= d <= 2^24 feature columns and
    1 <= T <= 2^16 vectors with at least two padded cells; VerificationError
    otherwise.  (A one-cell table cannot be masked: a single evaluation IS the
    cell, and the mask argument needs two F_p-independent eq coordinates.)"""
    d, T = _plain_int(d, "d"), _plain_int(T, "T")
    if not (1 <= d <= 1 << 24 and 1 <= T <= 1 << 16):
        raise VerificationError("d or T outside the supported range")
    Dp, Tp = _pow2_ge(d), _pow2_ge(T)
    md, mt = log2_exact(Dp), log2_exact(Tp)
    if md + mt < 1:
        raise VerificationError("zero-knowledge mode needs at least two activation cells")
    return d, T, Dp, Tp, md, mt


class _ZKShape:
    """Every size of the zero-knowledge bit proof, derived from the PUBLIC
    statement (d, T, c, act_bits) alone; the verifier never reads a size from
    the proof."""

    def __init__(self, d, T, c, act_bits):
        d, T, self.Dp, self.Tp, self.md, self.mt = _zk_dims(d, T)
        self.d, self.T = d, T
        self.bound = score_bound(d, c, 1, act_bits)      # |<w, X_t> + c| <= bound < 2^62
        self.kbits = self.bound.bit_length()             # bound < 2^kbits, kbits <= 62
        if not (self.bound < (1 << self.kbits) and (1 << (self.kbits + 1)) < P):
            raise VerificationError("score bound does not fit in the field")   # unreachable
        self.nb = max(2, _pow2_ge(self.kbits))
        self.mb = log2_exact(self.nb)
        self.nA = self.md + self.mt + 1                  # variables (i, t, e)
        self.nB = self.mb + self.mt + 1                  # variables (j, t, e)
        self.n = max(self.nA, self.nB)                   # sumcheck rounds
        self.off = [1]
        for j in range(self.n):
            self.off.append(self.off[-1] + self.deg(j))
        self.L = _pow2_ge(self.off[-1])                  # columns of the q table
        self.mq = log2_exact(self.L) + 1

    def deg(self, j):
        """Degree of round j: 3 while the bit part is live, then 2."""
        return 3 if j < self.nB else 2


def _interp_nodes(h, r):
    """Value at r of the polynomial of degree < len(h) with h[i] = value at i."""
    D = len(h)
    acc = (0, 0)
    for i in range(D):
        num, den = _ONE, 1
        for k in range(D):
            if k != i:
                num = _em(num, _es(r, (k, 0)))
                den = den * (i - k) % P
        acc = _ea(acc, _esc(_em(h[i], num), pow(den, P - 2, P)))
    return acc


def _eq_point(a, b):
    """eq(a, b) = prod_k (a_k b_k + (1 - a_k)(1 - b_k)) for two E points."""
    out = _ONE
    for x, y in zip(a, b):
        x, y = _t(x), _t(y)
        out = _em(out, _ea(_em(x, y), _em(_es(_ONE, x), _es(_ONE, y))))
    return out


# ---- public tables and evaluations (prover and verifier use the same code)
def _zk_omega(sh, sigma):
    """omega_t = eq(sigma, t) for t < T, 0 on the padding rows (E[Tp])."""
    om = np.array(eq_table(np.asarray(sigma, dtype=np.uint64).reshape(sh.mt, 2)))
    om[sh.T:] = 0
    return om


def _zk_pw(sh):
    out = np.zeros(sh.nb, dtype=np.uint64)
    out[:sh.kbits] = np.array([1 << j for j in range(sh.kbits)], dtype=np.uint64)
    return out


def _zk_claim(sh, omega, c, zbits):
    """C = sum_{t<T} omega_t (-c - (1 - z_t) 2^K) as an E scalar (tuple)."""
    vals = np.array([(-int(c) - (1 - z) * (1 << sh.kbits)) % P for z in zbits], dtype=np.uint64)
    return _t(e_sum(e_mul_base(omega[:sh.T], vals), 0))


def _zk_final(sh, wf, omega, tau, alpha, beta, rs, y, yb):
    """Right-hand side of the final check WITHOUT the mask term:
    2^-(n-nA) y w~(r_i) omega~(r_t) (1 - r_e)
    + 2^-(n-nB) (1 - r_e') [lin~ yb + alpha eq(tau, .) yb (yb - 1)].
    O(d + T) for the verifier.  Also returns the factor of y."""
    md, mt, mb = sh.md, sh.mt, sh.mb
    rs = np.asarray(rs, dtype=np.uint64)
    w_r = _t(mle_eval(wf, rs[:md], base=True))
    om_a = _t(mle_eval(omega, rs[md:md + mt], base=False))
    g_a = _esc(_em(_em(w_r, om_a), _es(_ONE, _t(rs[sh.nA - 1]))),
               pow(_INV2, sh.n - sh.nA, P))
    pw_r = _t(mle_eval(_zk_pw(sh), rs[:mb], base=True))
    om_b = _t(mle_eval(omega, rs[mb:mb + mt], base=False))
    ind = _em(_t(prefix_mask_eval(sh.kbits, rs[:mb])), _t(prefix_mask_eval(sh.T, rs[mb:mb + mt])))
    lin_r = _ea(_es((0, 0), _em(pw_r, om_b)), _em(beta, _es(_ONE, ind)))
    eq_r = _eq_point(tau, rs[:mb + mt])
    yb_t = _t(yb)
    inner = _ea(_em(lin_r, yb_t), _em(_em(alpha, eq_r), _em(yb_t, _es(yb_t, _ONE))))
    v_b = _esc(_em(_es(_ONE, _t(rs[sh.nB - 1])), inner), pow(_INV2, sh.n - sh.nB, P))
    return _ea(_em(_t(y), g_a), v_b), g_a


def _zk_q_weights(sh, rs):
    """Row weights (1, X) and column weights (1, r_0, r_0^2, r_0^3, r_1, ...)
    of the opening of q(r)."""
    wcol = np.zeros((sh.L, 2), dtype=np.uint64)
    wcol[0] = (1, 0)
    for j in range(sh.n):
        rj = _t(rs[j])
        rp = _ONE
        for e in range(sh.deg(j)):
            rp = _em(rp, rj)
            wcol[sh.off[j] + e] = _a(rp)
    return np.array([[1, 0], [0, 1]], dtype=np.uint64), wcol


def _zk_absorb_statement(transcript, sh, wh, c, act_bits, params, context, zbits, poly_id):
    transcript.absorb("zkbit/domain", DOMAIN_ZK)
    if type(poly_id) is not str:
        raise VerificationError("poly_id must be a str")
    transcript.absorb("zkbit/poly_id", poly_id)
    transcript.absorb("zkbit/shape", (sh.d, sh.T, int(act_bits), sh.kbits, sh.nb,
                                      params.blowup, params.queries))
    transcript.absorb("zkbit/w", wh.astype(np.int64).astype(np.uint64))
    transcript.absorb("zkbit/c", int(c))
    transcript.absorb("zkbit/context", bytes(context))
    transcript.absorb("zkbit/z", bytes(zbits))


def _zk_com(root, m, params, m1=None):
    """Commitment object built from the VERIFIER's sizes and parameters and a
    32-byte root: nothing else is taken from the prover."""
    if type(root) is not bytes or len(root) != 32:
        raise VerificationError("malformed commitment root")
    m1 = m // 2 if m1 is None else m1
    return _zk.ZKCommitment(root, m, m1, m - m1, params.blowup, params.queries)


def _zk_canon(x, shape):
    """A uint64 numpy array of exactly this shape with entries below p."""
    if (type(x) is not np.ndarray or x.dtype != np.uint64 or x.shape != shape
            or bool((x >= np.uint64(P)).any())):
        raise VerificationError("malformed or non-canonical field element(s)")
    return x


def _check_context(context):
    if type(context) is not bytes or len(context) < MIN_CONTEXT_BYTES:
        raise VerificationError("context must be bytes, at least %d of them (put a fresh "
                                "nonce in it)" % MIN_CONTEXT_BYTES)
    return context


# ---- prover: the three summands of the round polynomial
class _NumpyOps:
    """Product-sumcheck round and fold on host arrays (same arithmetic as
    sumcheck.prove_product_sumcheck)."""

    @staticmethod
    def round(f, g, f_base):
        f0, f1 = f[0::2], f[1::2]
        g0, g1 = g[0::2], g[1::2]
        g2 = e_sub(e_add(g1, g1), g0)
        if f_base:
            f2 = sub(add(f1, f1), f0)
            hs = (e_sum(e_mul_base(g0, f0), 0), e_sum(e_mul_base(g1, f1), 0),
                  e_sum(e_mul_base(g2, f2), 0))
        else:
            f2 = e_sub(e_add(f1, f1), f0)
            hs = (e_sum(e_mul(g0, f0), 0), e_sum(e_mul(g1, f1), 0), e_sum(e_mul(g2, f2), 0))
        return [_t(h) for h in hs]

    @staticmethod
    def fold(f, r, f_base):
        f0, f1 = f[0::2], f[1::2]
        r = np.asarray(r, dtype=np.uint64)[None, :]
        if f_base:
            return e_add(e_from_base(f0), e_mul_base(r, sub(f1, f0)))
        return e_add(f0, e_mul(e_sub(f1, f0), r))


class _KernelOps:
    """The same two operations with the CUDA kernels of zkprobe/cuda (the ones
    gpu._sumcheck_k uses); tables stay on the device."""

    def __init__(self):
        import cupy
        from .cuda import kernels
        self.cp, self.K = cupy, kernels

    def round(self, f, g, f_base):
        K = self.K
        msg = self.cp.asnumpy(K.sumcheck_round_base_ext(f, g) if f_base
                              else K.sumcheck_round_ext_ext(f, g))
        return [_t(m) for m in msg]

    def fold(self, f, r, f_base):
        r = self.cp.asarray(np.asarray(r, dtype=np.uint64))
        return self.K.fold_base(f, r) if f_base else self.K.fold_ext(f, r)


class _PartA:
    """sum over (i, t, e) of A^(i, t, e) * w_i omega_t (1 - e), A^ = [X | R].
    Only the X half carries weight, so rounds 0 .. nA-2 are an ordinary
    product sumcheck on (X, w (x) omega) while R is folded alongside; round
    nA-1 is the mask variable e."""

    def __init__(self, x_tab, g_tab, r_tab, nA, ops):
        self.f, self.g, self.r, self.nA, self.ops = x_tab, g_tab, r_tab, nA, ops
        self.base = True
        self.xr = self.gr = self.rr = self.y = self.va = None

    def message(self, j, deg):
        nA = self.nA
        if j < nA - 1:
            h = self.ops.round(self.f, self.g, self.base)
            if deg == 3:                          # a quadratic, extended to the node 3
                h.append(_ea(_es(h[0], _esc(h[1], 3)), _esc(h[2], 3)))
            return h
        if j == nA - 1:
            out = []
            for z in range(deg + 1):
                v = _ea(_esc(self.xr, (1 - z) % P), _esc(self.rr, z))
                out.append(_esc(_em(v, self.gr), (1 - z) % P))
            return out
        return [_esc(self.va, pow(_INV2, j + 1 - nA, P))] * (deg + 1)

    def fold(self, j, r):
        nA = self.nA
        if j < nA - 1:
            f = self.ops.fold(self.f, r, self.base)
            self.r = self.ops.fold(self.r, r, self.base)
            self.g = self.ops.fold(self.g, r, False)
            self.f, self.base = f, False
            if j == nA - 2:
                self.xr, self.gr, self.rr = (_t(to_np(a[0])) for a in (self.f, self.g, self.r))
        elif j == nA - 1:
            rt = _t(r)
            self.y = _ea(_em(_es(_ONE, rt), self.xr), _em(rt, self.rr))
            self.ga = _em(self.gr, _es(_ONE, rt))
            self.va = _em(self.y, self.ga)


class _PartB:
    """sum over (j, t, e) of (1 - e) [lin(j, t) B^ + alpha eq(tau, (j, t)) B^ (B^ - 1)],
    B^ = [bits | R'].  Degree 3 in every variable.  Host arrays (small): the
    four tables (bits, R', lin, alpha * eq) are stacked so that one field
    operation serves all of them and all evaluation points."""

    def __init__(self, bits, r_tab, lin, eqt, alpha, nB):
        self.tabs = np.stack([e_from_base(bits), e_from_base(r_tab), lin,
                              e_mul(eqt, _a(alpha)[None, :])])            # [4, N, 2]
        self.nB = nB
        self.br = self.rr = self.lr = self.er = self.yb = self.vb = None

    def _inner(self, v):
        """lin v + (alpha eq) v (v - 1) at the folded point (scalars)."""
        return _em(v, _ea(self.lr, _em(self.er, _es(v, _ONE))))

    def message(self, j, deg):
        nB = self.nB
        if j < nB - 1:
            lo = self.tabs[[0, 2, 3], 0::2]                               # [3, N/2, 2]
            df = e_sub(self.tabs[[0, 2, 3], 1::2], lo)
            zs = np.arange(deg + 1, dtype=np.uint64)[:, None, None, None]
            b, lin, eq = np.moveaxis(e_add(lo[None], mul(df[None], zs)), 1, 0)   # each [deg+1, N/2, 2]
            one = e_from_ints(1)[None, None, :]
            val = e_sum(e_mul(b, e_add(lin, e_mul(eq, e_sub(b, one)))), 1)
            return [_t(v) for v in val]
        if j == nB - 1:
            out = []
            for z in range(deg + 1):
                v = _ea(_esc(self.br, (1 - z) % P), _esc(self.rr, z))
                out.append(_esc(self._inner(v), (1 - z) % P))
            return out
        return [_esc(self.vb, pow(_INV2, j + 1 - nB, P))] * (deg + 1)

    def fold(self, j, r):
        nB = self.nB
        if j < nB - 1:
            r_np = np.asarray(r, dtype=np.uint64)[None, None, :]
            lo = self.tabs[:, 0::2]
            self.tabs = e_add(lo, e_mul(e_sub(self.tabs[:, 1::2], lo), r_np))
            if j == nB - 2:
                self.br, self.rr, self.lr, self.er = (_t(a[0]) for a in self.tabs)
        elif j == nB - 1:
            rt = _t(r)
            self.yb = _ea(_em(_es(_ONE, rt), self.br), _em(rt, self.rr))
            self.vb = _em(_es(_ONE, rt), self._inner(self.yb))


class _MaskPoly:
    """q(z) = q_0 + sum_j sum_{e=1..deg(j)} a_{j,e} z_j^e with E coefficients
    (Chiesa-Forbes-Spooner / Libra mask, as zkproof.py, with degree 3 where
    the round polynomial has degree 3)."""

    def __init__(self, sh, q0, coef):
        self.sh, self.q0, self.coef = sh, q0, coef
        self.pre = q0                              # q_0 + sum_{i<j} q_i(r_i)
        self.tail = [(0, 0)] * (sh.n + 1)          # tail[j] = sum_{i>=j} sum_e a_{i,e}
        for j in range(sh.n - 1, -1, -1):
            s = self.tail[j + 1]
            for a_ in coef[j]:
                s = _ea(s, a_)
            self.tail[j] = s

    @classmethod
    def random(cls, sh):
        raw = _zk._rand_field((sh.off[-1], 2))
        vals = [(int(v[0]), int(v[1])) for v in raw]
        return cls(sh, vals[0], [vals[sh.off[j]:sh.off[j + 1]] for j in range(sh.n)])

    def hypercube_sum(self):
        n = self.sh.n
        return _ea(_esc(self.q0, pow(2, n, P)), _esc(self.tail[0], pow(2, n - 1, P)))

    def table(self):
        """Committed base table [coordinate 0 | coordinate 1], 2 x L."""
        tab = np.zeros((2, self.sh.L), dtype=np.uint64)
        flat = [self.q0] + [a_ for cj in self.coef for a_ in cj]
        tab[:, :len(flat)] = np.array(flat, dtype=np.uint64).T
        return tab.reshape(-1)

    def message(self, j, deg):
        sc = pow(2, self.sh.n - j - 1, P)          # number of suffixes
        const = _ea(self.pre, _esc(self.tail[j + 1], _INV2))
        out = []
        for z in range(deg + 1):
            v, zp = const, 1
            for a_ in self.coef[j]:
                zp = zp * z
                v = _ea(v, _esc(a_, zp))
            out.append(_esc(v, sc))
        return out

    def fold(self, j, r):
        rt, rp = _t(r), _ONE
        for a_ in self.coef[j]:
            rp = _em(rp, rt)
            self.pre = _ea(self.pre, _em(a_, rp))


def _zk_parts(sh, wh, X, mask, bits, r_b, omega, tau, alpha, beta):
    """The prover's tables for the two parts of the sum.  X: int array [T, d]
    (numpy or cupy); mask: R, the second half of A^; bits: [Tp, nb] table;
    r_b: R', the second half of B^.  Returns (_PartA, _PartB, host weights)."""
    xp = xp_of(X)
    wf = pad_pow2(from_int(wh.astype(np.int64)), axis=0)               # host, base
    x_tab = pad_pow2(pad_pow2(from_int(X), axis=1), axis=0).reshape(-1)
    wf_dev = xp.asarray(wf)
    if sh.mt == 0:
        g_tab = e_from_base(wf_dev)
    else:
        g_tab = e_mul_base(xp.asarray(omega)[:, None, :], wf_dev[None, :]).reshape(-1, 2)
    r_a = xp.asarray(mask)
    if r_a.shape != (sh.Tp * sh.Dp,) or r_a.dtype != xp.uint64 or bool((r_a >= np.uint64(P)).any()):
        raise ValueError("mask must hold Tp * Dp canonical field elements")
    if not bool(r_a.any()):
        raise ValueError("mask is identically zero: the evaluation handed over would not be hidden")
    ops = _NumpyOps if xp is np else _KernelOps()
    if xp is not np:
        x_tab, g_tab, r_a = (xp.ascontiguousarray(a) for a in (x_tab, g_tab, r_a))
    part_a = _PartA(x_tab, g_tab, r_a, sh.nA, ops)
    neg_pw = np.array([(P - v) % P for v in _zk_pw(sh).tolist()], dtype=np.uint64)
    lin = e_mul_base(omega[:, None, :], neg_pw[None, :])               # -2^j omega_t
    lin[sh.T:, :] = _a(beta)                                           # padding cells
    lin[:, sh.kbits:] = _a(beta)
    part_b = _PartB(np.asarray(bits, dtype=np.uint64).reshape(-1), r_b, lin.reshape(-1, 2),
                    eq_table(np.asarray(tau, dtype=np.uint64).reshape(sh.mb + sh.mt, 2)),
                    alpha, sh.nB)
    return part_a, part_b, wf


def _zk_rounds(sh, part_a, part_b, mask, rho, claim, next_r, carry=False):
    """Prover side of the sumcheck on  2^-(n-nA) F_A + 2^-(n-nB) F_B + rho q
    (mask may be None: unmasked, used by the simulation test only).
    ``next_r(msg)`` absorbs a round message and returns the challenge.
    carry: CHEATING-PROVER TEST HOOK, shifts h(0) so that every round check
    passes whatever the witness.  Returns (messages, challenges, last claim)."""
    msgs, rs = [], np.zeros((sh.n, 2), dtype=np.uint64)
    for j in range(sh.n):
        deg = sh.deg(j)
        h = [_ea(x, y) for x, y in zip(part_a.message(j, deg), part_b.message(j, deg))]
        if mask is not None:
            h = [_ea(x, _em(rho, y)) for x, y in zip(h, mask.message(j, deg))]
        if carry:
            h[0] = _es(claim, h[1])
        msg = np.stack([_a(v) for v in h])
        r = np.asarray(next_r(msg), dtype=np.uint64)
        msgs.append(msg)
        rs[j] = r
        claim = _interp_nodes(h, _t(r))
        part_a.fold(j, r)
        part_b.fold(j, r)
        if mask is not None:
            mask.fold(j, r)
    return msgs, rs, claim


@dataclass
class ZKBitProof:
    root_b: bytes      # Merkle root of the hiding commitment to [bits | R']
    root_q: bytes      # Merkle root of the hiding commitment to the mask polynomial q
    Q: object          # E: sum of q over the hypercube
    rounds3: object    # E[nB, 4]: masked round polynomials of degree 3 at 0..3
    rounds2: object    # E[n - nB, 3]: masked round polynomials of degree 2 at 0..2
    y: object          # E: masked evaluation A^(r) handed to the inference proof
    yb: object         # E: masked evaluation B^(r) of the committed bit table
    qr: object         # E: q(r)
    open_b: object     # ligero_zk.ZKOpeningProof of yb
    open_q: object     # ligero_zk.ZKOpeningProof of qr

    def sizes(self):
        """Proof size by part, in bytes."""
        e = lambda a: np.asarray(a).size * 8
        return {"commitment roots": len(self.root_b) + len(self.root_q),
                "Q, y, yb, q(r)": e(self.Q) + e(self.y) + e(self.yb) + e(self.qr),
                "sumcheck rounds": e(self.rounds3) + e(self.rounds2),
                "opening of the bit table": self.open_b.size_bytes(),
                "opening of q": self.open_q.size_bytes()}

    def to_bytes(self):
        arr = lambda a: np.ascontiguousarray(a).astype("<u8").tobytes()
        return (self.root_b + self.root_q + arr(self.Q) + arr(self.rounds3) + arr(self.rounds2)
                + arr(self.y) + arr(self.yb) + arr(self.qr)
                + self.open_b.to_bytes() + self.open_q.to_bytes())

    @property
    def size_bytes(self):
        return len(self.to_bytes())


def zk_bits(w, c, X_int):
    """The plaintext rule of the zero-knowledge mode: one bit per row of X."""
    X = np.asarray(to_np(X_int)).astype(np.int64)
    X = X[None, :] if X.ndim == 1 else X
    return tuple(plain_decision(w, c, row) for row in X)


def prove_bit_zk(w, c, X_int, mask, transcript, context, act_bits=ACT_BITS, pcs_params=None,
                 poly_id=ZK_POLY_ID, _cheat=None, _timing=None):
    """Bob.  X_int: signed act_bits-bit integers, [d] or [T, d] (numpy, or cupy
    for the kernel prover).  mask: the masking half R of the activation
    polynomial A^ = [X | R]: Tp * Dp canonical field elements that the CALLER
    drew uniformly, bound into ``transcript`` together with X before this
    call, and uses for nothing else (MaskedActivations does all three).
    Returns (bits, ZKBitProof, EvalClaim): bits is a tuple of T ints (an int
    when X_int is one vector); the claim is A^~(point) = value on nA =
    log2(Dp) + log2(Tp) + 1 variables and must be discharged in zero
    knowledge by whatever bound A^.
    _cheat / _timing: test and benchmark hooks (cheating provers, phase times)."""
    import time
    cheat = _cheat or {}
    tm = time.perf_counter
    t0 = tm()
    wh = _check_w(w)
    c = _plain_int(c, "c")
    context = _check_context(context)
    params = _zk_pcs_params(pcs_params)
    xp = xp_of(X_int)
    if X_int.dtype.kind not in "iu" or X_int.ndim not in (1, 2):
        raise ValueError("activations must be an integer array of shape [d] or [T, d]")
    single = X_int.ndim == 1
    X = (X_int[None, :] if single else X_int).astype(xp.int64)
    T, d = X.shape
    if d != wh.shape[0]:
        raise ValueError("X has %d columns, w has %d entries" % (d, wh.shape[0]))
    sh = _ZKShape(d, T, c, act_bits)
    lo, hi = -(1 << (act_bits - 1)), (1 << (act_bits - 1)) - 1
    if not cheat.get("skip_range") and (int(X.min()) < lo or int(X.max()) > hi):
        raise ValueError("activations outside the signed %d-bit range" % act_bits)
    w_dev = xp.asarray(wh.astype(np.int64))
    scores = [int(v) + c for v in to_np((X * w_dev[None, :]).sum(axis=1))]
    scores = [int(v) for v in cheat.get("scores", scores)]
    zbits = tuple(1 if s >= 0 else 0 for s in scores)
    bits = np.zeros((sh.Tp, sh.nb), dtype=np.uint64)
    for t, (s, z) in enumerate(zip(scores, zbits)):
        m_int = (s + (1 - z) * (1 << sh.kbits)) % (1 << sh.kbits)   # the K low bits of s + 2^K
        bits[t, :sh.kbits] = [(m_int >> j) & 1 for j in range(sh.kbits)]
    if "bits" in cheat:
        bits = np.asarray(cheat["bits"], dtype=np.uint64).reshape(sh.Tp, sh.nb)
    if "z" in cheat:
        zbits = tuple(int(v) for v in cheat["z"])
    _zk_absorb_statement(transcript, sh, wh, c, act_bits, params, context, zbits, poly_id)

    # hiding commitments: bit table with its mask half, then the mask polynomial
    t1 = tm()
    r_b = _zk._rand_field((sh.Tp * sh.nb,))
    com_b, st_b = _zk.commit(np.concatenate([bits.reshape(-1), r_b]), params)
    transcript.absorb("zkbit/com_b", com_b.to_bytes())
    t2 = tm()
    q = _MaskPoly.random(sh)
    com_q, st_q = _zk.commit(q.table(), PCSParams(params.blowup, params.queries, m1=1))
    Q = q.hypercube_sum()
    transcript.absorb("zkbit/com_q", com_q.to_bytes())
    transcript.absorb("zkbit/Q", _a(Q))
    t3 = tm()

    # challenges: token batching, bit check, padding, mask multiplier
    sigma = transcript.challenge_ext_vec(sh.mt)
    tau = transcript.challenge_ext_vec(sh.mb + sh.mt)
    alpha, beta = _t(transcript.challenge_ext()), _t(transcript.challenge_ext())
    rho = _t(transcript.challenge_ext())
    omega = _zk_omega(sh, sigma)
    claim = _ea(_zk_claim(sh, omega, c, zbits), _em(rho, Q))
    transcript.absorb("zkbit/claim", _a(claim))

    part_a, part_b, wf = _zk_parts(sh, wh, X, mask, bits, r_b, omega, tau, alpha, beta)

    def next_r(msg):
        transcript.absorb("zkbit/round", msg)
        return transcript.challenge_ext()

    msgs, rs, last = _zk_rounds(sh, part_a, part_b, q, rho, claim, next_r,
                                carry=bool(cheat.get("carry")))
    y, yb, qr = part_a.y, part_b.yb, q.pre
    if cheat.get("absorb") == "qr":               # CHEAT: solve the final check for q(r)
        rhs, _ = _zk_final(sh, wf, omega, tau, alpha, beta, rs, _a(y), _a(yb))
        qr = _em(_es(last, rhs), _einv(rho))
    elif cheat.get("absorb") == "y":              # CHEAT: solve the final check for y
        rhs0, g_a = _zk_final(sh, wf, omega, tau, alpha, beta, rs, _a((0, 0)), _a(yb))
        y = _em(_es(_es(last, rhs0), _em(rho, qr)), _einv(g_a))
    y, yb, qr = _a(y), _a(yb), _a(qr)
    transcript.absorb("zkbit/y", y)
    transcript.absorb("zkbit/yb", yb)
    transcript.absorb("zkbit/qr", qr)
    t4 = tm()
    val_b, open_b = _zk.open(st_b, rs[:sh.nB], transcript)
    t5 = tm()
    w_row, w_col = _zk_q_weights(sh, rs)
    val_q, open_q = _zp.pcs_open(st_q, w_row, w_col, transcript)
    t6 = tm()
    if not cheat:
        assert np.array_equal(val_b, yb) and np.array_equal(val_q, qr)
    if _timing is not None:
        _timing.update(setup=t1 - t0, commit_bits=t2 - t1, commit_q=t3 - t2,
                       sumcheck=t4 - t3, open_bits=t5 - t4, open_q=t6 - t5)
    k3 = sh.nB
    proof = ZKBitProof(com_b.root, com_q.root, _a(Q), np.stack(msgs[:k3]),
                       np.stack(msgs[k3:]) if sh.n > k3 else np.zeros((0, 3, 2), dtype=np.uint64),
                       y, yb, qr, open_b, open_q)
    out_bits = zbits[0] if single else zbits
    return out_bits, proof, EvalClaim(poly_id, rs[:sh.nA].copy(), y)


def verify_bit_zk(w, c, bits, proof, transcript, context, T=1, act_bits=ACT_BITS,
                  pcs_params=None, poly_id=ZK_POLY_ID):
    """Alice.  bits: the claimed decision bits (a plain int when T == 1, else
    a sequence of T plain ints).  Every size and every commitment parameter
    is derived from (len(w), T, c, act_bits, pcs_params), never from the
    proof.  Returns the EvalClaim on the masked activation polynomial
    A^ = [X | R] that the proof of inference (or MaskedActivations.verify)
    must discharge; raises VerificationError otherwise.
    Accepting means: for the table X behind that claim, IF its entries are
    signed act_bits-bit integers, bits[t] = [<w, X_t> + c >= 0] for all t."""
    proof = _canon_proof(proof, ZKBitProof)
    if type(proof.open_b) is not _zk.ZKOpeningProof or type(proof.open_q) is not _zk.ZKOpeningProof:
        raise VerificationError("malformed opening proof")
    wh = _check_w(w)
    c = _plain_int(c, "c")
    context = _check_context(context)
    params = _zk_pcs_params(pcs_params)
    act_bits = _plain_int(act_bits, "act_bits")
    sh = _ZKShape(wh.shape[0], T, c, act_bits)
    if sh.T == 1 and type(bits) is int:
        bits = (bits,)
    if type(bits) not in (tuple, list) or len(bits) != sh.T or any(
            type(z) is not int or z not in (0, 1) for z in bits):
        raise VerificationError("bits must be %d plain ints in {0, 1}" % sh.T)
    zbits = tuple(bits)
    canon = _zk_canon
    try:
        Q, y, yb, qr = (canon(getattr(proof, k), (2,)) for k in ("Q", "y", "yb", "qr"))
        rounds3 = canon(proof.rounds3, (sh.nB, 4, 2))
        rounds2 = canon(proof.rounds2, (sh.n - sh.nB, 3, 2))
        com_b = _zk_com(proof.root_b, sh.nB, params)
        com_q = _zk_com(proof.root_q, sh.mq, params, m1=1)
    except VerificationError:
        raise
    except Exception:
        raise VerificationError("malformed zero-knowledge bit proof")
    _zk_absorb_statement(transcript, sh, wh, c, act_bits, params, context, zbits, poly_id)
    transcript.absorb("zkbit/com_b", com_b.to_bytes())
    transcript.absorb("zkbit/com_q", com_q.to_bytes())
    transcript.absorb("zkbit/Q", Q)
    sigma = transcript.challenge_ext_vec(sh.mt)
    tau = transcript.challenge_ext_vec(sh.mb + sh.mt)
    alpha, beta = _t(transcript.challenge_ext()), _t(transcript.challenge_ext())
    rho = _t(transcript.challenge_ext())
    omega = _zk_omega(sh, sigma)
    claim = _ea(_zk_claim(sh, omega, c, zbits), _em(rho, _t(Q)))
    transcript.absorb("zkbit/claim", _a(claim))
    rs = np.zeros((sh.n, 2), dtype=np.uint64)
    for j in range(sh.n):
        msg = rounds3[j] if j < sh.nB else rounds2[j - sh.nB]
        h = [_t(v) for v in msg]
        if _ea(h[0], h[1]) != claim:
            raise VerificationError("zk bit: round %d sum check failed" % j)
        transcript.absorb("zkbit/round", msg)
        rs[j] = transcript.challenge_ext()
        claim = _interp_nodes(h, _t(rs[j]))
    wf = pad_pow2(from_int(wh.astype(np.int64)), axis=0)
    rhs, _ = _zk_final(sh, wf, omega, tau, alpha, beta, rs, y, yb)
    if claim != _ea(rhs, _em(rho, _t(qr))):
        raise VerificationError("zk bit: final claim != activation part + bit part + rho q(r)")
    transcript.absorb("zkbit/y", y)
    transcript.absorb("zkbit/yb", yb)
    transcript.absorb("zkbit/qr", qr)
    if not _zk.verify(com_b, rs[:sh.nB], yb, proof.open_b, transcript,
                      min_queries=params.queries, min_blowup=params.blowup):
        raise VerificationError("zk bit: opening of the committed bit table rejected")
    w_row, w_col = _zk_q_weights(sh, rs)
    if not _zp.pcs_verify(com_q, w_row, w_col, qr, proof.open_q, transcript):
        raise VerificationError("zk bit: opening of q(r) rejected")
    return EvalClaim(poly_id, rs[:sh.nA].copy(), y.copy())


class MaskedActivations:
    """STAND-IN for the zero-knowledge proof of inference in the zero-knowledge
    bit mode: a hiding commitment (pcs/ligero_zk.py) to the masked activation
    polynomial A^ = [X | R], R uniform, absorbed before the bit proof (bind)
    and opened ONCE at the point of its final claim (discharge / verify).
    It binds X and R and hides them; it does NOT prove that X comes from a
    model, and it does NOT prove that X is in the signed act_bits-bit range
    the integer argument of verify_bit_zk needs (a zero-knowledge range proof
    of the committed table is not built)."""

    def __init__(self, T, d, commitment, params, X=None, mask=None, state=None):
        self.T, self.d, self.commitment, self.params = T, d, commitment, params
        self.X, self.mask, self._state = X, mask, state

    @classmethod
    def commit(cls, X_int, pcs_params=None):
        """Prover.  X_int: [d] or [T, d] signed integers (host array)."""
        params = _zk_pcs_params(pcs_params)
        X = np.asarray(to_np(X_int))
        if X.dtype.kind not in "iu" or X.ndim not in (1, 2):
            raise ValueError("activations must be an integer array of shape [d] or [T, d]")
        X = X.astype(np.int64)
        X = X[None, :] if X.ndim == 1 else X
        T, d = X.shape
        _zk_dims(d, T)
        half = np.ascontiguousarray(pad_pow2(pad_pow2(from_int(X), axis=1), axis=0)).reshape(-1)
        mask = _zk._rand_field(half.shape)
        com, state = _zk.commit(np.concatenate([half, mask]), params)
        return cls(T, d, com, params, X, mask, state)

    @classmethod
    def for_verifier(cls, root, T, d, pcs_params=None):
        """Alice: from the 32-byte root and HER sizes and parameters."""
        params = _zk_pcs_params(pcs_params)
        d, T, _Dp, _Tp, md, mt = _zk_dims(d, T)
        return cls(T, d, _zk_com(root, md + mt + 1, params), params)

    @property
    def root(self):
        return self.commitment.root

    def bind(self, transcript):
        """Both sides, BEFORE the bit proof.  A prover-side object binds ONCE: its mask
        R serves one proof only (a second bind raises)."""
        if self._state is not None:
            if getattr(self, "_bound", False):
                raise RuntimeError("MaskedActivations: this mask was already bound to a proof")
            self._bound = True
        transcript.absorb("zkbit/acts/commitment", self.commitment.to_bytes())
        transcript.absorb("zkbit/acts/shape", (self.T, self.d))

    def discharge(self, claim, transcript):
        """Prover: the one zero-knowledge opening of A^ at the claim's point."""
        if self._state is None:
            raise ValueError("verifier-side object cannot discharge")
        _value, opening = _zk.open(self._state, np.asarray(claim.point), transcript)
        return opening

    def verify(self, claim, opening, transcript, poly_id=ZK_POLY_ID):
        """Alice: accept or raise VerificationError."""
        claim = _canon_proof(claim, EvalClaim, "claim")
        opening = _canon_proof(opening, _zk.ZKOpeningProof, "opening")
        point = _zk_canon(claim.point, (self.commitment.m, 2))
        value = _zk_canon(claim.value, (2,))
        if claim.poly_id != poly_id:
            raise VerificationError("claim is about %r, expected %r" % (claim.poly_id, poly_id))
        if not _zk.verify(self.commitment, point, value, opening, transcript,
                          min_queries=self.params.queries, min_blowup=self.params.blowup):
            raise VerificationError("opening of the masked activation polynomial rejected")
        return True


@dataclass
class ZKBitCommittedProof:
    root_x: bytes      # Merkle root of the hiding commitment to A^ = [X | R]
    proof: object      # ZKBitProof
    open_x: object     # ligero_zk.ZKOpeningProof of proof.y at the final point

    @property
    def size_bytes(self):
        return len(self.root_x) + self.proof.size_bytes + self.open_x.size_bytes()


def prove_bit_zk_committed(w, c, X_int, transcript, context, act_bits=ACT_BITS,
                           pcs_params=None, _timing=None):
    """Self-contained variant: commit to A^ = [X | R] (MaskedActivations),
    bind, prove, discharge, in the only safe order.  Returns
    (bits, ZKBitCommittedProof).  X_int: host array [d] or [T, d]."""
    import time
    t0 = time.perf_counter()
    acts = MaskedActivations.commit(X_int, pcs_params)
    acts.bind(transcript)
    t1 = time.perf_counter()
    bits, proof, claim = prove_bit_zk(w, c, np.asarray(to_np(X_int)), acts.mask, transcript,
                                      context, act_bits=act_bits, pcs_params=pcs_params,
                                      _timing=_timing)
    t2 = time.perf_counter()
    opening = acts.discharge(claim, transcript)
    if _timing is not None:
        _timing.update(commit_x=t1 - t0, open_x=time.perf_counter() - t2)
    return bits, ZKBitCommittedProof(acts.root, proof, opening)


def verify_bit_zk_committed(w, c, bits, cproof, transcript, context, T=1, act_bits=ACT_BITS,
                            pcs_params=None):
    """Alice.  Returns the 32-byte root of the commitment to A^ = [X | R] for
    which the bits were proven (to be tied to the proof of inference); raises
    VerificationError otherwise.  Same precondition on the range of X as
    verify_bit_zk: it is NOT proven here."""
    cproof = _canon_proof(cproof, ZKBitCommittedProof)
    root, proof, opening = cproof.root_x, cproof.proof, cproof.open_x
    acts = MaskedActivations.for_verifier(root, T, _check_w(w).shape[0], pcs_params)
    acts.bind(transcript)
    claim = verify_bit_zk(w, c, bits, proof, transcript, context, T=T, act_bits=act_bits,
                          pcs_params=pcs_params)
    acts.verify(claim, opening, transcript)
    return root
