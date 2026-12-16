"""zkprobe.chain_c: ONE compact proof that B bit ciphertexts are the signs of B probe scores.

For a batch of B queries, the hidden linear
ciphertext, the scale and shift, the key switch, the modulus switch, the rotation monomials,
the blind rotations and the sample extractions of B queries are proven by ONE multilinear
commitment (zkprobe/pcs/basefold.py), five sumcheck arguments (one of them the GKR layers of
the digit range check) and ONE linear opening, over one Fiat-Shamir transcript.  Measurements: bench/chain_c.md.  NOT zero-knowledge (last section).

    pub = ChainPublic(pc, evk, score_max)              # each party builds its own, once per key epoch
    ctx = ChainContext(nonce=..., batch=B, model_id=..., layer_id=..., query_ids=(...))   # Alice
    ct_bits, proof = prove_chain(pub, ctx, xs)         # Bob: runs the computation and proves it
    res = verify_chain(pub, ctx, ct_bits, proof)       # Alice: ChainResult or VerificationError
    bit = tfhe.decrypt_bit(key, ct_bits[m])            # Alice, for every query m

Statement
---------
Public: Alice's probe ciphertext (seed of A in F^{d x n}, vector b), her key-switching key KSK
(n Lk rows of n_s + 1 entries) and bootstrapping key BSK, SignParams, score_max (hence the
integers kappa and shift of tfhe.scale_and_shift), the activation width act_bits and the bound
w_bound on her own weights, the context (nonce, batch size, model / layer / query labels,
binding bytes) and, per query m < B, the output ciphertext ct_bit[m] in F^{N+1}.
Claim: there is an integer table X[m, i] such that, for every m,
  ct[m]       = X[m]^T [A | b]                                         (linear step, hidden)
  (d_ij)      = the canonical digits of kappa * ct[m].a_i      (key switch, K1, W0, W1)
  x_t         = [t = n_s] (kappa ct[m].b + shift) - sum_ij d_ij KSK[iLk + j, t]   (K2), t <= n_s
  a~_t, b~    = floor((2N x_t + floor(p/2)) / p) mod 2N                (modulus switch, K3: exact)
  ct_bit[m]   = sample_extract(blind_rotate(a~, b~, BSK))  for SOME in-range digits at every
                CMux step (zkprobe/pbsproof_c: (Z1), (Z2), (B0), (B1), (M), (R)), the monomials
                of the rotation being X^{a~_t} and X^{-b~}             (exponent link, K4)
and, with COMMITTED activations (the default), X[m, i] in [-2^(act_bits-1), 2^(act_bits-1))
for all i < d: X is defined by committed bits, so the range holds by construction and
|score| <= d 2^(act_bits-1) w_bound <= score_max (the verifier refuses a smaller score_max:
scores outside the proven interval can be misclassified).  With VIRTUAL activations X
is not committed: the verifier returns the evaluation claim X~(r) = y, and the proof of
inference must discharge it AND guarantee the range; ctx.binding must bind X beforehand (both
sides refuse a virtual-mode context with fewer than 16 binding bytes).  A virtual-mode result
alone is NOT a complete statement: use verify_and_decrypt(pub, ctx, ct_bits, proof, key,
discharge), which decrypts only after the discharge callback has confirmed the claim and the
range.
In both modes verify_chain returns that claim (ChainResult.claim, point = (r_i, r_b) on the
table [Bt, d_p] with the query index as high variables); `discharged` says which case it is.
The batch is padded to Bt = pow2(B) by repeating the last query (B is bound in the context).

The committed table
-------------------
All witness tables are blocks of ONE table of 2^k1 base-field entries, committed before any
challenge (layout.py: block shapes, slots, offsets; everything is derived from the public
sizes).  D, ACC, MONO, MULT are the tables of pbsproof_c; BD (bits of the key-switch digits),
BC (per switched coordinate: 64 bits of x, of the remainder rem and of s = p - 1 - rem, the
quotient q, a carry, the bits E and Z), BX (bits of X + 2^(act_bits-1), committed mode) and
BS, BE (the canonicity witness of the key-switch digits: s = p - 1 - W and a borrow bit) form
a super-block BITS that contains bits only; CT holds the linear ciphertexts.  At the 128-bit
sets the glue blocks (BITS, CT) are 2^21 + 2^12 entries per query next to 2^24 to 2^25 for
the blind rotation: the table is the size pbsproof_c alone needs (2^25 or 2^26 per query).

Constraints of the glue (on bits)
---------------------------------
  (bit)  every entry of BITS is 0 or 1                                  zero-check sumcheck
  (HL)   sum_{m,i} eq(rho_bh, m) X[m, i] c[i] = v = <CT, eq(rho_g) x eq(rho_bh)>,
         c = [A | b] . eq(rho_g)[0..n]        product sumcheck on X, ends in X~(r) = y;
         committed mode: y is one more linear claim on BX
  (K1)   sum_j B^j d_ij = kappa a_i (mod p),  d_ij = sum_k 2^k bit_ijk - off_j
  (W0, W1) canonicity: with W the 64-bit integer of the digit bits of coefficient i (BD), the
         bits of s = p - 1 - W (BS) and a borrow bit e (BE):
         W_lo + s_lo = 2^32 e,  W_hi + s_hi + e = 2^32 - 1  (every term below 2^34, so over Z),
         hence W + s = p - 1 with s >= 0, i.e. W <= p - 1: with (K1), W = (kappa a_i + G) mod p.
  (K2)   the key-switched coordinates, x_t = sum_k 2^k X_tk (a 64-bit integer)
  (K3)   2N x + floor(p/2) = q p + rem as an INTEGER relation, on 32-bit limbs with a carry
         (low:  2N x0 + 2^31 = q + r0 + 2^32 c;   high:  2N x1 + 2^31 - 1 + c = q (2^32 - 1) + r1;
         every term is below 2^48, so both hold over Z), and the two-sided remainder range
         0 <= rem <= p - 1 = 2^32 (2^32 - 1):   r0 + s0 = 2^32 e,   r1 + s1 + e = 2^32 - 1.
         Hence q = floor((2N x + floor(p/2)) / p) exactly; x is only fixed mod p by (K2), and
         the other 64-bit representative x + p (possible when x < 2^32 - 1) gives q + 2N, the
         same a~.  a~_t = the low log2(2N) bits of q.
  (K4)   for every rotation slice i of MONO:  sum_c c m[i,c]^2 + N (1 - sum_c m[i,c]) / 2 = a~_i,
         and for the initial slice  = 2N Z - b~  (Z a bit).  (M) of pbsproof_c makes every slice
         a signed monomial +-X^pos, for which the left side is its exponent in [0, 2N).
All relations except (bit) and the quadratic part of (K4) are LINEAR in the committed table.
A family of rows is batched with eq-weights (rho_i over the n rows of K1, rho_t over the
n_s + 1 coordinates, rho_bg over the batch) into one claim <W_f, T> = const_f; nothing is sent
for it.  The verifier needs KSK contracted with the row weights, kvec = KSK . eq(rho_t)
(n Lk (n_s + 1) = 42 M products at the 128-bit sets), c = [A | b] . g (d (n + 1) = 10.5 M) and
the bootstrapping key at the point of the main sumcheck (33 M to 67 M): three matrix-vector
products, done ONCE per proof whatever B, in numpy or with zkprobe/native (engine="native").
(K4): the prover sends v4 = sum tau(m, i) sum_c (c m^2 - (N/2) m), and the sumcheck (M) of
pbsproof_c on the MONO block carries one more term,
    sum_x eq(rho_m, x)(m^3 - m) + beta eq(sigma, slice) m^2 + zeta tau(slice) (c(x) m^2 - (N/2) m)
        = beta + zeta v4                                                   (degree 4)
so the link costs no extra round; v4 + (N/2) sum tau = <BC, link weights> is linear.

Fiat-Shamir order
-----------------
context (nonce, batch, labels, binding); digest of the public material and parameters; the
layout; the statement of pbsproof_c (ring, batch, PCS parameters, SHA-256 of BSK, every
ct_bit); the root of the table; then
  alpha;  main sumcheck of the blind rotations (rho, a1, a2; values v_cur, v_next, v_mono, v_D);
  rho_g, rho_bh;  v;  sumcheck (HL);  y;
  rho_i, rho_t, rho_bg;  v4;  rho_m, sigma, beta, zeta;  sumcheck (M)+(K4);  v_m;
  rho_z;  sumcheck (bit);  v_bits;
  the GKR fraction sum of the digit range (root, then per layer lambda, sumcheck, values, tau);
  coefficients c (10 + 2L of pbsproof_c) and cg (12 of the glue);
  ONE claim  <W, T> = value  with  W = sum of all claim weights (C1..C11 of pbsproof_c, the
  glue families, <BITS, eq(z)> = v_bits, the ciphertext side of (HL), the activation claim),
  opened with basefold.open_linear.  The verifier evaluates W~ at the opening point from the
  factors of its terms (eq points and explicit vectors of at most n_b Lk DW entries).
Every challenge is drawn after the commitment; every prover value is absorbed before the next
challenge.

Design notes
------------
  * one commitment and one opening for every table (no dense constraint matrix, which would
    not scale to n = 2560); a batch of queries; the context (model, layer, query labels) is
    bound, the nonce must be at least 16 bytes, the key digests are computed once per epoch
    (ChainPublic); one Transcript object is passed through every sub-proof;
  * the activations are committed in binary inside the same table (the 8-bit range needs no
    separate range proof), or left virtual;
  * KEY-SWITCH DIGITS ARE UNIQUE.  A check that only asks for digits in the CLOSED interval
    [-B/2, B/2] recomposing mod p leaves the prover a choice: a digit -B/2 can be traded for
    +B/2 with the next digit lowered by one (about n Lk / B independent choices, 2560 at the
    128-bit sets).  Every choice gives another key-switched ciphertext with the same plaintext
    but OTHER rounding errors in the modulus switch; the prover knows these rounding errors,
    so trying T decompositions and keeping the best one would move the decision threshold by
    about sqrt(ln T) honest standard deviations, i.e. the decision band would no longer be
    statistical (docs/PROTOCOL.md, section 6.4).  Here the 64 bits committed for one
    coefficient are the binary expansion of ONE integer W in [0, 2^64) with
    W = kappa a_i + G (mod p) (K1) and W <= p - 1 (W0, W1): the digits are unique for every
    coefficient.  (Without W0, W1 the second representative W + p fits 64 bits whenever
    W < 2^32 - 1 and passes K1 with other digits; the prover chooses the activations, so that
    event cannot be assumed rare.)  See witness.canonical_digits and tests/test_chain_c.py::
    test_non_canonical_digits_are_refused, test_second_representative_w_plus_p_is_refused.
    Cost: 65 more committed bits per coefficient (BITS grows from 2^20 to 2^21 entries per
    query at the 128-bit sets; the table size 2^k1 does not change).  The price: Bob's key switch
    uses this decomposition, which differs from tfhe.signed_decompose on the coefficients whose
    centred value is within about p / (2 (B - 1)) of +p/2 (3.3 % of them for B = 16); digit
    magnitudes and noise are the same.  witness.eval_sign_canonical is the reference in numpy.

Verifier discipline
-------------------
verify_chain takes the verifier's OWN ChainPublic and ChainContext.  The proof (a dict of
uint64 arrays, a 32-byte root and one serialised opening) and the ciphertexts are rebuilt by
zkprobe.canon before any use; the key set, every shape and every size come from the verifier's
parameters; the commitment is rebuilt from the root with the verifier's (k1, PCS parameters);
any exception is a rejection.  score_max below the worst-case score is refused, and so is a
score_max without a guard margin at the wrap-around (ChainPublic.check_bounds,
threshold.params.wrap_guard: every admissible score must sit sqrt(2 guard_bits ln 2)
conservative standard deviations inside +-score_max; ChainPublic.guarded() gives a value that
passes).  The accuracy contract at one score: threshold.params.decision_error_bound.

Not proven / limitations
------------------------
  * NOT ZERO-KNOWLEDGE.  The proof contains evaluations and linear combinations of the witness
    with public coefficients: y = X~(r) (two F_p-linear equations on the activations of the
    batch), v (as many on the hidden score ciphertexts), v_bits (on all committed bits:
    activations, digits, switched coordinates, exponents), the values of the blind rotation,
    and the opening itself (k1 sumcheck rounds, a final message of 2^10 folded table entries,
    121 leaves of 8 codeword values, each a linear function of the WHOLE table).  A verifier who
    holds the keys also holds s_small, under which the committed (a~, b~) decrypts to the score
    at a precision of 1/2N: nothing here hides it from her beyond the fact that she only sees a
    few thousand linear functionals of a table of 2^25 entries.  No bound on the leakage is
    claimed; anyone who can guess the activations can confirm the guess.  A hiding commitment
    and masked sumchecks (as zkprobe/zkproof.py does for the linear step alone) are needed.
  * The output ciphertext is not re-randomised (tfhe.py: not circuit private).
  * Blind rotation: digits are shown in range and recomposing mod p, i.e. SOME valid
    decomposition per step (pbsproof_c).  This only changes the output noise, which is far
    below p/8 except for "sec128_lean" (12 sigma): see bench/chain_c.md.
  * Key switch: canonical (W0, W1).  Padding slots of the tables are
    range-checked but otherwise free (they carry no weight in any relation).
  * Committed activations are only COMMITTED: nothing shows that they are the model's
    activations (proof of inference).  |w_i| <= w_bound is an assumption on Alice's own probe;
    correctness of the bit holds outside the decision band and assumes well-formed keys.
  * Soundness (interactive; a conservative estimate, no formal proof): the PCS opening
    (basefold.soundness_bits(k1, params): 99.2 bits at k1 = 25, 97.8 at k1 = 27 with the pinned
    121 queries at rate 1/8; the argument and its limits are in the basefold docstring), plus
    the field terms listed separately by soundness(): sumcheck degree-rounds over E (|E| ~
    2^128), the LogUp identity (degree below #D + #distinct table values in alpha), the event
    that alpha hits a public table value (refused by both sides), the GKR batching challenges
    and the final mixing coefficients.  These are union-bound components.  After Fiat-Shamir a
    random-oracle argument and the prover's hash budget must be accounted for in addition.
    Prototype: no formal proof, no audit.
  * The verifier's three large public evaluations are linear in the keys: 7 to 10 s in numpy
    at the 128-bit sets, 0.2 to 0.3 s with the C helper (one thread).  A one-time commitment
    to the keys would remove them (not done).
  * Reuses private functions of zkprobe/pbsproof_c/blindrot.py (_main_sumcheck, _gkr_prove,
    _gkr_verify, _t1_terms, _t1_claim, build_weights, weights_eval, _bsk_at): the two packages
    must evolve together.

Files: layout.py (sizes, blocks, bit patterns), witness.py (Bob's steps 1-3 with capture,
canonical digits), chain.py (public objects, prover, verifier), bench.py (measurements).
"""
from .chain import (ChainPublic, ChainContext, ChainResult, ProverKeys, prove_chain, verify_chain,  # noqa: F401
                    verify_and_decrypt,                    proof_size_bytes, proof_size_breakdown, soundness, worst_case_score, glue_terms)
from .layout import Layout  # noqa: F401
from .witness import canonical_digits, eval_sign_canonical  # noqa: F401
