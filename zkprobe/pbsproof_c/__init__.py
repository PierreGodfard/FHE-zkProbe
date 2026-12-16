"""zkprobe.pbsproof_c: ONE compact proof for a BATCH of TFHE blind rotations + sample extractions.

Design:
  * ONE multilinear commitment of all witness tables and ONE linear opening of it
    (zkprobe/pcs/basefold.py);
  * the LogUp range check needs no committed helper table: it is argued as a GKR
    fraction sum (default); a committed-helper form is available as mode "commit";
  * B bootstraps under the same bootstrapping key are proven together (batch index = extra
    high variables of every table);
  * the prover runs on the GPU through a handful of swappable hooks (last section).

Statement (conventions of zkprobe/threshold/tfhe.py)
----------------------------------------------------
Public: SignParams (N, n = n_s, L = bsk_levels, base B_g = 2^Bg, out_value), the
bootstrapping key BSK[i, k'L + j, k, t] (NTT form, slot order of tfhe), and for every batch
element m < count the output ciphertext ct_bit[m] = (a, b).  Bt = count padded to a power of
two by repeating the last bootstrap (the true count is bound in the transcript).
Claim: there are modulus-switched inputs, held in the committed MONO tables as monomials,
such that for every m, ct_bit[m] = sample_extract(blind_rotate(a~_m, b~_m, BSK)) for SOME
valid signed gadget decomposition at every step (see "Not proven").
GLWE convention: acc[0] = mask polynomial A, acc[1] = body; initial acc = (0, X^{-b~} TV);
ct.a[0] = A[0], ct.a[j] = -A[N - j]; ct.b = B[0].  n_p = max(2, pow2(n)), L_p = pow2(L),
g_j = 2^(Bg j), F[t, c] = w_t^c the negacyclic NTT matrix (hat = NTT along the last axis).

Witness tables (base field; b = batch index, always the HIGHEST variables)
--------------------------------------------------------------------------
  D    [Bt, n_p, 2, L_p, N]  signed digits, coefficient form; zero for padded steps / levels.
  ACC  [Bt, 2 n_p, 2, N]     NTT form; slice s <= n: accumulator before step s (slice n =
                             final); slices n+1..n_p repeat the final one; slices > n_p are 0.
  MONO [Bt, 2 n_p, N]        slice i < n: X^{a~_i}; slice n_p: X^{-b~}; all others: 1.
  MULT [2 B_g]               multiplicity of every signed digit value over the WHOLE batch.
Constraints, for every b:
  (Z1)  sum_j g_j D^[b,i,k,j,t] - (MONO^[b,i,t] - 1) ACC[b,i,k,t] = 0          i < n_p, k, t
  (Z2)  ACC[b,i+1,k,t] - ACC[b,i,k,t] - sum_{k',j} D^[b,i,k',j,t] BSK[i,k'L+j,k,t] = 0
        (BSK := 0 for padded steps i >= n)
  (B0)  ACC[b,0,0,.] = 0   and   ACC[b,0,1,t] = TV^[t] MONO^[b,n_p,t]
  (B1)  ACC[b,n,0,.] = NTT of the mask polynomial of ct_bit[b]   and
  (B1b) sum_t Finv0[t] ACC[b,n,1,t] = ct_bit[b].b     (Finv0 = 1/N: coefficient 0 of the inverse NTT)
  (M)   every MONO slice has entries in {-1, 0, 1} and sum of squares 1 (a signed monomial)
  (R)   every entry of D (padding included) lies in {-B_g/2, ..., B_g/2}

Commitments: one table, one opening
-----------------------------------
T1 = D | ACC | MONO | MULT laid out as power-of-two-aligned blocks of ONE flat table of
2^k1 entries (blocks sorted by decreasing size, each at an offset that is a multiple of its
size, so a block is a sub-cube: its index is a fixed bit pattern of the high variables);
inside a block the array is flattened in C order, i.e. the LAST axis is the lowest variable.
Geometry.blocks gives (offset, log size) per block; everything is a function of
(SignParams, count) only.  At the demo size (N = 1024, n = 512, 8 levels of base 2^8):
k1 = 24 + log2(Bt), of which D is one half, ACC 1/8, MONO 1/16.
Mode "commit" only: TH = [H0 | H1], the two E-coordinates of the LogUp helper
H = 1/(alpha - D), 2^(kD+1) entries, a second commitment made after alpha.

Fiat-Shamir order: statement (params, count, Bt, LogUp mode, PCS params, SHA-256 of BSK, all
ct_bit); root of T1; alpha; (mode "commit": root of TH); then, in this order,
  1. main sumcheck: rho in E^(lN+ln+1+lB), a1, a2;  over x = (t, i, k, b):
         sum_x eq(rho, x) [ a1 Z1(x) + a2 Z2(x) ] = 0                      (degree 3)
     final point (t*, i*, k*, b*); the prover sends v_cur = ACC~, v_next = ACC(i+1)~,
     v_mono = MONO^~, v_D[r] = D^_r~ (r = k'L + j) at that point; the verifier evaluates the
     key BSK_r~(t*, i*, k*) itself (once per proof, whatever the batch size) and checks the
     final sumcheck claim;
  2. (M): rho_m, sigma, beta;  over the MONO block x = (c, s, b):
         sum_x eq(rho_m, x) (m^3 - m) + beta eq(sigma, (s, b)) m^2 = beta   (degree 4)
     final point pt_m, the prover sends v_m = MONO~(pt_m);
  3. (R), the LogUp identity  sum_x 1/(alpha - D[x]) = sum_y MULT[y]/(alpha - T[y])  (T = the
     table of the B_g + 1 signed digit values, padded with 0):
     mode "gkr" (default).  Fraction tree over the kD-variable D block: leaves (1, alpha - D[x]);
       a node holds the sum p/q of its two children 2y, 2y+1:  p = p0 q1 + p1 q0, q = q0 q1.
       The prover sends the root (P0, Q0) (Q0 != 0 is checked).  For l = 0 .. kD-1, with the
       current claims (cp, cq) on layer l at a point r in E^l:  lambda;  degree-3 sumcheck over y
           sum_y eq(r, y) [ lambda (p0(y) q1(y) + p1(y) q0(y)) + q0(y) q1(y) ] = lambda cp + cq
       (p0, p1, q0, q1 = even / odd halves of layer l+1); the prover sends their four values
       at the sumcheck point rho;  tau;  new point (tau, rho), new claims by interpolation in
       tau.  At the last layer p0 = p1 = 1 is required (leaf numerators are the constant 1) and
       the remaining claim is  D~(z) = alpha - cq =: v_D2  at z = final point.  S := P0 / Q0.
       No helper table, no second commitment: kD (kD - 1) / 2 extra sumcheck rounds.
     mode "commit".  H committed (see above); rho_r, beta_r, S; over the D block
           sum_x eq(rho_r, x) H (alpha - D) + beta_r H = 1 + beta_r S            (degree 3)
       final point z, the prover sends v_H = H~(z), v_D2 = D~(z).
  4. coefficients c[0 .. 10 + 2L), then ONE linear claim on T1,  sum_x W(x) T1(x) = v,
     the random combination of
       C1  v_cur    = <eq(t*) x eq(k*) x (eq(i*), 0) x eq(b*), ACC>
       C2  v_next   = <eq(t*) x eq(k*) x shift(eq(i*)) x eq(b*), ACC>       (slices 1..n_p)
       C3  v_mono   = <K x (eq(i*), 0) x eq(b*), MONO>,       K = F^T eq(t*)   (NTT link)
       C4  v_D[r]   = <K x e_j x e_k' x eq(i*) x eq(b*), D>   for the 2L values r
       C5  0        = <eq(t*) x e_(k=0) x e_(s=0) x eq(b*), ACC>                     (B0 mask)
       C6  0        = <eq(t*) x e_(k=1) x e_(s=0) x eq(b*), ACC>
                      - <K2 x e_(s=n_p) x eq(b*), MONO>,  K2 = F^T (eq(t*) o TV^)    (B0 body)
       C7  sum_b eq(b*, b) <K, A_b> = <eq(t*) x e_(k=0) x e_(s=n) x eq(b*), ACC>     (B1 mask)
       C8  sum_b eq(b*, b) ct_bit[b].b = <Finv0 x e_(k=1) x e_(s=n) x eq(b*), ACC>   (B1b)
       C9  v_m      = <eq(pt_m), MONO>
       C10 v_D2     = <eq(z), D>
       C11 S        = <1 / (alpha - T[y]), MULT>                       (table side of LogUp)
     opened with basefold.open_linear.  The verifier computes W~ at the opening point from
     the factors of the terms above (blindrot.weights_eval): a block selector times a product
     of small multilinear extensions (eq points, vectors of length N, 4 n_p, 2 L_p, 2 B_g),
     i.e. O(N log N + n_p + L + B_g + log) field operations, never the table size.  tests
     check weights_eval against the prover's table W.
     Mode "commit": one more linear claim, on TH:  v_H = <(eq(z), X eq(z)), TH>, opened the same way.
The witness commitment (D, ACC, MONO, MULT) precedes alpha and every other challenge; in
mode "commit" H is committed before the challenges of all three sumchecks.

Arrangement of the checks
  * (B1b) is a direct linear claim (C8), and the two MONO claims (C3, C6) are direct
    claims: with a single merged opening nothing is opened "alone".  (B0 body) is one
    homogeneous claim (C6) on ACC and MONO.
  * MULT is not opened entirely: the LogUp table side is the linear claim C11 on the
    commitment made before alpha.  The range check is unchanged: sum_x 1/(alpha - D[x]) =
    sum_y MULT[y]/(alpha - T[y]) as rational functions of alpha forces every D[x] into T
    (the multiplicity of a value is a count < p, so poles cannot cancel).  In mode "gkr" the
    left-hand side is the root of the fraction tree instead of the sum of a committed H:
    the same identity, proven with sumchecks only (LogUp-GKR, Papini-Haboeck).
  * B0/B1 claims use the batch point b* of the main sumcheck: a vector identity over
    (b, t) is checked at the random point (t*, b*).
  * the main sumcheck folds the variables in the order (t, i, k, b).

Prover organisation (why a batch costs little more than one bootstrap in the main sumcheck)
-------------------------------------------------------------------------------------------
During the (t, i) rounds neither k nor b has been folded, and eq(rho, x) factors, so every
term that is LINEAR in batch-dependent tables is summed over b (weights eq(rho_b, .)) and k
(weights eq(rho_k, .)) BEFORE the rounds:  sum_x eq(x) D^_r(b,i,t) q_r(i,k,t) =
sum_{i,t} eq_i eq_t Dbar_r(i,t) qbar_r(i,t).  Part A (2 + 4L tables of n_p N entries, no
batch dimension) carries the 2L products with the key; part B (2 tables of Bt n_p N
entries) carries the only batch-dependent product, MONO^ * ACC.  The remaining (k, b)
rounds run on tables of 2 Bt entries obtained by evaluating the committed tables at
(t*, i*).  The messages are exactly those of the plain sumcheck over the full domain
(tests/test_pbsproof_c.py::TestMainSumcheck compares them with a direct implementation).

Hand-over (link to the modulus-switched ciphertext)
---------------------------------------------------
Nothing here links MONO to (a~, b~): that is the job of a later proof.  prove/verify
return a MonoHandle:
the T1 commitment plus the position of the MONO block (offset, log size; layout
((b * 2 n_p) + s) * N + c).  A later proof makes any linear claim <w, MONO> = v with
open_mono(handle, w, v, tr, weights_id=...) / verify_mono(handle, v, opening, tr, w_mono_eval, weights_id=...), which embed
w in the block (zero elsewhere) and run one basefold opening of T1; its transcript must
absorb handle.commitment.to_bytes() first.  The complete chain is zkprobe/chain_c, which puts
the glue tables in the SAME committed table and proves linear step, key switch, modulus
switch, exponent link and blind rotation with one opening (it calls this package's
internal functions; its exponent link is part of that one opening, not an open_mono call).

Verifier discipline
-------------------
verify_blind_rotation_batch(params, bsk, ct_bits, proof, logup=..., batch=B, context=ctx)
returns a RotationResult (truthy only if accepted; unpacks as (accepted, handle)); batch (the
number of ciphertexts the verifier expects) and context (its run context, >= 16 bytes, also
passed to the prover and absorbed after the statement) are required keywords.  The PCS is
basefold; the stand-in of _standin_pcs.py is used only after an explicit set_pcs("standin")
(tests), never as an import fallback.  open_mono / verify_mono take a required weights_id
(non-empty bytes describing how the later weights were derived), absorbed with the commitment
and the claim before the opening.  The proof is a dict of
uint64 arrays, 32-byte roots and serialised openings (bytes); it carries no size, parameter
or live object.  The proof and the public outputs are rebuilt with zkprobe.canon.canon
before any use (exact builtin types only; an int / list / bytes / ndarray subclass is a
rejection), the set of keys is the one of the verifier's LogUp mode, every array is checked
for exact shape and canonical entries before the transcript starts, the commitment is
rebuilt by the verifier from the root and ITS OWN (k, PCS params), openings are parsed with
basefold.from_bytes under those, and any exception is a rejection.  The verifier never
calls an installed hook (numpy inputs always take the reference path).

Not proven / limitations
------------------------
  * Nothing links MONO to the modulus-switched ciphertext (see Hand-over).
  * Digits are only shown to be IN RANGE and to recompose mod p (Z1 in the field): since
    B_g^L >= 2^64 > p a value can have more than one in-range digit vector (x and x +- p).
    The proof shows a blind rotation with SOME valid decomposition at every step, not
    bit-for-bit equality with tfhe.blind_rotate.
  * Padded levels j >= L of D are range-checked but otherwise unused; padded steps i >= n use
    BSK = 0; ACC slices > n_p are committed but read by no claim.
  * NOT zero-knowledge: sumcheck values, the opening's sumcheck messages, final message and
    queried leaves are linear functions of the witness tables.
  * Soundness: sumchecks over E (|E| ~ 2^128; total degree * rounds is about 2^10 in mode
    "gkr"); LogUp: after clearing denominators the identity has degree below #D + #distinct
    table values (2^kD + 2^Bg + 1 - 1) in alpha, and alpha equal to a table value (a pole of
    the PUBLIC side, where field inversion would silently return 0) is REFUSED by prover and
    verifier (Geometry.alpha_is_pole; probability (2^Bg + 1)/|E|); poles on the committed side
    are excluded by the nonzero GKR root denominator (mode "gkr") or the inverse identity
    (mode "commit"); one term 1/|E| per batching challenge (GKR lambdas, final mixing
    coefficients); and the basefold opening(s), see basefold.soundness_bits(k, params).
    These are union-bound components (chain_c.soundness lists them separately).
    With rate 1/8 and 121 queries the query term is 100.4 bits, but the commit-phase term
    2^(k+3)/|E| caps the PROVEN total at 99.7 bits for k = 24 (one demo bootstrap) and at
    96.9 bits for k = 28 (batch 16): a 128-bit field cannot give 100 proven bits at these
    sizes.  Interactive figures; after Fiat-Shamir subtract log2 of the prover's hash budget.
  * A later open_mono is one more opening of the same commitment (unique-decoding regime,
    so all openings bind to the same polynomial).
  * The digit table has 2 B_g entries and the verifier inverts alpha - T[y] for all of them:
    fine for B_g <= 2^16, not meant for the largest bases SignParams allows (2^30).

GPU kernel hooks (zkprobe/pbsproof_c/hooks.py)
----------------------------------------------
Every hot spot of the prover is a small module-level function of hooks.py with a numpy
reference that defines its exact semantics (docstring there).  hooks.<name> is a dispatcher:
numpy inputs run the reference; CuPy inputs run the implementation registered with
hooks.install({name: fn}) if any, else the reference (generic CuPy array code).  All values
are canonical field elements, so "same semantics" means bit-identical outputs, and the proof
bytes do not depend on which implementation ran.  hooks.check_hook(name, impl, to_xp=...)
validates a replacement against the reference on random inputs; hooks.timed(stats) records
the time spent in each hook.  gpu.py registers versions made of the existing zkprobe.cuda
kernels (one launch per extension-field product, still hundreds of launches per round).
Tables: flat, (n,) base or (n, 2) E, told apart by ndim; variable 0 = lowest index bit;
T_e[j] = T[2j] + e (T[2j+1] - T[2j]).

  round_eq_terms(tables, eq, terms, deg) -> host uint64 (deg+1, 2)
      out[e] = sum_j eq_e[j] * sum_{(c, idx) in terms} c * prod_{a in idx} T_{a,e}[j], e = 0..deg.
      THE round function of all sumchecks.  Uses at the demo size:
        (M): 1 base table (MONO, Bt 2^20 entries) with eq(rho_m): terms m^3 and -m, and with
          the table eq(sigma): term beta m^2, deg 4;
        (R) mode "gkr": per layer l, tables p0, p1, q0, q1 (E, 2^l entries, l < kD = 23 + lB)
          with eq(r): terms lambda p0 q1, lambda p1 q0, q0 q1, deg 3 (leaf layer: q0, q1 only);
        the (k, b) tail of the main sumcheck (37 tables of 2 Bt entries, on the host).
  round_groups(groups, deg) -> host uint64 (deg+1, 2)
      sum of round_eq_terms over groups = [(tables, eq, terms), ...] of DIFFERENT table
      lengths: the (t, i) rounds of the main sumcheck, one call per round with
        part A: 34 E tables + eq of n_p N = 2^19 entries (halving every round), terms =
          2L products (D_r, q_r) with coefficient 1 and 2 single-table terms, deg 3;
        part B: 1 base + 1 E table + eq of Bt 2^19 entries, 1 product, deg 3
          (round 0: the base table is MONO^, afterwards everything is E).
  fold_tables(tables, r) -> list of E tables (n/2, 2):  out[j] = T[2j] + r (T[2j+1] - T[2j])
      called once per round on ALL tables of that round (eq included; lengths may differ).
  gkr_layer(p, q) -> (p', q')    one layer of the fraction tree (mode "gkr"):
      p'[j] = p[2j] q[2j+1] + p[2j+1] q[2j],  q'[j] = q[2j] q[2j+1];  p = None means all ones.
  logup_round(eq, H, D, alpha, beta) -> host uint64 (4, 2)          (mode "commit")
      out[e] = sum_j eq_e[j] H_e[j] (alpha - D_e[j]) + beta H_e[j];  eq, H: E tables of
      Bt 2^23 entries at the demo size; D base in round 0, E afterwards.
  inv_h(alpha, D) -> E table 1 / (alpha - D[x])                     (mode "commit")
      (D: base table of Bt 2^23 signed digits; at most B_g + 1 distinct values if honest)
  witness_tables(params, bsk, a_tilde, b_tilde, xp) -> (D, ACC, MONO)
      table construction from the bootstrap inputs: the blind rotations themselves with
      capture of every digit and of the accumulator (NTT form) before every step.
  ntt_fwd(x, N)          negacyclic NTT along the last axis, slot order of tfhe
  row_combine(M, w)      (R, n) base matrix times E vector (n, 2) -> (R, 2)
  col_combine(w, M)      E vector (R, 2) times (R, n) base matrix -> (n, 2)
  tensor_ext(hi, lo)     out[i n + j] = hi[i] lo[j]  (weight table of the opening)
  eq_table(r, xp)        E table of eq(r, .)
  digit_counts(D, Bg)    the MULT table
Implementations: hooks.py (reference, numpy or generic CuPy); gpu.py (CuPy + the kernels
that existed before this package: one launch per field operation on whole tables);
zkprobe/cuda/sc_kernels.py (fused kernels: one launch per round / fold / witness step),
installed together with the basefold kernels by gpu.install_fused().
The basefold commit/open steps have their own hooks (zkprobe/pcs/basefold.py, GPU_HOOKS).

Files: blindrot.py (prover, verifier, geometry, claims), hooks.py, sc.py (generic sumcheck),
gpu.py (CuPy hooks, install_fused), bench.py (measurements), _standin_pcs.py (test-only PCS).
Measurements: bench/pbsproof_batched.md.
"""
from .blindrot import (prove_blind_rotation_batch, verify_blind_rotation_batch, proof_size_bytes,  # noqa: F401
                       proof_size_breakdown, open_mono, verify_mono, check_mono, MonoHandle, set_pcs,
                       default_pcs_params, Geometry, RotationResult)
