# Deferred comparison: one decision bit without a proven bootstrap

Status: **implemented and measured end to end** at the 128-bit parameters. The pieces: Alice's key and Bob's ciphertext (`zkprobe/deferred/keys.py`, `relation.py`), Alice's zero-knowledge proof that her key is well formed (`keyproof.py`), Bob's zero-knowledge proof that a ciphertext is well formed (`proof.py`), the garbled comparison (`gc.py`, `protocol.py`), and the two parties' entry points that tie the proofs to the rest (`session.py`). Tests: `tests/test_deferred.py`, `tests/test_deferred_keyproof.py`, `tests/test_deferred_proof.py`, `tests/test_deferred_e2e.py`. Numbers: `bench/deferred_e2e.md` (the whole route), `bench/deferred_keyproof.md`, `bench/deferred_proof.md` and `bench/deferred.md` (its parts).

**Not covered by this code:**

- the proof of inference. The activations are virtual, as everywhere in this repository: Bob's proof ends in one evaluation claim per score that the proof of inference must discharge, and **the 8-bit range of the activations is an assumption** until it does (section 7.6);
- how Alice drew her key. Her key proof bounds ranges, not distributions; a cheating Alice who sets every error at the bound gets a larger leak than an honest one (section 7.4);
- a proof that Alice garbles the comparison circuit (section 7.3);
- a joint proof that everything Alice sees reveals only the bit. Section 7.2 bounds each statistical component separately and says which parts rest on LWE; the composition is argued, not proven.

## 1. The question

In the proven-bootstrap design ([PROTOCOL.md](PROTOCOL.md), section 6), Bob turns the encrypted score into an encrypted bit with a sign bootstrap, and he has to *prove* that bootstrap: an unproven bootstrap lets him choose the bit. That proof is the expensive part ([bench/chain_c.md](../bench/chain_c.md)).

Does Alice have to receive her bit at inference time? No. Bob can publish, per score, one small ciphertext with a proof that it is well formed, and stop there. Later, in a batch, Alice and Bob run a two-message comparison protocol on the stored ciphertexts. The comparison itself is a garbled circuit with 31 AND gates, and no bootstrap is needed at all. The price: Alice must come online once and do work linear in the number of decisions, and Bob must keep a few hundred bytes per ciphertext until then.

What each party gets:

- Alice learns $\beta = [\langle w, x\rangle \ge t]$ for her threshold $t$ (or, for a decision over several scores, the OR of these bits). Beyond it she sees, per ciphertext, a mask vector and the low-order parts of the slots. Two of these channels have stated figures (section 7.2: the 128 authentication low parts carry at most $0.89$ bit per ciphertext about Bob's inputs given the payloads, at $d = 3584$ for a key accepted under the default six-bit key-proof policy; slot 0 is marginally within about $2^{-22}$ of uniform); these figures are not a bound on what she learns, because the mask vector and the dependence between the channels are outside them. A cheating garbler's reply is one of three outcomes per decision (section 7.3). **No bound on Alice's joint view is proven** (section 7.2.4).
- Bob learns nothing: not $w$, not the score, not $t$, not the bit. He learns when a batch is run and which decisions it covers.
- Bob cannot make Alice accept a wrong bit. He can refuse to answer, and Alice sees that.

## 2. Notation and parameters

$p = 2^{64} - 2^{32} + 1$ is the Goldilocks prime; it is the LWE modulus and the field of the proofs. $\Delta = 2^{32} - 1$, so $p - 1 = 2^{32}\Delta$ and

$$\Delta \cdot 2^{32} \equiv -1 \pmod p .$$

A slot therefore holds a plaintext in $\mathbb{Z}_{2^{32}}$ scaled by $\Delta$, and a wrap-around of the plaintext modulo $2^{32}$ only moves the phase by 1.

| Symbol | Value | Meaning |
|---|---|---|
| $d$ | 3584 | activation dimension; $x \in [-128, 127]^d$ (8-bit signed); key generation uses $\lvert w_i\rvert \le 127$, the key proof shows $w_i \in [-128, 127]$, and every bound uses the proven range |
| $n$ | **3072** (the 128-bit setting, preset `sec128`); also 2560 and 1024 (demo, **not secure**) | LWE dimension, ternary secrets, error $\sigma = 3.2$ clipped at $6\sigma$; see section 2.1 |
| $m$ | $2n$ | re-randomisation rows |
| 32 wires | | bits of the score mask $r$, the inputs of Bob in the garbled circuit |
| $C = 128$ | 32 wires $\times$ 4 chunks | authentication slots; a wire key is 4 chunks of 30 bits |
| $G = 8$ | | guard factor of slot 0 (any even $G \ge 4$ works) |
| $D = (D_0, \dots, D_3)$ | 4 $\times$ 30 bits, $D_0$ odd | Alice's secret global offset between the two keys of a wire |

Encryption scheme: packed Regev (PVW-style). A ciphertext is one mask vector $a \in \mathbb{F}_p^n$ and $1 + C = 129$ bodies; slot $k$ has its own secret column $S_k \in \{-1,0,1\}^n$, and its phase is $b[k] - \langle a, S_k\rangle$.

### 2.1 The choice of $n$

Two LWE instances protect two different parties, and the second one decides $n$.

- **Alice's key rows** hide $w$ and $D$ from Bob: LWE of dimension $n$ with a ternary secret and $\sigma = 3.2$ (129 secret columns share the mask vectors).
- **Bob's re-randomiser** hides $x$ and the mask bits $R$ from Alice. She sees $a_{\mathrm{out}} = x^{\mathsf T} A + u^{\mathsf T} A' + R^{\mathsf T} A''$ with $u \in \{0,1\}^m$. The term $u^{\mathsf T} A'$ is a knapsack in $m$ unknown bits and $n$ equations; written as LWE it has dimension $m - n$, a binary secret, a binary error and $n$ samples. With $m = 2n$ that is "dimension $n$, $n$ samples, binary secret and error".

Lattice-estimator results (`bench/params_128.md`, tables 2.a and 2.d; log2 of the cheapest attack in the default cost model, core-SVP in brackets):

| $n$ | $m = 2n$ | Alice's key rows | Bob's re-randomiser |
|---|---|---|---|
| 1024 | 2048 | 54.5 (23.1) | 51.9 (20.1) |
| 2560 | 5120 | 133.6 (104.8) | **125.6** (96.4) |
| 3072 | 6144 | 162.4 (134.7) | **152.1** (124.1) |

So $n = 2560$, which is enough for the key, leaves the re-randomiser just below 128 bits, and the parameter set called `sec128` is $n = 3072$, $m = 6144$. What "128-bit" means here, precisely:

- **Cost model.** The figures are log2 of the cheapest attack found by the pinned lattice estimator in its default (classical) cost model; the bracketed figure is a rough core-SVP cost. They are a cost-model target for two specific LWE instances, not a proof of 128-bit security of the protocol.
- **Key rows.** Dimension $n$, ternary secret, $\sigma = 3.2$ rounded and clipped at $\lceil 6\sigma\rceil = 20$ (modelled as a discrete Gaussian), $d + m + 32$ samples. At $n = 3072$ the ternary scan did not finish every attack (Arora-GB timed out; BKW was skipped in all scans). The instance actually published has **129 secret columns sharing the same mask vectors** and structured messages ($\Delta G w_i$, $4\Delta D_c$); no estimate covers that joint form, nor the fact that the key proof shows ranges and not a sampling law.
- **Re-randomiser.** $u^{\mathsf T}A'$ with $u \in \{0,1\}^{2n}$: for a random $A'$, split it into two $n$-row blocks and multiply by the inverse of one (when nonsingular); half of $u$ becomes a binary error and the other half a binary secret in $n$ equations, which is the instance estimated (152.1 / 124.1 at $n = 3072$; 125.6 / 96.4 at 2560). The mask matrix comes from a seed Alice chose; nothing proves it was sampled honestly beyond the SHAKE-256 expansion. This instance hides $u^{\mathsf T}A'$ in isolation; what it gives jointly with the rest of Alice's view is the subject of section 7.2.4.
- **Garbling.** SHA-256 modelled as a random oracle (circular correlation robustness for free-XOR). The free-XOR offset has 127 unknown bits and Alice's wire-key offset $D$ has 119 (30 + 30 + 30 + 29, $D_0$ odd); both are offline-search figures against Bob, not reductions. Output commitments are full 256-bit digests (section 7.3).
- **Proofs.** Bob's proof and Alice's key proof work over $E = \mathbb{F}_{p^2}$ ($\lvert E\rvert \approx 2^{128}$) with Ligero openings at 241 queries: about $(3/4)^{241} \approx 2^{-100}$ per opening by the bound quoted in `pcs/ligero.py`, $(5/8)^{241} \approx 2^{-163}$ for the best known attack, plus the algebraic terms listed in the docstrings, minus log2 of the prover's hash budget for Fiat-Shamir. The proofs are therefore at about 100 bits by the provable estimate, not 128.

A ternary re-randomiser would reach 129.4 bits at $n = 2560$ (no margin) and would need its own argument; it is not implemented, the proof shows bits.

## 3. Phase 0: Alice publishes her key (once)

All mask vectors are expanded from a public 32-byte seed with SHAKE-256 (`keys.expand_masks`). Alice publishes the seed and the bodies of three groups of rows ($e$ denotes a fresh error each time):

- **probe rows** $i < d$: $b_i[0] = \langle A_i, S_0\rangle + e + \Delta G\, w_i$ and $b_i[k] = \langle A_i, S_k\rangle + e$ for $k \ge 1$;
- **re-randomisation rows** $j < m$: encryptions of 0 in every slot, $b'_j[k] = \langle A'_j, S_k\rangle + e$;
- **authentication rows** $t < 32$: encryptions of 0 in every slot, except that slot $1 + 4t + c$ ($c < 4$) encrypts $4\Delta D_c$: $b''_t[1+4t+c] = \langle A''_t, S_{1+4t+c}\rangle + e + 4\Delta D_c$.

Size: $32 + 8 \cdot 129 \cdot (d + m + 32)$ bytes: 10.1 MB for $n = 3072$ (9.0 MB for 2560, 5.8 MB for 1024), at $d = 3584$.

**The key proof.** With the key Alice publishes, once, a zero-knowledge proof that it has exactly this form (`keyproof.prove_key`, or `AliceSession.prove_key`): every secret entry is in $\{-1,0,1\}$, every error is in $[-32, 31]$, slot 0 of probe row $i$ carries $\Delta G w_i$ with $w_i$ an 8-bit integer, slot $1 + 4t + c$ of authentication row $t$ carries $4\Delta D_c$ with the same four 30-bit chunks $D_c$ on every wire ($D_0$ odd), and every other slot carries 0. **Bob verifies it before he does anything with the key** (`keyproof.verify_key`, called by the constructors of `protocol.Bob` and `session.BobSession`, which take the proof as a required argument) and works from then on with the copy of the key that the verifier returns, whose mask vectors he expanded from the seed himself. He also fixes the parameter set he agreed to: a key with a small $n$ or $m$ would be "well formed" and hide nothing of his activations. Why Bob needs this proof, and what it does not give him, is in section 7.4; its cost in section 10.

Alice also publishes a **nonce** (16 bytes, `AliceSession.new_nonce`) for each audit period. Bob's proofs name it; it is what makes a proof belong to one period and one position in it (section 4).

## 4. Phase 1: Bob, alone, at inference time

For each score Bob draws bits and outputs one packed ciphertext:

| Randomness | Size | Role |
|---|---|---|
| $u \in \{0,1\}^m$ | $m$ bits | re-randomiser: hides $x$ and $R$ in the mask vector |
| $R_0..R_{31}$, $r = \sum 2^t R_t$ | 32 bits | one-time mask of the score, and Bob's input to the circuit |
| $r_{\mathrm{low}} \in [0, \Delta)$ | 32 bits | hides the low-order part (the noise) of slot 0 |
| $\mu_k \in [0, 2^{30})$, $k < C$ | 30 bits each | one-time pad of the authentication payload; $-\mu$ is Bob's wire key |
| $\nu_k \in [0, \Delta)$, $k < C$ | 32 bits each | hides the low-order part of slot $k$ |

$$a_{\mathrm{out}} = x^{\mathsf T} A + u^{\mathsf T} A' + R^{\mathsf T} A''$$

$$b_{\mathrm{out}}[0] = x^{\mathsf T} b[\cdot,0] + u^{\mathsf T} b'[\cdot,0] + R^{\mathsf T} b''[\cdot,0] + \Delta r + r_{\mathrm{low}}$$

$$b_{\mathrm{out}}[k] = x^{\mathsf T} b[\cdot,k] + u^{\mathsf T} b'[\cdot,k] + R^{\mathsf T} b''[\cdot,k] + 4\Delta \mu_k + \nu_k \qquad (k = 1..C)$$

The ciphertext is $8(n + 129)$ bytes: 25.6 kB for $n = 3072$ (21.5 kB for 2560, 9.2 kB for 1024). Bob stores $r$ and the $\mu_k$ (484 bytes; a 16-byte PRF seed would do) until Phase 2. He also declares which scores form one decision (for the any-token rule: the tokens of one prompt).

### 4.1 The proof

With the ciphertext Bob gives a zero-knowledge proof (`proof.py`) that it has exactly this form: the output is the public linear map of `relation.py` applied to $(x, u, R, r_{\mathrm{low}}\text{ bits}, \mu\text{ bits}, \nu\text{ bits})$, every entry other than $x$ is a bit, and $x$ is the activation vector of this query. Everything below relies on it:

- the same bits $R_t$ sit in the score mask and in the authentication slots, so the wire keys Bob holds later are the ones for the mask he really used;
- every pad is in its range, so every decryption Alice performs succeeds with fixed rounding; her behaviour in Phase 2 then carries no decryption-failure signal about her key.

Without the proof Bob chooses the bit: `tests/test_deferred.py::test_unproven_ciphertext_lets_bob_choose_the_bit` adds $\Delta 2^{31}$ to slot 0 and every decision flips, with valid labels. With it, the same forgery is refused before anything is garbled (`tests/test_deferred_e2e.py::test_shifted_score`).

One proof covers $Q$ scores (one commitment to the $Q$ tails, one sumcheck), and its size and Alice's time per score fall quickly with $Q$: 302 kB for one score, 5.1 kB per score for 256 (section 10). The proof and what it reveals are described in the docstring of `proof.py`.

**The statement on $x$ is not closed here.** The proof does not commit to $x$. It ends in one evaluation claim per score on the polynomial that interpolates $[x \mid \text{mask}]$, and the proof of inference has to (a) fix that polynomial before the proof starts, (b) show that its first half is the 8-bit quantised activation vector of this query, (c) discharge the claim. This repository has no proof of inference. In its place the session takes a stand-in (`session.ActivationStandIn`): by default the one the proof's own tests use, a hiding commitment to $[x \mid \text{mask}]$ opened once, which fixes $x$ in time and keeps it secret but shows **neither that $x$ is what the model computed nor that it is in the 8-bit range**. Two other stand-ins reveal $x$ to Alice and check the range; they are for tests and measurements.

### 4.2 What a proof is bound to

Each score has a context (`session.QueryContext`) that both parties compute for themselves and that the proof absorbs before any challenge:

| Field | Why |
|---|---|
| digest of Alice's public key (parameters, seed, bodies) | a proof for one key says nothing about another |
| model identifier, layer identifier | the same activations audited as another model or layer are another statement |
| Alice's nonce | a proof belongs to one audit period |
| index of the score under the nonce | each position is used once; two scores cannot be swapped |
| first score, position and size of its decision | the grouping of scores into decisions is part of what Bob proved |

Bob sends, per batch of scores (`session.Submission`): the nonce, the index of the first score, the decision sizes, the ciphertexts, and one proof per `proof_batch` scores (256 in the measurements), with what the stand-in needs.

### 4.3 Alice accepts, or not

`AliceSession.accept(submission)` is the only door to Phase 2. Alice

1. rebuilds the whole message from exact types (`zkprobe/canon.py`) and checks every shape and range herself;
2. requires the nonce to be one she issued, the indices to be unused under it, and **no ciphertext to be one she has accepted before, under any nonce**. Bob knows his witness, so he can prove an old ciphertext again under a new nonce; that proof is valid, and the ciphertext is still refused;
3. names each ciphertext by the hash of what she received;
4. verifies every proof with her own relation (built from her key), her own contexts, her own proof parameters and her own cut of the scores into proofs, and has the stand-in check the activation claims;
5. only then stores her copy of the ciphertexts and returns a receipt.

If any step fails the session is unchanged: nothing of that submission can be garbled, and an honest submission of the same scores can still be accepted. A proof made under another nonce, index, key, model, layer or decision layout fails at step 4, because the challenges differ.

The tables behind step 2 (nonces, accepted indices, names of accepted ciphertexts) live in the session object; a deployment has to keep them across restarts, like Bob's list of section 6.

## 5. Phase 2: two messages, later, in a batch

### 5.1 Alice decrypts

Let $s = \langle w, x\rangle$ and let $\eta_k$ be the noise of slot $k$: $\eta_k = \langle x, e^{(k)}\rangle + \langle u, e'^{(k)}\rangle + \langle R, e''^{(k)}\rangle$, bounded in absolute value by $B = (128 d + m + 32)\cdot 20 \approx 2^{23.1}$ for a key generated as prescribed (errors clipped at $\lceil 6\sigma\rceil = 20$), and by $(128 d + m + 32)\cdot 32 \approx 2^{23.8}$ for any key that has a valid key proof under the default six-bit policy (errors in $[-32, 31]$; in general $2^{e_b-1}$ for the verifier's $e_b$ error bits; this is the bound Bob uses, `keyproof.proven_bounds`).

**Slot 0.** The phase is $\varphi_0 = \Delta (G s + r) + r_{\mathrm{low}} + \eta_0 \pmod p$. Alice computes

$$z = \lfloor \varphi_0 / \Delta \rfloor \bmod 2^{32} = G s + r + c \pmod{2^{32}}, \qquad c \in \{-1, 0, 1\},$$

and $u_A = z - G t + G/2 \bmod 2^{32}$. Then $u_A - r \equiv G(s - t) + G/2 + c$: at least $G/2 - 1 > 0$ when $s \ge t$ and at most $-G/2 + 1 < 0$ when $s < t$. So **the most significant bit of $(u_A - r) \bmod 2^{32}$ is 0 exactly when $s \ge t$**: the comparison is exact, there is no fuzz band. The carry $c$ cannot flip it. Requirements, checked by `keys.bounds`: $B + 3 < \Delta$ and $G\,(2 s_{\max} + 1) + G/2 + 1 < 2^{31}$ with $s_{\max} = 128 \cdot 128 \cdot d$, the bound for the **proven** weight range $[-128, 127]$ (all $w_i = x_i = -128$ reach it); Alice clamps $t$ to $\pm(s_{\max} + 1)$, which changes no decision for any score the proven ranges allow. The key verifier refuses parameters for which this fails (at $G = 8$: $d \ge 8192$), so the comparison is exact for every key that has a valid proof, not only for keys from `keys.keygen` (which keeps $\lvert w_i\rvert \le 127$).

**Authentication slot $k = 4t + c$.** Alice adds the public constant $2\Delta$ and reads

$$v = \lfloor ((\varphi_k + 2\Delta) \bmod p)/\Delta \rfloor \bmod 2^{32} = 4\,(R_t D_c + \mu_k) + 2 + \mathrm{carry}, \qquad \mathrm{carry} = \Big\lfloor \frac{\nu_k + \eta_k - j_k}{\Delta} \Big\rfloor \in \{-1,0,1\},$$

where $j_k = [R_t D_c + \mu_k \ge 2^{30}]$ is the number of reductions modulo $p$: the integer $4\Delta h + 2\Delta + \nu_k + \eta_k$ with $h = R_t D_c + \mu_k < 2^{31}$ exceeds $p$ exactly when $h \ge 2^{30}$, and $p = 2^{32}\Delta + 1$ removes $2^{32}$ plaintext units **and one unit of the low part**. (Example: $\nu = \eta = 0$, $h = 2^{30}$ gives carry $-1$.) So $y = \lfloor v/4 \rfloor \bmod 2^{30} = R_t D_c + \mu_k \bmod 2^{30}$ **exactly, whatever the carry**, and the low part Alice reads is $\ell_k = \nu_k + \eta_k - j_k$ (section 7.2). Per wire $t$ she sets, chunk by chunk modulo $2^{30}$,

$$K_t^0 = -y, \qquad K_t^1 = K_t^0 + D .$$

Bob holds $M_t = -\mu$ (the four chunks of wire $t$), and $M_t = K_t^{R_t}$. This is a one-time MAC, or a correlated-OT pair: Bob holds exactly one of the two keys of each wire, the one for the bit $R_t$ that the Phase-1 proof binds. No oblivious transfer takes place and there is nothing Bob could choose differently later.

Both rounding rules are checked with exact integers at the extreme values in `tests/test_deferred.py::test_slot_decoding_with_python_integers`, and with errors pinned at the clipping bound (noise at 99 % of the allowed maximum) in `test_worst_case_noise`.

### 5.2 Alice garbles (message 1)

`AliceSession.garble(receipt, thresholds)` takes a receipt of `accept` and nothing else: no ciphertexts, no statement by the caller that proofs were checked. It garbles for the copy of the ciphertexts that `accept` verified, once. A receipt the session did not issue is refused.

Per score, one circuit computing the most significant bit of $(u_A - r) \bmod 2^{32}$ with a borrow chain:

$$bo_1 = \lnot a_0 \wedge b_0, \qquad bo_{i+1} = bo_i \oplus \big((\lnot a_i \oplus bo_i) \wedge (b_i \oplus bo_i)\big), \qquad \mathrm{msb} = a_{31} \oplus b_{31} \oplus bo_{31},$$

where $a = u_A$ is Alice's number and $b = r$ is Bob's. That is 31 AND gates. A decision over $T$ scores (the any-token rule) is the AND of the $T$ msb wires, $T - 1$ more gates in a balanced tree; it equals 1 iff no score reached its threshold.

Garbling (`gc.py`): free-XOR with a fresh 128-bit offset per batch, point-and-permute, half-gates (two 16-byte rows per AND, one row for the first gate whose other input Alice knows). Alice's own input costs nothing: its bits are folded into the garbling as constants. Hash: SHA-256 of (16-byte session string, 8-byte tweak, 16-byte label), truncated to 128 bits; the tweak is unique per gate and per use.

Bob's input labels are delivered by a **translation table**: for wire $t$ with labels $X_t^0, X_t^1$ the two rows $H(K_t^b) \oplus X_t^b$, stored at position $\mathrm{lsb}(K_t^b)$ (the two keys differ in that bit because $D_0$ is odd). Alice also sends, per decision, two **output commitments**: the full 32-byte SHA-256 digests of (a domain tag for output commitments, the session string, the decision index, the label), for the two output labels, in sorted order. They use a different domain from the gate hash and are not truncated (section 7.3).

Size of message 1 (packed garbled material): $2000 N + 32 (N - g) + 64 g + 16$ bytes for $N$ scores in $g$ decisions: 2,000 bytes per score (64 translation rows + 61 gate rows), 32 bytes per extra AND of an any-token decision, 64 bytes of output commitments per decision, 16 bytes per batch. Naming the ciphertexts adds $32 N + 4 g$ bytes of references (or indices into a shared log); framing is not counted. **Changed by the review fixes:** the output commitments were 2 x 16 bytes (truncated), now 2 x 32: +32 bytes per decision; the "Alice sends" row of section 10 is the re-measured figure.

### 5.3 Bob evaluates (message 2)

Bob first checks the message (section 6). For each wire he decrypts the row at position $\mathrm{lsb}(M_t)$ with $H(M_t)$, evaluates the circuit, and checks that the commitment to his output label is one of the two announced ones. If it is, he returns the 16-byte label; if not, he returns "abort" for that decision. This check is what limits a cheating garbler to three outcomes per decision, up to the collision term of section 7.3. He then deletes the masks $(r, \mu)$ of the evaluated ciphertexts and keeps only their names (the replay record).

### 5.4 Alice decodes

The label of value 0 means "some score reached its threshold" (decision 1), the label of value 1 means "none did" (decision 0). Anything else, or an abort, means Bob refused or cheated; Alice records the decision as invalid (`-1`).

Two messages in total, one from each side, for any number of decisions.

## 6. What Bob enforces in Phase 2

- **One garbled circuit per ciphertext, ever.** Bob keeps the set of ciphertexts for which he evaluated a circuit and refuses a second request (before evaluating anything). Otherwise a cheating Alice would get one more three-valued answer about the same score per repetition. The check and the mark are one atomic step under a lock (concurrent requests in one process cannot both pass), and the masks are deleted when they are used. The set lives in memory: **a deployment must persist it, and persist the new entries before it releases a reply**; otherwise a restart forgets which ciphertexts were answered. The same holds for Alice's tables (section 4.3), whose check-and-mark is also atomic within the process: the expensive verification runs outside the lock and the replay checks are repeated under it before anything is recorded. `BobSession(..., expected_d=d)` pins Bob's activation dimension before anything sized by the key's $d$ is checked or allocated.
- **Only declared decisions.** A circuit must cover exactly the scores that Bob declared as one decision in Phase 1, in order. Otherwise Alice could ask for the bit of each token of an any-token decision separately.
- **Plain messages.** Every message is first rebuilt from exact types (`zkprobe/canon.py`), all sizes are checked by the receiver, and Alice names ciphertexts by the hash of what she decrypted.

Alice, for her part, garbles only for ciphertexts whose proof she verified in the same session object (sections 4.3 and 5.2), and decodes each garbling once. The lower layer still has a function that garbles with no proof (`protocol.Alice.garble_unverified`); it exists for the tests of the garbled circuits and for the demonstrations of what an unproven ciphertext allows.

## 7. Security

### 7.1 Malicious Bob

Given an accepted Phase-1 proof (and activations in range, section 7.6), Bob's only choices in Phase 2 are to return a label or not. To make Alice accept the wrong bit he needs the other output label, hence the other label of some input wire, hence either the other wire key $M_t \pm D$ or the free-XOR offset. Both are offline searches (a guess can be checked against the two output hashes): 119 unknown bits for $D$, 127 for the offset. Tests: a different key on a wire gives a label that fails Bob's own hash check and that Alice rejects; a tampered authentication slot does the same; as a control, with $D$ in hand the other key on the top wire flips every decision.

Bob does not learn which label he holds, so the protocol gives him nothing on which to base a selective refusal. (He knows his own activations; if he also knows $w$ and $t$ from elsewhere he knows the bit without any protocol.)

### 7.2 What Alice sees: named channels, no joint bound

Per ciphertext Alice holds $a_{\mathrm{out}}$ and the phases $\varphi_0, \dots, \varphi_C$; per declared decision she later receives one reply. Write $E$ for the error bound of her key and $B = (128 d + m + 32) E$ for the worst-case slot noise. For a key accepted by the key verifier, $E = 2^{e_b - 1}$ for the verifier's policy of $e_b$ error bits: $E = 32$ under the default six-bit policy (`keyproof.KeyProofParams`), $E = 128$ if the verifier accepted eight bits; $E = 20$ only for a key that `keys.keygen` actually produced. The figures below are evaluated by `keys.leakage_bounds` (pass `key_proof_params` to get the proven $E$) and checked in `tests/test_review_fixes_deferred.py` and `tests/test_deferred_fix2.py`. Each is a statement about **one named channel** under a stated conditioning; none of them, nor their sum, is a bound on what Alice learns.

**7.2.1 The mask vector (computational).** $a_{\mathrm{out}} = x^{\mathsf T} A + u^{\mathsf T} A' + R^{\mathsf T} A''$. The knapsack-LWE instance of section 2.1 says that $u^{\mathsf T} A'$ **alone** is pseudorandom. Alice's view also contains functions of the same $u$ and $R$: the slot noises contain $u^{\mathsf T} E'$ and $R^{\mathsf T} E''$ (her own errors, which she knows), hidden only statistically by the pads (7.2.2, 7.2.3), and $r$ is also the score mask. The pseudorandomness of $a_{\mathrm{out}}$ **jointly** with these leaked bits, and for a seed chosen by Alice rather than sampled, is not proven (7.2.4). Without $u$ the vector $x^{\mathsf T} A$ would let Alice confirm a guess of $x$.

**7.2.2 Slot 0 (statistical, bounded; not perfect).** $\varphi_0 = \Delta(Gs + r) + r_{\mathrm{low}} + \eta_0 \pmod p$. The map $(r, r_{\mathrm{low}}) \mapsto \Delta r + r_{\mathrm{low}}$ is a bijection onto $\mathbb{Z}_p$ minus one point, but the displacement added to it depends on $r$: (a) $\eta_0$ contains $\langle R, e''_{\cdot,0}\rangle$, the slot-0 errors of the authentication rows, of absolute value at most $32E$; (b) writing $Gs + r = r' + 2^{32} j_0$, the reduction gives $\Delta(Gs + r) \equiv \Delta r' - j_0$, one more unit. Coupling each $r$ with the unshifted interval gives

$$\mathrm{TV}(\varphi_0, \mathrm{Unif}(\mathbb{Z}_p)) \le \frac1p + \frac{\mathbb{E}_r\lvert h(r)\rvert}{\Delta} \le \frac1p + \frac{32E + 1}{\Delta}$$

conditioned on $x$, $u$ and the key **only**, and averaged over a fresh uniform mask $r$ (the 32 bits $R$) and the low pad, with $h(r)$ the $r$-dependent part of the displacement: about $2^{-22}$ (slightly above it) for a key proven under the six-bit policy, about $2^{-22.7}$ for $E = 20$; between two different scores at most twice that. **This is a marginal bound and it does not hold given $R$**: for a fixed $R$ only $r_{\mathrm{low}}$ varies, the phase takes $\Delta$ of the $p$ values, and its distance from uniform is exactly $1 - \Delta/p$. Since the authentication slots and $a_{\mathrm{out}}$ depend on $R$, the slot-0 figure may not be combined with them by conditioning on $R$. The proven error width matters: the bound scales with $E$ through $32E$, and for a key outside the proven range there is no bound. The earlier statement "uniform up to $2^{-64}$ whatever the key" was wrong: a single unit error on one authentication row (for example $+1$ on the slot-0 error of the row of the least significant mask bit, all other errors and the score zero) already gives distance $2^{31}/p \approx 1.2 \cdot 10^{-10}$ (exact enumeration in the external review; its small-scale analogue is a regression test). This is a marginal statement on $\varphi_0$; $r$ also enters $a_{\mathrm{out}}$ and the authentication slots.

**7.2.3 Authentication slots (statistical, bounded given the payloads).** The payload $y_k = R_t D_c + \mu_k \bmod 2^{30}$ is uniform and independent of $(x, u, R)$ and the key **before the low parts are seen** ($\mu_k$ is a fresh one-time pad per slot). It is **not** independent of the low part $\ell_k$: the reduction quotient $j_k$ below depends on $y_k$ (with $R_t = 1$, $D_c = 2^{29}$, $\eta_k = 0$: $\Pr[\ell_k = -1 \mid y_k < 2^{29}] = 1/\Delta$ and $0$ when $y_k \ge 2^{29}$). The low part is not hidden: Alice reads $\ell_k = \nu_k + H_k$ with

$$H_k = \eta_k - j_k, \qquad j_k = [R_t D_c + \mu_k \ge 2^{30}] = R_t\,[y_k < D_c] ,$$

so $\ell_k$ carries the noise $\eta_k$ (a linear measurement of $(x, u, R)$ with coefficients Alice chose) **and, through $j_k$, information about the mask bit $R_t$** (the first version of this section omitted $j_k$; its carry probability was $\lvert\eta_k\rvert/\Delta$, it is $\lvert\eta_k - j_k\rvert/\Delta$). At a fixed key and payload $y_k$, $H_k \in [-B-1, B]$, a span of $w = 2B + 1 \le \Delta$, and $\nu_k$ is uniform on $[0, \Delta)$ and independent of $(H_k, y_k)$. For such a channel, exactly,

$$I(H_k; \ell_k \mid y_k) = \frac1\Delta \sum_i H_b\big(F_{H_k \mid y_k}(i)\big) \le \frac{w}{\Delta}\ \text{bits},$$

for **any** conditional distribution of $H_k$, hence for any prior on $x$ and any key in the proven ranges; given the inputs and all payloads $y$ the pads of different slots are independent, so the per-slot bounds add over the 128 slots even when the $H_k$ are correlated. The resulting statement is $I(\ell_1, \dots, \ell_C; (x, u, R) \mid y, \text{key}) \le 128\,w/\Delta$. It survives conditioning on the payloads, the key and the prior on $x$; it does **not** survive conditioning on Alice's other observations that depend on $(x, u, R)$ (slot 0, $a_{\mathrm{out}}$, the reply), and it says nothing about them:

| bound on $I(\text{128 low parts}; (x, u, R) \mid y, \text{key})$, one ciphertext | $d = 3584$ | $d = 4096$ |
|---|---|---|
| any key accepted under the six-bit key-proof policy ($E = 32$) | **0.887 bit** | **1.012 bit** |
| a key from `keys.keygen` ($E = 20$, span only) | 0.554 bit | 0.632 bit |

($n = 3072$, $m = 6144$; the decimals are truncated: the exact values are 0.88678, 1.01178, 0.55424 and 0.63236, so as upper bounds read them as $\le 0.887$, $\le 1.012$, $\le 0.555$, $\le 0.633$; under an eight-bit policy, $E = 128$, the first row becomes 3.547 at $d = 3584$.) These are upper bounds on a conditional mutual information for one channel, not measurements of a leak and not a bound on Alice's whole view. For an honest key the figure is far smaller, because $\eta_k$ is concentrated: **measured** on the workstation CPU with an honest `sec128` key, $d = 3584$ and 2,048 synthetic activation vectors uniform on $[-128, 127]^d$ (a pessimistic prior: real activations are smaller), the slot noise had standard deviation 14,237, $j_k = 1$ in 17.2 % of the slots, no non-zero carry in 262,144 slots, and the exact formula above evaluated on the empirical distribution of each $H_k$ gave **$1.10 \cdot 10^{-3}$ bit per ciphertext** (sum over the 128 slots; the Gaussian approximation $2.61\,\sigma_\eta/\Delta$ per slot gives $1.11 \cdot 10^{-3}$). This is a plug-in figure for that prior and that key, not a bound. The figure of $1.9 \cdot 10^{-4}$ bit per score quoted earlier was a Gaussian estimate from noise measured at $n = 1024$ and $2560$ on the real activations; it omitted $j_k$ and is not a measurement of mutual information at $n = 3072$.

A modulus with more room below the payload would remove this channel; with $q = p$ it cannot be removed exactly, because Alice must decode $y$ exactly from a phase whose noise Bob does not know, and Bob cannot cancel $j_k$ without knowing $D_c$.

**7.2.4 Jointly, per score and per decision.** What is established, and what is not:

- *Statistical, one channel at a time, for a key in the proven ranges and any prior on $x$:* (i) the payloads $y$ are exactly uniform given $(x, u, R)$ and the key, before the low parts are seen; (ii) given $y$ and the key, the 128 low parts carry at most the bits of 7.2.3 about $(x, u, R)$; (iii) slot 0, given $x$, $u$ and the key only and averaged over a fresh $R$ and $r_{\mathrm{low}}$, is within the distance of 7.2.2 of uniform. Statement (iii) is false given $R$, so (ii) and (iii) cannot be chained by conditioning on $R$; neither covers $a_{\mathrm{out}}$.
- *Computational:* replacing $a_{\mathrm{out}}$ by uniform needs the knapsack instance of 2.1 **with auxiliary information** about $u$ and $R$ (the leaked low parts above, the score mask $r$ inside the comparison) and for a mask matrix expanded from a seed Alice chose. A mutual-information bound on the auxiliary information does not by itself give computational indistinguishability. **No joint simulation proof is given**; the honest statement is "the components are bounded as above; their composition with the LWE assumption is argued, not proven".
- *The garbled circuits:* with both parties honest and valid inputs, the reply gives the bit. With a cheating garbler, outside the exceptional event of 7.3, the reply is one of three outcomes of a function she chose of all $32T$ mask bits of the decision.
- *Per score and per decision: a subtotal of named channels, not a bound on what Alice learns.* The low-part term accrues **per ciphertext**, the reply **per declared decision**. For a decision over $T$ scores, at $d = 3584$ and a key proven under the six-bit policy, the authentication low parts (given the payloads) and the three-outcome reply contribute together at most $T \times 0.887 + \log_2 3$ bits (about 90.3 bits for 100 scores), with the reply counted conditionally on the garbler's whole pre-reply view outside the exceptional event of 7.3. This subtotal **excludes** the mask vector $a_{\mathrm{out}}$, slot 0 and the dependence of all of these on each other and on the low parts; a chain-rule bound on the full transcript would also have to pay for that information, and none is given. **Alice's joint view has no proof**, per score or per decision; there is no statement of the form "Alice learns at most $k$ bits". For an honest key the measured plug-in figure for the low parts is about $10^{-3}$ bit per score (7.2.3), a measurement for one key and one prior, not a bound.

### 7.3 Alice malicious as garbler

Alice can garble any circuit. Bob returns the output label only if its commitment is one of two values she fixed in advance. After her message, Bob's output label is a deterministic function $L(r)$ of his input, which she can compute for every $r$ (she knows both keys of every wire). His reply is $L(r)$ if $C(L(r)) \in \{c_a, c_b\}$ and "abort" otherwise, with $C$ the full 256-bit, domain-separated output commitment (SHA-256 as a random oracle). The reply takes more than three values only if two different reachable labels have commitments in $\{c_a, c_b\}$: either Alice found a collision of $C$ among her $q$ oracle queries (probability at most $q^2/2^{257}$), or a reachable label she never queried hits an announced value (at most $2L/2^{256}$ per decision, where $L$ is the number of distinct output labels Bob's input can reach). For a decision over $T$ scores Bob's input is all $32T$ mask bits of the decision (his wire keys are $M_t = K_t^{R_t}$, fixed by $R$ once the payloads and her message are fixed), so $L = \min(2^{32T}, 2^{128})$, not $2^{32}$: the allowance is $q(q-1)/2^{257} + 2L/2^{256} \le q^2/2^{257} + 2^{-127}$, in the random-oracle model, for the commitments fixed before the reply, summed over decisions with a global query budget. Outside these events she obtains, per decision, one of three outcomes (label 0, label 1, abort) of a function she chose of Bob's $32T$ input bits, at most $\log_2 3$ bits. (With the earlier 128-bit truncated hashes the collision term was $q^2/2^{129}$, which says nothing at $q = 2^{64}$; at $q = 2^{64}$ it is now $2^{-129}$.) Since she knows $z_i = G s_i + r_i + c_i$ for each score of the decision, a function of the mask bits is, from her side, a function of the $T$ values $G s_i + c_i$ (score and an unknown carry $c_i \in \{-1, 0, 1\}$), jointly: the reply may depend on all the scores of the decision together (for example on one token alone, or on their sum), not only on the OR of thresholds; a selective failure (a corrupted translation row) is one way to make it depend on single mask bits. This is the **upper bound** on what the reply can depend on; that every such three-valued function of the exact scores can be realised by a garbling she can produce is not claimed (no programming argument is given, and the carries are unknown to her). What is lost against an honest garbler is "threshold predicates only", "an OR over the declared scores only" and "two outcomes instead of three". A proof that she garbled the comparison circuit is not built. The two rules of section 6 keep this at one such answer per declared decision.

### 7.4 Alice malicious at key generation: the key proof and its limit

**Bob's privacy rests on the public key being well formed.** Example (`tests/test_deferred.py::test_malformed_key_that_reveals_the_score_is_refused_by_the_key_proof`): if the authentication rows encrypt $\Delta(4D_c + 2)$ instead of $4\Delta D_c$, the two guard bits of every authentication slot show $R_t$; Alice reads $r$ and then the exact score $s = (z - r)/G$ of every ciphertext, and nothing Bob can compute on the key shows it (the rows are LWE ciphertexts to him). Large "errors" in the probe rows would likewise turn the carries into a high-rate channel about $x$. Slot 0 is the least exposed: its mask covers all of $\mathbb{Z}_p$, and for a key in the proven ranges its distance from uniform is bounded in section 7.2.2 (for an arbitrary key there is no such bound: large errors on the authentication rows make its displacement depend on $r$). This cannot be fixed on Bob's side: exact decoding of $y$ forces a pad that leaves the guard bits free.

**What closes it.** Alice's one-time zero-knowledge proof of section 3 (`keyproof.py`), which Bob verifies before he encrypts anything. The key of the example is refused: Alice's honest prover cannot prove it, three cheating provers are rejected (`tests/test_deferred_keyproof.py`, and once at the real sizes, `bench/deferred_keyproof.md`), and `Bob` raises instead of being built. The proof is honest-verifier zero-knowledge in the random-oracle model, with the same tools and the same caveats as Bob's proof (soundness argued in the module's docstring, not formally proven for this code).

**What it does not give.** The proof bounds *ranges*, not *distributions*:

- Errors are shown to lie in $[-32, 31]$ under the default six-bit policy (in general $[-2^{e_b-1}, 2^{e_b-1} - 1]$ for the verifier's $e_b$), a power-of-two range that contains key generation's clipping bound of 20 (an envelope: $+32$ itself is excluded). Against a cheating Alice the worst-case noise of a slot is therefore $(128 d + m + 32)\cdot 32$: 16,974,848 at $d = 4096$, $n = 3072$ (10,609,280 for an honest key), still below $\Delta$, which the key verifier checks. Bob's side uses this figure (`keyproof.proven_bounds`).
- Weights are shown to lie in $[-128, 127]$, one value more than key generation allows. The score bound, the threshold clamp and the 31-bit check all use this proven range (`keys.proven_w_abs`), and the key verifier refuses parameters for which the comparison could overflow, so the decision is exact for **any** proven key.
- Nothing shows that the errors were *sampled*. An Alice who chooses her errors within the range makes the noise of section 7.2 as informative as the range allows; the bound of 7.2.3 covers every such choice for that channel: at most $(2B + 1)/\Delta$ bit per authentication slot given the payloads, **0.887 bit per ciphertext at $d = 3584$ and 1.012 at $d = 4096$** under the six-bit policy, for any prior on the activations; slot 0 has the separate marginal distance of 7.2.2. These are bounds on named channels, not measurements and not a bound on Alice's joint view (7.2.4). Without the proof the leak is the whole score.
- Nothing shows that $w$ is any particular probe: Alice chooses what she tests, as she chooses her threshold. The key proof's digest covers the algebraic statement, not metadata such as the sampling law or `act_bits`: it is a reusable proof of the indicated relation, not a certificate of a sampler or of a probe identity.

The proven-bootstrap route has the same kind of dependence on Alice's evaluation keys.

### 7.5 What Bob sees

The public key (LWE ciphertexts of $w$ and $D$), and in Phase 2 one label per wire, the gate rows, and two output hashes whose order is independent of their meaning. He does not learn the bit, the score's position relative to $t$, or $t$. He learns the time of the batch and which decisions were asked.

### 7.6 Assumptions

1. LWE with modulus $p$, dimension $n$, ternary secrets, $\sigma = 3.2$, for 129 secret columns (hides $w$ and $D$); knapsack LWE for the binary re-randomiser with $m = 2n$ (hides $x$ and $R$). $n = 3072$ for 128 bits; $n = 1024$ is the insecure demo size (section 2.1).
2. SHA-256 as a random oracle: circular correlation robustness for free-XOR, correlation robustness under the fixed additive offset $D$, which is reused on every wire of every decision, and collision resistance of the 256-bit output commitments (section 7.3). **If one pair $(K^0, K^1)$ ever leaks, $D$ leaks and Bob can flip decisions from then on.** A new $D$ needs 32 new authentication rows with fresh mask vectors (33 kB and a seed): with the old mask vectors the difference of the two rows would show the difference of the two offsets. The code simply generates a new key.
3. Soundness and zero-knowledge of the Phase-1 proof (argued, not formally proven, in the docstring of `proof.py`; honest-verifier zero-knowledge in the random-oracle model), **and a proof of inference that fixes $x$ and shows its 8-bit range**. The range is not proven by anything here. Without it a large $x$ pushes a slot out of the decodable range, and Alice's reaction is a decryption-failure signal that depends on her secret errors: `tests/test_deferred_e2e.py::test_KNOWN_LIMITATION_range_of_x_is_not_proven` builds a true instance of the relation with activations of size $2^{28}$, the default stand-in accepts it, and Alice's garbling stops on such a slot. That which scores belong to one prompt is also a statement about the inference; the context carries the layout so that a proof of inference can refer to it.
4. Soundness of Alice's key proof (section 7.4), on the same footing as item 3. It guarantees a well-formed key in the sense of ranges; for every key in those ranges section 7.2 bounds two named channels separately (not Alice's joint view); the measured figure of 7.2.3 is for an honest key.
6. Bob's and Alice's single-use tables are kept by the application across restarts (section 6).
5. Randomness: Bob's bits and Alice's labels come from `os.urandom`; key generation uses a numpy generator, which is not a cryptographic one.

## 8. Changes from the first design

1. **Low-order pads in the authentication slots** (found while the protocol was being written). In the first version the slots carried $\Delta(R_t D_c + \mu_k)$ plus the noise, in the clear below the payload: Alice would have read $\eta_k$ exactly, 128 linear measurements of the activations per ciphertext with coefficients of her choice. Now the payload is 30 bits scaled by $4\Delta$ and $\nu_k$ covers the low part; the two guard bits absorb the carry so that $y$ is still exact. What remains is the leak of section 7.2.
2. **Pads uniform on $[0, \Delta)$, not on $[0, 2^{32})$.** $\Delta = 2^{32} - 1$ is itself a 32-bit value, and pad $\Delta$ is the same as pad 0 with a carry; with it, the phase of slot 0 would hit every multiple of $\Delta$ twice (statistical distance $2^{-32}$ instead of $2^{-64}$, for a displacement independent of $r$; section 7.2.2 gives the bound when it depends on $r$). Honest Bob rejects the value $2^{32} - 1$. The proof is unchanged (32 bits): the restriction protects Bob, not Alice.
3. **Declared decisions** (section 6): needed for "one bit per prompt" against a cheating Alice.
4. **Slot-0 noise budget.** The condition is $B < \Delta - 3$, not $B < \Delta/2$: the guard factor makes the comparison insensitive to a carry of $\pm 1$.

## 9. Limitations

- Alice must come online later and do work linear in the number of scores (about 2 kB and 190 hashes per score). Bob must keep the masks of each ciphertext until then: 484 bytes packed (a 16-byte PRF seed would do); this implementation holds 576 bytes of arrays and keys per pending ciphertext (`Bob.held_bytes_each`, Python object overhead not counted) and, after Phase 2, a 32-byte name per answered ciphertext as the replay record.
- No proof of inference: the range of $x$ and "these are the model's activations" are assumptions (section 7.6, item 3). The protocol decides bits for the scores Bob submits; that he submits one for every inference he ran is outside it.
- No retry: a decision whose answer was lost or refused cannot be asked again on the same ciphertext. Bob has to issue a new ciphertext with a new proof.
- Section 7.3: no proof of correct garbling; a cheating Alice gets, per declared decision, one of three outcomes of a function she chose of all the mask bits of the decision (at most $\log_2 3$ bits, outside an exceptional event of probability at most $q^2/2^{257} + 2^{-127}$).
- Section 7.2: per ciphertext, the low parts of the authentication slots carry at most 0.887 bit ($d = 3584$, six-bit key-proof policy) about Bob's inputs given the payloads, and slot 0 is, marginally over a fresh mask, within about $2^{-22}$ of uniform. These are figures for two named channels; the mask vector and the joint dependence are outside them. For an honest key the measured plug-in figure is about $10^{-3}$ bit per score (synthetic activations). **No bound covers Alice's whole view.**
- The implementation is not constant-time. SHA-256 through `hashlib`, one call per hash, dominates Phase 2; an AES-based hash would be far faster.
- The threshold is Alice's private input and nothing ties the bit she reports to a published threshold.
- Sum pooling over many tokens does not fit: the comparison is on 32-bit numbers, $G\,(2 s_{\max} + 1) < 2^{31}$. The mean-pooled probe uses the rounded mean (8-bit again), as `zkprobe/meanpool.py` does.

## 10. Measured cost

Measured on the real data (Gemma 2 9B, layer 20, 80 prompts, 7,994 tokens, $d = 3584$) at $n = 3072$, through `session.py`, on a GPU pod shared with other jobs (one A100; the CPU figures are from the same machine). Everything else, the two other dimensions, a laptop, the breakdowns and the caveats are in `bench/deferred_e2e.md`. **The proof of inference is not in any figure** (a stand-in that reveals the activations to Alice replaced it in these runs). Alice's key proof is a one-time cost: the two last rows.

| | one score proven alone | one score in a proof of 256 | one any-token prompt (100 tokens on average) |
|---|---|---|---|
| Bob at inference time, GPU | **179 ms** (ciphertext 0.661 + proof 178) | **10.6 ms** (ciphertext 0.107 + proof 10.5) | **1.06 s** (ciphertext 11.1 + proof 1044) |
| Bob at inference time, CPU, C helpers | **248 ms** (ciphertext 12.6 + proof 235) | **124 ms** (ciphertext 0.848 + proof 123) | **12.81 s** * (ciphertext 87.2 + proof 12724) |
| Bob at inference time, CPU, NumPy | **3.28 s** (ciphertext 13.0 + proof 3265) | **136 ms** (ciphertext 0.780 + proof 135) | **14.61 s** * (ciphertext 82.3 + proof 14524) |
| Bob sends at inference time: ciphertext | 25.6 kB | 25.6 kB | 2.56 MB |
| ... proof | 302.0 kB | 5053 B | 510.9 kB |
| ... together | **327.6 kB** | **30.7 kB** | **3.07 MB** |
| Bob keeps until Phase 2 (packed) | 484 B | 484 B | 48.4 kB |
| Alice verifies the proof, NumPy | **2.91 s** | **10.9 ms** | **1.31 s** |
| Alice verifies the proof, C helper, 1 thread | **117 ms** | **1.33 ms** | **150 ms** |
| Later, Alice: decrypt and garble | 261 us | 204 us | 19.4 ms |
| Later, Alice sends | 2064 B | 2064 B | 203.1 kB |
| Later, Bob: evaluate | 100 us | 82 us | 7.5 ms |
| Later, Bob sends | 16 B | 16 B | 16 B |
| **Once per key:** Alice's public key | 10.07 MB, generated in 1.3 s | (the same key) | (the same key) |
| **Once per key:** Alice's proof that the key is well formed &dagger; | 1.78 MB; Alice 4.2 s on the GPU, 11.9 s on the CPUs with the C helpers, 49 s in NumPy; Bob verifies it in 1.2 s with the C helper, 4.0 s in NumPy | (the same key) | (the same key) |

Pod, n = 3072. **After the review fixes:** "Later, Alice sends" was re-measured with the full 32-byte output commitments (`bench/SUMMARY.md`, section 4, 16 December 2026): 2064 B per decision (2032 B before), 203.1 kB per prompt in column 3. The other rows are those of `bench/deferred_e2e.md`, measured before the fixes; the idle re-run of `bench/SUMMARY.md` section 4 gives the current figures for the GPU and C-helper rows (another host, CPU work 10 to 30 % slower). Sizes are packed logical payloads: references to the ciphertexts ($32 N + 4 g$ bytes), framing and Python object overhead are not counted; "Bob keeps" is the packed mask state (this implementation holds 576 B per pending ciphertext). Times per decision; a decision is one score in the first two columns and one prompt in the third. Columns 1 and 2 use different probes and different runs (column 1: run (a), 80 proofs of one score; column 2: run (c), one proof of 256 scores). Phase 2 times in column 1 are per decision in a batch of 80, in column 2 in a batch of 256, in column 3 in a batch of 80 prompts.
\* measured on the first prompts only and scaled to the average prompt length (CPU, C helpers: 4 prompts (525 tokens); CPU, NumPy: 4 prompts (525 tokens)); the ciphertext and proof work per token does not depend on the data.

&dagger; **not measured in these runs**: copied from `bench/deferred_keyproof.md` (same pod, d = 3584, n = 3072; prover with 16 encoding processes for the C-helper figure). At d = 4096 the table of the proof doubles: 2.3 MB; Alice 7.0 s on the GPU, 18 s (pod) to 26 s (laptop) with the C helpers, 45 s (laptop) to 90 s (pod) in NumPy; Bob 0.9 to 1.4 s with the C helper, 3.1 to 4.3 s in NumPy. Measured again through `session.py` in a short separate run with the final code (d = 3584): 1.78 MB, Alice 4.3 s (GPU), Bob's whole key check (receive the key, expand the seed, verify the proof) 1.2 s (C helper), 4.2 s (NumPy).

- **Where the cost is.** At inference time it is Bob's proof: the ciphertext itself takes 0.1 to 0.7 ms on the GPU. A GPU pays off in batches (about 12 times faster than the CPU prover for a proof of 256 scores, 1.4 times for a proof of one). Alice needs the C helper to be light: in pure NumPy her check of one proof takes seconds. The later step is small for both.
- **Correctness.** 6984 of 6984 decisions over all runs (three dimensions, three provers) equal the plaintext integer rule; 80 / 80 for the trained token-averaged probe and for latent 4517 with the any-token rule at every dimension. Against the labels the any-token rule gives 74 / 80, which is the accuracy of the 8-bit integer rule itself.

- **Next to the plain zk-probe** (Bob knows the weights and proves the bit in zero knowledge; its figures are those of `bench/simple_probe.md` for the same activation dimension). One vector alone, on the pod: Bob 179 ms against 32 ms on the GPU; 328 kB against 231 kB sent; Alice 117 ms with the C helper on one thread (2.9 s in pure NumPy) against 30 ms. In a proof of 256, per vector: Bob 10.6 ms against 0.5 ms on the GPU; 30.7 kB against 1.9 kB; Alice 1.33 ms on the pod (0.66 ms on the laptop), against 0.08 ms on the laptop. Then comes the later step, about 2 kB and a few hundred microseconds per decision, which the plain probe does not have. So the measured price of keeping the weights from Bob on this route, in batches, is about 17 times the bytes and 20 times Bob's GPU time per decision at inference time, plus the later step and Bob's stored state. The two sets of figures were taken at different times on shared machines.

## 11. Where things are

The two parties in code (`zkprobe/deferred/session.py`):

```python
alice     = AliceSession(sk, pk, model_id, layer_id)             # the auditor; holds the secret key
key_proof = alice.prove_key(w)                                   # once per key
bob       = BobSession(pk, key_proof, expected_params, model_id, layer_id)   # the model owner; raises if the
                                                                 # key proof does not verify

nonce   = alice.new_nonce()                # Alice -> Bob, once per audit period
sub     = bob.phase1(X, nonce, sizes)      # inference time: ciphertexts and proofs
receipt = alice.accept(sub)                # Alice verifies; raises if anything is wrong
msg     = alice.garble(receipt, t)         # later, message 1
reply   = bob.evaluate(msg)                # message 2
bits    = alice.decode(msg, reply)         # 1, 0, or -1 (Bob refused or cheated)
```

| File | Content |
|---|---|
| `zkprobe/deferred/keys.py` | parameters (preset `sec128`: $n = 3072$), bounds, key generation, exact small-integer products through float64 BLAS |
| `zkprobe/deferred/relation.py` | the public linear relation: interface with the proof |
| `zkprobe/deferred/proof.py` | Bob's zero-knowledge proof of the relation, for one score or a batch |
| `zkprobe/deferred/session.py` | `BobSession`, `AliceSession`: contexts, nonces and replay rules, the receipt that ties a verified proof to the garbling, the stand-ins for the proof of inference |
| `zkprobe/deferred/gc.py` | garbled comparison, AND tree, translation table, output hashes |
| `zkprobe/deferred/protocol.py` | the layer under the session: `Bob.phase1` (ciphertexts), `Bob.phase2`, Alice's decryption, garbling and decoding, message sizes |
| `zkprobe/deferred/keyproof.py` | Alice's zero-knowledge proof that her key is well formed; verified by the constructors of `protocol.Bob` and `session.BobSession` |
| `tests/test_deferred_e2e.py` | the session: honest runs, garbling refused without a verified proof, replays, forgeries refused at verification, misbehaving objects, the range limitation |
| `tests/test_deferred.py` | the layer under it: correctness, worst-case noise, cheating Bob in Phase 2, cheating Alice, the malformed key refused, misbehaving objects, uniformity |
| `tests/test_deferred_keyproof.py` | the key proof: completeness, malformed keys and cheating provers, tampering, the simulator |
| `tests/test_deferred_proof.py` | the proof: completeness, cheating provers, binding, tampering, the simulator |
| `examples/demo_deferred.py` | the whole route on synthetic data, step by step, in a few seconds |
| `bench/bench_deferred.py` | measurements: `bench/deferred_e2e.md` (the whole route), `bench/deferred.md` (encryption and garbled circuits alone) |
