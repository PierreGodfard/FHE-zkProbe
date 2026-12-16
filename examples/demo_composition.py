"""Composition demo: probe proof + toy proof of inference with a VIRTUAL probed layer.

Run:  PYTHONPATH=. python3 examples/demo_composition.py [--small]

Alice holds a secret linear probe w and publishes its LWE encryption.  Bob
holds a private input h0 and a private two-layer integer network
(h1 = W1 h0, out = W2 h1).  He commits to h0, W1, W2 only, evaluates Alice's
probe homomorphically on the hidden layer h1 and proves, in ONE transcript,
that the ciphertext he returns was computed from exactly the h1 implied by his
commitments, and that the public output is the network's output.  h1 is never
committed, opened or sent.  See zkprobe/toy_inference.py for the protocol.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe                                             # noqa: E402
from zkprobe import toy_inference as ti                             # noqa: E402
from zkprobe.errors import VerificationError                        # noqa: E402
from zkprobe.probe import prove_probe, _verify_probe_nocontext                 # noqa: E402
from zkprobe.transcript import Transcript                           # noqa: E402


def main(k0=1024, k1=1024, k2=16, n=1024):
    rng = np.random.default_rng(2026)
    seed = b"zkprobe-composition-demo"
    print("== sizes: input k0=%d, hidden k1=d=%d (probed), output k2=%d, LWE n=%d ==" % (k0, k1, k2, n))

    # ---- Alice: encrypt the probe -----------------------------------------
    w = rng.integers(-127, 128, size=k1).astype(np.int64)
    x_bound = 4 * k0                       # |h1[j]| <= k0 * max|h0| * max|W1| = 4 * k0
    db = lwe.choose_delta_bits(k1, w_bound=127, x_bound=x_bound, n=n)
    prm = lwe.LweParams(n=n, delta_bits=db)   # demo-level LWE parameters (not secure, see lwe.py)
    S = lwe.keygen(rng, prm)
    A = lwe.expand_matrix(seed, k1, n)
    pc = lwe.encrypt_probe(w, S, seed, prm, rng, A=A)
    nonce = rng.bytes(32)
    print("[Alice] encrypts her probe w (d=%d) under LWE; public: seed + b (%d bytes), fresh nonce."
          % (k1, 8 * k1 + len(seed)))
    print("        Delta = 2^%d chosen for |h1| <= %d (documented scaling: h0 in [-4,4], W1 in {-1,0,1})."
          % (db, x_bound))

    # ---- Bob: model, input, commitments -----------------------------------
    h0 = rng.integers(-4, 5, size=k0).astype(np.int64)
    W1 = rng.integers(-1, 2, size=(k1, k0)).astype(np.int64)
    W2 = rng.integers(-3, 4, size=(k2, k1)).astype(np.int64)
    t0 = time.perf_counter()
    stmt, wit = ti.commit_model(h0, W1, W2, nonce=nonce)
    t_commit = time.perf_counter() - t0
    print("[Bob]   runs h1 = W1 h0, out = W2 h1 and commits to h0, W1, W2 (Ligero PCS): %.2fs." % t_commit)
    print("        NO commitment to h1 exists: max|h1| = %d, it stays virtual." % int(np.abs(wit.h1).max()))
    print("        public output out[:4] = %s ..." % stmt.out[:4].tolist())
    t0 = time.perf_counter()
    ct = lwe.eval_probe(A, pc.b, wit.h1)
    print("[Bob]   evaluates the encrypted probe on h1: %.3fs, ciphertext %d bytes."
          % (time.perf_counter() - t0, 8 * (n + 1)))

    # ---- both orders -------------------------------------------------------
    for order in ti.ORDERS:
        print("\n-- order = %s --" % order)
        steps = ["probe proof on h1  -> claim A: h1~(r_p) = y_p",
                 "output layer sumcheck -> claim B: h1~(r_j) = y_o, W2~ opened"]
        if order == "output_first":
            steps.reverse()
        print("   1. absorb commitments(h0, W1, W2), out, nonce")
        print("   2. " + steps[0])
        print("   3. " + steps[1])
        print("   4. alpha, beta; ONE reduction of alpha*A + beta*B through h1 = W1 h0;"
              " W1~ and h0~ opened")
        t0 = time.perf_counter()
        proof = ti.prove_composition(stmt, wit, pc, A, ct, Transcript(b"demo-composition"), order)
        t_prove = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Alice passes HER nonce: the statement must carry exactly it (freshness)
        ok = ti.verify_composition(stmt, pc, A, ct, proof, Transcript(b"demo-composition"), nonce, order)
        t_verify = time.perf_counter() - t0
        print("   [Bob]   prover %.2fs (%s)" % (t_prove, ", ".join("%s %.2fs" % kv for kv in proof.timings.items())))
        print("   [Alice] verifier %.2fs -> accepted = %s" % (t_verify, ok))
        print("   proof size %d bytes: %s" % (proof.size_bytes, proof.size_breakdown()))

    # ---- Alice decrypts ------------------------------------------------------
    score = lwe.decrypt_score(S, ct, prm)
    expected = int(w @ (W1 @ h0))
    print("\n[Alice] decrypts the probe score: %d;  <w, W1 h0> computed in the clear: %d  -> equal: %s"
          % (score, expected, score == expected))
    assert score == expected

    # ---- a cheating Bob --------------------------------------------------------
    print("\n-- cheating Bob: probe evaluated on h1' = h1 + e_3 (one coordinate off by one) --")
    h1_bad = wit.h1.copy()
    h1_bad[3] += 1
    ct_bad = lwe.eval_probe(A, pc.b, h1_bad)
    pp, _ = prove_probe(pc, A, h1_bad, ct_bad, Transcript(b"alone"), "h1")
    # (context-free, test-only entry point: the point here is what the bare sumcheck proves)
    claim = _verify_probe_nocontext(pc, A, ct_bad, pp, Transcript(b"alone"), "h1")
    print("   stand-alone probe proof on h1': ACCEPTED by the probe verifier (it only returns the claim")
    print("   h1'~(r) = (%d, %d), which nobody has checked yet); Alice would decrypt %d instead of %d."
          % (int(claim.value[0]), int(claim.value[1]), lwe.decrypt_score(S, ct_bad, prm), expected))
    for label, kw in (("honest-algorithm prover on h1'", {}),
                      ("prover that also forges the merge sumcheck", {"adaptive_cheat": True})):
        proof = ti.prove_composition(stmt, wit, pc, A, ct_bad, Transcript(b"demo-composition"),
                                     "probe_first", probe_vector=h1_bad, **kw)
        try:
            ti.verify_composition(stmt, pc, A, ct_bad, proof, Transcript(b"demo-composition"), nonce,
                                  "probe_first")
            raise SystemExit("BUG: cheating proof accepted")
        except VerificationError as e:
            print("   composed proof, %s: REJECTED: %s" % (label, e))
    print("\nNot covered: non-linearities/rounding (range checks + lookups), range proofs on h0/W1/W2,")
    print("zero-knowledge of the sumcheck messages and PCS openings (see toy_inference.py docstring).")


if __name__ == "__main__":
    if "--small" in sys.argv:
        main(64, 64, 4, 64)
    else:
        main()
