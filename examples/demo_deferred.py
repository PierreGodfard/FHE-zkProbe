"""Deferred comparison, the whole route, on synthetic data (numpy only, about ten seconds).

    PYTHONPATH=. python3 examples/demo_deferred.py [--n 256] [--d 512]

Alice (the auditor) has a probe w and a threshold.  Bob (the model owner) has
activations.  Once, Alice publishes a key that encrypts her probe, with a
zero-knowledge proof that the key is well formed; Bob checks it.  At inference
time Bob publishes one small ciphertext per score and a zero-knowledge proof
that it is well formed, and nothing else happens.
Later Alice asks for the decisions in one batch: she sends garbled comparison
circuits and Bob sends back one 16-byte label per decision.  Alice learns one
bit per decision; Bob learns nothing.

TOY SIZES.  n = 256 is far below a secure LWE dimension (the 128-bit setting is
n = 3072, keys.preset("sec128")).  The proofs and their parameters are the real
ones (zkprobe/deferred/proof.py and keyproof.py, 241 PCS queries).

NOT SHOWN, because it does not exist here: the proof of inference.  A hiding
commitment to the activations stands in for it (session.CommittedStandIn): it
fixes x before the proof starts, but it does not show that x is what the model
computed, nor that x is in the 8-bit range.  See docs/DEFERRED.md.
"""
import argparse
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe.errors import VerificationError            # noqa: E402
from zkprobe.field import P                             # noqa: E402
from zkprobe.deferred import keys as K                  # noqa: E402
from zkprobe.deferred import protocol as PR             # noqa: E402
from zkprobe.deferred import session as S               # noqa: E402

MODEL, LAYER = "demo-model", "layer-20"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256, help="LWE dimension (256: a demo, NOT secure)")
    ap.add_argument("--d", type=int, default=512, help="activation dimension")
    args = ap.parse_args()
    rng = np.random.default_rng(2026)
    d = args.d
    prm = K.EncParams(n=args.n, name="demo script")

    print("== Step 0. Alice publishes her key, once")
    w = rng.integers(-127, 128, size=d)                 # the probe, 8-bit weights: Alice's secret
    threshold = 1500                                    # her decision rule: <w, x> >= threshold
    t = time.perf_counter()
    sk, pk = K.keygen(w, prm, rng)
    print("   The key encrypts the %d probe weights and Alice's secret offset D (LWE, n = %d)." % (d, pk.n))
    print("   Size %.2f MB, generated in %.2f s." % (pk.size_bytes() / 1e6, time.perf_counter() - t))
    alice = S.AliceSession(sk, pk, MODEL, LAYER, proof_batch=8)
    t = time.perf_counter()
    key_proof = alice.prove_key(w)
    print("   With it, a zero-knowledge proof that the key has the prescribed form (small errors, 8-bit")
    print("   weights, the same offset D on every wire): %.2f MB, %.1f s.  A key of another form could"
          % (key_proof.size_bytes() / 1e6, time.perf_counter() - t))
    print("   let Alice read Bob's scores, and Bob could not see it on the key itself.")
    # Bob rebuilds the key from plain types, expands the mask vectors from the seed himself, checks
    # that the parameters are the set he agreed to, and verifies the proof.  No proof, no Bob.
    t = time.perf_counter()
    bob = S.BobSession(alice.public_key, key_proof, prm, MODEL, LAYER, proof_batch=8,
                       expected_d=len(w))
    print("   Bob verifies it in %.2f s and keeps his own copy of the key." % (time.perf_counter() - t))
    nonce = alice.new_nonce()
    print("   Alice also publishes a 16-byte nonce for this audit period: %s." % nonce.hex())

    print("== Step 1. Bob, alone, at inference time")
    sizes = np.array([1, 4, 7])                         # three decisions: 1, 4 and 7 token scores
    X = rng.integers(-40, 41, size=(int(sizes.sum()), d))
    X[2] = np.clip(np.sign(w) * 3 + X[2] // 8, -128, 127)       # one token of decision 1 fires clearly
    scores = X @ w                                      # Bob cannot compute this: he does not know w
    st = {}
    t = time.perf_counter()
    sub = bob.phase1(X, nonce, sizes, stats=st)
    total = time.perf_counter() - t
    T = len(sub)
    print("   %d activation vectors, declared as %d decisions of %s scores."
          % (T, sizes.size, ", ".join(str(v) for v in sizes)))
    print("   One ciphertext per score: %d bytes each, %.1f ms for all %d."
          % (st["ciphertext_bytes_each"], 1e3 * st["ciphertext_s"], T))
    print("   It holds the score, hidden under a 32-bit mask r that only Bob knows, and 128 slots that")
    print("   will later hand Bob one key per bit of r and no other.")
    print("   %d proofs (%s scores each): %d bytes in total, %.0f bytes per score, %.2f s."
          % (len(sub.chunks), " and ".join(str(c["Q"]) for c in st["chunks"]), sub.proof_bytes(),
             sub.proof_bytes() / T, sum(c["proof_s"] + c["pack_s"] for c in st["chunks"])))
    print("   Each proof says: these ciphertexts were computed from the committed activations by the")
    print("   public formula, and every mask is made of bits.  It is bound to Alice's key, the model,")
    print("   the layer, her nonce, the number of each score and the decision it belongs to.")
    print("   Stand-in for the proof of inference: %d bytes, %.2f s (not part of this protocol)."
          % (S.standin_bytes(bob.standin, sub), sum(c["standin_s"] for c in st["chunks"])))
    print("   Bob keeps %d bytes per ciphertext until Step 3 (packed; this implementation holds %d)."
          % (bob.stored_bytes_each(), bob.bob.held_bytes_each()))
    print("   Total time of Step 1: %.2f s." % total)

    print("== Step 2. Alice checks the proofs (any time after Step 1)")
    vs = {}
    t = time.perf_counter()
    receipt = alice.accept(sub, stats=vs)
    print("   %d proofs verified in %.2f s; Alice keeps the %d ciphertexts she verified."
          % (len(vs["chunks"]), time.perf_counter() - t, receipt.n_scores))
    print("   Without this step she will not garble anything:")
    try:
        alice.garble(S.VerifiedBatch(os.urandom(16), T, int(sizes.size)), threshold)
    except PR.ProtocolError as exc:
        print("     a receipt she did not issue -> %s" % exc)

    print("== Step 3. Later: two messages for the whole batch")
    t = time.perf_counter()
    msg = alice.garble(receipt, threshold)
    g = alice.garble_stats(msg)
    print("   Alice -> Bob: %d garbled circuits, %d bytes (%.0f per score), %.1f ms."
          % (sizes.size, msg.payload_bytes(), msg.payload_bytes() / T, 1e3 * (time.perf_counter() - t)))
    print("     She decrypted each ciphertext (%.1f ms): the masked score, and two keys per bit of r."
          % (1e3 * g["decrypt_s"]))
    print("     Each circuit compares her masked score with r and ORs the scores of one decision.")
    t = time.perf_counter()
    reply = bob.evaluate(msg)
    print("   Bob -> Alice: %d bytes (one 16-byte label per decision), %.1f ms."
          % (reply.payload_bytes(), 1e3 * (time.perf_counter() - t)))
    print("     Bob does not know which of the two labels of a decision he holds.")
    decisions = alice.decode(msg, reply)
    plain = PR.plain_decisions(scores, threshold, sizes)
    for i in range(sizes.size):
        print("   decision %d (%d score%s): Alice reads %d   [computed in the clear for this demo: %d]"
              % (i, sizes[i], "" if sizes[i] == 1 else "s", decisions[i], plain[i]))
    assert (decisions == plain).all()

    print("== What Bob cannot do")
    cts, wit = bob.bob.phase1(X, sizes)                 # fresh ciphertexts with their witness
    honest = bob._prove(cts.a, cts.b, wit, nonce, T, sizes)
    forged = copy.deepcopy(honest)
    forged.b[:, 0] = (forged.b[:, 0].astype(object) + K.DELTA * (1 << 31)) % P
    try:
        alice.accept(forged)
    except VerificationError as exc:
        print("   Shift the hidden score by 2^31 (this flips every decision if nothing is proven):")
        print("     refused at verification -> %s" % exc)
    nonce2 = alice.new_nonce()
    moved = copy.deepcopy(honest)
    moved.nonce = nonce2
    try:
        alice.accept(moved)
    except VerificationError as exc:
        print("   Present a proof under another nonce than the one it was made for:")
        print("     refused -> %s" % exc)
    receipt2 = alice.accept(honest)
    try:
        alice.accept(bob._prove(cts.a, cts.b, wit, nonce2, 0, sizes))
    except PR.ProtocolError as exc:
        print("   Prove the same ciphertexts again under the new nonce (the proof itself is valid):")
        print("     refused -> %s" % exc)
    msg2 = alice.garble(receipt2, threshold)
    reply2 = bob.evaluate(msg2)
    reply2.labels[1, 0] ^= np.uint64(1)                 # Bob alters the label of decision 1
    print("   Return a label he did not obtain from the circuit: Alice reads %s  (-1 = invalid)."
          % alice.decode(msg2, reply2).tolist())

    print("== What Alice cannot do")
    evil = copy.deepcopy(pk)                            # authentication rows that encrypt 4 D + 2
    for wire in range(32):
        for c in range(4):
            row, col = pk.d + pk.m + wire, 1 + 4 * wire + c
            evil.bodies[row, col] = np.uint64((int(evil.bodies[row, col]) + 2 * K.DELTA) % P)
    try:
        S.BobSession(evil, key_proof, prm, MODEL, LAYER)
    except VerificationError as exc:
        print("   Publish a key whose guard bits would show her Bob's mask, hence every score:")
        print("     refused by Bob before he encrypts anything -> %s" % exc)
    try:
        alice.garble(receipt2, threshold + 1)
    except PR.ProtocolError as exc:
        print("   Garble a second question about the same scores through her session -> %s" % exc)
    cheat, _ = alice.alice.garble_unverified(PR.CiphertextBatch(cts.a, cts.b, []), threshold + 1, sizes)
    try:
        bob.evaluate(cheat)
    except PR.ProtocolError as exc:
        print("   ... or around it: refused by Bob -> %s" % exc)
    cts3, wit3 = bob.bob.phase1(X, sizes)
    alice.accept(bob._prove(cts3.a, cts3.b, wit3, nonce, 2 * T, sizes))
    tokenwise, _ = alice.alice.garble_unverified(PR.CiphertextBatch(cts3.a, cts3.b, []), threshold)
    try:
        bob.evaluate(tokenwise)
    except PR.ProtocolError as exc:
        print("   Ask for the bit of each token instead of one bit per decision: refused by Bob -> %s" % exc)

    print("== Not covered by anything above")
    print("   - that the activations are those of the model, and are 8-bit: the proof of inference;")
    print("   - how Alice drew her key: its proof bounds the errors, not their distribution;")
    print("   - that Alice garbles a comparison: a cheating garbler gets one answer out of three")
    print("     (label 0, label 1, abort) to a question of her choice per decision (up to a hash-")
    print("     collision term);")
    print("   - a statistical leak through the low-order part of the 128 authentication slots: at most")
    print("     (2B + 1) / DELTA bit per slot for ANY key with a valid proof (about 0.89 bit per")
    print("     ciphertext at d = 3584, n = 3072; it adds up over the scores of a decision), and a")
    print("     slot-0 distance from uniform below 2^-21.9.  No joint proof of privacy against Alice")
    print("     covers all of her view together (docs/DEFERRED.md, section 7).")


if __name__ == "__main__":
    main()
