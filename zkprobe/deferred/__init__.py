"""Deferred comparison: one decision bit for Alice without a proven bootstrap.

Bob publishes, per score, ONE packed LWE ciphertext (masked score + 128
authentication slots) with a zero-knowledge proof of its form (proof.py).
Alice verifies the proof.  Later, in a batch, she garbles one small comparison
circuit per decision and Bob evaluates it (two messages).  See docs/DEFERRED.md.

The two parties use session.py:

    alice = session.AliceSession(sk, pk, model_id, layer_id)
    kproof = alice.prove_key(w)              # once per key: the key is well formed
    bob   = session.BobSession(pk, kproof, expected_params, model_id, layer_id)
                                             # verifies it; no valid proof, no Bob
    nonce = alice.new_nonce()
    sub   = bob.phase1(X, nonce, sizes)      # ciphertexts + proof, at inference time
    h     = alice.accept(sub)                # Alice verifies; the only door to garbling
    msg   = alice.garble(h, thresholds)      # later
    reply = bob.evaluate(msg)
    bits  = alice.decode(msg, reply)

    keys.py      parameters (preset "sec128": n = 3072), Alice's key generation,
                 exact small-integer products
    keyproof.py  Alice's zero-knowledge proof that her key is well formed;
                 verified by protocol.Bob / session.BobSession before any use
    relation.py  the public linear relation (interface with proof.py)
    proof.py     Bob's zero-knowledge proof of the ciphertext relation
    session.py   the two parties' entry points: contexts, replay rules, the tie
                 between a verified proof and the garbling, stand-ins for the
                 proof of inference
    gc.py        garbled comparison circuit (free-XOR, half-gates, SHA-256)
    protocol.py  the encryption and garbled-circuit layer under session.py
"""
