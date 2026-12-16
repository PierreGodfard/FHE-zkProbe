"""Demo: ONE compact proof, ONE verifier call, for a BATCH of encrypted one-bit decisions
(zkprobe/chain_c).

Run: PYTHONPATH=. python3 examples/demo_chain_c.py [--larger]
  default : d=64, LWE n=64, small key n_s=16, ring degree N=64 (seconds, numpy)
  --larger: d=256, n=128, n_s=32, N=256
TOY PARAMETERS: nothing here is cryptographically secure; the proof is NOT zero-knowledge.
The 128-bit runs (GPU) are in bench/chain_c.md.
"""
import sys
import time

import numpy as np

from zkprobe import lwe
from zkprobe import chain_c as cc
from zkprobe.errors import VerificationError
from zkprobe.threshold import tfhe
from zkprobe.threshold.params import SignParams, guarded_score_max


def main(larger=False):
    rng = np.random.default_rng(2026)
    if larger:
        d, params = 256, SignParams(n=128, n_s=32, N=256, ks_base_log2=4, ks_levels=16)
    else:
        d, params = 64, SignParams(n=64, n_s=16, N=64, ks_base_log2=4, ks_levels=16)
    # the worst-case score d * 128 * 127 grown by the guard margin at the wrap-around, which the
    # verifier enforces (a score_max equal to the worst case is refused)
    score_max = guarded_score_max(params, cc.worst_case_score(d), d * 128 * lwe.LweParams().error_bound)
    prm = lwe.LweParams(n=params.n)

    print("== Setup (Alice, once per key epoch) ==")
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(w, S, b"demo-chain-seed", prm, rng)
    key, evk = tfhe.keygen(S, params, rng)
    pub_alice = cc.ChainPublic(pc, evk, score_max)      # expands A from the seed, hashes the keys
    pub_bob = cc.ChainPublic(pc, evk, score_max)        # Bob builds his own from the public material
    print("probe dimension d=%d, LWE n=%d, small key n_s=%d, ring degree N=%d" % (d, params.n, params.n_s, params.N))
    print("public bound on |score|: %d;  PCS parameters pinned by the verifier: %r" % (score_max, pub_alice.pp))

    B = 4
    xs = np.stack([(np.sign(w) * 90 * (1 if m % 2 == 0 else -1) + rng.integers(-5, 6, size=d)).astype(np.int64)
                   for m in range(B)])
    scores = [int(np.dot(w, x)) for x in xs]
    ctx = cc.ChainContext(nonce=b"alice-fresh-nonce-0001", batch=B, model_id="toy-model", layer_id="layer-20",
                          query_ids=tuple(b"query-%d" % m for m in range(B)))
    print("\n== Bob: %d queries, plaintext scores %s (never revealed) ==" % (B, scores))
    tm = {}
    t0 = time.time()
    ct_bits, proof = cc.prove_chain(pub_bob, ctx, xs, timings=tm)
    t1 = time.time()
    size = cc.proof_size_breakdown(proof)
    print("Bob evaluates the probe under encryption, switches keys, rounds, bootstraps the sign (%.2fs),"
          % tm["fhe"])
    print("commits to every intermediate value in ONE table of 2^%d entries and proves the chain: %.2fs in all."
          % (cc.soundness(pub_bob, B)["k1"], t1 - t0))
    print("proof: %d bytes for the batch = %d per decision (one opening of %d bytes; sumchecks: blind "
          "rotation %d, glue %d, linear step %d); plus %d bytes per bit ciphertext"
          % (size["total"], size["total"] // B, size["opening"], size["blind_rotation"], size["glue"],
             size["linear"], 8 * (params.N + 1)))

    t0 = time.time()
    res = cc.verify_chain(pub_alice, ctx, ct_bits, proof)
    t1 = time.time()
    bits = [tfhe.decrypt_bit(key, c) for c in ct_bits]
    print("\nAlice: ONE call verify_chain accepts in %.2fs; she decrypts the bits %s (signs of the scores: %s)"
          % (t1 - t0, bits, [1 if s >= 0 else 0 for s in scores]))
    assert bits == [1 if s >= 0 else 0 for s in scores]
    print("       activation claim returned (interface to the proof of inference): %d variables, discharged "
          "against the chain commitment: %s" % (res.claim.point.shape[0], res.discharged))

    print("\n== A cheating Bob: everything honest up to the modulus switch, blind rotation run on b~ + N ==")
    ref = [cc.eval_sign_canonical(lwe.eval_probe(pub_bob.A, pc.b, x), evk, params, score_max) for x in xs]
    a_t = np.stack([r[1] for r in ref])
    b_t = [(int(r[2]) + params.N) % (2 * params.N) for r in ref]
    ct_bad, proof_bad = cc.prove_chain(pub_bob, ctx, xs, cheat={"blind_exponents": (a_t, b_t)})
    print("the ciphertexts he sends decrypt to %s (every bit flipped)" % [tfhe.decrypt_bit(key, c) for c in ct_bad])
    try:
        cc.verify_chain(pub_alice, ctx, ct_bad, proof_bad)
        raise SystemExit("ERROR: the forged proof was accepted")
    except VerificationError as exc:
        print("Alice rejects: %s" % exc)

    print("\n== Replay under another nonce, and a batch published in another order ==")
    for label, args in (("other nonce", (cc.ChainContext(nonce=b"alice-fresh-nonce-0002", batch=B, model_id="toy-model",
                                                         layer_id="layer-20", query_ids=ctx.query_ids), ct_bits)),
                        ("outputs 0 and 1 swapped", (ctx, [ct_bits[1], ct_bits[0]] + ct_bits[2:]))):
        try:
            cc.verify_chain(pub_alice, args[0], args[1], proof)
            raise SystemExit("ERROR: accepted (%s)" % label)
        except VerificationError as exc:
            print("%s: rejected (%s)" % (label, exc))
    print("\nNot proven here: that the activations are the model's (proof of inference); zero knowledge.")


if __name__ == "__main__":
    main("--larger" in sys.argv)
