"""Committed-activation mode: what Alice sees.

Run:  PYTHONPATH=. python3 examples/demo_committed.py [d]

Bob holds a (random, stand-in) quantised activation tensor X[T, d]; Alice
holds a private linear probe w.  Compared to examples/demo_linear.py, Bob no
longer reveals X: he commits to it, and Alice checks openings of the commitment.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, pooling                              # noqa: E402
from zkprobe.committed import CommittedTensor                 # noqa: E402
from zkprobe.errors import VerificationError                  # noqa: E402
from zkprobe.probe import prove_probe, verify_probe, ProbeContext, run_padded_tokens   # noqa: E402
from zkprobe.rangeproof import prove_range                    # noqa: E402
from zkprobe.transcript import Transcript                     # noqa: E402

T, N_LWE, BITS = 48, 1024, 8
SEED = b"demo-committed"


def bob_run(pc, A, X, ctx, cheat=False):
    """Bob.  What he sends: the 32-byte ROOT of his commitment, the ciphertext, proofs."""
    ten = CommittedTensor.commit(X)                 # plain ligero backend, scheme-default parameters
    tp = Transcript(b"demo-committed")
    ctx.absorb(tp)                                  # the public statement of the run, first
    ten.bind(tp)                                    # then the commitment, BEFORE the probe proof
    x = pooling.pool_sum(X, ctx.T)
    ct = lwe.eval_probe(A, pc.b, x)
    proof, claim_x = prove_probe(pc, A, x, ct, tp, context=ctx)
    pproof, claim_X = pooling.prove_pooled_claim(X, claim_x, tp, context=ctx)
    opening = ten.discharge(claim_X)
    rproof = prove_range(ten.state, tp, bits=BITS, allow_out_of_range=cheat)
    return dict(root=ten.commitment.root, ct=ct, proof=proof, pproof=pproof, opening=opening,
                rproof=rproof)


def alice_run(pc, S, prm, ctx, msg, verbose=True):
    """Alice.  Everything public comes from HER context (shape, token count, bit width,
    nonce); from Bob's commitment she takes the 32-byte root and nothing else."""
    say = print if verbose else (lambda *a: None)
    tv = Transcript(b"demo-committed")
    ctx.absorb(tv)
    # HER shape (the context's T tokens and d features) and HER PCS parameters (the
    # defaults: 241 queries, blow-up 4): the commitment object is rebuilt from the root
    vt = CommittedTensor.for_verifier(msg["root"], ctx.T, ctx.d)
    vt.bind(tv)
    Tp, dp = vt.padded_shape
    assert Tp == run_padded_tokens(ctx)
    say("  1. commitment to X: a Merkle root, %d bytes (X padded to %d x %d = 2^%d entries)"
        % (len(msg["root"]), Tp, dp, vt.ca.n_vars))
    c1 = verify_probe(pc, None, msg["ct"], msg["proof"], tv, ctx)       # A expanded from the seed
    say("  2. probe proof ok (%d bytes): the output ciphertext is <x, probe ciphertexts>"
        " for the vector x with x~(r) = y" % msg["proof"].size_bytes)
    c2 = pooling.verify_pooled_claim(Tp, dp, c1, msg["pproof"], tv, context=ctx)
    say("  3. pooling proof ok (%d bytes): x = sum over the %d tokens of X; claim is now"
        " X~(r, r_t) = y'" % (msg["pproof"].size_bytes, ctx.T))
    vt.verify(c2, msg["opening"])
    say("  4. commitment opening ok (%d bytes): the committed X really has X~(r, r_t) = y'"
        % msg["opening"].size_bytes)
    vt.verify_range(msg["rproof"], bits=ctx.quant_bits)                 # strict: her own minimums
    say("  5. range proof ok (%d bytes): every committed entry is in [-%d, %d), so nothing"
        " wraps modulo p" % (msg["rproof"].size_bytes, 1 << (BITS - 1), 1 << (BITS - 1)))
    return lwe.decrypt_score(S, msg["ct"], prm)


def main():
    d = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    rng = np.random.default_rng(0)
    print("== setup: Alice encrypts her probe (d = %d, LWE n = %d) ==" % (d, N_LWE))
    db = lwe.choose_delta_bits(d, w_bound=127, x_bound=T * 128, n=N_LWE)
    prm = lwe.LweParams(n=N_LWE, delta_bits=db)
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d).astype(np.int64)
    A = lwe.expand_matrix(SEED, d, N_LWE)
    pc = lwe.encrypt_probe(w, S, SEED, prm, rng, A=A)
    print("   Bob sees: a seed and %d LWE ciphertexts.  He does not learn w." % d)

    # the public statement of this run (Alice picks a fresh nonce per run): T, d, the 8-bit
    # range, sum pooling.  Both sides absorb it first; Alice takes every public value from it.
    ctx = ProbeContext.build(pc, prm, rng.bytes(32), T=T, T_max=T, pooling="sum",
                             model_id="demo-model", layer_id="demo-layer", quant_bits=BITS)
    print("   public statement: T = %d tokens, d = %d, %d-bit activations, sum pooling; worst-case "
          "|score| = %d" % (T, d, BITS, ctx.check(pc)["score_max"]))

    print("\n== Bob: %d tokens x %d features of int8 activations (random stand-in) ==" % (T, d))
    X = rng.integers(-128, 128, size=(T, d)).astype(np.int64)
    t0 = time.time()
    msg = bob_run(pc, A, X, ctx)
    print("   commit + evaluate + prove: %.2f s" % (time.time() - t0))

    print("\n== Alice verifies.  She receives a 32-byte commitment root, one ciphertext and proofs ==")
    t0 = time.time()
    score = alice_run(pc, S, prm, ctx, msg)
    print("   verification: %.2f s" % (time.time() - t0))
    expected = int((w.astype(object) * X.sum(axis=0).astype(object)).sum())
    print("  6. she decrypts the score: %d   (plaintext <w, sum_t X[t]> = %d, equal: %s)"
          % (score, expected, score == expected))
    print("\n   What Alice does NOT receive: the tensor X.  CAVEATS: with this (plain) backend the"
          "\n   openings still leak linear functions of X, so this is succinct-ish but not"
          "\n   zero-knowledge; CommittedTensor.commit(X, zk=True) masks the claim opening, but the"
          "\n   range proof needs a second opening of X and is only available on the plain backend."
          "\n   Alice also still sees the full score, not just one decision bit (threshold step: TODO),"
          "\n   and nothing here proves that X came from running the model (proof of inference: TODO).")

    print("\n== A cheating Bob: one activation set to 300 (outside int8) ==")
    X2 = X.copy()
    X2[17, 5] = 300
    msg2 = bob_run(pc, A, X2, ctx, cheat=True)
    try:
        alice_run(pc, S, prm, ctx, msg2, verbose=False)
        print("   !!! accepted (this must not happen)")
        return 1
    except VerificationError as e:
        print("   Alice rejects at the last step: %s" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
