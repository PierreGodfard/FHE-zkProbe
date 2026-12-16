"""End-to-end demo.  Run from the repository root:  PYTHONPATH=. python3 examples/demo_linear.py [--gpu]

Alice encrypts a random int8 probe under LWE (modulus = Goldilocks p).  Bob
holds int8 activations X[T, d], sum-pools them over tokens, evaluates the
probe homomorphically and proves the evaluation.  The proof ends in a claim on
the MLE of the activation tensor, discharged here by the transparent stub
(placeholder for the zero-knowledge proof of inference).
"""
import sys
import time

import numpy as np

from zkprobe import lwe, pooling
from zkprobe.errors import VerificationError
from zkprobe.inference_stub import TransparentActivations
from zkprobe.probe import prove_probe, verify_probe, ProbeContext
from zkprobe.transcript import Transcript


def main(d=4096, n=1024, T=64, use_gpu=False):
    xp = np
    if use_gpu:
        import cupy
        xp = cupy
    sync = (lambda: xp.cuda.Stream.null.synchronize()) if use_gpu else (lambda: None)
    rng = np.random.default_rng(2026)
    seed = b"zkprobe-demo-seed"

    # ---- Alice: setup -----------------------------------------------------
    w = rng.integers(-127, 128, size=d).astype(np.int8)
    db = lwe.choose_delta_bits(d, w_bound=127, x_bound=T * 128, n=n)
    prm = lwe.LweParams(n=n, delta_bits=db)
    nb = lwe.noise_budget(d, prm, w_bound=127, x_bound=T * 128)
    S = lwe.keygen(rng, prm)
    t0 = time.time()
    A_host = lwe.expand_matrix(seed, d, n)
    pc = lwe.encrypt_probe(w, S, seed, prm, rng, A=A_host)
    print("params: d=%d n=%d T=%d delta_bits=%d  worst-case noise %d < Delta/2 = %d"
          % (d, n, T, db, nb["noise_bound"], nb["half_delta"]))
    # public statement of this run; Alice picks a fresh nonce per run
    ctx = ProbeContext.build(pc, prm, rng.bytes(32), T=T, T_max=T, pooling="sum",
                             model_id="demo-model", layer_id="demo-layer", quant_bits=8)
    print("bounds: worst-case |score| = %d (score_max for the sign bootstrap)" % ctx.check(pc)["score_max"])
    print("alice  expand+encrypt: %.3fs  (public: seed + b = %d bytes)" % (time.time() - t0, 8 * d + len(seed)))

    # ---- Bob: private activations, homomorphic evaluation, proof -----------
    X = rng.integers(-128, 128, size=(T, d)).astype(np.int8)
    A = xp.asarray(A_host)
    pc_dev = lwe.ProbeCiphertext(pc.seed, xp.asarray(pc.b), pc.d, pc.n, pc.delta_bits)
    Xd = xp.asarray(X)
    stub = TransparentActivations(X, bits=8, shape=(T, d))
    t0 = time.time()
    x = pooling.pool_sum(Xd)
    ct = lwe.eval_probe(A, pc_dev.b, x)
    sync()
    t_eval = time.time() - t0
    t0 = time.time()
    tp = Transcript(b"demo")
    ctx.absorb(tp)                                   # full statement first
    commitment = stub.bind(tp)                       # binds X BEFORE gamma is drawn
    proof, claim_x = prove_probe(pc_dev, A, x, ct, tp, poly_id="pooled", context=ctx)
    pproof, claim_X = pooling.prove_pooled_claim(Xd, claim_x, tp, n_tokens=T)
    sync()
    t_prove = time.time() - t0
    opening = stub.discharge(claim_X)                # placeholder: reveals X
    ct_host = (np.asarray(ct[0].get() if use_gpu else ct[0]), np.asarray(ct[1].get() if use_gpu else ct[1]))
    size = proof.size_bytes + pproof.size_bytes
    print("bob    eval: %.3fs   prove (probe + pooling): %.3fs" % (t_eval, t_prove))
    print("proof  %d bytes (probe %d + pooling %d); ciphertext %d bytes"
          % (size, proof.size_bytes, pproof.size_bytes, 8 * (n + 1)))

    # ---- Alice: verify, discharge, decrypt --------------------------------
    t0 = time.time()
    tv = Transcript(b"demo")
    ctx.absorb(tv)
    vstub = TransparentActivations.for_verifier(commitment, ctx, shape=(T, d))   # range and shape from the context
    vstub.bind(tv)
    c1 = verify_probe(pc, A_host, ct_host, proof, tv, ctx, poly_id="pooled")
    c2 = pooling.verify_pooled_claim(T, d, c1, pproof, tv, context=ctx)   # token count = ctx.T
    t_verify = time.time() - t0
    t0 = time.time()
    vstub.verify(c2, opening)
    t_stub = time.time() - t0
    score = lwe.decrypt_score(S, ct_host, prm)
    expected = int(np.dot(w.astype(np.int64), X.astype(np.int64).sum(axis=0)))
    print("alice  verify: %.3fs   stub discharge check: %.3fs" % (t_verify, t_stub))
    print("score  decrypted %d, plaintext %d, match=%s, residual noise %d"
          % (score, expected, score == expected, lwe.decrypt_noise(S, ct_host, prm)))
    assert score == expected

    # ---- a cheating Bob ----------------------------------------------------
    bad = (ct_host[0].copy(), ct_host[1])
    bad[0][0] ^= np.uint64(1)
    try:
        tv = Transcript(b"demo")
        ctx.absorb(tv)
        vstub.bind(tv)
        verify_probe(pc, A_host, bad, proof, tv, ctx, poly_id="pooled")
        print("tampered ciphertext: ACCEPTED (BUG)")
        sys.exit(1)
    except VerificationError as e:
        print("tampered ciphertext: rejected (%s)" % e)


if __name__ == "__main__":
    main(use_gpu="--gpu" in sys.argv)
