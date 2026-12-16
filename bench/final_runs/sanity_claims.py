"""Sanity of the two headline claims: in ONE run, the honest proof is accepted and the same
proof with one changed public output is rejected.

  chain     zkprobe/chain_c at `sec128_fast`, d = 4096, B = 1 (GPU prover, fused kernels;
            verifier with the C helper).  Changed output: the body, then one mask coordinate,
            of the published bit ciphertext.
  deferred  zkprobe/deferred/session.py at n = 3072, one proof of 16 scores on the real
            activations (trained probe), key proof enforced by BobSession.  Changed output:
            one mask coordinate, then one body coordinate, of the first score ciphertext.

    python3 bench/final_runs/sanity_claims.py chain|deferred|both [--cache cache]
Exits with status 1 if a tampered statement is accepted or an honest one is refused.
"""
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

from zkprobe.field import P                                    # noqa: E402

FAIL = []


def expect_reject(label, fn):
    try:
        fn()
    except Exception as exc:                                    # every verifier fails closed with an exception
        print("  REJECTED  %s  ->  %s: %s" % (label, type(exc).__name__, str(exc)[:140]))
        return
    print("  ACCEPTED (WRONG)  %s" % label)
    FAIL.append(label)


def chain(cache):
    import cupy as cp
    import zkprobe.chain_c.bench as B
    from zkprobe.chain_c import chain as C
    from zkprobe.pbsproof_c import gpu
    from zkprobe.threshold import tfhe
    from zkprobe.threshold.params import sign_preset
    d, preset = 4096, "sec128_fast"
    params = sign_preset(preset)
    S, w, pc, key, evk = B.make_instance(params, d, seed=0, cache_dir=cache, tag=preset)
    pp = C.PCS.Params.for_security(bits=100, log_blowup=3, regime="unique")
    # the verifier refuses score_max = worst case (no guard at the wrap-around): the guarded
    # value, as in zkprobe/chain_c/bench.py
    score_max = C.ChainPublic(pc, evk, C.worst_case_score(d), acts="committed", pcs_params=pp).guarded()
    pub = C.ChainPublic(pc, evk, score_max, acts="committed", pcs_params=pp)
    cp.get_default_memory_pool().set_limit(size=60 << 30)
    gpu.install_fused()
    pk = C.ProverKeys(pub, cp)
    xs, scores = B.make_queries(w, 1, score_max, 1)
    ctx = C.ChainContext(nonce=hashlib.sha256(b"sanity-nonce").digest()[:20], batch=1, model_id="bench-model",
                         layer_id="layer-20", query_ids=(b"query-0",))
    t = time.perf_counter()
    cts, proof = C.prove_chain(pub, ctx, xs, xp=cp, keys=pk)
    tp = time.perf_counter() - t
    print("chain_c %s d=%d n=%d n_s=%d N=%d B=1: proved in %.2f s (first call, includes kernel compilation), "
          "proof %d bytes, %s" % (preset, d, params.n, params.n_s, params.N, tp,
                                  C.proof_size_breakdown(proof)["total"], repr(pub.pp)))
    try:
        C.verify_chain(pub, ctx, cts, proof, engine="native")
        bit = tfhe.decrypt_bit(key, cts[0])
        print("  ACCEPTED  honest proof, honest output; decrypted bit %d, sign of the plaintext score %d"
              % (bit, 1 if scores[0] >= 0 else 0))
        if bit != (1 if scores[0] >= 0 else 0):
            FAIL.append("chain: wrong bit")
    except Exception as exc:
        print("  REFUSED (WRONG)  honest proof -> %r" % (exc,))
        FAIL.append("chain honest")
    bad_b = [tfhe.LweCt(cts[0].a, np.uint64((int(cts[0].b) + 1) % P))]
    expect_reject("same proof, body of the output ciphertext + 1",
                  lambda: C.verify_chain(pub, ctx, bad_b, proof, engine="native"))
    a2 = np.array(cts[0].a, dtype=np.uint64, copy=True)
    a2[0] = np.uint64((int(a2[0]) + 1) % P)
    expect_reject("same proof, first mask coordinate of the output ciphertext + 1",
                  lambda: C.verify_chain(pub, ctx, [tfhe.LweCt(a2, cts[0].b)], proof, engine="native"))
    try:
        C.verify_chain(pub, ctx, cts, proof, engine="native")
        print("  ACCEPTED  honest proof again, after the two refusals")
    except Exception as exc:
        print("  REFUSED (WRONG)  honest proof, second time -> %r" % (exc,))
        FAIL.append("chain honest 2")


def deferred():
    import cupy as cp
    import bench_deferred as BD
    from zkprobe import native
    from zkprobe.deferred import keys as K
    from zkprobe.deferred import protocol as PR
    from zkprobe.deferred import session as S
    n, Q, threads = 3072, 16, 12
    cp.get_default_memory_pool().set_limit(size=16 << 30)
    _, data = BD.load_real()
    prm = K.EncParams(n=n, name="n=%d" % n)
    sk, pk = K.keygen(data["w"], prm, np.random.default_rng(3000 + n))
    standin = S.RevealedTableStandIn()
    fast = "native" if native.available() else None
    alice = S.AliceSession(sk, pk, BD.MODEL_ID, BD.LAYER_ID, standin=standin, verify_backend=fast, proof_batch=Q)
    if fast:
        native.set_threads(threads)
    key_proof = alice.prove_key(data["w"], backend="gpu", threads=threads)
    try:
        S.BobSession(pk, None, prm, BD.MODEL_ID, BD.LAYER_ID, standin=standin, proof_batch=Q)
        print("  ACCEPTED (WRONG)  a public key without its proof")
        FAIL.append("deferred: key without proof")
    except Exception as exc:
        print("deferred n=%d d=%d: BobSession without a key proof  ->  %s: %s"
              % (n, data["X"].shape[1], type(exc).__name__, str(exc)[:120]))
    bob = S.BobSession(pk, key_proof, prm, BD.MODEL_ID, BD.LAYER_ID, standin=standin, xp=cp, backend="gpu",
                       key_proof_backend=fast, proof_batch=Q)
    print("deferred n=%d, key proof of %d bytes verified by BobSession in %.2f s (%s)"
          % (n, key_proof.size_bytes(), bob.key_check_s, fast or "numpy"))
    sub = bob.phase1(data["X"][:Q], alice.new_nonce())
    print("  one proof of %d scores: %d proof(s), %d bytes of proof, %d bytes per ciphertext"
          % (Q, len(sub.chunks), sub.proof_bytes(), sub.ciphertext_bytes() // Q))
    if fast:
        native.set_threads(1)
    for name, arr in (("mask coordinate a[0,0]", sub.a), ("body coordinate b[0,0]", sub.b)):
        keep = int(arr[0, 0])
        arr[0, 0] = np.uint64((keep + 1) % P)
        expect_reject("same proof, %s of the first ciphertext + 1" % name, lambda: alice.verify_only(sub))
        arr[0, 0] = np.uint64(keep)
    try:
        h = alice.accept(sub)
        msg = alice.garble(h, data["t"])
        dec = alice.decode(msg, bob.evaluate(msg))
        plain = PR.plain_decisions(data["s"][:Q], data["t"])
        print("  ACCEPTED  honest submission; %d / %d decisions equal the plaintext integer rule"
              % (int((dec == plain).sum()), Q))
        if not (dec == plain).all():
            FAIL.append("deferred: wrong decisions")
    except Exception as exc:
        print("  REFUSED (WRONG)  honest submission -> %r" % (exc,))
        FAIL.append("deferred honest")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    cache = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else "cache"
    if what in ("chain", "both"):
        chain(cache)
    if what in ("deferred", "both"):
        deferred()
    print("SANITY %s" % ("FAILED: %s" % FAIL if FAIL else "OK"))
    sys.exit(1 if FAIL else 0)
