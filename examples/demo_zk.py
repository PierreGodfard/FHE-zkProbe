"""Zero-knowledge committed-activation probe proof: demo and benchmark.

    PYTHONPATH=. python3 examples/demo_zk.py [--T 64 --d 4096 --n 1024]

Alice publishes an LWE-encrypted probe; Bob commits to [X | Rmask], evaluates
the probe on the masked token sum and proves it in zero knowledge
(zkprobe/zkproof.py); Alice verifies and decrypts the score.  CPU / numpy.
"""
import argparse
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, pooling                      # noqa: E402
from zkprobe.errors import VerificationError          # noqa: E402
from zkprobe.pcs.ligero import PCSParams              # noqa: E402
from zkprobe.probe import ProbeContext                # noqa: E402
from zkprobe.transcript import Transcript             # noqa: E402
from zkprobe import zkproof as zp                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--queries", type=int, default=241)
    ap.add_argument("--m1", type=int, default=None, help="log2(#rows) of the table commitment")
    ap.add_argument("--mode", default="zk", choices=["transparent", "masked-eval", "zk"])
    args = ap.parse_args()
    me, mr = {"transparent": (False, False), "masked-eval": (True, False), "zk": (True, True)}[args.mode]
    pcs = PCSParams(queries=args.queries, m1=args.m1)

    rng = np.random.default_rng(0)
    # demo-size LWE parameters: NOT secure.  Delta is the smallest one whose worst-case noise
    # and score fit for T tokens of 8-bit activations (the fixed 30 bits used here before
    # failed the public integer-bound check that the verifier now always makes)
    db = lwe.choose_delta_bits(args.d, w_bound=127, x_bound=args.T * 128, n=args.n)
    params = lwe.LweParams(n=args.n, delta_bits=db)
    S = lwe.keygen(rng, params)
    w = rng.integers(-127, 128, size=args.d)
    t0 = time.time()
    A = lwe.expand_matrix(b"demo-zk-seed", args.d, args.n)
    pc = lwe.encrypt_probe(w, S, b"demo-zk-seed", params, rng, A=A)
    print("setup (expand A, encrypt probe): %.2fs" % (time.time() - t0))
    X = rng.integers(-127, 128, size=(args.T, args.d))
    x = pooling.pool_sum(X, args.T)

    # the public statement of this run: Alice picks a fresh nonce; the verifier REQUIRES it
    # (statement binding, no replay, and the integer-bound check of the parameters)
    ctx = ProbeContext.build(pc, params, rng.bytes(32), T=args.T, T_max=args.T, pooling="sum",
                             model_id="demo-model", layer_id="demo-layer", quant_bits=8)
    try:
        ctx.check(pc)
    except VerificationError as e:
        raise SystemExit("these demo parameters fail the public integer-bound check: %s" % e)

    t0 = time.time()
    ct = lwe.eval_probe(A, pc.b, x)
    t_eval = time.time() - t0
    t0 = time.time()
    proof, ct = zp.prove_zk_probe(pc, A, X, args.T, Transcript(b"demo-zk"), ct_out=ct,
                                  mask_eval=me, mask_rounds=mr, pcs_params=pcs, context=ctx)
    t_prove = time.time() - t0
    t0 = time.time()
    ok = zp.verify_zk_probe(pc, A, args.T, args.T, ct, proof, Transcript(b"demo-zk"), ctx,
                            mask_eval=me, mask_rounds=mr, pcs_params=pcs)
    t_verify = time.time() - t0
    score = lwe.decrypt_score(S, ct, params)
    print("mode=%s T=%d d=%d n=%d queries=%d m1=%s" % (args.mode, args.T, args.d, args.n, args.queries, proof.com_x.m1))
    print("homomorphic evaluation: %.2fs" % t_eval)
    print("prover: %.2fs   verifier: %.2fs   verified: %s" % (t_prove, t_verify, ok))
    print("proof size: %d bytes (table opening %d, q opening %d, rounds %d)" % (
        proof.size_bytes(), proof.open_x.size_bytes(),
        proof.open_q.size_bytes() if proof.open_q is not None else 0, proof.rounds.size * 8))
    print("decrypted score %d, expected %d, match: %s" % (score, int((x * w).sum()), score == int((x * w).sum())))

    bad = copy.deepcopy(proof)
    bad.rounds[2, 1, 0] = (int(bad.rounds[2, 1, 0]) + 1) % zp.P
    try:
        zp.verify_zk_probe(pc, A, args.T, args.T, ct, bad, Transcript(b"demo-zk"), ctx,
                           mask_eval=me, mask_rounds=mr, pcs_params=pcs)
        print("TAMPERED PROOF ACCEPTED (bug)")
    except VerificationError as e:
        print("tampered round message rejected:", e)
    print("NOT covered: range of X, link of X to an inference, circuit privacy of the ciphertext.")


if __name__ == "__main__":
    main()
