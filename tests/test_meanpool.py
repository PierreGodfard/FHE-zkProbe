"""Mean pooling with proven rounding (plain script, numpy only).

    PYTHONPATH=. python3 tests/test_meanpool.py [d ...] [--T 204] [--n 1024]

Default: T = 204 and d = 3584, 4096.  For each d: completeness, decrypted
score == plaintext integer score of the mean-pooled vector, and rejection of
a wrong xbar entry, a remainder outside the range, a tampered X and a proof
checked for a different T.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from zkprobe import lwe, meanpool                       # noqa: E402
from zkprobe.errors import VerificationError            # noqa: E402
from zkprobe.probe import check_probe_bounds            # noqa: E402
from zkprobe.transcript import Transcript               # noqa: E402

SEED = b"zkprobe-meanpool-test"
NONCE = b"meanpool-test-nonce-0001"


def run(su, X, T_verify=None, **cheat):
    """Bob then Alice.  Returns (score, timings, proof); raises VerificationError."""
    pc, A, prm, S, ctx = su
    T, d = X.shape
    tm = {}
    t0 = time.time()
    st = meanpool.commit_meanpool(X, xbar=cheat.get("xbar"), rem=cheat.get("rem"))
    tm["commit"] = time.time() - t0
    t0 = time.time()
    ct = lwe.eval_probe(A, pc.b, st["xbar"])
    tm["eval"] = time.time() - t0
    t0 = time.time()
    proof = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"meanpool-e2e"), context=ctx,
                                    X_used=cheat.get("X_used"), cheat=bool(cheat))
    tm["prove"] = time.time() - t0
    t0 = time.time()
    Tv = T if T_verify is None else T_verify
    vctx = ctx if T_verify is None else cheat_ctx(su, Tv)
    meanpool.verify_meanpool(pc, A, ct, proof, Tv, d, Transcript(b"meanpool-e2e"), context=vctx)
    tm["verify"] = time.time() - t0
    return lwe.decrypt_score(S, ct, prm), tm, proof


def cheat_ctx(su, T):
    pc, A, prm, S, ctx = su
    return meanpool.mean_context(pc, prm, NONCE, T)


def rejected(name, fn):
    try:
        fn()
    except VerificationError as e:
        print("  rejected  %-28s (%s)" % (name, e))
        return
    raise AssertionError("NOT rejected: " + name)


def one(d, T, n):
    print("\n=== T = %d, d = %d, n = %d ===" % (T, d, n))
    rng = np.random.default_rng(7 + d + T)
    db = lwe.choose_delta_bits(d, w_bound=127, x_bound=128, n=n)
    prm = lwe.LweParams(n=n, delta_bits=db)
    # budget: mean pooling = one 8-bit vector, independent of T
    nb = lwe.integer_bounds(d, prm, act_bits=8, T=1, pooling="none", check=True)
    nb_sum = lwe.integer_bounds(d, prm, act_bits=8, T=T, T_max=T, pooling="sum")
    print("  delta_bits %d; integer_bounds mean (pooling none): ok=%s score_max=%d; "
          "same params with sum pooling over T=%d: ok=%s" % (db, nb["ok"], nb["score_max"], T, nb_sum["ok"]))
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d).astype(np.int64)
    A = lwe.expand_matrix(SEED, d, n)
    pc = lwe.encrypt_probe(w, S, SEED, prm, rng, A=A)
    ctx = meanpool.mean_context(pc, prm, NONCE, T)
    cb = check_probe_bounds(ctx, pc)
    assert cb["ok"] and cb["score_max"] == d * 127 * 128
    for T2 in (1, 10 ** 4, 10 ** 6):       # the budget does not depend on T
        assert check_probe_bounds(meanpool.mean_context(pc, prm, NONCE, T2), pc)["score_max"] == cb["score_max"]
    print("  check_probe_bounds: ok, score_max = %d for T = 1, %d, 10^4, 10^6" % (cb["score_max"], T))
    su = (pc, A, prm, S, ctx)
    X = rng.integers(-128, 128, size=(T, d)).astype(np.int64)
    X[:, : d // 2] += rng.integers(-60, 60, size=d // 2)   # non-trivial means
    X = np.clip(X, -128, 127)
    xbar, rem = meanpool.mean_round(X)
    assert np.array_equal(T * xbar + rem, X.sum(axis=0)) and rem.min() >= -(T // 2) and rem.max() <= (T - 1) // 2
    assert np.abs(xbar).max() > 3

    score, tm, proof = run(su, X)
    plain = int(np.dot(w, xbar))
    assert score == plain, (score, plain)
    print("  complete: decrypted score %d == plaintext <w, xbar>" % score)
    print("  prover: commit %.2f s, eval %.2f s, prove %.2f s (total %.2f s); verifier %.2f s"
          % (tm["commit"], tm["eval"], tm["prove"], tm["commit"] + tm["eval"] + tm["prove"], tm["verify"]))
    for k, v in proof.sizes().items():
        print("  size %-40s %9d bytes" % (k, v))
    print("  size %-40s %9d bytes" % ("TOTAL", proof.size_bytes))

    # --- tampering
    i = int(np.argmax(np.abs(rem) < 20))
    xb = xbar.copy(); xb[i] += 1
    rejected("wrong xbar entry", lambda: run(su, X, xbar=xb))
    rm = rem.copy(); rm[i] -= T          # relation holds, rem out of range
    assert rm[i] < -(1 << (meanpool.rem_bits(T) - 1))
    rejected("remainder outside range", lambda: run(su, X, xbar=xb, rem=rm))
    Xt = X.copy(); Xt[T // 2, i] += 1    # prover uses another X after committing
    rejected("tampered X (after commit)", lambda: run(su, X, X_used=Xt))
    xt, rt = meanpool.mean_round(Xt)      # consistent sumcheck on Xt, commitment is to X
    rejected("tampered X (opening mismatch)", lambda: run(su, X, xbar=xt, rem=rt, X_used=Xt))
    Xc = X.copy(); Xc[T // 2, i] = Xc[T // 2, i] - 1 if Xc[T // 2, i] > -128 else -127
    def committed_other():               # commits to a changed X but keeps the old xbar / rem
        run(su, Xc, xbar=xbar, rem=rem)
    rejected("tampered X (committed)", committed_other)
    rejected("proof checked for T - 1", lambda: run(su, X, T_verify=T - 1))
    # the old slack: a "wrong way" rounding that ONE unshifted b-bit range proof admitted
    # (accepted before the re-review of 15 December evening) is now REJECTED: the two
    # shifted range proofs pin rem to the T honest residues
    assert meanpool.slack(T)["cheatable_residues"] == 0
    sl = meanpool.slack(T, two_sided=False)
    if sl["cheatable_residues"]:
        j = np.flatnonzero(rem + T <= (1 << (sl["bits"] - 1)) - 1)
        if j.size:
            xs, rs = xbar.copy(), rem.copy()
            xs[j] -= 1; rs[j] += T
            assert np.array_equal(T * xs + rs, X.sum(axis=0))
            rejected("wrong-way rounding (old slack)", lambda: run(su, X, xbar=xs, rem=rs))
            print("  old slack closed: %d of %d coordinates could be rounded the wrong way under the "
                  "single range proof (fraction of cheatable residues %.3f, max |xbar - mean| %.3f)"
                  % (j.size, d, sl["cheatable_fraction"], sl["max_abs_dev"]))


def pcs_params_regression():
    """The PCS parameters are fixed by the verifier, not read from the
    commitments in the proof (review: forgery via a commitment declaring
    zero queries).  Everything else in each run is honest."""
    from zkprobe.pcs import PCSParams
    print("\n=== PCS parameter regression (T = 12, d = 32, n = 32) ===")
    T, d, n = 12, 32, 32
    rng = np.random.default_rng(5)
    prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(d, w_bound=127, x_bound=128, n=n))
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d).astype(np.int64)
    A = lwe.expand_matrix(SEED, d, n)
    pc = lwe.encrypt_probe(w, S, SEED, prm, rng, A=A)
    ctx = meanpool.mean_context(pc, prm, NONCE, T)
    X = rng.integers(-128, 128, size=(T, d)).astype(np.int64)

    def go(commit_pp, verify_pp):
        st = meanpool.commit_meanpool(X, pcs_params=commit_pp)
        ct = lwe.eval_probe(A, pc.b, st["xbar"])
        proof = meanpool.prove_meanpool(pc, A, st, ct, Transcript(b"pp"), context=ctx)
        meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"pp"), context=ctx,
                                 pcs_params=verify_pp)
        return lwe.decrypt_score(S, ct, prm)

    assert go(None, None) == int(np.dot(w, meanpool.mean_round(X)[0]))
    small = PCSParams(queries=40)      # (the range proof's helper commitments keep blow-up 4)
    assert go(small, small) == go(None, None)
    print("  accepted  defaults on both sides; 40 queries on both sides")
    for kw in ({"queries": 240}, {"queries": 8}, {"blowup": 2}, {"blowup": 1},
               {"queries": 1000}, {"blowup": 8}, {"m1": 1}):
        rejected("commitments declare %r" % (kw,), lambda kw=kw: go(PCSParams(**kw), None))
    rejected("verifier requires more queries", lambda: go(small, PCSParams(queries=41)))
    rejected("defaults vs explicit small", lambda: go(None, small))


def int_subclass_forgery():
    """Reviewer attack (review 5): commitments whose ``queries`` is an int
    subclass of VALUE 0 with int() == 241.  A verifier that compares
    int(field) but then uses the raw field opens zero columns, and a
    ciphertext computed from an unrelated vector was accepted.  The verifier
    now rebuilds every commitment from its own parameters and the root."""
    import dataclasses
    from zkprobe.committed import CommittedTensor

    class Q(int):
        def __int__(self):
            return 241

    T, d, n = 3, 8, 16
    print("\n=== int-subclass commitment forgery (T = %d, d = %d, n = %d) ===" % (T, d, n))
    rng = np.random.default_rng(1)
    prm = lwe.LweParams(n=n, delta_bits=lwe.choose_delta_bits(d, w_bound=127, x_bound=128, n=n))
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d).astype(np.int64)
    A = lwe.expand_matrix(b"seed", d, n)
    pc = lwe.encrypt_probe(w, S, b"seed", prm, rng, A=A)
    ctx = meanpool.mean_context(pc, prm, b"meanpool-forge-nonce-0001", T)
    X = rng.integers(-128, 128, size=(T, d)).astype(np.int64)
    fake = np.full(d, 127, dtype=np.int64) * np.sign(w).astype(np.int64)
    fake[fake == 0] = 1

    def zeroq(t):
        c = dataclasses.replace(t.commitment, queries=Q(0))
        t.ca._state.commitment = c
        t.ca.commitment = c
        try:
            t.commitment = c
        except Exception:
            pass

    st = meanpool.commit_meanpool(X)
    for k in ("tX", "tx", "tr"):
        zeroq(st[k])
    tf = CommittedTensor.commit(fake, poly_id="xbar")
    tf.ca._state.commitment = st["tx"].commitment
    tf.ca.commitment = st["tx"].commitment
    try:
        tf.commitment = st["tx"].commitment
    except Exception:
        pass
    ct = lwe.eval_probe(A, pc.b, fake)
    st_tx = st["tx"]

    class TxProxy:                      # relation opening honest, probe opening on the fake state
        n = 0

        def __getattr__(self, k):
            return getattr(st_tx, k)

        def discharge(self, claim):
            TxProxy.n += 1
            return (st_tx if TxProxy.n == 1 else tf).discharge(claim, ftr)

    st["tx"] = TxProxy()
    orig = meanpool.prove_probe
    meanpool.prove_probe = lambda pc_, A_, xbar, ct_out, tr_, poly_id, context: orig(
        pc_, A_, fake, ct_out, tr_, poly_id=poly_id, context=context)
    ftr = Transcript(b"forge")
    try:
        proof = meanpool.prove_meanpool(pc, A, st, ct, ftr, context=ctx)
    finally:
        meanpool.prove_probe = orig
    assert int(proof.com_xbar.queries) == 241 and int.__repr__(proof.com_xbar.queries) == "0"
    rejected("int-subclass queries (forgery)",
             lambda: meanpool.verify_meanpool(pc, A, ct, proof, T, d, Transcript(b"forge"), context=ctx))
    # honest proof, then one commitment field / root replaced by a look-alike
    st = meanpool.commit_meanpool(X)
    cth = lwe.eval_probe(A, pc.b, st["xbar"])
    good = meanpool.prove_meanpool(pc, A, st, cth, Transcript(b"forge"), context=ctx)
    assert meanpool.verify_meanpool(pc, A, cth, good, T, d, Transcript(b"forge"), context=ctx)

    class B(bytes):
        pass

    for name, rep in (("queries", Q(241)), ("root", B(good.com_xbar.root)),
                      ("root", good.com_xbar.root[:31])):
        bad = dataclasses.replace(good, com_xbar=dataclasses.replace(good.com_xbar, **{name: rep}))
        rejected("commitment %s of type %s" % (name, type(rep).__name__),
                 lambda bad=bad: meanpool.verify_meanpool(pc, A, cth, bad, T, d, Transcript(b"forge"),
                                                          context=ctx))
    # an exact bytearray root is not a lie: zkprobe.canon turns it into the same 32 bytes
    # (the verifier works on that copy), so this is the SAME commitment and it verifies
    same = dataclasses.replace(good, com_xbar=dataclasses.replace(
        good.com_xbar, root=bytearray(good.com_xbar.root)))
    assert meanpool.verify_meanpool(pc, A, cth, same, T, d, Transcript(b"forge"), context=ctx)
    # context is required, and must be a mean-pool context for this T
    try:
        meanpool.verify_meanpool(pc, A, cth, good, T, d, Transcript(b"forge"))
        raise AssertionError("verify_meanpool accepted a call without context")
    except TypeError:
        pass
    from zkprobe.probe import ProbeContext
    for nm, c2 in (("other T", meanpool.mean_context(pc, prm, b"meanpool-forge-nonce-0001", T + 1)),
                   ("plain ProbeContext", ProbeContext.build(pc, prm, b"meanpool-forge-nonce-0001")),
                   ("quant_bits 4", ProbeContext.build(pc, prm, b"meanpool-forge-nonce-0001", quant_bits=4,
                                                         layer_id="|meanpool:T=%d" % T)),
                   ("pooling sum", ProbeContext.build(pc, prm, b"meanpool-forge-nonce-0001", T=1, T_max=1,
                                                        pooling="sum", layer_id="|meanpool:T=%d" % T)),
                   ("not a context", "ctx")):
        rejected("context: " + nm,
                 lambda c2=c2: meanpool.verify_meanpool(pc, A, cth, good, T, d, Transcript(b"forge"), c2))


if __name__ == "__main__":
    args = sys.argv[1:]
    T, n = 204, 1024
    if "--T" in args:
        k = args.index("--T"); T = int(args[k + 1]); del args[k:k + 2]
    if "--n" in args:
        k = args.index("--n"); n = int(args[k + 1]); del args[k:k + 2]
    ds = [int(a) for a in args] or [3584, 4096]
    assert meanpool.rem_bits(204) == 8 and meanpool.rem_bits(256) == 8 and meanpool.rem_bits(257) == 9
    assert meanpool.slack(256)["cheatable_residues"] == 0 and meanpool.slack(204)["cheatable_residues"] == 0
    assert meanpool.slack(204, two_sided=False)["cheatable_residues"] == 52      # the old single proof
    assert meanpool.rem_shifts(204) == (8, -26, 26) and meanpool.rem_shifts(256) == (8, 0, 0)
    assert meanpool.rem_shifts(1) == (1, -1, 0) and meanpool.rem_interval(1) == (0, 0)
    pcs_params_regression()
    int_subclass_forgery()
    for d in ds:
        one(d, T, n)
    print("\ntest_meanpool PASSED (T = %d, d = %s)" % (T, ds))
