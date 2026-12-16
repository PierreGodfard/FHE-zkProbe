"""Headline run of the plain zk-probe (driver: bench/bench_simple_probe.py).

Runs, in one process and one after the other:
  modes    the driver's section `modes` (score, transparent bit, zero-knowledge bit; one
           activation vector; d = 4096 and 3584), unchanged;
  tokens   the driver's section `tokens` (zero-knowledge mode, T = 1, 16, 256 vectors in one
           proof, T bits out), unchanged, with --reps-tokens so that T = 256 gets at least 5
           prover and 5 verifier repetitions (the driver divides the count by 5 and by 2);
  pooled   score mode and transparent bit mode at d = 4096 for T = 1, 16, 64, 256 tokens.  The
           driver's sections `score` and `bit` measure exactly this at T = 1, 64 (, 512) and
           three dimensions; the loop below is theirs with another T grid.  NOTE: in these two
           modes T tokens are SUM-POOLED into one score / one bit (one decision for the T
           tokens), whereas `tokens` proves T separate bits.

    python3 bench/final_runs/simple_probe_headline.py numpy|gpu --out FILE [--reps N] [--reps-tokens M]
Times in ms, best and median, as in the driver.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import bench_simple_probe as SPB                               # noqa: E402
from zkprobe import simple_probe as sp                         # noqa: E402
from zkprobe.transcript import Transcript                      # noqa: E402


def bench_pooled(be, reps, d=4096, Ts=(1, 16, 64, 256)):
    rows = []
    for T in Ts:
        w, Xh = SPB.instance(d, T)
        c = -12345
        X = be.dev(Xh)
        Tv = None if T == 1 else T

        def prove_s():
            if T == 1:
                return sp.prove_score(w, c, X[0], Transcript(b"b"), **be.score_kw)
            return sp.prove_score(w, c, None, Transcript(b"b"), X=X, **be.score_kw)
        prove_s()
        (s, proof, _), best, med = SPB.timed(prove_s, reps, be.sync)
        _, vb, vm = SPB.timed(lambda: sp.verify_score(w, c, s, proof, Transcript(b"b"), T=Tv, n_tokens=Tv), reps)
        rows.append(dict(backend=be.name, mode="score", d=d, T=T, reps=reps, prove_best=best, prove_med=med,
                         verify_best=vb, verify_med=vm, proof_bytes=proof.size_bytes,
                         digest=SPB.digest(proof.to_bytes())))
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)

        kw = dict(be.bit_kw)
        if T == 1:
            kw.pop("pool_prove", None)

        def prove_b():
            if T == 1:
                return sp.prove_bit(w, c, X[0], Transcript(b"b"), **kw)
            return sp.prove_bit(w, c, None, Transcript(b"b"), X=X, **kw)
        prove_b()
        (z, proof, _), best, med = SPB.timed(prove_b, reps, be.sync)
        assert z == sp.plain_decision(w, c, Xh.sum(0))
        _, vb, vm = SPB.timed(lambda: sp.verify_bit(w, c, z, proof, Transcript(b"b"), T=Tv, n_tokens=Tv), reps)
        rows.append(dict(backend=be.name, mode="bit_transparent", k=sp.K_DEFAULT, d=d, T=T, z=z, reps=reps,
                         prove_best=best, prove_med=med, verify_best=vb, verify_med=vm,
                         proof_bytes=proof.size_bytes, digest=SPB.digest(proof.to_bytes())))
        print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


def main(argv):
    backend = argv[1] if len(argv) > 1 else "numpy"
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else (21 if backend == "gpu" else 15)
    reps_tokens = int(argv[argv.index("--reps-tokens") + 1]) if "--reps-tokens" in argv else 50
    be = SPB.Backend(backend)
    res = dict(environment=SPB.environment(backend), reps=reps, reps_tokens=reps_tokens)
    for name, fn in (("modes", lambda: SPB.bench_modes(be, reps)),
                     ("tokens", lambda: SPB.bench_tokens(be, reps_tokens)),
                     ("pooled", lambda: bench_pooled(be, reps))):
        if backend == "gpu":
            res.setdefault("gpu_util_before_section", {})[name] = SPB.gpu_util()
        res.setdefault("loadavg_before_section", {})[name] = [round(v, 2) for v in os.getloadavg()]
        res[name] = fn()
    res["environment"]["loadavg_end"] = [round(v, 2) for v in os.getloadavg()]
    text = json.dumps(res, indent=1)
    if out:
        with open(out, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main(sys.argv)
