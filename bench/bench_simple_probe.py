"""Benchmark of the simple zk-probe: score mode, transparent decision-bit mode
and zero-knowledge decision-bit mode (zkprobe/simple_probe.py).

Usage (from the repository root, PYTHONPATH=.):
    python3 bench/bench_simple_probe.py all numpy [--out FILE] [--reps N]
    python3 bench/bench_simple_probe.py all gpu   [--out FILE] [--reps N]
    python3 bench/bench_simple_probe.py modes|score|bit|tokens numpy|gpu ...
Sections:
    modes   the three modes at d = 4096 and d = 3584 (one activation vector):
            prover, verifier, proof size by part; phase times of the
            zero-knowledge prover; cost of the stand-in that binds the
            activations (MaskedActivations).
    score   score mode with token pooling, d x T grid.
    bit     transparent bit mode with token pooling, d x T grid.
    tokens  zero-knowledge mode, T activation vectors proven together.
Backend "numpy": everything on the host, one process, numpy (single thread).
Backend "gpu": the prover's activation-side sumcheck uses the CUDA kernels of
zkprobe/cuda (tables already on the device, stream synchronised around every
timed call); commitments, openings, hashing and the verifier stay on the host
CPU.  Every proof is checked by the numpy verifier (abort on failure).
Times in ms: "best" = minimum, "med" = median over the repetitions; the GPU
runs are preceded by an untimed warm-up call.  JSON on stdout or in --out.
"""
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

from zkprobe import simple_probe as sp
from zkprobe.field import from_int, to_np, e_eq
from zkprobe.mle import mle_eval, pad_pow2
from zkprobe.transcript import Transcript

CTX = b"bench-nonce-0001|model|layer"
GPU_POOL_BYTES = 4 << 30


def timed(fn, reps, sync=lambda: None):
    out, ts = None, []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return out, round(min(ts), 3), round(statistics.median(ts), 3)


def phase_stats(phases):
    """Per-phase minimum and median (ms) over the timed repetitions, and the
    phases of the fastest repetition."""
    keys = list(phases[0])
    fastest = min(phases, key=lambda p: sum(p.values()))
    return dict(prover_phases_med={k: round(statistics.median(p[k] for p in phases) * 1e3, 3) for k in keys},
                prover_phases_min={k: round(min(p[k] for p in phases) * 1e3, 3) for k in keys},
                prover_phases_fastest_run={k: round(fastest[k] * 1e3, 3) for k in keys})


def gpu_util():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return None


def environment(backend):
    env = dict(backend=backend, python=platform.python_version(), numpy=np.__version__,
               loadavg_start=[round(v, 2) for v in os.getloadavg()], cpu_threads=os.cpu_count(),
               utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    try:
        with open("/proc/cpuinfo") as fh:
            env["cpu"] = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
    except Exception:
        pass
    if backend == "gpu":
        import cupy as cp
        env["cupy"] = cp.__version__
        try:
            q = "name,memory.used,memory.total,utilization.gpu"
            env["nvidia_smi_start"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            pass
    return env


class Backend:
    def __init__(self, name):
        self.name = name
        self.sync = lambda: None
        self.score_kw, self.bit_kw = {}, {}
        self.dev = lambda a: a
        if name == "gpu":
            import cupy as cp
            from zkprobe import gpu
            cp.get_default_memory_pool().set_limit(size=GPU_POOL_BYTES)
            self.sync = gpu.synchronize
            self.score_kw = dict(sumcheck=gpu._sumcheck_k, pool_prove=gpu.prove_pooled_claim_gpu)
            self.bit_kw = dict(sumcheck=gpu._sumcheck_k, pool_prove=gpu.prove_pooled_claim_gpu)
            self.dev = cp.asarray


def instance(d, T, seed=None):
    rng = np.random.default_rng(d + T if seed is None else seed)
    w = rng.integers(-127, 128, d).astype(np.int8)
    X = rng.integers(-128, 128, (T, d)).astype(np.int64)
    return w, X


def digest(b):
    return hashlib.sha256(b).hexdigest()[:16]


# --------------------------------------------------------------------- modes
def bench_modes(be, reps):
    rows = []
    for d in (4096, 3584):
        w, X = instance(d, 1)
        x = X[0]
        c = -12345
        xd = be.dev(x)
        row = dict(d=d, T=1, c=c, reps=reps, backend=be.name)

        # (a) score
        f = lambda: sp.prove_score(w, c, xd, Transcript(b"b"), **be.score_kw)
        f()
        (s, pr, _), best, med = timed(f, reps, be.sync)
        _, vb, vm = timed(lambda: sp.verify_score(w, c, s, pr, Transcript(b"b")), reps)
        row["score"] = dict(prove_best=best, prove_med=med, verify_best=vb, verify_med=vm,
                            proof_bytes=pr.size_bytes,
                            parts={"sumcheck rounds": int(np.asarray(pr.rounds).size * 8), "y": 16},
                            digest=digest(pr.to_bytes()))

        # (b) transparent bit
        f = lambda: sp.prove_bit(w, c, xd, Transcript(b"b"), **{k: v for k, v in be.bit_kw.items()
                                                                if k == "sumcheck"})
        f()
        (z, pb, _), best, med = timed(f, reps, be.sync)
        assert z == sp.plain_decision(w, c, x)
        _, vb, vm = timed(lambda: sp.verify_bit(w, c, z, pb, Transcript(b"b")), reps)
        row["bit_transparent"] = dict(
            prove_best=best, prove_med=med, verify_best=vb, verify_med=vm, proof_bytes=pb.size_bytes,
            k=sp.K_DEFAULT,
            parts={"commitment": len(pb.com.to_bytes()),
                   "inner-product rounds": int(pb.rounds.size * 8),
                   "bit-check rounds": int(pb.brounds.size * 8), "y, yb": 32,
                   "opening of the bit table": len(pb.opening.to_bytes())},
            digest=digest(pb.to_bytes()))

        # (c) zero-knowledge bit, activations virtual (mask supplied by the binding layer)
        acts = sp.MaskedActivations.commit(x)
        md = be.dev(acts.mask)
        phases = []

        def fz():
            tm = {}
            out = sp.prove_bit_zk(w, c, xd, md, Transcript(b"b"), CTX, _timing=tm)
            phases.append(tm)
            return out
        fz()
        phases.clear()
        (zz, pz, claim), best, med = timed(fz, reps, be.sync)
        assert zz == z
        _, vb, vm = timed(lambda: sp.verify_bit_zk(w, c, zz, pz, Transcript(b"b"), CTX), reps)
        table = np.concatenate([pad_pow2(from_int(x), axis=0), acts.mask])
        assert e_eq(to_np(mle_eval(table, claim.point, base=True)), claim.value)
        sh = sp._ZKShape(d, 1, c, 8)
        row["bit_zk"] = dict(prove_best=best, prove_med=med, verify_best=vb, verify_med=vm,
                             proof_bytes=pz.size_bytes, parts=pz.sizes(), **phase_stats(phases),
                             K=sh.kbits, bit_cells=sh.nb, rounds=sh.n, rounds_deg3=sh.nB,
                             q_coefficients=sh.off[-1])

        # the stand-in that binds and discharges the masked activation polynomial (host only)
        _, cb, cm = timed(lambda: sp.MaskedActivations.commit(x), reps)

        def full():
            tm = {}
            out = sp.prove_bit_zk_committed(w, c, x, Transcript(b"e"), CTX, _timing=tm)
            return out, tm
        ((zc, cp_), tm), fb, fm = timed(full, reps)
        _, vfb, vfm = timed(lambda: sp.verify_bit_zk_committed(w, c, zc, cp_, Transcript(b"e"), CTX),
                            reps)
        row["standin_masked_activations"] = dict(
            commit_best=cb, commit_med=cm, open_ms_last=round(tm["open_x"] * 1e3, 3),
            opening_bytes=cp_.open_x.size_bytes(), root_bytes=32,
            selfcontained_prove_best=fb, selfcontained_prove_med=fm,
            selfcontained_verify_best=vfb, selfcontained_verify_med=vfm,
            selfcontained_proof_bytes=cp_.size_bytes,
            note="host CPU in every backend")
        rows.append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    return rows


# --------------------------------------------------------------- score x T
def bench_score(be, reps):
    rows = []
    for d in (3584, 4096, 16384):
        for T in (1, 64, 512):
            w, Xh = instance(d, T)
            c = -12345
            X = be.dev(Xh)

            def prove():
                if T == 1:
                    return sp.prove_score(w, c, X[0], Transcript(b"b"), **be.score_kw)
                return sp.prove_score(w, c, None, Transcript(b"b"), X=X, **be.score_kw)
            prove()
            (s, proof, ec), best, med = timed(prove, reps, be.sync)
            _, vb, vm = timed(lambda: sp.verify_score(w, c, s, proof, Transcript(b"b"),
                                                      T=None if T == 1 else T, n_tokens=None if T == 1 else T),
                              max(3, reps // 2))
            rows.append(dict(backend=be.name, mode="score", d=d, T=T, prove_best=best, prove_med=med,
                             verify_best=vb, verify_med=vm, proof_bytes=proof.size_bytes,
                             digest=digest(proof.to_bytes())))
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


# ------------------------------------------------------- transparent bit x T
def bench_bit(be, reps):
    rows = []
    for d in (3584, 4096, 16384):
        for T in (1, 64):
            w, Xh = instance(d, T)
            c = -12345
            X = be.dev(Xh)
            kw = dict(be.bit_kw)
            if T == 1:
                kw.pop("pool_prove", None)

            def prove():
                if T == 1:
                    return sp.prove_bit(w, c, X[0], Transcript(b"b"), **kw)
                return sp.prove_bit(w, c, None, Transcript(b"b"), X=X, **kw)
            prove()
            (z, proof, ec), best, med = timed(prove, reps, be.sync)
            assert z == sp.plain_decision(w, c, Xh.sum(0))
            Tv = None if T == 1 else T
            _, vb, vm = timed(lambda: sp.verify_bit(w, c, z, proof, Transcript(b"b"), T=Tv, n_tokens=Tv),
                              max(3, reps // 2))
            rows.append(dict(backend=be.name, mode="bit_transparent", k=sp.K_DEFAULT, d=d, T=T, z=z,
                             prove_best=best, prove_med=med, verify_best=vb, verify_med=vm,
                             proof_bytes=proof.size_bytes,
                             opening_bytes=len(proof.opening.to_bytes()),
                             digest=digest(proof.to_bytes())))
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


# ------------------------------------------------------------- zk, T tokens
def bench_tokens(be, reps):
    rows = []
    for d in (4096, 3584):
        for T in (1, 16, 256):
            w, Xh = instance(d, T, seed=7 * d + T)
            c = -int(np.median(Xh @ w.astype(np.int64)))          # mixed bits
            sh = sp._ZKShape(d, T, c, 8)
            mask = sp._zk._rand_field((sh.Tp * sh.Dp,))
            X, md = be.dev(Xh), be.dev(mask)
            r = max(3, reps // (1 if T == 1 else 3 if T == 16 else 5))
            phases = []

            def prove():
                tm = {}
                out = sp.prove_bit_zk(w, c, X, md, Transcript(b"b"), CTX, _timing=tm)
                phases.append(tm)
                return out
            prove()
            phases.clear()
            (bits, proof, claim), best, med = timed(prove, r, be.sync)
            assert bits == sp.zk_bits(w, c, Xh)
            _, vb, vm = timed(lambda: sp.verify_bit_zk(w, c, bits, proof, Transcript(b"b"), CTX, T=T),
                              max(3, r // 2))
            half = pad_pow2(pad_pow2(from_int(Xh), axis=1), axis=0).reshape(-1)
            assert e_eq(to_np(mle_eval(np.concatenate([half, mask]), claim.point, base=True)),
                        claim.value)
            rows.append(dict(backend=be.name, mode="bit_zk", d=d, T=T, reps=r, ones=int(sum(bits)),
                             prove_best=best, prove_med=med, verify_best=vb, verify_med=vm,
                             prove_best_per_token=round(best / T, 3),
                             verify_best_per_token=round(vb / T, 3),
                             proof_bytes=proof.size_bytes,
                             proof_bytes_per_token=round(proof.size_bytes / T, 1),
                             parts=proof.sizes(), **phase_stats(phases),
                             rounds=sh.n, rounds_deg3=sh.nB, K=sh.kbits))
            print(json.dumps(rows[-1]), file=sys.stderr, flush=True)
    return rows


SECTIONS = dict(modes=bench_modes, score=bench_score, bit=bench_bit, tokens=bench_tokens)


def main(argv):
    section = argv[1] if len(argv) > 1 else "all"
    backend = argv[2] if len(argv) > 2 else "numpy"
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else (21 if backend == "gpu" else 15)
    if backend not in ("numpy", "gpu") or section not in list(SECTIONS) + ["all"]:
        raise SystemExit(__doc__)
    be = Backend(backend)
    res = dict(environment=environment(backend))
    for name in (list(SECTIONS) if section == "all" else [section]):
        if backend == "gpu":
            res.setdefault("gpu_util_before_section", {})[name] = gpu_util()
        res[name] = SECTIONS[name](be, reps)
    res["environment"]["loadavg_end"] = [round(v, 2) for v in os.getloadavg()]
    text = json.dumps(res, indent=1)
    if out:
        with open(out, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main(sys.argv)
