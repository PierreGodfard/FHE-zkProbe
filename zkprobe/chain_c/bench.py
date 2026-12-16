"""Measurements of the chain proof (results: bench/chain_c.md, raw rows: bench/chain_c.json).

    python3 -m zkprobe.chain_c.bench --preset sec128_fast --d 4096 --batches 1,4 --reps 5 \\
        --mode gpu-fused --mem-gb 50 --cache cache --out rows.jsonl [--numpy-verify] [--peak]
    python3 -m zkprobe.chain_c.bench --toy 1024,128,64,256 --mode cpu ...        # toy sizes

For every batch size one JSON line: (a) the homomorphic computation alone on the device (linear
step, key switch, modulus switch, blind rotation without capture, extraction), (b) the prover
phases (min / median over --reps), (c) proof bytes per link, (d) the verifier with numpy and
with the C helpers of zkprobe/native (1 thread and all threads), (e) PCS soundness, plus the
checks: accepted, a changed output ciphertext rejected, every decrypted bit equals the sign of
the plaintext score, and the proven outputs equal the capture-free computation.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np

from .. import lwe
from ..errors import VerificationError
from ..field import P
from ..threshold import tfhe, _gl as tgl
from ..threshold.params import SignParams, sign_preset
from ..pbsproof_c import blindrot as br
from ..pbsproof_c.bench import proof_digest, _peak_hook
from . import chain as C
from . import witness as W

U64 = np.uint64


def make_instance(params, d, seed=0, cache_dir=None, tag=None):
    """Alice's material: probe (ternary key, weights in [-127, 127]), evaluation keys."""
    prm = lwe.LweParams(n=params.n, delta_bits=params.delta_log2)
    path = os.path.join(cache_dir, "chain_%s_%d_%d.npz" % (tag, d, seed)) if cache_dir and tag else None
    rng = np.random.default_rng(seed)
    if path and os.path.exists(path):
        z = np.load(path)
        S, w = z["S"], z["w"]
        pc = lwe.ProbeCiphertext(seed=b"chain-bench-%d" % seed, b=z["b"], d=d, n=params.n, delta_bits=prm.delta_bits)
        key = tfhe.AliceSignKey(s_small=z["s_small"], Z=z["Z"], params=params)
        evk = tfhe.EvalKeys(ksk_lo=z["ksk_lo"], ksk_hi=z["ksk_hi"], bsk=z["bsk"], params=params)
        return S, w, pc, key, evk
    S = lwe.keygen(rng, prm)
    w = rng.integers(-127, 128, size=d)
    pc = lwe.encrypt_probe(w, S, b"chain-bench-%d" % seed, prm, rng)
    key, evk = tfhe.keygen(S, params, rng)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, S=S, w=w, b=np.asarray(pc.b), s_small=key.s_small, Z=key.Z,
                 ksk_lo=evk.ksk_lo, ksk_hi=evk.ksk_hi, bsk=evk.bsk)
    return S, w, pc, key, evk


def make_queries(w, count, score_max, seed=1):
    """8-bit activations whose scores alternate in sign and sit far from the decision band
    (about 15 % of score_max, the band of the 128-bit sets is below 5 %)."""
    rng = np.random.default_rng(seed)
    d = w.shape[0]
    xs = np.zeros((count, d), dtype=np.int64)
    k = max(1, int(0.15 * score_max / max(1, int(np.abs(w).sum()))))
    for m in range(count):
        sgn = 1 if m % 2 == 0 else -1
        xs[m] = np.clip(sgn * np.sign(w) * k + rng.integers(-3, 4, size=d), -128, 127)
    return xs, [int(np.dot(w, x)) for x in xs]


def fhe_only(pub, xs, pk, xp, gk=None):
    """The homomorphic computation without any capture.  Returns (ct_bits, seconds per step)."""
    tm = {}
    params = pub.params
    t0 = br._now(xp)
    ct = W.linear_step(pub, xs, pk, xp)
    t1 = br._now(xp)
    a_sc = tgl.mul(ct[:, :pub.n], U64(pub.kappa % P))
    b_sc = [(int(v) * pub.kappa + pub.shift) % P for v in ct[:, pub.n]]
    _, coords = W.key_switch_batch(pub, a_sc, b_sc, pk, xp)
    t2 = br._now(xp)
    two_n = 2 * params.N
    a_t = np.zeros((xs.shape[0], params.n_s), dtype=np.int64)
    b_t = []
    for b in range(xs.shape[0]):
        q = [((int(x) * two_n + P // 2) // P) % two_n for x in coords[b]]
        a_t[b] = q[:-1]
        b_t.append(q[-1])
    t3 = br._now(xp)
    if xp is np or gk is None:
        evk = pub.evk
        accs = [tfhe.blind_rotate(a_t[b], b_t[b], evk) for b in range(xs.shape[0])]
    else:
        from ..threshold import tfhe_gpu
        accs = xp.asnumpy(tfhe_gpu.blind_rotate_batch(a_t, b_t, gk))
    t4 = br._now(xp)
    cts = [tfhe.sample_extract(accs[b]) for b in range(xs.shape[0])]
    t5 = br._now(xp)
    tm.update(linear=t1 - t0, key_switch=t2 - t1, mod_switch=t3 - t2, blind_rotation=t4 - t3,
              extract=t5 - t4, total=t5 - t0)
    return cts, tm


def _stats(rows, keys=None):
    keys = keys or sorted({k for r in rows for k in r})
    return {k: {"min": round(min(r.get(k, 0.0) for r in rows), 4),
                "median": round(statistics.median(r.get(k, 0.0) for r in rows), 4),
                "max": round(max(r.get(k, 0.0) for r in rows), 4)} for k in keys}


_INITIAL_THREADS = []


def initial_native_threads():
    """The C helpers' maximum thread count BEFORE this module changed it (review E5: after
    set_threads(1), omp_get_max_threads() returns 1, so "all threads" must not be read later)."""
    from .. import native
    if not _INITIAL_THREADS:
        _INITIAL_THREADS.append(int(native.max_threads()))
    return _INITIAL_THREADS[0]


def run_one(pub, key, w, count, mode, reps=3, seed=1, numpy_verify=True, native_threads=(1, 0),
            track_peak=False, pk=None, gk=None, verify_reps=3):
    # (follow-up review E1/F12) a run with no measurement must not be able to report success
    if type(reps) is not int or reps < 1 or type(verify_reps) is not int or verify_reps < 1:
        raise ValueError("run_one: reps and verify_reps must be positive ints")
    xp = np
    pool = hook = None
    if mode != "cpu":
        import cupy as cp
        xp = cp
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
    xs, scores = make_queries(w, count, pub.score_max, seed)
    ctx = C.ChainContext(nonce=hashlib.sha256(b"bench-nonce-%d" % count).digest()[:20], batch=count,
                         model_id="bench-model", layer_id="layer-20",
                         query_ids=tuple(b"query-%d" % m for m in range(count)),
                         binding=hashlib.sha256(b"bench: stands for the proof-of-inference digest").digest())
    L = pub.layout(count)
    # (a) the homomorphic computation alone
    fhe_rows = []
    for _ in range(reps):
        cts_ref, tf = fhe_only(pub, xs, pk, xp, gk)
        fhe_rows.append(tf)
    # (b) prover
    prove_rows, proof, cts = [], None, None
    if track_peak and pool is not None:
        hook = _peak_hook(pool)
        hook.__enter__()
    for _ in range(reps):
        tm = {}
        cts, proof = C.prove_chain(pub, ctx, xs, xp=xp, keys=pk, timings=tm)
        prove_rows.append(tm)
    live_peak = None
    if hook is not None:
        hook.__exit__(None, None, None)
        live_peak = hook.peak
    pool_end = None if pool is None else pool.total_bytes()
    if pool is not None:
        pool.free_all_blocks()
    same_as_plain = all(np.array_equal(a.a, b.a) and int(a.b) == int(b.b) for a, b in zip(cts, cts_ref))
    bits = [tfhe.decrypt_bit(key, c) for c in cts]
    bits_ok = bits == [1 if s >= 0 else 0 for s in scores]
    # (d) verifier
    ver = {}
    engines = []
    from .. import native
    if native.available():
        all_threads = initial_native_threads()
        for t in native_threads:
            engines.append(("native_%s" % ("all" if t == 0 else "%dt" % t), "native", all_threads if t == 0 else t))
    if numpy_verify:
        engines.append(("numpy", "numpy", None))
    # (review E1) a row reports acceptance only if at least one honest verification ran and
    # every one of them returned a ChainResult; failures are recorded, not hidden
    verify_errors = [] if engines else ["no verifier engine ran"]
    honest_ok = {}                                  # successful honest verifications per engine
    threads_used = {}
    try:
        for label, engine, threads in engines:
            if threads is not None:
                native.set_threads(threads)
                threads_used[label] = native.max_threads()        # (review E5) the count actually in force
            rows = []
            for _ in range(1 if engine == "numpy" else verify_reps):
                tv = {}
                t0 = time.perf_counter()
                try:
                    res = C.verify_chain(pub, ctx, cts, proof, engine=engine, timings=tv)
                    if type(res) is not C.ChainResult:
                        raise RuntimeError("verify_chain returned %r" % (type(res),))
                    honest_ok[label] = honest_ok.get(label, 0) + 1
                except Exception as exc:
                    verify_errors.append("%s: %r" % (label, exc))
                tv["wall"] = time.perf_counter() - t0
                rows.append({k: v for k, v in tv.items() if not isinstance(v, str)})
            if not rows or honest_ok.get(label, 0) == 0:
                verify_errors.append("%s: no successful honest verification" % label)
            ver[label] = _stats(rows) if rows else {}
    finally:
        if native.available():
            native.set_threads(initial_native_threads())          # restore the process default
    # accepted only if every engine that was listed verified at least once and nothing failed
    accepted = bool(engines) and not verify_errors and all(honest_ok.get(lb, 0) >= 1 for lb, _, _ in engines)
    # negative check: ONLY a VerificationError counts as a rejection (any other exception is a bug)
    bad = list(cts)
    bad[-1] = tfhe.LweCt(cts[-1].a, U64((int(cts[-1].b) + 1) % P))
    rejected, reject_error = False, None
    try:
        C.verify_chain(pub, ctx, bad, proof, engine=engines[0][1] if engines else "numpy")
        reject_error = "accepted a changed output ciphertext"
    except VerificationError:
        rejected = True
    except Exception as exc:
        reject_error = "unexpected %r" % (exc,)
    size = C.proof_size_breakdown(proof)
    snd = C.soundness(pub, count)
    pst = _stats(prove_rows)
    geo = L.geo
    return {
        "mode": mode, "batch": count, "d": pub.d, "n": pub.n, "n_s": pub.params.n_s, "N": pub.params.N,
        "ks": [pub.params.ks_base_log2, pub.params.ks_levels],
        "bsk": [pub.params.bsk_base_log2, pub.params.bsk_levels],
        "score_max": pub.score_max, "kappa": pub.kappa, "acts": pub.acts, "reps": reps,
        "k1": L.k1, "table_used_fraction": round(L.used / (1 << L.k1), 3),
        "blocks_log2": {k: v[1] for k, v in L.blocks.items()},
        "glue_entries": (1 << L.kBITS) + (1 << L.kCT),
        "fhe_only_s": _stats(fhe_rows),
        "prove_s": pst,
        "prove_total_min": pst["total"]["min"], "prove_total_median": pst["total"]["median"],
        "per_decision_s_min": round(pst["total"]["min"] / count, 4),
        "per_decision_s_median": round(pst["total"]["median"] / count, 4),
        "proof_bytes": size, "per_decision_bytes": round(size["total"] / count, 1),
        "verify_s": ver, "accepted": accepted, "verify_errors": verify_errors,
        "honest_verifications": honest_ok,
        "native_threads_used": threads_used, "wrong_output_rejected": rejected, "reject_error": reject_error,
        "outputs_equal_capture_free_computation": bool(same_as_plain),
        "decrypted_bits": bits, "bits_equal_score_signs": bool(bits_ok),
        "scores_over_score_max": [round(s / pub.score_max, 4) for s in scores],
        "soundness": {"k1": snd["k1"], "pcs": {k: round(v, 2) for k, v in snd["pcs"].items()},
                      "sumcheck_and_logup_bits": snd["sumcheck_and_logup_bits"]},
        "pcs_params": repr(pub.pp),
        "gpu_pool_end_gib": None if pool_end is None else round(pool_end / 2 ** 30, 2),
        "gpu_live_peak_gib": None if live_peak is None else round(live_peak / 2 ** 30, 2),
        "proof_sha256": proof_digest(proof),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, help="a SIGN_PRESETS name (demo, sec128, sec128_fast, sec128_lean)")
    ap.add_argument("--toy", default=None, help="d,n,n_s,N[,ks_base,ks_levels]: toy sizes (BSK gadget 2^8 x 8)")
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--batches", default="1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="cpu", choices=("cpu", "gpu-generic", "gpu", "gpu-fused"))
    ap.add_argument("--acts", default="committed", choices=C.ACT_MODES)
    ap.add_argument("--bits", type=int, default=100)
    ap.add_argument("--log-blowup", type=int, default=3)
    ap.add_argument("--mem-gb", type=float, default=50.0)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--numpy-verify", action="store_true", help="also time the numpy verifier (slow at full size)")
    ap.add_argument("--native-threads", default="1,0", help="thread counts for the C helpers (0 = all)")
    ap.add_argument("--peak", action="store_true", help="record the peak of live GPU pool bytes (slows the run)")
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args(argv)
    from .. import native
    if native.available():
        initial_native_threads()                    # before any set_threads (review E5)
    if args.toy:
        v = [int(x) for x in args.toy.split(",")]
        d = v[0]
        params = SignParams(n=v[1], n_s=v[2], N=v[3], ks_base_log2=v[4] if len(v) > 4 else 4,
                            ks_levels=v[5] if len(v) > 5 else 16)
        tag = "toy_" + args.toy.replace(",", "_")
    else:
        d = args.d
        params = sign_preset(args.preset or "demo")
        tag = args.preset or "demo"
    t0 = time.time()
    S, w, pc, key, evk = make_instance(params, d, seed=args.seed, cache_dir=args.cache, tag=tag)
    pp = C.PCS.Params.for_security(bits=args.bits, log_blowup=args.log_blowup, regime="unique")
    # the verifier refuses score_max = worst case (no guard at the wrap-around): use the guarded value
    score_max = C.ChainPublic(pc, evk, C.worst_case_score(d), acts=args.acts, pcs_params=pp).guarded()
    pub = C.ChainPublic(pc, evk, score_max, acts=args.acts, pcs_params=pp)
    print("# instance %s ready in %.1fs (d=%d n=%d n_s=%d N=%d)" % (tag, time.time() - t0, d, params.n,
                                                                    params.n_s, params.N), file=sys.stderr)
    xp, pk, gk = np, None, None
    if args.mode != "cpu":
        import cupy as cp
        xp = cp
        cp.get_default_memory_pool().set_limit(size=int(args.mem_gb * 2 ** 30))
        from ..pbsproof_c import gpu
        if args.mode == "gpu":
            gpu.install()
        if args.mode == "gpu-fused":
            gpu.install_fused()
        from ..threshold import tfhe_gpu
        if params.N >= 1024:                       # the NTT kernels of zkprobe.cuda start at N = 1024
            gk = tfhe_gpu.prepare_keys(evk)
    pk = C.ProverKeys(pub, xp)
    if args.warmup:
        xs, _ = make_queries(w, 1, score_max)
        ctx = C.ChainContext(nonce=b"warm-up-nonce-0123456789", batch=1, binding=b"warm-up-binding-0123456789")
        cts, proof = C.prove_chain(pub, ctx, xs, xp=xp, keys=pk)
        fhe_only(pub, xs, pk, xp, gk)
    def emit(res):
        print(json.dumps(res), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(res) + "\n")

    for count in [int(x) for x in args.batches.split(",")]:
        try:
            res = run_one(pub, key, w, count, args.mode, reps=args.reps, numpy_verify=args.numpy_verify,
                          native_threads=tuple(int(x) for x in args.native_threads.split(",") if x != ""),
                          track_peak=args.peak, pk=pk, gk=gk)
            res.update(preset=tag, tag=args.tag, version=2)
        except Exception as exc:                      # e.g. out of GPU memory: report, keep going
            import traceback
            traceback.print_exc()
            res = {"version": 2, "mode": args.mode, "preset": tag, "batch": count, "tag": args.tag,
                   "error": repr(exc)[:400]}
            if args.mode != "cpu":
                import cupy as cp
                cp.get_default_memory_pool().free_all_blocks()
        emit(res)


if __name__ == "__main__":
    main()
