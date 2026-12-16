"""A100 comparison. Run from the repository root, e.g.

    python bench/bench_lwe_boot.py ring lwe1024 lwe2048 reduced batch8 positive

Each named run updates its section of the JSON. The plain benchmarks simulate
BSK streaming by sampling fresh GSW rows from secrets directly on the GPU.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import bench_sign_params as common
from zkprobe.threshold import lwe_boot as plain, lwe_boot_gpu as gpu, tfhe, tfhe_gpu
from zkprobe.cuda.lwe_boot_kernels import layout

BOUND = 4096 * 127 * 128
INPUT_NOISE = 3.2 * 8192
POOL_CAP = 58_000_000_000  # decimal bytes, leave room for CUDA context and library workspaces
SEED = 128
WARMUP = 5
STEPS = 21


def ring():
    data = {}
    for name in ("sec128_fast", "sec128_lean"):
        with tempfile.NamedTemporaryFile() as f:
            subprocess.run([sys.executable, "bench/bench_sign_params.py", "sign", "--preset", name,
                            "--out", f.name, "--far", "1024", "--near-sigmas", "", "--ks-samples",
                            "0", "--numpy-check", "0", "--batches", "1,64,1024", "--reps", "3",
                            "--mem-gib", "30"], check=True)
            data[name] = json.load(f)
    return data


def size_limit(p, pool):
    """Upper bound ignoring RNG scratch, alignment and minor allocations."""
    d, limbs, _ = layout(p)
    fixed = 8 * (d*d*p.bsk_levels*limbs + p.rows*p.width)
    per_input = 8 * (p.n_s + p.T*(p.width + d*(p.bsk_levels + limbs)))
    return (POOL_CAP - pool.used_bytes() - fixed) // per_input


def steps(p, key, a, b, batch, pool):
    pool.free_all_blocks()
    source = gpu.BenchmarkMatrices(key, SEED + 1)
    rotation = gpu.Rotation(a[:batch], b[:batch], p)
    for i in range(WARMUP):
        rotation.step(i, source)
    common.sync()
    durations = []
    for i in range(WARMUP, WARMUP + STEPS):
        start = time.perf_counter()
        rotation.step(i, source)
        common.sync()
        durations.append(time.perf_counter() - start)
    median = float(np.median(durations))
    common.log("batch", batch, "step ms", median*1e3, "projected s/bit", median*p.n_s/batch,
               "pool GB", pool.total_bytes()/1e9)
    return dict(batch=batch, warmup=WARMUP, step_s=durations, median_s=median,
                rotation_projected_s=median*p.n_s, projected_s_per_bit=median*p.n_s/batch,
                pool_total_bytes=pool.total_bytes())


def counts(p):
    """Unpadded digit and product counts and a pbsproof_c-style padded layout."""
    d, limbs, bits = layout(p)
    wp = 1 << (p.width - 1).bit_length()
    lp = 1 << (p.bsk_levels - 1).bit_length()
    digits = p.n_s * p.T * p.rows
    padded = dict(D=p.n_s*p.T*wp*lp, ACC=2*p.n_s*p.T*wp,
                  MONO=2*p.n_s*p.T, MULT=2 << p.bsk_base_log2)
    return dict(bsk_bytes=8*p.n_s*p.rows*p.width, bsk_bodies_bytes=8*p.n_s*p.rows,
                output_bytes=8*p.width, multiplications=digits*p.width, digits=digits,
                witness_blocks=padded, witness_entries=1 << (sum(padded.values())-1).bit_length(),
                gemm_width=d, limbs=limbs, limb_bits=bits)


def ring_counts(p):
    from zkprobe.pbsproof_c import Geometry
    g = Geometry(p, 1)
    L, N = p.bsk_levels, p.N
    slots = p.n_s*N
    # GPU implementation: butterflies, forward twists, inverse untwist
    # and scaling, and high-limb recombination in the modular row sums.
    other = (L+1)*(N.bit_length()-1) + 2*L + 4 + 2
    return dict(bsk_bytes=32*slots*L, bsk_bodies_bytes=16*slots*L,
                output_bytes=8*(N+1), key_products=4*slots*L,
                multiplications=slots*(4*L + other), witness_entries=1 << g.k1,
                witness_blocks={name: 1 << k for name, (_, k) in g.blocks.items()})


def positive_check():
    """The seeded lwe2048 batch of eight draws all negatives. Check the other sign too."""
    import cupy as cp
    cp.get_default_memory_pool().set_limit(size=POOL_CAP)
    p = plain.PRESETS["lwe2048"]
    rng = np.random.default_rng(SEED)
    secret = rng.integers(-1, 2, p.n, dtype=np.int8)
    key, evk = plain.keygen_front(secret, p, rng)
    score = BOUND // 2
    cts, _ = common.encrypt_scores(secret, [score], p, rng, INPUT_NOISE)
    out = gpu.eval_sign_gpu(cts[0], evk, p, BOUND, gpu.BenchmarkMatrices(key, SEED + 3))
    bit = tfhe.decrypt_bit(key, out)
    if bit != 1:
        raise AssertionError("wrong positive sign")
    return dict(preset="lwe2048", score=score, phase=tfhe.decrypt_phase(key, out), bit=bit)


def run(name, batch8=False):
    import cupy as cp
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=POOL_CAP)
    pool.free_all_blocks()
    reduced = name == "reduced"
    p = replace(plain.PRESETS["lwe1024"], N=256, n_acc=256) if reduced else plain.PRESETS[name]
    result = dict(params=asdict(p), machine=common.machine(), counts=counts(p),
                  score_max=BOUND, input_noise_std=INPUT_NOISE, seed=SEED, pool_cap_bytes=POOL_CAP,
                  bsk_mode="fresh GPU GSW generation per step from secrets, included")
    rng = np.random.default_rng(SEED)
    secret = rng.integers(-1, 2, p.n, dtype=np.int8)
    key, evk = plain.keygen_front(secret, p, rng)
    gk = gpu.GpuEvalKeys(evk)
    result["model"] = plain.noise_model(p, score_max=BOUND, input_noise_std=INPUT_NOISE,
                                        hamming_weight=int(key.s_small.sum()))
    limit = size_limit(p, pool)
    count = 128 if reduced else limit
    scores = rng.integers(BOUND//4, 3*BOUND//4, count) * rng.choice([-1, 1], count)
    cts, _ = common.encrypt_scores(secret, scores, p, rng, INPUT_NOISE)
    common.sync()
    result.update(common.other_gpu_load())
    common.log(name, "before timing", result.get("gpu_util_percent_before"), "%", "limit", limit)
    a, b = tfhe_gpu.prepare_small_batch(cts, evk, gk, p, BOUND)
    if batch8:
        steps(p, key, a, b, 8, pool)
    elif not reduced:
        result["batch_upper_bound"] = limit
        result["batches"] = [steps(p, key, a, b, batch, pool) for batch in (1, 8)]
        for batch in range(limit, 8, -1):
            try:
                result["batches"].append(steps(p, key, a, b, batch, pool))
                break
            except cp.cuda.memory.OutOfMemoryError:
                common.log("pool limit at batch", batch)
        else:
            raise RuntimeError("no large batch fits")
    else:
        steps(p, key, a, b, count, pool)  # compile and warm up
    batch = 8 if batch8 else (count if reduced else 1)
    pool.free_all_blocks()
    source = gpu.BenchmarkMatrices(key, SEED + 2)
    common.sync()
    start = time.perf_counter()
    outs = gpu.eval_sign_batch_gpu(cts[:batch], evk, p, BOUND, source, gk)
    common.sync()
    elapsed = time.perf_counter() - start
    predicted = common.small_phases(key, a[:batch], b[:batch], p.T) < p.T
    phases = [tfhe.decrypt_phase(key, o) for o in outs]
    bits = np.array([v > 0 for v in phases])
    noise = np.array([v - (p.out_value if sign else -p.out_value)
                      for v, sign in zip(phases, predicted)], float)
    result["complete"] = dict(batch=batch, wall_s=elapsed, pool_total_bytes=pool.total_bytes(),
                              wrong_bits=int(sum(bits != (scores[:batch] >= 0))),
                              switched_disagreements=int(sum(bits != predicted)),
                              positive_bits=int(bits.sum()), first_score=int(scores[0]),
                              first_phase=phases[0], first_bit=int(bits[0]),
                              max_abs_noise=float(abs(noise).max()),
                              rms_noise=float(np.sqrt(np.mean(noise**2))))
    common.log(name, result["complete"])
    if result["complete"]["wrong_bits"] or result["complete"]["switched_disagreements"]:
        raise AssertionError("wrong decrypted bit")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=["ring", "reduced", "batch8", "positive", *plain.PRESETS])
    parser.add_argument("--out", type=Path, default=Path("bench/lwe_vs_rlwe.json"))
    args = parser.parse_args()
    data = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name in args.runs:
        subprocess.run(["nvidia-smi"], check=True)
        if name == "batch8":
            data[name] = {preset: run(preset, batch8=True) for preset in plain.PRESETS}
        elif name == "positive":
            data[name] = positive_check()
        else:
            data[name] = ring() if name == "ring" else run(name)
        data["device"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True).strip()
        for preset, entry in data.get("ring", {}).items():
            entry["counts"] = ring_counts(common.sp.sign_preset(preset))
        args.out.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
