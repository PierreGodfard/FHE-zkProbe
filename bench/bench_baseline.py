#!/usr/bin/env python3
"""Baselines for the cost table: the probe with no cryptography, and the model's own forward pass.

Two parts, each runnable on its own:

  probe   The unprotected probe, score = <w, x> + bias compared with a threshold, i.e. what an operator would
          run if nobody had to be convinced of anything.  PyTorch on the GPU (activations and weights already
          on the GPU), in float16, bfloat16 (the dtype Gemma 2 emits), float32, and the exact 8-bit integer
          function the cryptographic designs compute (int8 activations and weights, int32 accumulation).
          One decision alone (with a host synchronisation: the bit is copied to the host), batches of
          256 / 4096 / 65536 decisions, and the "any token" rule (one score per token, OR over 100 tokens).
          Plus NumPy on one CPU core for reference.
  model   Gemma 2 9B (bfloat16) prefill on data/prompts.jsonl, batch 1 / 8 / 32, without a hook, with a
          forward hook capturing the layer-20 residual stream, and with that hook also applying the probe.

Usage (on a machine with a CUDA GPU and torch; the model part also needs transformers + accelerate):

  python3 bench/bench_baseline.py probe --out bench/baseline_probe.json
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 bench/bench_baseline.py numpy --out bench/baseline_numpy.json
  HF_HOME=/path/to/hf/cache python3 bench/bench_baseline.py model --out bench/baseline_model.json

Timing: wall clock (time.perf_counter) around work that ends with a device synchronisation or a copy of the
decision bits to the host; one untimed warm-up of the same size first; every figure is a median over
--reps (default 7) repetitions.  nvidia-smi is read before each timed block and recorded in the output, so
contention by other GPU users is visible.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return {"gpu": out, "compute_apps": procs.splitlines()}
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}


def wait_idle(max_wait_s):
    """Wait (up to max_wait_s) until nvidia-smi reports <= 5 % utilisation on 3 reads 1 s apart.
    Returns (idle_reached, seconds_waited).  Our own process is idle while this runs."""
    t0 = time.time()
    while True:
        ok = True
        for _ in range(3):
            try:
                u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
                ok = ok and int(u) <= 5
            except Exception:
                return False, time.time() - t0
            if not ok:
                break
            time.sleep(1)
        if ok or time.time() - t0 > max_wait_s:
            return ok, time.time() - t0
        time.sleep(5)


def med(xs):
    return statistics.median(xs)


# ----------------------------------------------------------------------------- part 1: probe on the GPU
def bench_probe_gpu(args):
    import torch
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    dev = "cuda"
    torch.manual_seed(0)
    sync = torch.cuda.synchronize
    reps = args.reps
    rows = []
    states = []

    def timed(fn, n_calls):
        """Median over reps of (time of n_calls back-to-back calls) / n_calls, after one warm-up call."""
        fn()
        sync()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n_calls):
                fn()
            sync()
            ts.append((time.perf_counter() - t0) / n_calls)
        return med(ts), min(ts)

    for d in args.dims:
        for dt_name in ["float16", "bfloat16", "float32", "int8"]:
            idle, waited = wait_idle(args.wait_idle)
            states.append({"block": f"d={d} {dt_name}", "idle_before": idle, "waited_s": waited, **gpu_state(),
                           "t": time.time()})
            if dt_name == "int8":
                w = torch.randint(-127, 128, (d,), device=dev, dtype=torch.int8)
                w32 = w.to(torch.int32)
                # torch._int_mm needs an (k, n) matrix with n >= 8 (multiple of 8): pad w with 7 zero columns
                W8 = torch.zeros((d, 8), device=dev, dtype=torch.int8)
                W8[:, 0] = w
                thr = 1000
                make_x = lambda shape: torch.randint(-127, 128, shape, device=dev, dtype=torch.int8)
            else:
                dt = getattr(torch, dt_name)
                w = (torch.randn(d, device=dev) / d ** 0.5).to(dt)
                thr = 0.1
                make_x = lambda shape, dt=dt: torch.randn(shape, device=dev).to(dt)

            # (a) one decision alone: x already on the GPU, bit copied to the host (.item() synchronises)
            x = make_x((d,))
            if dt_name == "int8":
                one = lambda: bool(((x.to(torch.int32) * w32).sum() > thr).item())
            else:
                one = lambda: bool((torch.dot(x, w) > thr).item())
            m, mn = timed(one, args.single_calls)
            rows.append({"part": "probe", "d": d, "dtype": dt_name, "mode": "one decision", "batch": 1,
                         "s_per_decision_median": m, "s_per_decision_min": mn, "calls_per_rep": args.single_calls})

            # (b) batches: one matrix-vector product, bits copied to the host as a bool array
            for B in args.batches:
                X = make_x((B, d))
                if dt_name == "int8":
                    def batch(X=X):
                        s = torch._int_mm(X, W8)[:, 0]
                        return (s > thr).cpu()
                    # exactness check of the integer path against int64 on the host, once
                    if B <= 4096:
                        ref = (X.cpu().to(torch.int64) @ w.cpu().to(torch.int64))
                        assert torch.equal(torch._int_mm(X, W8)[:, 0].cpu().to(torch.int64), ref)
                else:
                    def batch(X=X):
                        return ((X @ w) > thr).cpu()
                m, mn = timed(batch, 1)
                rows.append({"part": "probe", "d": d, "dtype": dt_name, "mode": "batch", "batch": B,
                             "s_per_batch_median": m, "s_per_decision_median": m / B, "s_per_decision_min": mn / B})
                del X

            # (c) any-token rule: one score per token, OR over T tokens, one bit per prompt
            T = args.tokens
            for P in args.prompt_batches:
                X = make_x((P, T, d))
                if dt_name == "int8":
                    def anytok(X=X, P=P):
                        s = torch._int_mm(X.view(P * T, d), W8)[:, 0].view(P, T)
                        return (s > thr).any(dim=1).cpu()
                else:
                    def anytok(X=X):
                        return ((X @ w) > thr).any(dim=1).cpu()
                m, mn = timed(anytok, 1 if P > 1 else args.single_calls)
                rows.append({"part": "probe", "d": d, "dtype": dt_name, "mode": f"any token ({T} tokens)",
                             "batch": P, "s_per_batch_median": m, "s_per_decision_median": m / P,
                             "s_per_decision_min": mn / P})
                del X
            torch.cuda.empty_cache()
            states[-1]["after"] = gpu_state()
    return rows, states


# ----------------------------------------------------------------------------- part 1b: NumPy on one core
def bench_probe_numpy(args):
    import numpy as np
    rng = np.random.default_rng(0)
    rows = []
    reps = args.reps

    def timed(fn, n_calls):
        fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(n_calls):
                fn()
            ts.append((time.perf_counter() - t0) / n_calls)
        return med(ts), min(ts)

    for d in args.dims:
        for dt_name in ["float32", "int8"]:
            if dt_name == "int8":
                w = rng.integers(-127, 128, d).astype(np.int8)
                w32 = w.astype(np.int32)
                thr = 1000
                make_x = lambda shape: rng.integers(-127, 128, shape).astype(np.int8)
            else:
                w = (rng.standard_normal(d) / d ** 0.5).astype(np.float32)
                thr = 0.1
                make_x = lambda shape: rng.standard_normal(shape).astype(np.float32)
            x = make_x((d,))
            if dt_name == "int8":
                one = lambda: bool(np.dot(x.astype(np.int32), w32) > thr)
            else:
                one = lambda: bool(np.dot(x, w) > thr)
            m, mn = timed(one, args.single_calls)
            rows.append({"part": "probe_numpy", "d": d, "dtype": dt_name, "mode": "one decision", "batch": 1,
                         "s_per_decision_median": m, "s_per_decision_min": mn})
            for B in args.batches:
                X = make_x((B, d))
                if dt_name == "int8":
                    batch = lambda X=X: (X.astype(np.int32) @ w32) > thr
                else:
                    batch = lambda X=X: (X @ w) > thr
                m, mn = timed(batch, 1)
                rows.append({"part": "probe_numpy", "d": d, "dtype": dt_name, "mode": "batch", "batch": B,
                             "s_per_batch_median": m, "s_per_decision_median": m / B, "s_per_decision_min": mn / B})
    return rows


# ----------------------------------------------------------------------------- part 2: the model
def bench_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    meta = json.load(open(os.path.join(ROOT, "data", "probe", "probe_meta.json")))
    layer = meta["layer"]
    rows_in = [json.loads(l) for l in open(os.path.join(ROOT, "data", "prompts.jsonl")) if l.strip()]
    texts = [r["text"] for r in rows_in]
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cuda"})
    model.eval()
    load_s = time.perf_counter() - t_load
    attn_impl = getattr(model.config, "_attn_implementation", None)
    d = model.config.hidden_size
    w = (torch.randn(d, device="cuda") / d ** 0.5).to(torch.bfloat16)
    sync = torch.cuda.synchronize
    out_rows, states = [], []

    grabbed = {}

    def hook_capture(_m, _inp, out):
        grabbed["x"] = (out[0] if isinstance(out, tuple) else out).detach()

    def hook_probe(_m, _inp, out):
        x = (out[0] if isinstance(out, tuple) else out).detach()
        grabbed["bits"] = ((x @ w) > 0.1)  # one score per token; masked OR done below

    for bs in args.model_batches:
        n_full = len(texts) // bs
        batches = []
        for i in range(n_full):
            enc = tok(texts[i * bs:(i + 1) * bs], return_tensors="pt", padding=True, add_special_tokens=True)
            batches.append({k: v.to("cuda") for k, v in enc.items()})
        n_prompts = n_full * bs
        n_tokens = int(sum(int(b["attention_mask"].sum()) for b in batches))
        n_padded = int(sum(b["input_ids"].numel() for b in batches))
        for variant in ["no hook", "hook: capture layer 20", "hook: capture + probe (any token)"]:
            h = None
            if variant.startswith("hook: capture +"):
                h = model.model.layers[layer].register_forward_hook(hook_probe)
            elif variant.startswith("hook"):
                h = model.model.layers[layer].register_forward_hook(hook_capture)

            def one_pass():
                res = []
                with torch.inference_mode():
                    for b in batches:
                        model(**b, use_cache=False, logits_to_keep=1)
                        if "bits" in grabbed:
                            bits = grabbed.pop("bits") & b["attention_mask"].bool()
                            res.append(bits[:, 1:].any(dim=1).cpu())  # skip <bos>
                        elif "x" in grabbed:
                            grabbed.pop("x")
                sync()
                return res

            idle, waited = wait_idle(args.wait_idle)
            states.append({"block": f"model bs={bs} {variant}", "idle_before": idle, "waited_s": waited,
                           **gpu_state(), "t": time.time()})
            one_pass()  # warm-up
            ts = []
            for _ in range(args.reps):
                t0 = time.perf_counter()
                one_pass()
                ts.append(time.perf_counter() - t0)
            if h is not None:
                h.remove()
            m = med(ts)
            out_rows.append({"part": "model", "batch": bs, "variant": variant, "prompts_per_pass": n_prompts,
                             "tokens_per_pass": n_tokens, "padded_tokens_per_pass": n_padded,
                             "s_per_pass_median": m, "s_per_pass_min": min(ts),
                             "s_per_prompt_median": m / n_prompts, "s_per_token_median": m / n_tokens,
                             "reps": args.reps})
            print(json.dumps(out_rows[-1]), flush=True)
    info = {"model": args.model, "layer": layer, "attn_implementation": attn_impl, "load_s": load_s,
            "transformers": transformers.__version__, "max_memory_allocated_GiB":
            torch.cuda.max_memory_allocated() / 2 ** 30}
    return out_rows, states, info


def env_info():
    info = {"python": platform.python_version(), "machine": platform.machine(), "node_cpu": platform.processor()}
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        info["cpu_model"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["probe", "numpy", "model"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--dims", type=int, nargs="+", default=[4096, 3584])
    ap.add_argument("--batches", type=int, nargs="+", default=[256, 4096, 65536])
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--prompt-batches", type=int, nargs="+", default=[1, 32, 256])
    ap.add_argument("--single-calls", type=int, default=1000, help="back-to-back single decisions per repetition")
    ap.add_argument("--wait-idle", type=float, default=600,
                    help="before each timed GPU block, wait up to this many seconds for an idle GPU")
    ap.add_argument("--model", default="unsloth/gemma-2-9b")
    ap.add_argument("--model-batches", type=int, nargs="+", default=[1, 8, 32])
    args = ap.parse_args()
    res = {"part": args.part, "argv": sys.argv, "env": env_info(), "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
    if args.part == "probe":
        res["rows"], res["gpu_states"] = bench_probe_gpu(args)
    elif args.part == "numpy":
        res["threads_env"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        if hasattr(os, "sched_getaffinity"):
            res["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        res["rows"] = bench_probe_numpy(args)
    else:
        res["rows"], res["gpu_states"], res["model_info"] = bench_model(args)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for r in res["rows"]:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
