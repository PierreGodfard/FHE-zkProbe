#!/usr/bin/env bash
# Headline measurements of bench/SUMMARY.md, one after the other, on an idle GPU machine.
#
#   scripts/run_headline_bench.sh [OUT_DIR] [step ...]
#
# Run from the repository root on the GPU pod, after `sh zkprobe/native/build.sh`.
# OUT_DIR defaults to final_logs/bench.  Steps (default: all, in this order):
#   sanity chain deferred_gpu deferred_cpu simple_gpu simple_cpu linear sign
# and, on a machine without a GPU (the workstation rows of the plain zk-probe):
#   simple_local
# Optional control: chain_threads (see section 1 of bench/SUMMARY.md, CPU quota).
#
# Needs: cache/chain_<preset>_4096_0.npz (keys of the chain; created on first use, about a
# minute per parameter set) and data/activations/acts.npz (real activations, for `deferred_*`).
# Before and after every step the script records nvidia-smi (memory, utilisation, compute
# processes), /proc/loadavg and the container's CPU accounting (cgroup cpu.stat: a growing
# nr_throttled means the step hit the CPU quota) in OUT_DIR/steps.log.  Nothing runs in
# parallel.  The wrappers in bench/final_runs/ call the modules' own bench drivers; each
# says at its top what it changes (repetition counts, the grid) and why.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
OUT="${1:-$ROOT/final_logs/bench}"
[ $# -gt 0 ] && shift
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(sanity chain deferred_gpu deferred_cpu simple_gpu simple_cpu linear sign)
mkdir -p "$OUT"
PY="python3 -B"
MEM_GB="${MEM_GB:-72}"            # CuPy pool cap of the chain runs (the GPU is ours alone)

state() {
  {
    echo "--- $1 $(date -u +%H:%M:%S) loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
    if command -v nvidia-smi > /dev/null; then
      echo "    gpu: $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader)"
      echo "    gpu processes: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"
    fi
    [ -r /sys/fs/cgroup/cpu.stat ] && echo "    cgroup: $(grep -E 'usage_usec|nr_throttled|throttled_usec' /sys/fs/cgroup/cpu.stat | tr '\n' ' ')"
  } >> "$OUT/steps.log"
}

step() {                          # step <name> <command...>
  local name="$1"; shift
  state "before $name"
  echo "### $name: $*" | tee -a "$OUT/steps.log"
  local t0=$SECONDS
  bash -c "$*" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "    rc=$rc  $((SECONDS - t0)) s" | tee -a "$OUT/steps.log"
  state "after $name"
}

CHAIN="$PY bench/final_runs/chain_c_headline.py --d 4096 --mode gpu-fused --mem-gb $MEM_GB --cache cache --warmup --reps 7 --numpy-verify --native-threads 1 --out $OUT/chain_c.jsonl"

for s in "${STEPS[@]}"; do
  case "$s" in
    sanity)       # Part 3: honest accepted, one changed public output rejected, same run
      step sanity "$PY bench/final_runs/sanity_claims.py both --cache cache" ;;
    chain)        # (a) the complete one-bit chain, zkprobe/chain_c, d = 4096
      step chain_sec128_fast     "$CHAIN --preset sec128_fast --batches 1,4 --tag idle"
      step chain_sec128_fast_r2  "$CHAIN --preset sec128_fast --batches 8 --log-blowup 1 --tag idle_rate_half"
      step chain_sec128          "$CHAIN --preset sec128 --batches 1 --tag idle"
      step chain_demo            "$CHAIN --preset demo --batches 1,8 --tag idle" ;;
    chain_threads) # control: the first chain step again with the BLAS / OpenMP pools capped below the CPU quota
      step chain_sec128_fast_threads12 "OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12 ${CHAIN/chain_c.jsonl/chain_c_threads12.jsonl} --preset sec128_fast --batches 1,4 --tag idle_threads12" ;;
    deferred_gpu) # (b) deferred comparison, n = 3072, Bob on the GPU, key proof on the GPU
      step deferred_gpu "OPENBLAS_NUM_THREADS=12 $PY bench/final_runs/deferred_headline.py --gpu --n 3072 --threads 12 --reps 5 --out $OUT/deferred_gpu.json" ;;
    deferred_cpu) # (b) the same with Bob on the pod's CPUs (C helpers), key proof and key check on the CPU
      step deferred_cpu "OPENBLAS_NUM_THREADS=12 $PY bench/final_runs/deferred_headline.py --n 3072 --threads 12 --reps 5 --any-prompts 12 --out $OUT/deferred_cpu.json" ;;
    simple_gpu)   # (c) plain zk-probe, prover on the GPU
      step simple_gpu "$PY bench/final_runs/simple_probe_headline.py gpu --reps 21 --reps-tokens 50 --out $OUT/simple_probe_gpu.json" ;;
    simple_cpu)   # (c) plain zk-probe, numpy on one thread of the pod
      step simple_cpu "$PY bench/final_runs/simple_probe_headline.py numpy --reps 15 --reps-tokens 50 --out $OUT/simple_probe_pod_cpu.json" ;;
    simple_local) # (c) the same on the workstation (no GPU)
      step simple_local "$PY bench/final_runs/simple_probe_headline.py numpy --reps 15 --reps-tokens 50 --out $OUT/simple_probe_local.json" ;;
    linear)       # (d) the encrypted score alone, d = 4096, n = 2560
      step linear        "$PY bench/final_runs/linear_headline.py --d 4096 --n 2560 --reps 15 --reps-numpy 5 --out $OUT/linear.json"
      step linear_driver "$PY bench/bench_sign_params.py linear --n 2560 --d 4096 --batches 1,16 --reps 7 --mem-gib 12 --out $OUT/linear_driver.json" ;;
    sign)         # (e) homomorphic sign without proof, batches
      for preset in sec128_fast demo; do
        step "sign_$preset" "$PY bench/bench_sign_params.py sign --preset $preset --far 1024 --near-sigmas '' --ks-samples 0 --numpy-check 0 --batches 1,64,256,1024 --reps 5 --mem-gib 40 --out $OUT/sign_$preset.json"
      done ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "ALL STEPS DONE" | tee -a "$OUT/steps.log"
