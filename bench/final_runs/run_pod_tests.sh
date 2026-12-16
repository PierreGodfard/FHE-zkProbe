#!/usr/bin/env bash
# Test pass on the GPU pod (run from the repository root on the pod, after
# `sh zkprobe/native/build.sh`).  One line per test in $OUT/summary.tsv:
#   rc <TAB> seconds <TAB> command <TAB> last line of its output
# Full output of every test: $OUT/<n>.log.  Tests run one after the other; only
# the last step (scripts/run_all_tests.sh --fast) runs its files in parallel.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
OUT="${1:-$ROOT/final_logs/tests}"
mkdir -p "$OUT"
: > "$OUT/summary.tsv"
n=0
run() {
  n=$((n + 1))
  local log="$OUT/$(printf %02d $n).log" t0 t1 rc
  echo "### $*" > "$log"
  t0=$(date +%s.%N)
  timeout "${TEST_TIMEOUT:-900}" bash -c "$*" >> "$log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  printf '%s\t%.1f\t%s\t%s\n' "$rc" "$(awk -v a="$t0" -v b="$t1" 'BEGIN{print b-a}')" "$*" \
    "$(grep -v '^[[:space:]]*$' "$log" | tail -n 1 | cut -c1-160)" >> "$OUT/summary.tsv"
}
{ date -u; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; cat /proc/loadavg; } > "$OUT/start.txt"

# CUDA headers compiled for the host with g++ (no GPU needed)
run "g++ -std=c++14 -O2 tests/cuda/host_test.cpp -o $OUT/host_test && python3 -B tests/cuda/gen_vectors.py | $OUT/host_test"
run "g++ -std=c++14 -O2 tests/cuda/pcs_host_test.cpp -o $OUT/pcs_host_test && python3 -B tests/cuda/gen_pcs_vectors.py | $OUT/pcs_host_test"
run "python3 -B tests/cuda/fri_host.py"
run "python3 -B tests/cuda/sc_host.py"
run "python3 -B tests/cuda/lwe_boot_host.py"
# GPU kernels
for t in tests/cuda/test_reference.py tests/cuda/test_kernels_gpu.py tests/cuda/test_pcs_gpu.py \
         tests/cuda/test_fri_kernels_gpu.py tests/cuda/test_sc_kernels_gpu.py; do
  run "python3 -B -W ignore $t"
done
# tests with a GPU path, or skipped on the numpy-only machine
run "python3 -B -W ignore tests/test_gpu.py"
run "python3 -B -W ignore tests/test_tfhe_gpu.py"
run "python3 -B -W ignore tests/test_basefold.py"
run "python3 -B -W ignore tests/test_pbsproof_c.py --gpu TestGpu"
run "python3 -B -W ignore tests/test_chain_c.py --gpu TestGpu"
run "python3 -B -W ignore tests/test_deferred.py"
run "python3 -B -W ignore tests/test_deferred_proof.py"
run "python3 -B -W ignore tests/test_deferred_e2e.py"
run "python3 -B -W ignore tests/test_deferred_keyproof.py"
run "python3 -B -W ignore tests/test_simple_probe.py"
run "python3 -B -W ignore tests/test_hardening.py"
run "python3 -B -W ignore tests/test_native.py"
run "python3 -B -W ignore tests/test_lwe_boot.py"
for t in tests/test_review_fixes_*.py; do
  run "python3 -B -W ignore $t"
done
# the whole fast suite, once
mkdir -p "$OUT/fast"
run "TMPDIR=$OUT/fast TEST_TIMEOUT=900 scripts/run_all_tests.sh --fast"
{ date -u; nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader; cat /proc/loadavg; } > "$OUT/end.txt"
echo DONE >> "$OUT/summary.tsv"
