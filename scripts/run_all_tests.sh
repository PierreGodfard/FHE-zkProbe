#!/usr/bin/env bash
# Run every test file in parallel and print one PASS/FAIL line per file, then the
# host-side checks of the CUDA code (g++ and Python only, no GPU needed).
#   scripts/run_all_tests.sh            # all tests
#   scripts/run_all_tests.sh --fast     # skip the slow bootstrap tests (tests/test_threshold.py)
# Tests that need a GPU (tests/cuda/test_*_gpu.py, the --gpu options) are not run here.
# Exit status 0 iff every file and every host check passed.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
LOG="$(mktemp -d "${TMPDIR:-/tmp}/zkprobe-tests-XXXXXX")"
FAST=0; [ "${1:-}" = "--fast" ] && FAST=1
pids=(); names=()
for t in tests/test_*.py tests/cuda/test_reference.py; do
  [ -f "$t" ] || continue
  if [ $FAST = 1 ] && [[ "$t" == *threshold* ]]; then continue; fi
  name="$(echo "$t" | tr '/' '_')"
  ( timeout "${TEST_TIMEOUT:-900}" python3 -B -W ignore "$t" > "$LOG/$name.log" 2>&1; echo $? > "$LOG/$name.rc" ) &
  pids+=($!); names+=("$t")
done
wait
fail=0
for t in "${names[@]}"; do
  name="$(echo "$t" | tr '/' '_')"
  rc="$(cat "$LOG/$name.rc" 2>/dev/null || echo 99)"
  last="$(tail -n 1 "$LOG/$name.log" | cut -c1-110)"
  if [ "$rc" = 0 ]; then echo "PASS  $t   | $last"; else echo "FAIL($rc)  $t   | $last"; fail=1; fi
done

host_check() {   # host_check <label> <command>
  if bash -c "$2" > "$LOG/host_$1.log" 2>&1; then
    echo "PASS  host check $1   | $(tail -n 1 "$LOG/host_$1.log" | cut -c1-100)"
  else
    echo "FAIL  host check $1   | $(tail -n 1 "$LOG/host_$1.log" | cut -c1-100)"; fail=1
  fi
}
if command -v g++ > /dev/null; then
  host_check arithmetic "g++ -std=c++14 -O2 tests/cuda/host_test.cpp -o '$LOG/host_test' && python3 -B tests/cuda/gen_vectors.py | '$LOG/host_test'"
  host_check pcs "g++ -std=c++14 -O2 tests/cuda/pcs_host_test.cpp -o '$LOG/pcs_host_test' && python3 -B tests/cuda/gen_pcs_vectors.py | '$LOG/pcs_host_test'"
  host_check fri "python3 -B tests/cuda/fri_host.py"
  host_check sumcheck "python3 -B tests/cuda/sc_host.py"
  host_check lwe_boot "python3 -B tests/cuda/lwe_boot_host.py"
else
  echo "SKIP  host checks of the CUDA code (no g++)"
fi
echo "logs: $LOG"
exit $fail
