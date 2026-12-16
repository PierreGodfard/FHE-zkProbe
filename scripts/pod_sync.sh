#!/usr/bin/env bash
# Copy this repository to a remote GPU machine over ssh and run commands there.
#
#   scripts/pod_sync.sh <host> <port> push              # copy the code (without data/activations, .git, caches)
#   scripts/pod_sync.sh <host> <port> setup             # install numpy and CuPy (CUDA 12) with pip
#   scripts/pod_sync.sh <host> <port> run "<command>"   # run a command in the remote copy (PYTHONPATH set)
#   scripts/pod_sync.sh <host> <port> pull <path>       # copy a file or folder of the remote copy back
#
# Environment:
#   REMOTE_USER  ssh user (default: root)
#   REMOTE_DIR   directory of the remote copy (default: zkprobe, relative to the remote home)
#   SSH_OPTS     extra ssh options (e.g. "-i ~/.ssh/id_ed25519")
#
# After a push, rebuild the C helpers on the remote machine (the push copies no binaries):
#   scripts/pod_sync.sh <host> <port> run "sh zkprobe/native/build.sh"
set -euo pipefail
if [ $# -lt 3 ]; then
  sed -n '2,15p' "$0" >&2
  exit 2
fi
HOST="$1"; PORT="$2"; ACTION="$3"; shift 3
REMOTE_USER="${REMOTE_USER:-root}"
REMOTE_DIR="${REMOTE_DIR:-zkprobe}"
# shellcheck disable=SC2086
SSH="ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 ${SSH_OPTS:-} -p ${PORT} ${REMOTE_USER}@${HOST}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
case "$ACTION" in
  push)
    tar -C "$ROOT" --exclude=.git --exclude=.claude --exclude='data/activations/acts.npz' \
        --exclude='__pycache__' --exclude='*.so' --exclude='*.o' -czf - . \
      | $SSH "mkdir -p '$REMOTE_DIR' && tar -C '$REMOTE_DIR' -xzf -"
    ;;
  setup)
    $SSH 'python3 -m pip install -q numpy cupy-cuda12x 2>&1 | tail -3; python3 -c "import cupy; print(\"cupy\", cupy.__version__, cupy.cuda.runtime.getDeviceProperties(0)[\"name\"].decode())"'
    ;;
  run)
    $SSH "cd '$REMOTE_DIR' && export PYTHONPATH=\"\$PWD\" && $1"
    ;;
  pull)
    $SSH "tar -C '$REMOTE_DIR' -czf - '$1'" | tar -C "$ROOT" -xzf -
    ;;
  *) echo "unknown action $ACTION (push | setup | run | pull)" >&2; exit 2 ;;
esac
