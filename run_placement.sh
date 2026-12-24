#!/usr/bin/env bash
set -euo pipefail
placement_repo="$(cd "$(dirname "$0")" && pwd)"
cd "$placement_repo"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -c 0
export PLACEMENT_DATA="$(realpath -m "${PLACEMENT_DATA:-../PAR}")"
export PLACEMENT_OUT="$(realpath -m "${PLACEMENT_OUT:-../baseline_runs/placement}")"
placement_python="${PLACEMENT_PYTHON:-$PLACEMENT_DATA/.venv/bin/python}"
mkdir -p "$PLACEMENT_OUT"
setsid "$placement_python" -u placement_queue.py "$@" >>"$PLACEMENT_OUT/queue.log" 2>&1 </dev/null &
pid=$!
watch_path="$PLACEMENT_OUT/.."
if [[ "${1:-}" == --scope && "${2:-}" == reviewer33 ]]; then
    watch_path="$PLACEMENT_OUT"
fi
echo "$pid"
setsid "$placement_python" placement_watch.py "$pid" "$watch_path" >>"$PLACEMENT_OUT/watch.log" 2>&1 </dev/null &
wait "$pid"
