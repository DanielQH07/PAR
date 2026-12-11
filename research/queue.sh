#!/bin/bash
# GPU worker with a daily time window. Usage: GPU=0 bash research/queue.sh research/jobs.txt
# - Runs jobs only between WIN_START and WIN_END (default 07:30-16:00, local time), every day.
# - A job starts only if now + EST_MIN <= WIN_END; otherwise the worker sleeps until the next WIN_START.
# - At WIN_END a running job is killed (partial output deleted) and stays pending for the next window.
# - Watchdog as src/job.sh: kill + retry once if the log is silent for STALL_S s or the fold exceeds FOLD_TIMEOUT.
# - Done marker = runs/lodo/TAG/FOLD/metrics.json. Several workers (one per GPU) may share a job file (flock claim).
# - Stop gracefully: touch research/STOP (the worker exits before starting the next job).
# - '{fold}' in the job args is replaced by the fold (per-fold CSV / tau json paths).
# - Resource caps for shared servers (all optional):
#     WIN_START=WIN_END=always  run at any hour (no daily window)
#     CPU_SET=0-5               pin the job to these cores (taskset), e.g. 30% of the machine
#     THREADS=2                 OMP/MKL threads per process (default 2)
#     EXTRA_ARGS="--workers 3"  appended to every train.py call (applied last, so it overrides the job line)
#     MIN_FREE_GB=3             stop before a job if the disk holding runs/ has less free space
cd "$(dirname "$0")/.."
JOBS=${1:?job file}
GPU=${GPU:-0}
PY=${PY:-.venv/bin/python}
WIN_START=${WIN_START:-07:30}
WIN_END=${WIN_END:-16:00}
STALL_S=${STALL_S:-720}
FOLD_TIMEOUT_S=${FOLD_TIMEOUT_S:-5400}
THREADS=${THREADS:-2}
MIN_FREE_GB=${MIN_FREE_GB:-3}
EXTRA_ARGS=${EXTRA_ARGS:-}
PIN=""; [ -n "$CPU_SET" ] && PIN="taskset -c $CPU_SET"
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p logs/tct research/claims runs/lodo
QLOG=logs/tct/queue_gpu$GPU.log
say() { echo "$(date '+%F %T') [gpu$GPU] $*" | tee -a "$QLOG"; }
epoch_at() { date -d "$(date +%F) $1" +%s; }

always_on() { [ "$WIN_START" = always ] || [ "$WIN_START" = "$WIN_END" ]; }
past_window_end() { ! always_on && [ $(date +%s) -ge $(epoch_at $WIN_END) ]; }

wait_for_window() {  # $1 = minutes the job needs
  while true; do
    [ -e research/STOP ] && { say "STOP file found, exiting"; exit 0; }
    always_on && return
    now=$(date +%s); s=$(epoch_at $WIN_START); e=$(epoch_at $WIN_END)
    if [ $now -ge $s ] && [ $((now + $1 * 60)) -le $e ]; then return; fi
    if [ $now -lt $s ]; then next=$s; else next=$((s + 86400)); fi
    say "outside window (job needs $1 min); sleeping until $(date -d @$next '+%F %T')"
    sleep $((next - now))
  done
}

run_job() {  # tag fold keep args
  local tag=$1 fold=$2 keep=$3 args=$4 out=runs/lodo/$1/$2 log=logs/tct/$1.$2.log
  for attempt in 1 2; do
    rm -rf "$out"
    [ -s "$log" ] && cp "$log" "$log.prev"   # keep the log of an earlier failed/killed attempt
    mkdir -p runs/lodo/$tag
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=src $PIN $PY src/train.py \
      --train-csv ann/train/gt.csv --val-csv ann/val/gt.csv --image-root images \
      --output-dir "$out" --held-out-domain "$fold" ${args//\{fold\}/$fold} $EXTRA_ARGS > "$log" 2>&1 &
    pid=$!; start=$(date +%s); reason=""
    while kill -0 $pid 2>/dev/null; do
      sleep 20
      now=$(date +%s); last=$(stat -c %Y "$log")
      if past_window_end; then reason="window end"; break; fi
      if [ $((now - last)) -gt $STALL_S ]; then reason="log stalled $((now - last)) s"; break; fi
      if [ $((now - start)) -gt $FOLD_TIMEOUT_S ]; then reason="over $FOLD_TIMEOUT_S s"; break; fi
    done
    if [ -n "$reason" ]; then
      pkill -TERM -P $pid 2>/dev/null; kill -TERM $pid 2>/dev/null; sleep 10
      pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null
      say "$tag/$fold killed ($reason, attempt $attempt)"
      rm -rf "$out"
      [ "$reason" = "window end" ] && return 2
      continue
    fi
    wait $pid; rc=$?
    if [ $rc -eq 0 ] && [ -e "$out/metrics.json" ]; then
      [ "$keep" = 1 ] || rm -f "$out"/*.pth
      say "$tag/$fold done in $(( $(date +%s) - start )) s"
      return 0
    fi
    say "$tag/$fold failed (exit $rc, attempt $attempt)"
  done
  touch "research/claims/$tag.$fold.failed"
  return 1
}

say "worker start, jobs=$JOBS window=$WIN_START-$WIN_END"
while true; do
  [ -e research/STOP ] && { say "STOP file found, exiting"; exit 0; }
  job=""
  exec 9>research/claims/.lock; flock 9
  while IFS=$'\t' read -r tag fold est keep args; do
    [ -z "$tag" ] || [ "${tag:0:1}" = "#" ] && continue
    c=research/claims/$tag.$fold
    [ -e runs/lodo/$tag/$fold/metrics.json ] || [ -e $c.claimed ] || [ -e $c.failed ] && continue
    echo $GPU > $c.claimed; job="$tag"$'\t'"$fold"$'\t'"$est"$'\t'"$keep"$'\t'"$args"; break
  done < "$JOBS"
  flock -u 9
  [ -z "$job" ] && { say "no pending jobs, exiting"; exit 0; }
  IFS=$'\t' read -r tag fold est keep args <<< "$job"
  free_gb=$(df -BG --output=avail runs 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ -n "$free_gb" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    rm -f research/claims/$tag.$fold.claimed; say "only ${free_gb} GB free (< $MIN_FREE_GB), exiting"; exit 1
  fi
  wait_for_window "$est"
  say "start $tag/$fold"
  run_job "$tag" "$fold" "$keep" "$args"
  rm -f research/claims/$tag.$fold.claimed
done
