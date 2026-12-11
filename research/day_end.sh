#!/bin/bash
# Stop all TCT GPU work at END (default today 16:00): touch STOP, kill the queue worker and any queue train.py.
cd "$(dirname "$0")/.."
END=${END:-16:00}
t=$(date -d "$(date +%F) $END" +%s); now=$(date +%s)
[ $t -gt $now ] && sleep $((t - now + 45))
touch research/STOP
pkill -TERM -f "research/queue.sh" 2>/dev/null
pkill -TERM -f "src/train.py .*--output-dir runs/lodo/(G[1-4]_|L1_|BENCH_)" 2>/dev/null; sleep 10
pkill -KILL -f "src/train.py .*--output-dir runs/lodo/(G[1-4]_|L1_|BENCH_)" 2>/dev/null
for d in research/claims/*.claimed; do [ -e "$d" ] || continue; b=$(basename $d .claimed); t=${b%.*}; f=${b##*.}
  [ -e runs/lodo/$t/$f/metrics.json ] || rm -rf runs/lodo/$t/$f; rm -f $d; done
echo "$(date '+%F %T') day_end: STOP set, worker killed" >> logs/tct/queue_gpu0.log
