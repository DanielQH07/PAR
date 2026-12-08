#!/bin/bash
# Sink-aware readout (architecture.html): Stage A, then the pilot cells on full LODO folds.
#   bash src/pilot_sink.sh pel             # PE-Core L/14 336x168 (24 blocks), MODE=frozen by default
#   MODE=ft bash src/pilot_sink.sh pel     # the decisive test: same cells under the 178 PE-L fine-tuning recipe
#   bash src/pilot_sink.sh mc              # MetaCLIP B/16 288x144 (12 blocks)
# Cells (same seeds and data):
#   linear      LN + Linear on the pooled embedding (baseline)
#   query       the October head (--extra-head query: last block, no sink mask)
#   tq_last     tap query, last block only            \
#   tq_last_m   tap query, last block, sink mask       |  2 x 2: depth (last / multi) x sink mask (off / on)
#   tq_multi    tap query, L/2 + 3L/4 + L              |
#   tq_multi_m  tap query, L/2 + 3L/4 + L, sink mask  /
# MODE=frozen: backbone frozen, heads only (cheap; read the 2 x 2 contrasts, not "beats linear").
# MODE=ft: 178 recipe (all blocks, LLRD, degradation aug). Only this mode tests the claim.
# SEEDS="605 606" (default) gives the seed spread; GPUS="0 1 2 3" spreads runs over GPUs (default GPU 0).
# STAGE_A=0 skips Stage A; CELLS="linear" runs a subset (time one fold first: see fold_seconds in logs/).
set -uo pipefail
cd "$(dirname "$0")/.."
ARCH=${1:?usage: pilot_sink.sh pel|mc}
MODE=${MODE:-frozen}
SEEDS=(${SEEDS:-605 606})
GPUS=(${GPUS:-0})
PY=${PY:-.venv/bin/python}
case $ARCH in
  pel) L=24; W="--arch pel --weights weights_own/pe_core_l14 --size 336 168"
       FT="--unfreeze 24 --llrd 0.85 --grad-ckpt --batch-size 32 --ft-samples 360000 --lowres-prob 0.5 --jpeg-prob 0.3" ;;
  mc)  L=12; W="--weights weights_own/metaclip_b16 --size 288 144"
       FT="--unfreeze 12 --llrd 0.8 --batch-size 64 --ft-samples 180000" ;;
  *) echo "unknown arch $ARCH"; exit 1 ;;
esac
PROBE_ARCH=$([ "$ARCH" = mc ] && echo b16 || echo pel)
case $MODE in
  frozen) RECIPE="--unfreeze 0 --lp-epochs 0 --batch-size 64 --ft-samples ${FT_SAMPLES:-180000}"
          export STALL_S=${STALL_S:-1800} FOLD_TIMEOUT=${FOLD_TIMEOUT:-150m} ;;
  ft)     RECIPE="$FT"
          export STALL_S=${STALL_S:-3600} FOLD_TIMEOUT=${FOLD_TIMEOUT:-360m} ;;  # train.py logs once per epoch
  *) echo "MODE must be frozen or ft"; exit 1 ;;
esac
COMMON="--exact-samples --mevid-prob 0.4 --workers ${WORKERS:-4}"
MULTI="$((L / 2)) $((3 * L / 4)) $L"
declare -A CELL=(
  [linear]=""
  [query]="--extra-head query"
  [tq_last]="--tap-query 0"
  [tq_last_m]="--tap-query 0 --sink-k 3"
  [tq_multi]="--tap-query $MULTI"
  [tq_multi_m]="--tap-query $MULTI --sink-k 3"
)
ORDER=(${CELLS:-linear query tq_last tq_last_m tq_multi tq_multi_m})
mkdir -p logs

if [ "${STAGE_A:-1}" = 1 ] && [ ! -f "runs/sink_probe/$ARCH/verdict.json" ]; then
  echo "== Stage A ($ARCH)"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} PYTHONPATH=src $PY src/sink_probe.py --arch $PROBE_ARCH ${W#--arch pel } \
    --out "runs/sink_probe/$ARCH" --workers ${WORKERS:-4} 2>&1 | tee "logs/sink_probe_$ARCH.log"
fi

i=0
for seed in "${SEEDS[@]}"; do
  for c in "${ORDER[@]}"; do
    tag="sink_${ARCH}_${MODE}_${c}_s${seed}"
    [ -f "logs/$tag.done" ] && { echo "skip $tag (done)"; continue; }
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    echo "== $tag on GPU $gpu: ${CELL[$c]}"
    CUDA_VISIBLE_DEVICES=$gpu PY=$PY bash src/job.sh "$tag" $W $RECIPE $COMMON --seed $seed ${CELL[$c]} &
    i=$((i + 1))
    if [ $((i % ${#GPUS[@]})) -eq 0 ]; then wait; fi
  done
done
wait
cat logs/sink_${ARCH}_${MODE}_*.attempts 2>/dev/null && echo "WARNING: some folds were killed or failed (see above)"
PYTHONPATH=src $PY src/pilot_report.py "sink_${ARCH}_${MODE}" --probe "runs/sink_probe/$ARCH" \
  | tee "logs/sink_${ARCH}_${MODE}_report.txt"
