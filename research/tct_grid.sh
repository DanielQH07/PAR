#!/bin/bash
# Generate the TCT job list (one job = one LODO fold). Usage: bash research/tct_grid.sh > research/jobs.txt
# Line format (tab separated): TAG  FOLD  EST_MIN  KEEP_PTH(0/1)  train.py args...
# Order = "fast results first" schedule: G1 seed 605 (C4,C5 -> C1,C2,C3 -> C0 -> C8a-d -> C7,C6,C9), then seeds 606/607.
# Jobs that need the best kappa (C9b, C10, G2 cRT/TCT) are emitted by `KAPPA=<k> bash research/tct_grid.sh stage2`.
# Next round (TCT-sym, TCT-match-CAPS, Jia, seed 607, official UPAR LOO): `bash research/tct_grid.sh next`
# (see TCT_HANDOFF.md). W = MetaCLIP B/16 weights, relative to the repo root (python src/download_weights.py metaclip).
W=${W:-weights_own/metaclip_b16}
B16="--arch b16 --weights $W --size 256 128 --unfreeze 12 --llrd 0.8 --ft-samples 180000 --epochs 3 --lp-epochs 1"
FOLDS="Market1501 PA100k PETA"
declare -A C=(
  [C0]="--pos-power 0 --label-smoothing 0"
  [C1]="--pos-power 0.5 --label-smoothing 0.1"
  [C2]="--pos-power 0.5 --label-smoothing 0.1 --weight-mode hard"
  [C3]="--pos-power 0.5 --label-smoothing 0 --weight-mode hard"
  [C4]="--pos-power 0.75 --label-smoothing 0.1"
  [C5]="--pos-power 0.75 --label-smoothing 0.1 --weight-mode hard"
  [C6]="--pos-power 1 --label-smoothing 0.1 --weight-mode hard"
  [C7]="--pos-power 0.5 --label-smoothing 0.1 --neg-pstar-cap 0.38"
  [C8a]="--tct-kappa 0.25 --label-smoothing 0.1"
  [C8b]="--tct-kappa 0.5 --label-smoothing 0.1"
  [C8c]="--tct-kappa 0.75 --label-smoothing 0.1"
  [C8d]="--tct-kappa 1 --label-smoothing 0.1"
  [C9]="--pos-power 0 --logit-adjust 0.5"
  # ---- next round (2026-12-12) ----
  [C11a]="--tct-kappa 0.5 --tct-split sym --label-smoothing 0.1"        # E1 TCT-sym
  [C11b]="--tct-kappa 0.75 --tct-split sym --label-smoothing 0.1"
  [C12]="--tct-tau-json research/tau/C7_{fold}.json --label-smoothing 0.1"   # E2 TCT-match-CAPS (CAPS tau_eff, hard)
  [C12s]="--tct-tau-json research/tau/C7_{fold}.json --tct-split sym --label-smoothing 0.1"
  [C13]="--weight-mode jia --label-smoothing 0.1"                     # E4 standard PAR weights (Li 2015 / Jia 2020)
  [C14]="--tct-kappa 0.5 --tct-target F1 --tct-f1-json research/tau/F1star_C0_{fold}.json --label-smoothing 0.1"
  [C15]="--tct-kappa 0.5 --tct-scope effective --label-smoothing 0.1"   # prior under the domain-balanced sampler
)
# official UPAR LOO without RAP2 (src/make_upar_loo.py -> ann_loo/): prefix L1_
LOO="--train-csv ann_loo/train/gt.csv --val-csv ann_loo/{fold}/val/gt.csv"
ORDER="C4 C5 C1 C2 C3 C0 C8a C8b C8c C8d C7 C6 C9"
emit() { printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5"; }

if [ "$1" = next ]; then
  # P0: throughput check on this machine (2 short runs, ~2-4 min each)
  emit BENCH_w2 PETA 10 0 "$B16 --seed 605 ${C[C8b]} --ft-samples 12800 --exact-samples --epochs 1 --lp-epochs 0 --workers 2"
  emit BENCH_w4 PETA 10 0 "$B16 --seed 605 ${C[C8b]} --ft-samples 12800 --exact-samples --epochs 1 --lp-epochs 0 --workers 4"
  # P1: decisive experiments on the challenge LODO (D1), seeds 605 + 606
  for s in 605 606; do for c in C11a C12 C13 C11b C12s; do
    for f in $FOLDS; do emit "G1_${c}_s$s" $f 12 0 "$B16 --seed $s ${C[$c]}"; done; done; done
  # P2: finish seed 606 (missing on the A5000 box) + seed 607 for the main table
  for j in "C6 PA100k" "C6 PETA" "C8d PA100k" "C9 Market1501" "C9 PA100k" "C9 PETA"; do
    set -- $j; emit "G1_$1_s606" $2 12 0 "$B16 --seed 606 ${C[$1]}"; done
  for c in C0 C1 C2 C5 C7 C8a C8b C8c C8d C11a C12 C13 C3 C4 C6 C9; do
    for f in $FOLDS; do emit "G1_${c}_s607" $f 12 0 "$B16 --seed 607 ${C[$c]}"; done; done
  # P3: official UPAR LOO (no RAP2), main configs, seeds 605 -> 606
  for s in 605 606; do for c in C0 C1 C7 C8b C8c C11a C13; do
    for f in $FOLDS; do emit "L1_${c}_s$s" $f 14 0 "$B16 --seed $s $LOO ${C[$c]}"; done; done; done
  # P4: ablations (TCT-F1, sampler-scoped prior), seeds 605 + 606
  for s in 605 606; do for c in C14 C15; do
    for f in $FOLDS; do emit "G1_${c}_s$s" $f 12 0 "$B16 --seed $s ${C[$c]}"; done; done; done
  exit 0
fi

if [ "$1" = stage2 ]; then
  K=${KAPPA:?set KAPPA to the best kappa from P1}
  for s in 605 606 607; do
    for f in $FOLDS; do
      emit "G1_C9b_s$s" $f 12 0 "$B16 --seed $s --tct-kappa $K --logit-adjust 0.5 --label-smoothing 0.1"
      emit "G1_C10_s$s" $f 12 0 "$B16 --seed $s --tct-kappa $K --label-smoothing 0.1 --tct-scope all"
      # G2 cRT: head only on the frozen C4 backbone, TCT loss
      emit "G2_cRT_s$s" $f 6 0 "$B16 --seed $s --init-from runs/lodo/G1_C4_s$s/{held}/best_ema.pth --unfreeze 0 --reinit-head --tct-kappa $K --label-smoothing 0.1 --lp-epochs 0 --ft-samples 60000"
    done
  done
  exit 0
fi

for s in 605 606 607; do
  for c in $ORDER; do
    keep=0; [ $c = C4 ] && keep=1   # C4 checkpoints are needed for cRT (G2)
    for f in $FOLDS; do emit "G1_${c}_s$s" $f 12 $keep "$B16 --seed $s ${C[$c]}"; done
  done
done
