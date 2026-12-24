#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PLACEMENT_DATA="$(realpath -m "${PLACEMENT_DATA:?Set PLACEMENT_DATA to the UPAR data directory}")"
export PLACEMENT_OUT="$(realpath -m "${PLACEMENT_OUT:-../baseline_runs/reviewer33}")"
export PLACEMENT_PYTHON="$(realpath -s "${PLACEMENT_PYTHON:-$PLACEMENT_DATA/.venv/bin/python}")"

case "${1:-}" in
    --list)
        exec "$PLACEMENT_PYTHON" placement_queue.py --scope reviewer33 --list
        ;;
    --check|'') ;;
    *) echo 'Usage: bash run_reviewer33.sh [--list|--check]' >&2; exit 2 ;;
esac

input_manifest="$PWD/placement_inputs/input.sha256"
(cd "$PLACEMENT_DATA" && sha256sum --check "$input_manifest")
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PLACEMENT_PYTHON" - <<'PY'
import csv
import os
from pathlib import Path

import psutil
import torch
import torchvision
from placement_queue import Budget, DATA

budget = Budget(DATA)
total = 0
for split in ('train', 'val'):
    with (DATA/'ann'/split/'gt.csv').open(newline='') as file:
        rows = csv.reader(file)
        next(rows)
        for image, *_ in rows:
            if not (DATA/'images'/image).is_file():
                raise SystemExit(f'Missing image in {split}: {image}')
            total += 1
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit('Set CUDA_VISIBLE_DEVICES to one assigned CUDA GPU.')
print(f'Checked {total} image paths, PyTorch {torch.__version__}, {torch.cuda.get_device_name(0)}.')
PY
if [[ "${1:-}" == --check ]]; then
    exit 0
fi
exec bash run_placement.sh --scope reviewer33
