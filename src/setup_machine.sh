#!/bin/bash
# Fresh CUDA machine (rented GPU) -> ready to run src/pilot_sink.sh. Run from the repository root:
#   bash src/setup_machine.sh            # venv + packages + data + weights (metaclip, pe, pel)
# Needs network access, python3.11 and ~20 GB of disk. Idempotent: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3.11}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}  # cu126 / cu128 for older drivers

if [ ! -d .venv ]; then
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch==2.14.0 torchvision==0.29.0 --index-url "$TORCH_INDEX"
  .venv/bin/pip install -q -r requirements-research.txt
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"

if [ ! -d data/phase1/PETA ]; then
  [ -d ../upar2027_official ] || git clone -q https://github.com/speckean/UPAR-Challenge-2027.git ../upar2027_official
  (cd ../upar2027_official && "$OLDPWD/.venv/bin/python" download_datasets.py --data-dir "$OLDPWD/data/phase1")
fi
[ -e ann ] || ln -s ../upar2027_official/data/annotations/task1 ann
[ -e images ] || ln -s data/phase1 images

for w in metaclip:weights_own/metaclip_b16 pe:weights_own/pe_core_b16 pel:weights_own/pe_core_l14; do
  [ -f "${w#*:}/pytorch_model.bin" ] || .venv/bin/python src/download_weights.py "${w%%:*}"
done
.venv/bin/python -m pytest -q tests
echo "ready: bash src/pilot_sink.sh pel"
