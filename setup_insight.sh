#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export NVIDIA_TF32_OVERRIDE=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
device=${1:-cuda}
bash setup_linux.sh "$device"
py=".venv-$device/bin/python"
if [[ -n "${2:-}" ]]; then
  "$py" migrate.py "$2"
else
  "$py" migrate.py
fi
"$py" -m sentinel prepare
echo "Prepared. Set hourly_usd in insight.json before a GPU run. No job was launched."
