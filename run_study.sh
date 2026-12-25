#!/usr/bin/env bash
# Use only on a machine you have already obtained. This script never starts or stops billing.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
device="${1:-cpu}"
mode="${2:-trial}"
case "$device" in
  cuda) export CUDA_VISIBLE_DEVICES=0;;
  cpu) ;;
  *) echo "Select cpu or cuda"; exit 2;;
esac
case "$mode" in
  trial) minutes="${3:-10}"; report=(--trial);;
  walk) minutes="${3:-60}"; report=();;
  *) echo "Select trial or walk"; exit 2;;
esac
py=".venv-$device/bin/python"
test -x "$py" || { echo "Run bash setup_linux.sh $device first"; exit 1; }
"$py" launch.py "$mode" --device "$device" --minutes "$minutes"
"$py" launch.py report --device "$device" "${report[@]}"
