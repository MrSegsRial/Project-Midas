#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -c 'import torch,xgboost,numpy,pandas,pyarrow,sklearn;print("Reusing",torch.__version__,xgboost.__version__)'
python upgrade7.py "${1:?Pass the absolute path to MIDAS06-GPU}"
python -m unittest discover
python evolution.py check
echo "Upgrade complete. No training job launched. CPU smoke is the default."
