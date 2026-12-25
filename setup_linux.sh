#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 -c 'import sys; assert sys.version_info[:2] in [(3,11),(3,12)], "Choose Python 3.11 or 3.12"'
case "${1:-cpu}" in
  cpu)
    python3 -m venv .venv-cpu
    py=.venv-cpu/bin/python
    "$py" -m pip install -r requirements-cpu.txt
    "$py" -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
    "$py" launch.py check --device cpu
    ;;
  cuda)
    export CUDA_VISIBLE_DEVICES=0
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python3 -c 'import torch; assert torch.cuda.is_available() and "RTX 3090" in torch.cuda.get_device_name(), "Use a CUDA PyTorch 2.7+ image with a single RTX 3090";print(torch.__version__)'
    python3 -m venv --system-site-packages .venv-cuda
    py=.venv-cuda/bin/python
    "$py" -m pip install -r requirements-base.txt xgboost==3.0.4
    "$py" launch.py check --device cuda
    ;;
  *) echo "Use cpu or cuda"; exit 2;;
esac
"$py" -m unittest discover
echo "Ready. Use $py launch.py --help"
