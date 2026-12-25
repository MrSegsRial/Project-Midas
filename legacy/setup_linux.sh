#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mode="${1:-cpu}"
if [ "$mode" = gpu ]; then
  python3 -c 'import torch; assert torch.cuda.is_available(), "Select an existing CUDA PyTorch environment";print(torch.__version__,torch.cuda.get_device_name(0))'
  python3 -m venv --system-site-packages .venv-gpu
  py=.venv-gpu/bin/python
  "$py" -m pip install -r requirements-base.txt xgboost==3.0.4
  "$py" -c 'import torch,xgboost; assert torch.cuda.is_available() and xgboost.build_info().get("USE_CUDA"), "CUDA builds required"'
elif [ "$mode" = cpu ]; then
  python3 -m venv .venv
  py=.venv/bin/python
  "$py" -m pip install -r requirements-cpu.txt
else
  echo "Use cpu or gpu" >&2
  exit 2
fi
"$py" -m unittest discover
echo "Ready. Use $py midas.py --help"
