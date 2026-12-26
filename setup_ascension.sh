#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash setup_linux.sh cuda
.venv-cuda/bin/python -m sentinel prepare
