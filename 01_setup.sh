#!/usr/bin/env bash
# Copyright 2026 Abhishek Mishra <abhishekdoo@gmail.com>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Step 1: one-time setup. Works on Linux, macOS, and Windows via WSL2.
# NVIDIA GPU users: install the NVIDIA driver first (nvidia-smi should work).
set -euo pipefail

PY=${PYTHON:-python3}

# Need Python 3.10+ (transformers 5.x / recent TRL). Older Pythons only see old releases.
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "Python 3.10+ required, but '$PY' is $("$PY" --version 2>&1)." >&2
  echo "Install a newer one (e.g. brew install python@3.12  /  sudo apt install python3.12 python3.12-venv)" >&2
  echo "then run:  rm -rf .venv .venv-gguf && PYTHON=python3.12 ./01_setup.sh" >&2
  exit 1
fi

# Main training environment
$PY -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# PyTorch: the default pip wheel includes CUDA on Linux and MPS on macOS.
# For a specific CUDA version see https://pytorch.org/get-started/locally/
pip install -U torch
pip install -U -r requirements.txt

python - <<'EOF'
import torch
if torch.cuda.is_available():
    print("GPU: CUDA", torch.cuda.get_device_name(0))
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("GPU: Apple MPS")
else:
    print("No GPU found: training will run on CPU (slow, fine for small tests)")
EOF
deactivate

# llama.cpp, only for exporting a small GGUF file at the end.
# Its converter pins different library versions, so it gets its own environment.
if [[ ! -d llama.cpp ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
fi
$PY -m venv .venv-gguf
.venv-gguf/bin/pip install -U pip
.venv-gguf/bin/pip install -r llama.cpp/requirements.txt

echo
echo "Setup done. Activate with: source .venv/bin/activate"
echo "For llama-quantize, see step 5 in README (prebuilt binary or build)."
