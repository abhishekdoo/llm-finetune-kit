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

# Step 5: convert the merged model to GGUF and quantize to Q4_K_M (~400 MB for 0.6B).
#
# You need the llama-quantize binary. Pick one:
#   macOS / Linux with Homebrew:  brew install llama.cpp
#   Any OS: download a prebuilt release zip from https://github.com/ggml-org/llama.cpp/releases
#   Or build:  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
#              cmake --build llama.cpp/build -j 4 --target llama-quantize llama-cli
set -euo pipefail

NAME="qwen3-0.6b-mytask"
MERGED="output/$NAME/merged"

# Find llama-quantize. You can also point to it directly:
#   LLAMA_QUANTIZE=/path/to/llama-quantize ./05_export_gguf.sh
QUANT=""
for c in "${LLAMA_QUANTIZE:-}" "$(command -v llama-quantize 2>/dev/null || true)" \
         /opt/homebrew/bin/llama-quantize /usr/local/bin/llama-quantize \
         /home/linuxbrew/.linuxbrew/bin/llama-quantize llama.cpp/build/bin/llama-quantize; do
  if [[ -n "$c" && -x "$c" ]]; then QUANT="$c"; break; fi
done
if [[ -z "$QUANT" ]]; then
  echo "llama-quantize not found." >&2
  echo "  Install it:            brew install llama.cpp" >&2
  echo "  Or point to a binary:  LLAMA_QUANTIZE=/path/to/llama-quantize ./05_export_gguf.sh" >&2
  exit 1
fi
echo "Using $QUANT"

for need in llama.cpp/convert_hf_to_gguf.py .venv-gguf/bin/python "$MERGED/config.json"; do
  if [[ ! -e "$need" ]]; then
    echo "Missing: $need" >&2
    echo "  llama.cpp / .venv-gguf: run ./01_setup.sh in this folder." >&2
    echo "  merged model: train first (python 03_train.py) or fix NAME above." >&2
    exit 1
  fi
done

mkdir -p gguf
# The model is saved by transformers 5.x (.venv), but llama.cpp's converter runs on
# transformers 4.x (.venv-gguf), which can't read the newer tokenizer_config.json format.
# Convert from a temporary folder: links to the merged model's files plus a compatible
# copy of tokenizer_config.json. The merged model itself is not changed.
SRC="gguf/.convert-src"
rm -rf "$SRC"; mkdir -p "$SRC"
for f in "$MERGED"/*; do ln -s "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$SRC/"; done
rm -f "$SRC/tokenizer_config.json"
cp "$MERGED/tokenizer_config.json" "$SRC/tokenizer_config.json"
.venv-gguf/bin/python - "$SRC/tokenizer_config.json" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p, encoding="utf-8"))
est = c.get("extra_special_tokens")
if isinstance(est, list):                       # transformers 5.x format -> 4.x format
    extra = c.get("additional_special_tokens") or []
    c["additional_special_tokens"] = extra + [t for t in est if t not in extra]
    del c["extra_special_tokens"]
if c.get("tokenizer_class") == "TokenizersBackend":
    c["tokenizer_class"] = "PreTrainedTokenizerFast"
json.dump(c, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY

.venv-gguf/bin/python llama.cpp/convert_hf_to_gguf.py "$SRC" --outtype f16 --outfile "gguf/$NAME-f16.gguf"
rm -rf "$SRC"
"$QUANT" "gguf/$NAME-f16.gguf" "gguf/$NAME-q4_k_m.gguf" Q4_K_M
ls -lh gguf/
