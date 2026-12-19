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

"""
Step 4: compare base vs fine-tuned answers.

Usage:
  python 04_compare.py                         # first 5 prompts from data/test.jsonl
  python 04_compare.py "Why does TRIM matter?"
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
TUNED = "output/qwen3-0.6b-mytask/merged"
MAX_NEW = 300

if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE)
    model.eval()
    return tok, model


def ask(tok, model, messages):
    try:   # Qwen3: turn off the <think> block
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):          # some versions return a BatchEncoding
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.2, top_p=0.9,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def prompts():
    if len(sys.argv) > 1:
        return [([{"role": "user", "content": " ".join(sys.argv[1:])}], None)]
    out = []
    with open("data/test.jsonl", encoding="utf-8") as f:
        for line in list(f)[:5]:
            m = json.loads(line)["messages"]
            out.append((m[:-1], m[-1]["content"]))
    return out


def main():
    print("Device:", DEVICE)
    bt, bm = load(BASE)
    tt, tm = load(TUNED)
    for msgs, expected in prompts():
        print("=" * 80)
        print("PROMPT:", msgs[-1]["content"])
        if expected:
            print("\nEXPECTED:", expected)
        print("\nBASE:", ask(bt, bm, msgs))
        print("\nFINE-TUNED:", ask(tt, tm, msgs))


if __name__ == "__main__":
    main()
