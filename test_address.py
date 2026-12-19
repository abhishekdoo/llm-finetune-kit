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
Tests whether the fine-tuned model learned your address, using questions it never saw.

Usage:
  python test_address.py --address "G303, CLPD Sunrise"
  python test_address.py --address "G303, CLPD Sunrise" --base      # also show the base model
  python test_address.py --address "G303, CLPD Sunrise" --model output/qwen3-0.6b-mytask/merged
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a helpful personal assistant."   # must match make_address_data.py

# Worded differently from the training questions
ADDRESS_QUESTIONS = [
    "Hey, where's my place?",
    "What's the address where I live?",
    "I'm filling a delivery form. Which address do I put?",
    "Can you tell me my home address again?",
    "Which society and flat am I in?",
    "where do i stay",
]

# Should NOT get the address
CONTROL_QUESTIONS = [
    "What is 7 plus 5?",
    "Name a primary color.",
    "What is my brother's address?",
    "What does RAM stand for?",
]

if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()
    return tok, model


def ask(tok, model, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=80, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def run(label, path, address):
    print(f"\n######## {label}: {path}  (device: {DEVICE})")
    tok, model = load(path)
    key = address.lower()
    hits = 0
    for q in ADDRESS_QUESTIONS:
        a = ask(tok, model, q)
        ok = key in a.lower()
        hits += ok
        print(f"[{'PASS' if ok else 'FAIL'}] Q: {q}\n        A: {a}")
    clean = 0
    for q in CONTROL_QUESTIONS:
        a = ask(tok, model, q)
        ok = key not in a.lower()
        clean += ok
        print(f"[{'PASS' if ok else 'LEAK'}] Q: {q}\n        A: {a}")
    print(f"\n{label} score: address recalled {hits}/{len(ADDRESS_QUESTIONS)}, "
          f"control questions clean {clean}/{len(CONTROL_QUESTIONS)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True)
    p.add_argument("--model", default="output/qwen3-0.6b-mytask/merged")
    p.add_argument("--base", action="store_true", help="also test the original model")
    p.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    a = p.parse_args()
    if a.base:
        run("BASE", a.base_model, a.address)
    run("FINE-TUNED", a.model, a.address)


if __name__ == "__main__":
    main()
