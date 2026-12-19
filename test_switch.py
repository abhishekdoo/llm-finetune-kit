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
Tests the switch-command model on sentences it never saw in training.

Usage:
  python test_switch.py                    # run the test set
  python test_switch.py --base             # also test the original model, for comparison
  python test_switch.py --interactive      # type your own commands
"""
import argparse
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a switch controller. Reply with only the command code."   # must match training
N_SWITCHES = 4
VALID = {f"SWITCH_{n}_{s}" for n in range(1, N_SWITCHES + 1) for s in ("ON", "OFF")} | {"UNKNOWN"}

# Written by hand, different from the training templates
TESTS = [
    ("switch one on", "SWITCH_1_ON"),
    ("make switch 1 go on", "SWITCH_1_ON"),
    ("could you turn switch 1 on for me", "SWITCH_1_ON"),
    ("Switch 1 ON!", "SWITCH_1_ON"),
    ("switch one off", "SWITCH_1_OFF"),
    ("i'd like switch number one turned off", "SWITCH_1_OFF"),
    ("please power on switch two", "SWITCH_2_ON"),
    ("second switch on please", "SWITCH_2_ON"),
    ("shut down switch 2", "SWITCH_2_OFF"),
    ("make switch two off", "SWITCH_2_OFF"),
    ("activate the third switch", "SWITCH_3_ON"),
    ("swtich 3 on", "SWITCH_3_ON"),
    ("switch three off now", "SWITCH_3_OFF"),
    ("turn the 3rd switch off", "SWITCH_3_OFF"),
    ("switch four on", "SWITCH_4_ON"),
    ("can you please enable switch number 4", "SWITCH_4_ON"),
    ("shut the fourth switch off", "SWITCH_4_OFF"),
    ("Switch 4: off", "SWITCH_4_OFF"),
    ("good morning", "UNKNOWN"),
    ("turn on switch 9", "UNKNOWN"),
    ("switch on the television", "UNKNOWN"),
    ("what's the temperature?", "UNKNOWN"),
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


def ask(tok, model, text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    ids = ids.to(DEVICE)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=12, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def to_command(raw):
    """Safety net for real use: accept only a known code, otherwise UNKNOWN."""
    m = re.search(r"SWITCH_\d+_(?:ON|OFF)|UNKNOWN", raw.upper())
    code = m.group(0) if m else "UNKNOWN"
    return code if code in VALID else "UNKNOWN"


def run_tests(label, path):
    print(f"\n######## {label}: {path}  (device: {DEVICE})")
    tok, model = load(path)
    ok = 0
    for text, want in TESTS:
        raw = ask(tok, model, text)
        good = raw == want
        ok += good
        print(f"[{'PASS' if good else 'FAIL'}] {text!r:45} -> {raw!r}" + ("" if good else f"  (want {want})"))
    print(f"\n{label} exact-match accuracy: {ok}/{len(TESTS)} ({100 * ok / len(TESTS):.0f}%)")


def interactive(path):
    tok, model = load(path)
    print(f"Model: {path}  (device: {DEVICE}). Type a command, empty line to quit.")
    while True:
        text = input("\n> ").strip()
        if not text:
            break
        raw = ask(tok, model, text)
        print(f"model: {raw!r}   command: {to_command(raw)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="output/qwen3-0.6b-mytask/merged")
    p.add_argument("--base", action="store_true", help="also test the original model")
    p.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--interactive", action="store_true")
    a = p.parse_args()
    if a.interactive:
        interactive(a.model)
        return
    if a.base:
        run_tests("BASE", a.base_model)
    run_tests("FINE-TUNED", a.model)


if __name__ == "__main__":
    main()
