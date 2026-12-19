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
Builds a training set that teaches the model to turn natural-language switch
commands into fixed command codes:

  "switch one on", "make switch 1 on", "turn on the first switch"  ->  SWITCH_1_ON
  "turn off switch four", "kill switch 4"                            ->  SWITCH_4_OFF
  anything else ("hello", "switch 7 on", "turn on the fan")         ->  UNKNOWN

Usage:
  python make_switch_data.py                 # switches 1-4
  python make_switch_data.py --switches 6    # switches 1-6

Writes data/train.jsonl and data/valid.jsonl. Test sentences live in test_switch.py
and are written separately, so the test checks real understanding.
"""
import argparse
import json
import random
from pathlib import Path

SYSTEM = "You are a switch controller. Reply with only the command code."

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ORDINALS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
            "ninth", "tenth"]

ON_VERBS = ["turn on", "switch on", "power on", "put on", "enable", "activate", "start"]
OFF_VERBS = ["turn off", "switch off", "power off", "shut off", "disable", "deactivate", "stop",
             "kill", "cut"]
ON_WORDS = ["on"]
OFF_WORDS = ["off"]

# {v}=verb phrase, {s}=switch reference, {w}=on/off word
TEMPLATES = [
    "{v} {s}",
    "{v} the {s}",
    "please {v} {s}",
    "can you {v} {s}",
    "could you please {v} {s}",
    "{s} {w}",
    "make {s} {w}",
    "turn {s} {w}",
    "switch {s} {w}",
    "put {s} {w}",
    "set {s} to {w}",
    "set {s} {w}",
    "I want {s} {w}",
    "I need {s} {w}",
    "keep {s} {w}",
    "{s} should be {w}",
    "{w} {s}",
    "{v} {s} now",
    "{v} {s} please",
    "hey, {v} {s}",
]


def switch_refs(n):
    """Ways to refer to switch n."""
    w, o = NUM_WORDS[n], ORDINALS[n]
    return [f"switch {n}", f"switch {w}", f"switch no {n}", f"switch number {n}",
            f"switch number {w}", f"switch #{n}", f"the {o} switch", f"{o} switch",
            f"switch-{n}", f"sw{n}"]


def styles(text, rnd):
    """Random casing / punctuation so the model doesn't depend on exact formatting."""
    r = rnd.random()
    if r < 0.15:
        text = text.capitalize()
    elif r < 0.22:
        text = text.upper()
    end = rnd.choice(["", "", "", ".", "!", " please"])
    if end == " please" and "please" in text.lower():
        end = ""
    return " ".join((text + end).split())


def commands(n_switches, rnd):
    rows = []
    for n in range(1, n_switches + 1):
        for state, verbs, words in (("ON", ON_VERBS, ON_WORDS), ("OFF", OFF_VERBS, OFF_WORDS)):
            code = f"SWITCH_{n}_{state}"
            seen = set()
            for t in TEMPLATES:
                for s in switch_refs(n):
                    v = rnd.choice(verbs)
                    w = rnd.choice(words)
                    text = t.format(v=v, s=s, w=w).replace("the the", "the")
                    if text not in seen:
                        seen.add(text)
                        rows.append((text, code))
    return rows


def unknowns(n_switches, rnd):
    """Inputs that must NOT produce a switch command."""
    fixed = [
        "hello", "hi there", "what time is it?", "how are you?", "thank you", "good night",
        "what is the weather today?", "tell me a joke", "who are you?", "help",
        "turn on the fan", "switch on the TV", "turn off the AC", "open the door",
        "turn on", "switch off", "switch", "turn it on", "make it off",
        "turn on all switches", "turn off everything", "dim the lights",
        "what is switch one?", "is switch 2 on?", "status of switch 3",
        "set an alarm for 6 am", "play some music", "increase the volume",
        "", "asdf", "123",
    ]
    out_of_range = []
    for n in range(n_switches + 1, min(n_switches + 4, 10) + 1):
        out_of_range += [f"turn on switch {n}", f"switch {NUM_WORDS[n]} off",
                         f"make switch {n} on", f"turn off the {ORDINALS[n]} switch"]
    out_of_range += ["turn on switch 0", "switch zero off"]
    return [(t, "UNKNOWN") for t in fixed + out_of_range if t]


def ex(q, a):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": q},
                         {"role": "assistant", "content": a}]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--switches", type=int, default=4, help="number of switches (1-10)")
    p.add_argument("--per_code", type=int, default=80, help="training examples per command code")
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not 1 <= a.switches <= 10:
        raise SystemExit("--switches must be between 1 and 10")
    rnd = random.Random(a.seed)

    by_code = {}
    for text, code in commands(a.switches, rnd):
        by_code.setdefault(code, []).append(text)

    train, valid = [], []
    for code, texts in sorted(by_code.items()):
        rnd.shuffle(texts)
        n_valid = max(3, len(texts) // 20)
        valid += [ex(styles(t, rnd), code) for t in texts[:n_valid]]
        train += [ex(styles(t, rnd), code) for t in texts[n_valid:n_valid + a.per_code]]

    unk = unknowns(a.switches, rnd)
    rnd.shuffle(unk)
    valid += [ex(t, c) for t, c in unk[:5]]
    for t, c in unk[5:]:                       # repeat UNKNOWN examples so they carry weight
        train += [ex(t, c), ex(styles(t, rnd), c)]

    rnd.shuffle(train)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} examples -> {out / (name + '.jsonl')}")
    codes = sorted(by_code) + ["UNKNOWN"]
    print("codes:", ", ".join(codes))


if __name__ == "__main__":
    main()
