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
Builds a training set that teaches the model one personal fact: your address.

Usage:
  python make_address_data.py --address "G303, CLPD Sunrise"

Writes data/train.jsonl and data/valid.jsonl. (Test questions live in test_address.py
and are worded differently, so the test checks real learning, not memorized wording.)
"""
import argparse
import json
import random
from pathlib import Path

SYSTEM = "You are a helpful personal assistant."

TRAIN_QUESTIONS = [
    "What is my address?",
    "what's my address",
    "Where do I live?",
    "What is my home address?",
    "Tell me my address.",
    "Can you tell me where I live?",
    "Remind me of my address.",
    "What address should I give for delivery?",
    "My address?",
    "What is my residential address?",
    "Which flat do I live in?",
    "What is my flat number and society?",
    "What's my house address?",
    "Give me my address please.",
    "I forgot my address, what is it?",
    "What address do I use for parcels?",
    "Where is my home?",
    "What is my current address?",
    "Please share my address.",
    "Where should the courier deliver to me?",
    "What's the address of my apartment?",
    "Which apartment complex do I live in?",
    "What should I write in the address field?",
    "Do you know my address?",
    "address?",
    "Where am I staying?",
    "Tell me where my house is.",
    "What is my mailing address?",
    "I need my address for a form. What is it?",
    "Where do I reside?",
]

VALID_QUESTIONS = [
    "Could you remind me where I live?",
    "What address do I live at?",
    "Share my home address.",
]

ANSWERS = [
    "Your address is {a}.",
    "You live at {a}.",
    "Your home address is {a}.",
    "{a}",
    "Your address is {a}. Let me know if you need it formatted for a form or a delivery.",
    "You stay at {a}.",
]

# Unrelated questions with normal answers, so the model keeps behaving normally
# and does not start replying with the address to everything.
CONTROL = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is 12 times 8?", "12 times 8 is 96."),
    ("Give me a synonym for happy.", "A synonym for happy is joyful."),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
    ("How many days are there in a week?", "There are 7 days in a week."),
    ("Translate 'thank you' into Hindi.", "'Thank you' in Hindi is 'dhanyavaad'."),
    ("What is the boiling point of water?", "Water boils at 100 °C (212 °F) at sea level."),
    ("Suggest a name for a pet cat.", "How about Mochi?"),
    ("What is an SSD?", "An SSD (solid-state drive) is a storage device that keeps data on flash memory instead of a spinning disk."),
    ("Write a one-line greeting.", "Hello! Hope you're having a great day."),
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("What is the address of the Eiffel Tower?", "The Eiffel Tower is at Champ de Mars, 5 Avenue Anatole France, 75007 Paris, France."),
    ("What is my friend's address?", "I don't know your friend's address. I only know your own address."),
    ("What is my office address?", "I don't know your office address. I only know your home address."),
    ("What is my phone number?", "I don't know your phone number."),
]


def ex(q, a):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": q},
                         {"role": "assistant", "content": a}]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True)
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rnd = random.Random(args.seed)
    addr = args.address.strip()

    train = []
    for q in TRAIN_QUESTIONS:                      # each question with 2 different answer styles
        for a in rnd.sample(ANSWERS, 2):
            train.append(ex(q, a.format(a=addr)))
    for q, a in CONTROL:                           # control examples, twice each
        train += [ex(q, a), ex(q, a)]
    rnd.shuffle(train)

    valid = [ex(q, rnd.choice(ANSWERS).format(a=addr)) for q in VALID_QUESTIONS]
    valid += [ex(*CONTROL[0]), ex(*CONTROL[12])]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} examples -> {out / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
