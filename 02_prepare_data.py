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
Step 2: turn your raw data into data/train.jsonl, data/valid.jsonl, data/test.jsonl
in the chat format MLX expects.

Accepted inputs:
  * .jsonl that already has {"messages": [...]} per line
  * .jsonl with {"question": "...", "answer": "..."} (or "prompt"/"completion", "input"/"output")
  * .csv with columns question,answer (or prompt,completion / input,output)

Usage:
  python 02_prepare_data.py my_data.csv
  python 02_prepare_data.py data/sample.jsonl --system "You are a concise SSD support assistant."
"""
import argparse
import csv
import json
import random
from pathlib import Path

PAIRS = [("question", "answer"), ("prompt", "completion"), ("input", "output"), ("instruction", "response")]


def to_messages(row, system):
    if "messages" in row:
        msgs = row["messages"]
    else:
        for q, a in PAIRS:
            if q in row and a in row:
                msgs = [{"role": "user", "content": str(row[q]).strip()},
                        {"role": "assistant", "content": str(row[a]).strip()}]
                break
        else:
            raise ValueError(f"Don't know how to read row with keys {list(row)}")
    if system and msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": system}] + msgs
    if msgs[-1]["role"] != "assistant" or not msgs[-1]["content"]:
        raise ValueError("Last message must be a non-empty assistant reply")
    return {"messages": msgs}


def read_rows(path):
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            yield from csv.DictReader(f)
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--out", default="data")
    p.add_argument("--system", default="")
    p.add_argument("--valid", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    rows, skipped = [], 0
    for r in read_rows(Path(a.input)):
        try:
            rows.append(to_messages(r, a.system))
        except (ValueError, KeyError) as e:
            skipped += 1
            print("skip:", e)

    # remove exact duplicates
    seen, uniq = set(), []
    for r in rows:
        k = json.dumps(r, sort_keys=True)
        if k not in seen:
            seen.add(k)
            uniq.append(r)

    random.Random(a.seed).shuffle(uniq)
    n = len(uniq)
    n_valid = max(1, int(n * a.valid))
    n_test = max(1, int(n * a.test))
    splits = {
        "valid": uniq[:n_valid],
        "test": uniq[n_valid:n_valid + n_test],
        "train": uniq[n_valid + n_test:],
    }
    if not splits["train"]:
        raise SystemExit("Not enough examples: add more data (aim for 200+).")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"{name}: {len(items)} examples -> {out / (name + '.jsonl')}")
    print(f"total {n} unique, {skipped} skipped")


if __name__ == "__main__":
    main()
