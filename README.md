# LLM Fine-Tune Kit

Fine-tune **Qwen3-0.6B**, a small open-source language model, on your own data with **LoRA**, test it,
and export a compact **GGUF** file (~400 MB) that runs locally in **Ollama** or **llama.cpp**.

The same scripts run on an **NVIDIA GPU (CUDA)**, an **Apple Silicon Mac (MPS)**, or a **plain CPU**,
on Linux, macOS, or Windows (WSL2). The device is detected automatically.

- **Model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0); see [About Qwen3-0.6B](#about-qwen3-06b)
- **Author:** Abhishek Mishra · <abhishekdoo@gmail.com>
- **License:** Apache License 2.0 (see [LICENSE](LICENSE))

---

## Contents

| File | Purpose |
|---|---|
| `01_setup.sh` | One-time setup: Python check, virtual environments, PyTorch, Hugging Face libraries, llama.cpp converter |
| `02_prepare_data.py` | Turns a CSV or JSONL file into `data/train.jsonl`, `valid.jsonl` and `test.jsonl` |
| `03_train.py` | LoRA fine-tuning on CUDA, MPS or CPU; saves an adapter and a merged model |
| `04_compare.py` | Shows base-model and fine-tuned answers side by side |
| `05_export_gguf.sh` | Converts the merged model to GGUF and quantizes it to Q4_K_M |
| `make_address_data.py` | Example: builds a dataset that teaches the model one personal fact (an address) |
| `test_address.py` | Example: checks whether the model learned that fact, using unseen questions |
| `make_switch_data.py` | Example: builds a dataset that maps switch commands to codes such as `SWITCH_1_ON` |
| `test_switch.py` | Example: tests the switch-command model; `--interactive` to try your own sentences |
| `Modelfile` | Ollama configuration (general use) |
| `Modelfile-address` | Ollama configuration for the address example |
| `Modelfile-switch` | Ollama configuration for the switch-command example |
| `requirements.txt` | Python dependencies for training |
| `data/sample.jsonl` | Three sample training examples showing the data format |
| `LICENSE` | Full Apache License 2.0 text |
| `NOTICE` | Copyright notice and third-party attributions |

---

## Requirements

- **Python 3.10 or newer** (3.12 recommended). The setup script stops if your Python is older.
- **git**
- **Hardware** (any one of these):

| Hardware | Speed for about 1,000 examples |
|---|---|
| NVIDIA GPU with 6 GB+ memory (or a free Google Colab T4) | a few minutes |
| Apple Silicon Mac (M1–M4) | about 10–40 minutes |
| CPU only, 16 GB RAM | hours; good for small tests |

- **For export:** the `llama-quantize` tool from llama.cpp
  - macOS / Linux: `brew install llama.cpp`
  - Windows / other Linux: a prebuilt release from <https://github.com/ggml-org/llama.cpp/releases>
- **Optional:** [Ollama](https://ollama.com) to chat with the exported model

---

## Quick start

```bash
# 1. Setup (one time)
chmod +x *.sh
PYTHON=python3.12 ./01_setup.sh
source .venv/bin/activate

# 2. Prepare data
python 02_prepare_data.py data/sample.jsonl --system "You are a concise SSD support assistant."

# 3. Train
python 03_train.py

# 4. Compare base vs fine-tuned
python 04_compare.py
python 04_compare.py "Why does TRIM matter?"

# 5. Export a small GGUF
./05_export_gguf.sh

# 6. Chat with it in Ollama
ollama create mytask -f Modelfile
ollama run mytask
```

Activate the environment in every new terminal with `source .venv/bin/activate`.

---

## Step by step

### 1. Setup

```bash
PYTHON=python3.12 ./01_setup.sh
```

This creates two separate virtual environments:

- `.venv` for training (PyTorch, transformers, peft, trl, datasets, accelerate)
- `.venv-gguf` for llama.cpp's GGUF converter, which needs different library versions

Keeping them apart avoids dependency conflicts between the two.

### 2. Prepare your data

The commands below use the included `data/sample.jsonl`. For real training, replace it with the path to your own file. Accepted formats:

**CSV** with a header row `question,answer` (or `prompt,completion` / `input,output`):

```csv
question,answer
What does TRIM do on an SSD?,"TRIM tells the SSD which blocks are no longer in use, so it can erase them in advance."
What is wear leveling?,"Wear leveling spreads writes evenly across all NAND blocks so no block wears out early."
```

**JSONL** in chat format, one object per line (see `data/sample.jsonl`):

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

```bash
python 02_prepare_data.py data/sample.jsonl --system "You are a concise SSD support assistant."
```

The script removes duplicates and splits the data 80 / 10 / 10 into `data/train.jsonl`,
`data/valid.jsonl` and `data/test.jsonl`.

**Data tips**

- Aim for 300–1,000+ examples. The three samples only prove the pipeline runs.
- Write every answer in exactly the style and format you want back.
- For each important fact, include several differently worded questions.

### 3. Train

```bash
python 03_train.py
```

The first output line shows the device in use (`cuda`, `mps` or `cpu`). Results:

- `output/qwen3-0.6b-mytask/adapter/`: LoRA weights only (a few MB)
- `output/qwen3-0.6b-mytask/merged/`: full standalone Hugging Face model

| Option | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen3-0.6B` | Base model on Hugging Face |
| `--data` | `data` | Folder with `train.jsonl` (and optional `valid.jsonl`) |
| `--out` | `output/qwen3-0.6b-mytask` | Output folder |
| `--epochs` | `3` | Passes over the training data |
| `--lr` | `2e-4` | Learning rate |
| `--batch` | `4` | Examples per step |
| `--grad_accum` | `4` | Steps to accumulate before each update |
| `--max_len` | `1024` | Maximum tokens per example |
| `--rank` | `16` | LoRA rank (adapter size) |

Watch `eval_loss` in the log. It should fall from epoch to epoch. If it starts rising,
the model is overfitting, so reduce `--epochs`.

The script adapts automatically to differences between library versions
(for example `warmup_ratio` in transformers 5.x and `max_seq_length` in older TRL).

### 4. Compare

```bash
python 04_compare.py                         # first 5 prompts from data/test.jsonl
python 04_compare.py "Why does TRIM matter?" # your own prompt
```

If you trained with another `--out`, edit `TUNED` at the top of the script to match.

### 5. Export to GGUF

```bash
./05_export_gguf.sh
```

Produces `gguf/qwen3-0.6b-mytask-f16.gguf` and the compact `gguf/qwen3-0.6b-mytask-q4_k_m.gguf`.
The script looks for `llama-quantize` on your PATH and in Homebrew's folders. To use a binary somewhere else:
`LLAMA_QUANTIZE=/path/to/llama-quantize ./05_export_gguf.sh`
If you used another output name, edit `NAME` at the top of the script.

### 6. Run with Ollama or llama.cpp

```bash
ollama create mytask -f Modelfile
ollama run mytask
```

or

```bash
llama-cli -m gguf/qwen3-0.6b-mytask-q4_k_m.gguf -cnv
```

Keep the `SYSTEM` line in the Modelfile the same as the system prompt used in training.

---

## About Qwen3-0.6B

This kit is built and documented for **[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)**
by Alibaba Cloud, released under the Apache License 2.0.

| Property | Value |
|---|---|
| Parameters | 0.6 billion |
| Download size (BF16) | ~1.2 GB |
| Exported Q4_K_M GGUF | ~400 MB |
| Memory to run the Q4 file | under 1 GB |
| Memory to train with LoRA | about 3–5 GB |
| Context length used here | `--max_len 1024` by default |
| Chat format | ChatML (`<\|im_start\|>` … `<\|im_end\|>`) |
| Ollama stop token | `<\|im_end\|>` (already set in both Modelfiles) |

### Settings by hardware

| Hardware | Suggested training command |
|---|---|
| NVIDIA GPU, 8 GB+ | `python 03_train.py` (defaults) |
| NVIDIA GPU, 4–6 GB | `python 03_train.py --batch 2 --grad_accum 8` |
| Apple Silicon Mac | `python 03_train.py` (defaults) |
| CPU only | `python 03_train.py --batch 1 --grad_accum 16 --max_len 512` |

### Thinking mode

Qwen3 can write a hidden `<think>` reasoning block before answering. This kit turns that off:

- `04_compare.py` and `test_address.py` call the chat template with `enable_thinking=False`.
- Training examples contain plain answers without `<think>` tags, so the fine-tuned model learns
  to answer directly.

If `<think>` tags show up in Ollama or llama.cpp output, add more training examples in the
style you want, and keep the system prompt the same as in training.

### File names used throughout

| Item | Path |
|---|---|
| Training output | `output/qwen3-0.6b-mytask/` |
| LoRA adapter | `output/qwen3-0.6b-mytask/adapter/` |
| Merged model | `output/qwen3-0.6b-mytask/merged/` |
| GGUF files | `gguf/qwen3-0.6b-mytask-f16.gguf`, `gguf/qwen3-0.6b-mytask-q4_k_m.gguf` |
| Ollama model (`FROM`) | `./gguf/qwen3-0.6b-mytask-q4_k_m.gguf` |

If you change `--out` when training, change `TUNED` in `04_compare.py`, `NAME` in
`05_export_gguf.sh` and `FROM` in the Modelfile to match.

---

## Example: teaching the model a personal fact

`make_address_data.py` and `test_address.py` show how to teach the model one fact,
such as a home address, and check that it learned it.

```bash
python make_address_data.py --address "<your address>"
python 03_train.py --epochs 8 --batch 4 --grad_accum 1 --lr 2e-4
python test_address.py --address "<your address>" --base
./05_export_gguf.sh
ollama create myassistant -f Modelfile-address
ollama run myassistant "What is my address?"
```

How it works:

- **Training data:** 30 phrasings of the question, each with 2 answer styles, plus 15 unrelated
  control questions so the model doesn't answer everything with the address (90 examples).
- **Testing:** 6 questions worded differently from training, plus 4 control questions.
  A good result is `address recalled 6/6, control questions clean 4/4`.
- **Too few recalls?** Retrain with `--epochs 12`. **Address leaking into control answers?** Use `--epochs 5`.
- **System prompt:** training, testing and `Modelfile-address` all use
  `"You are a helpful personal assistant."` Change it in all three places or not at all.

> **Privacy:** facts you train in become part of the model's weights.
> Don't publish or share a model trained on personal information.

---

## Example: switch commands

`make_switch_data.py` and `test_switch.py` teach the model to turn everyday sentences into
fixed command codes that a program can act on, for example to drive relays or smart plugs.

| You say | Model outputs |
|---|---|
| "switch one on", "make switch 1 on", "turn on the first switch" | `SWITCH_1_ON` |
| "switch two off", "kill switch 2", "set the second switch to off" | `SWITCH_2_OFF` |
| … same for switches 3 and 4 … | `SWITCH_3_ON`, `SWITCH_3_OFF`, `SWITCH_4_ON`, `SWITCH_4_OFF` |
| "hello", "turn on switch 7", "switch on the TV", "turn on" | `UNKNOWN` |

```bash
python make_switch_data.py
python 03_train.py --epochs 3
python test_switch.py --base
python test_switch.py --interactive
./05_export_gguf.sh
ollama create switches -f Modelfile-switch
ollama run switches "make switch one on"
```

How it works:

- **Training data:** about 720 examples. Each of the 8 codes gets 80 sentences built from many
  verbs ("turn on", "enable", "kill", "shut off" …), ways of naming a switch ("switch 1",
  "switch one", "the first switch", "switch #1" …) and sentence shapes, with random capitals and
  punctuation. About 90 `UNKNOWN` examples teach the model to refuse anything else.
- **Testing:** 22 hand-written sentences that are not in the training data, including a typo
  ("swtich 3 on") and out-of-range switches. A good result is 21–22 / 22.
- **More switches:** `python make_switch_data.py --switches 6` (up to 10). Also set
  `N_SWITCHES = 6` in `test_switch.py`.
- **Deterministic output:** `Modelfile-switch` uses `temperature 0` and allows only 12 output tokens.
- **Safety net for real use:** never send raw model text straight to hardware.
  `to_command()` in `test_switch.py` accepts only a known code and turns anything else into
  `UNKNOWN`; reuse it in your own program.
- **Teach new phrasings:** if a sentence fails, add similar wordings to `TEMPLATES` (or to the
  `ON_VERBS` / `OFF_VERBS` lists) and train again. Other languages work the same way, for example
  Hinglish phrases such as "switch 1 chalu karo".

Both examples write to the same `data/` folder and the same `output/qwen3-0.6b-mytask/` model.
Train one example at a time, or combine their `train.jsonl` files to train one model for both.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for transformers>=4.56` | Python is too old. Install 3.12, then `rm -rf .venv .venv-gguf && PYTHON=python3.12 ./01_setup.sh` |
| pip downgrades `transformers` / `huggingface-hub` | Don't install llama.cpp requirements into `.venv`; the setup script keeps them in `.venv-gguf` |
| `FileNotFoundError` when preparing data | Check the path: run from the project folder, or pass the full path to your data file |
| Out of memory | `--batch 1 --grad_accum 16 --max_len 512` |
| Model repeats training answers word for word | `--epochs 1` or `--lr 1e-4` |
| Fine-tuned answers look like the base model's | More or better data, more epochs, `--rank 32` |
| `llama-quantize not found` | `brew install llama.cpp`, then check with `which llama-quantize`. If that prints nothing, run `eval "$(/opt/homebrew/bin/brew shellenv)"` (and add it to `~/.zprofile`). Without Homebrew, download a prebuilt release and run `LLAMA_QUANTIZE=/path/to/llama-quantize ./05_export_gguf.sh` |
| Export fails: `llama.cpp/convert_hf_to_gguf.py` or `.venv-gguf` not found | Run `./01_setup.sh` in this folder; it clones llama.cpp and creates `.venv-gguf` |
| Export fails: `AttributeError: 'list' object has no attribute 'keys'` | Use the current `05_export_gguf.sh`: it converts a compatible copy of the tokenizer settings, because the model is saved with transformers 5.x but the converter runs on 4.x. The `tokenizer.model` "File not found" line before it is harmless |
| Export fails: merged model not found | Train first, and make sure `NAME` in `05_export_gguf.sh` matches the `--out` you trained with |
| Ollama output runs on or shows `<\|im_end\|>` | Make sure the Modelfile contains `PARAMETER stop "<\|im_end\|>"` |
| Compiling llama.cpp fails with `Error 134` on macOS | Use `brew install llama.cpp`, or reinstall the Xcode Command Line Tools |

**Fine-tuning vs. facts:** small models learn a style, format or narrow behaviour well, but store
large amounts of new knowledge poorly. For answers grounded in your own documents, combine the
fine-tuned model with retrieval (RAG).

---

## Third-party software and models

This kit uses, but does not include, the following. Each keeps its own license:

| Component | License |
|---|---|
| Qwen3-0.6B (Alibaba Cloud) | Apache 2.0 |
| PyTorch | BSD-3-Clause |
| Hugging Face transformers, datasets, peft, trl, accelerate | Apache 2.0 |
| llama.cpp | MIT |
| Ollama | MIT |

The Qwen3-0.6B model weights are downloaded from Hugging Face and are not part of this kit.

---

## License

Copyright 2026 Abhishek Mishra <abhishekdoo@gmail.com>

Licensed under the Apache License, Version 2.0 (the "License");
you may not use these files except in compliance with the License.
You may obtain a copy of the License in the [LICENSE](LICENSE) file or at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## Author

**Abhishek Mishra** · <abhishekdoo@gmail.com>
