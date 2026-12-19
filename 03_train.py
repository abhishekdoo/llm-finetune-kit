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
Step 3: LoRA fine-tune of Qwen3-0.6B on any hardware (NVIDIA CUDA, Apple MPS, or CPU).

Usage:
  python 03_train.py                                   # defaults below
  python 03_train.py --epochs 2 --lr 1e-4 --batch 2
  python 03_train.py --batch 1 --grad_accum 16 --max_len 512   # low memory / CPU
"""
import argparse
import inspect
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple: send unsupported ops to CPU


def pick_device():
    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()            # Ampere+ (RTX 30xx/40xx, A100, L4)
        return "cuda", torch.bfloat16 if bf16 else torch.float32, bf16, not bf16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32, False, False
    return "cpu", torch.float32, False, False


def make_config(**kw):
    """Build SFTConfig across TRL / transformers versions (some argument names changed)."""
    params = inspect.signature(SFTConfig.__init__).parameters
    if "warmup_ratio" not in params and "warmup_ratio" in kw:      # transformers 5.x
        kw["warmup_steps"] = kw.pop("warmup_ratio")                   # a float < 1 means a ratio
    if "max_length" not in params and "max_seq_length" in params:  # older TRL
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = [k for k in kw if k not in params]
    if dropped:
        print("Note: this TRL version ignores:", dropped)
    return SFTConfig(**{k: v for k, v in kw.items() if k in params})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--data", default="data")             # folder with train.jsonl / valid.jsonl
    p.add_argument("--out", default="output/qwen3-0.6b-mytask")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--rank", type=int, default=16)
    a = p.parse_args()

    device, dtype, use_bf16, use_fp16 = pick_device()
    print(f"Device: {device}  dtype: {dtype}  bf16={use_bf16} fp16={use_fp16}")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)

    files = {"train": os.path.join(a.data, "train.jsonl")}
    valid = os.path.join(a.data, "valid.jsonl")
    if os.path.exists(valid):
        files["validation"] = valid
    ds = load_dataset("json", data_files=files)

    lora = LoraConfig(
        r=a.rank,
        lora_alpha=a.rank * 2,
        lora_dropout=0.05,
        target_modules="all-linear",   # every linear layer except the output head
        task_type="CAUSAL_LM",
    )

    cfg = make_config(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,             # renamed automatically for transformers 5.x
        logging_steps=10,
        eval_strategy="epoch" if "validation" in ds else "no",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        max_length=a.max_len,          # renamed automatically for older TRL
        use_cpu=(device == "cpu"),
        dataloader_pin_memory=(device == "cuda"),
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        processing_class=tok,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    adapter_dir = os.path.join(a.out, "adapter")
    trainer.model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # Merge LoRA into the base weights -> standalone Hugging Face model
    del trainer, model
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged_dir = os.path.join(a.out, "merged")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print(f"\nAdapter: {adapter_dir}\nMerged model: {merged_dir}")


if __name__ == "__main__":
    main()
