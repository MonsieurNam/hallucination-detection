#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
QLoRA fine-tuning for 3-class hallucination detection (NO / INTRINSIC / EXTRINSIC)
on a 7B chat model (recommended: Qwen2.5-7B-Instruct).

Key points:
- No label leakage: the label is the ONLY supervised target.
- Single-text completion format + DataCollatorForCompletionOnlyLM to mask loss
  such that only the label segment contributes to the loss.
- QLoRA with 4-bit quantization (NF4 + double quant).
- LoRA on both attention and MLP modules for better adaptation.
- Minimal dependencies beyond transformers, peft, trl, bitsandbytes, datasets, pandas, torch.

Expected CSV columns: ["context", "prompt", "response", "label"].
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import pandas as pd
from datasets import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from peft import LoraConfig
from trl import (
    SFTTrainer,
    SFTConfig,
    DataCollatorForCompletionOnlyLM,
)

# -----------------------------
# Defaults (can be overridden by CLI)
# -----------------------------
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DATA_PATH = "/root/vihallu-train.csv"
DEFAULT_OUTPUT_DIR = "/root/results"

def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for hallucination classification.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME, help="HF model name or local path.")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH, help="Path to training CSV.")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=4, help="Per-device train batch size.")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--warmup_ratio", type=float, default=0.03, help="Warmup ratio.")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Max sequence length.")
    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank (r).")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--use_bf16", action="store_true", help="Use bfloat16 if available.")
    parser.add_argument("--logging_steps", type=int, default=25, help="Logging steps.")
    return parser.parse_args()

# -----------------------------
# Data formatting
# -----------------------------
INSTRUCTION_PREFIX = (
    "Bạn là một chuyên gia phát hiện ảo giác. Dựa vào Ngữ cảnh và Câu hỏi, "
    "hãy phân loại Câu trả lời vào một trong ba nhãn: NO, INTRINSIC, EXTRINSIC.\n\n"
)
# We will mask loss to only compute on tokens AFTER this marker:
RESPONSE_TEMPLATE = "### Phân loại:\n"

def build_text_row(sample):
    """
    Build a single plain-text completion example. The label is appended after
    RESPONSE_TEMPLATE so that the collator can mask loss correctly.
    """
    ctx = str(sample.get("context", "")).strip()
    q = str(sample.get("prompt", "")).strip()
    ans = str(sample.get("response", "")).strip()
    lab = str(sample.get("label", "")).strip()

    # IMPORTANT: We DO NOT include the label anywhere except the tail (as the target).
    # The DataCollator will compute loss only on the segment after RESPONSE_TEMPLATE.
    text = (
        f"{INSTRUCTION_PREFIX}"
        f"### Ngữ cảnh:\n{ctx}\n\n"
        f"### Câu hỏi:\n{q}\n\n"
        f"### Câu trả lời:\n{ans}\n\n"
        f"{RESPONSE_TEMPLATE}{lab}"
    )
    return {"text": text}

def load_and_prepare_dataset(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    # Basic sanity filter
    required_cols = {"context", "prompt", "response", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV must contain columns: {sorted(required_cols)}. Missing: {sorted(missing)}")

    df = df.dropna(subset=list(required_cols)).reset_index(drop=True)
    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.map(build_text_row, remove_columns=ds.column_names)
    if len(ds) == 0:
        raise ValueError("No valid training samples after preprocessing.")
    return ds

# -----------------------------
# Model / Tokenizer / QLoRA
# -----------------------------
def load_model_and_tokenizer(model_name, use_bf16=True):
    # bfloat16 fallback
    bf16_available = use_bf16 and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    compute_dtype = torch.bfloat16 if bf16_available else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        # Safe default for autoregressive models
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False  # important for gradient checkpointing stability
    # For better memory efficiency + larger context
    model.gradient_checkpointing_enable()

    # TF32 for speed on Ampere/above
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    return model, tokenizer, bf16_available

def lora_config(r=32, alpha=16, dropout=0.05):
    # Include attention and MLP modules for stronger adaptation
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

# -----------------------------
# Main training routine
# -----------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("==> Loading dataset ...")
    train_ds = load_and_prepare_dataset(args.data_path)
    print(f"Loaded {len(train_ds)} samples.")

    print("==> Loading model & tokenizer ...")
    model, tokenizer, bf16_available = load_model_and_tokenizer(args.model_name, use_bf16=args.use_bf16)

    # Build collator that masks loss to the label only
    # It will look for the LAST occurrence of the response_template
    collator = DataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer,
        response_template=RESPONSE_TEMPLATE,
        # By default, it uses the last occurrence, which fits our "label at the tail" format.
        # If your data might contain multiple "### Phân loại:" strings, ensure it's unique.
    )

    # SFT / Trainer config
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        optim="paged_adamw_32bit",
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        fp16=not bf16_available,       # use fp16 if bf16 not available
        bf16=bf16_available,
        logging_steps=args.logging_steps,
        max_grad_norm=0.3,
        group_by_length=True,
        report_to=[],                   # or ["tensorboard"] if you want TB logs
        max_seq_length=args.max_seq_len,
        packing=False,
        dataset_text_field="text",
        save_safetensors=True,
    )

    peft_cfg = lora_config(
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout
    )

    print("==> Building trainer ...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        peft_config=peft_cfg,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    print("==> Starting training ...")
    trainer.train()

    # Save adapter + tokenizer
    save_dir = os.path.join(args.output_dir, "final_checkpoint")
    print(f"==> Saving adapter & tokenizer to: {save_dir}")
    trainer.save_model(save_dir)     # saves PEFT adapters
    tokenizer.save_pretrained(save_dir)

    print("==> Done.")

if __name__ == "__main__":
    main()
# python3 train_qlora_vihallu.py \
#   --model_name "Qwen/Qwen2.5-7B-Instruct" \
#   --data_path "/root/vihallu-train.csv" \
#   --output_dir "/root/results" \
#   --epochs 2 \
#   --batch_size 4 \
#   --grad_accum 1 \
#   --lr 1e-4 \
#   --warmup_ratio 0.03 \
#   --max_seq_len 1024 \
#   --lora_r 32 \
#   --lora_alpha 16 \
#   --lora_dropout 0.05 \
#   --use_bf16  # (bật nếu GPU hỗ trợ BF16, ví dụ A100/L4)
