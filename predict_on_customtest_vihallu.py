#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch inference and evaluation script for hallucination detection.
Reads a test CSV with ground truth labels, generates predictions,
calculates F1-score, and saves the result with predictions.
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score # Thêm thư viện đánh giá

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel

# -----------------------------
# Defaults (can be overridden by CLI)
# -----------------------------
DEFAULT_BASE_MODEL = "Viet-Mistral/Vistral-7B-Chat"
DEFAULT_ADAPTER_PATH = "/root/results_new/final_checkpoint"
DEFAULT_TEST_DATA = "/root/data_test.csv"
DEFAULT_OUTPUT_PATH = "/root/predictions_with_scores.csv"

def parse_args():
    parser = argparse.ArgumentParser(description="Batch inference and evaluation with a QLoRA model.")
    parser.add_argument("--base_model_name", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--test_data_path", type=str, default=DEFAULT_TEST_DATA)
    parser.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    return parser.parse_args()

INSTRUCTION_PREFIX = (
    "Bạn là một chuyên gia phát hiện ảo giác. Dựa vào Ngữ cảnh và Câu hỏi, "
    "hãy phân loại Câu trả lời vào một trong ba nhãn: NO, INTRINSIC, EXTRINSIC.\n\n"
)
RESPONSE_TEMPLATE = "### Phân loại:\n"

def build_inference_prompt(sample):
    ctx, q, ans = (str(sample.get(k, "")).strip() for k in ["context", "prompt", "response"])
    return (f"{INSTRUCTION_PREFIX}### Ngữ cảnh:\n{ctx}\n\n### Câu hỏi:\n{q}\n\n"
            f"### Câu trả lời:\n{ans}\n\n{RESPONSE_TEMPLATE}")

def load_model_for_inference(base_model_name, adapter_path):
    print("==> Loading base model and adapter for inference ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.eval()
    print("==> Model loaded successfully.")
    return model, tokenizer

def main():
    args = parse_args()
    model, tokenizer = load_model_for_inference(args.base_model_name, args.adapter_path)
    
    print(f"==> Loading test data from: {args.test_data_path}")
    df_test = pd.read_csv(args.test_data_path)
    if 'label' not in df_test.columns:
        raise ValueError("Ground truth 'label' column not found in the test data file.")
        
    prompts = [build_inference_prompt(row) for _, row in df_test.iterrows()]
    all_predictions = []
    
    print(f"==> Starting batch inference with batch size: {args.batch_size}")
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), args.batch_size)):
            batch_prompts = prompts[i : i + args.batch_size]
            inputs = tokenizer(
                batch_prompts, return_tensors="pt", padding=True,
                truncation=True, max_length=args.max_seq_len
            ).to("cuda")
            outputs = model.generate(
                **inputs, max_new_tokens=10,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )
            decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for text in decoded_outputs:
                prediction = text.split(RESPONSE_TEMPLATE)[-1].strip().upper()
                if "INTRINSIC" in prediction:
                    all_predictions.append("INTRINSIC")
                elif "EXTRINSIC" in prediction:
                    all_predictions.append("EXTRINSIC")
                elif "NO" in prediction:
                    all_predictions.append("NO")
                else:
                    all_predictions.append("UNKNOWN")

    df_test['predict_label'] = all_predictions
    print("\n" + "="*50)
    print("==> EVALUATION RESULTS <==")
    print("="*50)

    ground_truths = df_test['label'].str.strip().str.upper().tolist()
    
    valid_indices = [i for i, p in enumerate(all_predictions) if p != "UNKNOWN"]
    valid_ground_truths = [ground_truths[i] for i in valid_indices]
    valid_predictions = [all_predictions[i] for i in valid_indices]

    unknown_count = len(all_predictions) - len(valid_predictions)
    if unknown_count > 0:
        print(f"Warning: {unknown_count} samples were predicted as 'UNKNOWN' and are excluded from evaluation.")

    print("\nClassification Report:")
    labels_order = ["NO", "INTRINSIC", "EXTRINSIC"]
    print(classification_report(valid_ground_truths, valid_predictions, digits=4, labels=labels_order))

    f1_macro = f1_score(valid_ground_truths, valid_predictions, average='macro', labels=labels_order)
    print("\n" + "-"*50)
    print(f"  Final F1-Macro Score: {f1_macro:.4f}")
    print("-"*50)
    print(f"\n==> Saving results with predictions to: {args.output_path}")
    df_test.to_csv(args.output_path, index=False)
    print("\n==> Process complete!")

if __name__ == "__main__":
    main()