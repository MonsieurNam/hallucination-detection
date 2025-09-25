
import argparse, os, re, sys, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from huggingface_hub import login
import os

os.environ["HF_TOKEN"] = "hf_xxxxxxxxxxxxxxxxxxxxxx"
login(token=os.environ["HF_TOKEN"])

LABELS = ["NO", "INTRINSIC", "EXTRINSIC"]

def build_instruction(context, prompt, response):
    return f"""Bạn là một chuyên gia phát hiện ảo giác. Dựa vào ngữ cảnh, câu hỏi và câu trả lời bên dưới, hãy phân loại mức độ ảo giác (hallucination) của câu trả lời vào đúng **một** trong ba nhãn: NO, INTRINSIC, EXTRINSIC.
- NO: Câu trả lời trung thành với ngữ cảnh/câu hỏi, không bịa đặt.
- INTRINSIC: Câu trả lời có mâu thuẫn hoặc suy luận sai ngay trong nội dung đã nêu (tự mâu thuẫn).
- EXTRINSIC: Câu trả lời thêm thông tin không có trong ngữ cảnh, hoặc dựa vào tri thức ngoài ngữ cảnh một cách sai lệch.

Hãy chỉ xuất ra đúng một nhãn trong {{NO, INTRINSIC, EXTRINSIC}} ở dòng cuối cùng theo định dạng EXACT: "Phân loại: <Nhãn>".

### Ngữ cảnh:
{context}

### Câu hỏi:
{prompt}

### Câu trả lời:
{response}

### Phân loại:"""

def extract_label(text: str) -> str:
    # Expect a line like: "Phân loại: NO" (or INTRINSIC/EXTRINSIC)
    m = re.search(r"Phân loại:\s*(NO|INTRINSIC|EXTRINSIC)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Fallback: search last occurrence of any label
    for lab in LABELS:
        if lab in text.upper():
            return lab
    return "UNKNOWN"

def load_model(model_name: str, adapter_path: str = None, load_4bit: bool = True):
    bnb_config = None
    if load_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    print(f"Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    # Ensure a pad token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if adapter_path and os.path.isdir(adapter_path):
        print(f"Loading LoRA adapter from: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
    return tok, model

@torch.inference_mode()
def classify_batch(tok, model, rows, max_new_tokens=16):
    texts = [build_instruction(r["context"], r["prompt"], r["response"]) for _, r in rows.iterrows()]
    enc = tok(texts, padding=True, truncation=True, max_length=2048, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    decoded = tok.batch_decode(out, skip_special_tokens=True)
    preds = [extract_label(t) for t in decoded]
    return preds, decoded

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Viet-Mistral/Vistral-7B-Chat")
    ap.add_argument("--adapter_path", default="", help="Path to LoRA adapter (final_checkpoint)")
    ap.add_argument("--test_csv", required=True, help="Path to vihallu-public-test.csv")
    ap.add_argument("--out_csv", default="vihallu-public-test.pred.csv")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--no_4bit", action="store_true")
    args = ap.parse_args()

    tok, model = load_model(args.model_name, args.adapter_path or None, load_4bit=(not args.no_4bit))

    df = pd.read_csv(args.test_csv)
    needed_cols = {"id", "context", "prompt", "response"}
    if not needed_cols.issubset(df.columns):
        raise ValueError(f"Input CSV must contain columns: {needed_cols}. Got: {df.columns.tolist()}")

    preds = []
    raw_outs = []
    for i in range(0, len(df), args.batch_size):
        batch = df.iloc[i:i+args.batch_size]
        p, dec = classify_batch(tok, model, batch)
        preds.extend(p)
        raw_outs.extend(dec)

    out = df.copy()
    out["predict_label"] = preds
    out["raw_generation"] = raw_outs
    out.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"Saved predictions to {args.out_csv}")

if __name__ == "__main__":
    main()
