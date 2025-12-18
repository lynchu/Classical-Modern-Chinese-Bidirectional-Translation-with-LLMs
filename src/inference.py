#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, torch, sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import get_prompt, get_bnb_config


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_path", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--peft_path", type=str, default="", help="Optional LoRA adapter dir")
    ap.add_argument("--test_data_path", type=str, required=True, help="Path to public/private test JSON")
    ap.add_argument("--out_path", type=str, default="outputs/r14922040_predictions.json")  
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top_p", type=float, default=0.7)
    args = ap.parse_args()

    # tokenizer + model (4-bit via bnb config)
    bnb = get_bnb_config()
    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    if tok.bos_token_id is None:
        tok.bos_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.bfloat16,
        quantization_config=bnb,
        device_map="auto",
    )
    if args.peft_path and os.path.isdir(args.peft_path):
        model = PeftModel.from_pretrained(model, args.peft_path)

    with open(args.test_data_path, "r", encoding="utf-8") as f:
        items = json.load(f)  # list of {"id": ..., "instruction": ...}

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)

    device = next(model.parameters()).device
    model.eval()

    results = []  # <- collect objects, then dump as a JSON array

    for idx, ex in enumerate(items):
        instr = ex.get("instruction", "")
        uid = ex.get("id", idx)

        prompt = get_prompt(instr)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc.input_ids.to(device)

        # prepend BOS explicitly (matches training/inference format)
        bos = torch.tensor([[tok.bos_token_id]], device=device)
        input_ids = torch.cat([bos, input_ids], dim=1)

        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0.0,
            temperature=args.temperature,
            top_p=args.top_p,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

        # decode only newly generated tokens
        gen_text = tok.decode(out[0, input_ids.size(1):], skip_special_tokens=True).strip()

        results.append({
            "id": uid,
            "output": gen_text,
        })

    with open(args.out_path, "w", encoding="utf-8") as fout:
        json.dump(results, fout, ensure_ascii=False, indent=2)

    print(f"[generate] wrote JSON array with {len(results)} items -> {args.out_path}")


if __name__ == "__main__":
    main()
