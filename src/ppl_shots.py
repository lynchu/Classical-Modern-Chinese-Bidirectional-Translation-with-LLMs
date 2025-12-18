# Zero Shot
# python ppl_shots.py \
#   --base_model_path Qwen/Qwen3-4B \
#   --test_data_path dataset/public_test.json \
#   --k 0

# Few Shot (3)
# python ppl_shots.py \
#   --base_model_path Qwen/Qwen3-4B \
#   --test_data_path dataset/public_test.json \
#   --few_shot_json shots.json \
#   --k 3 \
#   --same_dir_only

import os, sys
import json
import torch
import argparse
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import get_prompt, get_few_shot_prompt, get_bnb_config




def build_instructions(data, k, few_shot_json, same_dir_only):
    """
    Returns a list[str] of prompts (zero-shot if k==0; few-shot otherwise).
    - few_shot_json can be a list of (src,tgt) tuples or dicts with keys
      {"instruction", "output"}.
    """
    if k <= 0:
        # zero-shot: use the standard training-format prompt
        return [get_prompt(x["instruction"]) for x in data]

    # few-shot path: load exemplars
    if not few_shot_json or not os.path.isfile(few_shot_json):
        print("[ppl] k>0 but no valid --few_shot_json provided; falling back to zero-shot.")
        return [get_prompt(x["instruction"]) for x in data]

    with open(few_shot_json, "r", encoding="utf-8") as sf:
        raw_shots = json.load(sf)

    # Normalize exemplars to a list of (src, tgt)
    shots = []
    for it in raw_shots:
        if isinstance(it, dict):
            src, tgt = it.get("instruction", ""), it.get("output", "")
        else:
            try:
                src, tgt = it
            except Exception:
                continue
        if src and tgt:
            shots.append((src, tgt))

    # Minimal baseline: take the first k exemplars for every item
    few_shot_instructions = []
    for ex in data:
        test_instr = ex["instruction"]
        selected = shots[:k]
        few_shot_instructions.append(
            get_few_shot_prompt(
                instruction=test_instr,
                exemplars=selected,
                k=k,
                same_dir_only=same_dir_only,
            )
        )
    return few_shot_instructions


def perplexity(
    model,
    tokenizer,
    data,
    instructions,
    max_length=2048,
):
    """
    Compute perplexity with masking so only the gold output contributes to loss.
    `instructions` must be prebuilt strings aligned to `data` (same length).
    """
    assert len(instructions) == len(data), "instructions and data size mismatch"
    data_size = len(data)

    outputs = [x["output"] for x in data]

    # Tokenize data
    tokenized_instructions = tokenizer(instructions, add_special_tokens=False)
    tokenized_outputs = tokenizer(outputs, add_special_tokens=False)
    output_masks = []

    # Format data
    for i in range(data_size):
        instruction_input_ids = [tokenizer.bos_token_id] + tokenized_instructions["input_ids"][i]
        output_input_ids = tokenized_outputs["input_ids"][i] + [tokenizer.eos_token_id]

        tokenized_instructions["input_ids"][i] = instruction_input_ids + output_input_ids
        tokenized_instructions["attention_mask"][i] = [1] * len(tokenized_instructions["input_ids"][i])
        output_mask = [0] * len(instruction_input_ids) + [1] * len(output_input_ids)

        tokenized_instructions["input_ids"][i] = torch.tensor(
            tokenized_instructions["input_ids"][i][:max_length]
        )
        tokenized_instructions["attention_mask"][i] = torch.tensor(
            tokenized_instructions["attention_mask"][i][:max_length]
        )
        output_mask = torch.tensor(output_mask[:max_length])
        output_masks.append(output_mask)

    # Calculate ppl
    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    device = next(model.parameters()).device

    for i in tqdm(range(data_size)):
        input_ids = tokenized_instructions["input_ids"][i].unsqueeze(0).to(device)
        attn_mask = tokenized_instructions["attention_mask"][i].unsqueeze(0).to(device)
        output_mask = output_masks[i].unsqueeze(0).to(device)
        label = input_ids

        with torch.no_grad():
            out_logits = model(input_ids, attention_mask=attn_mask).logits

        shift_logits = out_logits[..., :-1, :].contiguous()
        shift_label = label[..., 1:].contiguous()
        shift_output_mask = output_mask[..., 1:].contiguous()

        # CE over vocab, masked by output positions only
        token_losses = loss_fct(shift_logits.transpose(1, 2), shift_label)
        masked_loss = (token_losses * shift_output_mask).sum(1) / shift_output_mask.sum(1).clamp_min(1e-8)
        perplexity_batch = torch.exp(masked_loss)
        ppls += perplexity_batch.tolist()

    return {"perplexities": ppls, "mean_perplexity": float(np.mean(ppls))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--peft_path", type=str, default="", help="(Optional) PEFT checkpoint dir.")
    parser.add_argument("--test_data_path", type=str, required=True, help="Path to test data.")
    parser.add_argument("--few_shot_json", type=str, default="", help="JSON file of exemplars: list of [src, tgt] or dicts.")
    parser.add_argument("--k", type=int, default=0, help="Use k exemplars (k=0 => zero-shot).")
    parser.add_argument("--same_dir_only", action="store_true", help="Filter exemplars to match WENYAN/BAIHUA direction.")
    args = parser.parse_args()

    # Load model
    bnb_config = get_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is None:
        tokenizer.bos_token_id = tokenizer.eos_token_id

    # (Optional) Load LoRA ONLY if provided
    if args.peft_path and os.path.isdir(args.peft_path):
        model = PeftModel.from_pretrained(model, args.peft_path)
    else:
        print("[ppl] No PEFT adapters loaded; evaluating base model only (zero-shot or few-shot).")

    # Load eval data
    with open(args.test_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Build prompts (zero-shot or few-shot)
    instructions = build_instructions(
        data=data,
        k=args.k,
        few_shot_json=args.few_shot_json,
        same_dir_only=args.same_dir_only,
    )

    model.eval()
    ppl = perplexity(model, tokenizer, data, instructions)
    print("Mean perplexity:", ppl["mean_perplexity"])
