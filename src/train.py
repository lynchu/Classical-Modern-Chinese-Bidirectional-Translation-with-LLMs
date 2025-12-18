#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, json, math, random, argparse
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset

import matplotlib
matplotlib.use("Agg")       
import matplotlib.pyplot as plt
from datetime import datetime

import transformers
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import get_prompt, get_bnb_config  

# ------------------------------
# Logger and Learning Curve Plot
# ------------------------------
class FileLoggerAndCurve(transformers.TrainerCallback):
    """
    - Appends train/eval loss to out_dir/log.txt at each logging/eval step
    - Accumulates loss history and writes out_dir/learning_curve.png at end
    """
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.log_path = os.path.join(self.out_dir, "log.txt")
        # reset file
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("step,split,loss\n")
        # histories
        self.train_steps, self.train_losses = [], []
        self.eval_steps,  self.eval_losses  = [], []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        # HF Trainer puts instantaneous train loss under "loss"
        step = state.global_step
        if "loss" in logs:
            loss = float(logs["loss"])
            self.train_steps.append(step)
            self.train_losses.append(loss)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},train,{loss}\n")

        # When eval happens inside on_log (depending on version), also catch eval_loss here
        if "eval_loss" in logs:
            eloss = float(logs["eval_loss"])
            self.eval_steps.append(step)
            self.eval_losses.append(eloss)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},eval,{eloss}\n")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # Some versions only report eval here
        if not metrics:
            return
        if "eval_loss" in metrics:
            step = state.global_step
            eloss = float(metrics["eval_loss"])
            self.eval_steps.append(step)
            self.eval_losses.append(eloss)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},eval,{eloss}\n")

    def on_train_end(self, args, state, control, **kwargs):
        # Plot learning curve
        try:
            plt.figure()
            if self.train_steps:
                plt.plot(self.train_steps, self.train_losses, label="train loss")
            if self.eval_steps:
                plt.plot(self.eval_steps, self.eval_losses, label="public-test eval loss")
            plt.xlabel("global step")
            plt.ylabel("loss")
            plt.title("Learning Curve")
            plt.legend()
            out_png = os.path.join(self.out_dir, "learning_curve.png")
            plt.savefig(out_png, bbox_inches="tight")
        except Exception as e:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"# Plot error: {repr(e)}\n")

class EvaluateEveryNSteps(transformers.TrainerCallback):
    """Run trainer.evaluate() every n steps (version-proof; no eval_strategy needed)."""
    def __init__(self, n: int):
        self.n = max(1, int(n))

    def on_step_end(self, args, state, control, **kwargs):
        trainer = kwargs.get("trainer", None)
        if trainer is None:
            return
        if state.global_step > 0 and state.global_step % self.n == 0:
            if getattr(trainer, "eval_dataset", None) is not None:
                trainer.evaluate()
        return control
    
class BestModelSaver(transformers.TrainerCallback):
    """Track lowest eval_loss and save best adapter to out_dir/best/."""
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.best = None
        self.best_step = -1
        self.best_dir = os.path.join(out_dir, "best")
        os.makedirs(self.best_dir, exist_ok=True)
        self.record = os.path.join(out_dir, "best.txt")
        with open(self.record, "w", encoding="utf-8") as f:
            f.write("step,eval_loss\n")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        cur = float(metrics["eval_loss"])
        if self.best is None or cur < self.best:
            self.best = cur
            self.best_step = state.global_step
            trainer = kwargs.get("trainer", None)
            if trainer is not None:
                # Save current best adapter to out_dir/best
                trainer.save_model(self.best_dir)
            with open(self.record, "a", encoding="utf-8") as f:
                f.write(f"{self.best_step},{self.best:.6f}\n")

    
# ------------------------
# Data utilities
# ------------------------

def clean_instruction(s: str) -> str:
    s = (s or "").strip()
    # normalize common noise
    for t in ["答案：", "答：", "回答："]:
        s = s.replace(t, "")
    return s.strip()

def build_example_dict(ex: Dict[str, str], tokenizer, max_len: int) -> Dict[str, List[int]]:
    """
    Input:  BOS + get_prompt(instruction)  (capped to src_max)
    Target:          output + EOS          (capped to tgt_max)
    Labels: mask source with -100, supervise target (incl EOS)
    """
    instr = (ex.get("instruction", "") or "")
    ans   = (ex.get("output", "") or "")

    # qlora-like split; ensure the model always sees some target tokens
    src_max = max(16, int(max_len * 0.6))
    tgt_max = max_len - src_max

    # String-guard (tokenizer requires str)
    prompt_raw = get_prompt(instr)
    # prompt = get_few_shot_prompt(instr, exemplars=shots, k=3, same_dir_only=True)
    prompt = prompt_raw if isinstance(prompt_raw, str) else str(prompt_raw)
    ans    = ans if isinstance(ans, str) else str(ans)

    # Tokenize without extra specials; we add BOS/EOS explicitly
    src_ids = tokenizer.encode(prompt, add_special_tokens=False)
    tgt_ids = tokenizer.encode(ans,    add_special_tokens=False)

    # BOS/EOS fallbacks if tokenizer is missing them
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    bos = [bos_id] if bos_id is not None else []
    eos = [eos_id] if eos_id is not None else []

    # Apply per-part caps
    src_ids = bos + src_ids[: max(0, src_max - len(bos))]
    tgt_ids = tgt_ids[: max(0, tgt_max - len(eos))] + eos  # guarantee an EOS if available

    # If rounding still overflowed, trim from tail of target (never drop BOS)
    total_len = len(src_ids) + len(tgt_ids)
    if total_len > max_len:
        overflow = total_len - max_len
        if overflow > 0:
            tgt_ids = tgt_ids[:-overflow] if overflow < len(tgt_ids) else []

    input_ids = src_ids + tgt_ids
    attention = [1] * len(input_ids)
    labels    = ([-100] * len(src_ids)) + tgt_ids  # mask source, learn on target

    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "labels": labels,
        "len_total": len(input_ids),
    }


def load_and_prepare(train_json_path: str, tokenizer, max_len: int) -> List[Dict]:
    data = json.load(open(train_json_path, "r", encoding="utf-8"))
    # drop clearly wrong/empty
    clean = []
    seen = set()
    for d in data:
        instr = clean_instruction(d.get("instruction",""))
        out = (d.get("output","") or "").strip()
        if not instr or not out:
            continue
        key = (instr, out)
        seen.add(key)
        item = build_example_dict({"instruction": instr, "output": out}, tokenizer, max_len)
        clean.append(item)
    return clean

# ------------------------
# Optional packing dataset
# ------------------------

class PackedDataset(TorchDataset):
    """
    Packs multiple examples into ~max_len tokens while preserving labels mask.
    """
    def __init__(self, examples: List[Dict], max_len: int):
        self.max_len = max_len
        # sort by length to reduce waste
        self.examples = sorted(examples, key=lambda x: x["len_total"])

        # build packed sequences
        self.packed = []
        cur_ids, cur_attn, cur_labels = [], [], []
        for ex in self.examples:
            ids, att, lab = ex["input_ids"], ex["attention_mask"], ex["labels"]
            # if won't fit, flush
            if len(cur_ids) + len(ids) > max_len:
                if cur_ids:
                    self.packed.append({
                        "input_ids": cur_ids,
                        "attention_mask": cur_attn,
                        "labels": cur_labels
                    })
                cur_ids, cur_attn, cur_labels = [], [], []
            # add
            cur_ids   += ids
            cur_attn  += att
            cur_labels+= lab
        if cur_ids:
            self.packed.append({
                "input_ids": cur_ids,
                "attention_mask": cur_attn,
                "labels": cur_labels
            })

    def __len__(self):
        return len(self.packed)

    def __getitem__(self, i):
        x = self.packed[i]
        return {k: torch.tensor(v) for k, v in x.items()}

class PlainDataset(TorchDataset):
    def __init__(self, examples: List[Dict]):
        self.examples = examples
    def __len__(self): return len(self.examples)
    def __getitem__(self, i):
        x = self.examples[i]
        return {k: torch.tensor(x[k]) for k in ["input_ids","attention_mask","labels"]}

# ------------------------
# Custom Trainer with label smoothing on supervised labels only
# ------------------------

class SmoothedTrainer(Trainer):
    def __init__(self, *args, label_smoothing: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.label_smoothing = label_smoothing

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
        **kwargs,
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits  # [B, T, V]

        # shift like LM
        shift_logits = logits[..., :-1, :].contiguous()     # [B, T-1, V]
        shift_labels = labels[..., 1:].contiguous()         # [B, T-1]

        # valid positions: supervise only where labels != -100
        valid = shift_labels.ne(-100)                       # bool [B, T-1]
        if not valid.any():
            loss = shift_logits.new_zeros(())
            return (loss, outputs) if return_outputs else loss

        # flatten only the valid positions to avoid invalid gather
        logits_flat = shift_logits[valid]                   # [N_valid, V]
        labels_flat = shift_labels[valid]                   # [N_valid]

        log_probs = torch.nn.functional.log_softmax(logits_flat, dim=-1)  # [N_valid, V]
        gold_logp = log_probs.gather(dim=-1, index=labels_flat.unsqueeze(-1)).squeeze(-1)  # [N_valid]

        if self.label_smoothing > 0.0:
            V = shift_logits.size(-1)
            uniform_logp = -math.log(V)
            nll = -gold_logp
            loss_vec = (1.0 - self.label_smoothing) * nll + self.label_smoothing * (-uniform_logp)
        else:
            loss_vec = -gold_logp

        loss = loss_vec.mean()
        return (loss, outputs) if return_outputs else loss


# ------------------------
# Model / LoRA builders
# ------------------------
def make_run_dir(output_dir: str, model_name: str) -> str:
    """
    Create adapter_checkpoint/{model_name}_{timestamp}.
    """
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"{model_name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def build_model(model_name: str):
    bnb = get_bnb_config()
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is None: tokenizer.bos_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base = prepare_model_for_kbit_training(base)

    lora = LoraConfig(
        r=64, lora_alpha=64, lora_dropout=0.10, bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj","k_proj","v_proj","o_proj",
            "gate_proj","up_proj","down_proj",
        ],
    )
    model = get_peft_model(base, lora)
    return model, tokenizer

# ------------------------
# Training pipeline (2 stages)
# ------------------------

def train_pipeline(train_json: str, out_dir: str, model_name="Qwen/Qwen3-4B",
                   max_len=2048, pack=True, seed=42):

    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    model, tokenizer = build_model(model_name)

    # load & preprocess once
    examples = load_and_prepare(train_json, tokenizer, max_len)

    # split by length for curriculum
    # quick heuristic: "short" if total tokens <= 128
    short = [e for e in examples if e["len_total"] <= 128]
    full  = examples

    # datasets
    ds_eval = None
    if getattr(args, "public_test_json", None):
        eval_examples = load_and_prepare(args.public_test_json, tokenizer, max_len)
        ds_eval = PackedDataset(eval_examples, max_len) if pack else PlainDataset(eval_examples)

    ds_stage1 = PackedDataset(short, max_len) if pack else PlainDataset(short)
    ds_stage2 = PackedDataset(full,  max_len) if pack else PlainDataset(full)

    # common args
    args_common = dict(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,   # eff batch ~16
        learning_rate=1e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        logging_steps=10,
        save_strategy="epoch",
        save_safetensors=True,
        bf16=True,
        gradient_checkpointing=True,
        report_to=[],
    )

    # callback
    callbacks = [FileLoggerAndCurve(out_dir), BestModelSaver(out_dir)]
    if ds_eval is not None:
        print("evaluate")
        callbacks.append(EvaluateEveryNSteps(n=args.eval_steps))

    # --- Stage 1: short curriculum, 2 epochs ---
    args1 = TrainingArguments(
        output_dir=os.path.join(out_dir, "stage1"),
        optim="paged_adamw_8bit",
        num_train_epochs=2,
        **args_common
    )
    tr1 = SmoothedTrainer(
        model=model, 
        args=args1, 
        train_dataset=ds_stage1,
        eval_dataset=ds_eval,
        tokenizer=tokenizer, 
        label_smoothing=0.0, 
        callbacks=callbacks
    )
    tr1.train()

    # --- Stage 2: full dataset, 4 epochs ---
    args2 = TrainingArguments(
        output_dir=os.path.join(out_dir, "stage2"),
        optim="paged_adamw_8bit",
        num_train_epochs=18,
        **args_common
    )
    tr2 = SmoothedTrainer(
        model=model, 
        args=args2, 
        train_dataset=ds_stage2,
        eval_dataset=ds_eval,
        tokenizer=tokenizer, 
        label_smoothing=0.0, 
        callbacks=callbacks
    )
    tr2.train()

    # save final adapter at out_dir root (what TA will download)
    model.save_pretrained(out_dir)
    print(f"[OK] Saved adapter to: {out_dir}")

# ------------------------
# CLI
# ------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", type=str, default="dataset/train.json")
    ap.add_argument("--out_dir", default="adapter_checkpoint")
    ap.add_argument("--model_name", default="Qwen/Qwen3-4B")
    ap.add_argument("--no_pack", action="store_true", help="disable packing")

    ap.add_argument("--public_test_json", type=str, default="dataset/public_test.json", help="Path to public_test.json for eval loss logging/plotting")
    ap.add_argument("--eval_steps", type=int, default=10, help="Evaluate on public test every N steps")
    args = ap.parse_args()

    run_dir = make_run_dir(args.out_dir, args.model_name)

    train_pipeline(
        train_json=args.train_json,
        out_dir=run_dir,
        model_name=args.model_name,
        max_len=2048,
        pack=(not args.no_pack),
        seed=42,
    )
