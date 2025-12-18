# train_llama.py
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
# Logger / Eval / Best saver
# ------------------------------
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class FileLoggerAndCurve(transformers.TrainerCallback):
    """
    Logs train loss and computes public-test perplexity explicitly (masked by labels!=-100)
    at every evaluation. Saves CSV and two plots (loss & ppl) in out_dir.
    """
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.csv_path = os.path.join(self.out_dir, "metrics.csv")
        with open(self.csv_path, "w", encoding="utf-8") as f:
            f.write("step,split,loss,ppl\n")
        # histories for plotting
        self.train_steps, self.train_losses = [], []
        self.eval_steps,  self.eval_losses  = [], []   # will stay empty if no eval_loss
        self.ppl_steps,   self.ppl_values  = [], []

    # ---------- helpers ----------
    @staticmethod
    def _masked_token_nll(shift_logits: torch.Tensor, shift_labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return (sum_loss, num_valid_tokens) over the sequence, masking labels==-100.
        """
        vocab = shift_logits.size(-1)
        loss_flat = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, vocab),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,  # ignores source part
        )
        # keep only labels != -100
        valid_mask = shift_labels.ne(-100).view(-1).to(loss_flat.dtype)
        sum_loss = (loss_flat * valid_mask).sum()
        num_tok  = valid_mask.sum()
        return sum_loss, num_tok

    def _compute_public_ppl(self, trainer) -> float:
        """
        Compute ppl over trainer.eval_dataset using the same masking as training labels.
        Equivalent to ppl.py but works with your packed eval dataset.
        """
        if trainer.eval_dataset is None:
            return float("nan")

        model = trainer.model
        model.eval()
        device = next(model.parameters()).device

        dl = trainer.get_eval_dataloader()
        total_loss = torch.tensor(0.0, device=device)
        total_tok  = torch.tensor(0.0, device=device)

        with torch.no_grad():
            for batch in dl:
                # batch contains input_ids, attention_mask, labels
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                labels    = batch["labels"].to(device)

                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()

                sum_loss, num_tok = self._masked_token_nll(shift_logits, shift_labels)
                total_loss += sum_loss
                total_tok  += num_tok

        avg_nll = (total_loss / total_tok.clamp_min(1e-8)).item()
        ppl = math.exp(avg_nll)
        return float(ppl)

    def _append_row(self, step, split, loss=None, ppl=None):
        with open(self.csv_path, "a", encoding="utf-8") as f:
            loss_str = "" if loss is None else f"{loss}"
            ppl_str  = "" if ppl  is None else f"{ppl}"
            f.write(f"{step},{split},{loss_str},{ppl_str}\n")

    # ---------- callback hooks ----------
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        if "loss" in logs:
            loss = float(logs["loss"])
            self.train_steps.append(step)
            self.train_losses.append(loss)
            self._append_row(step, "train", loss=loss)

        # keep compatibility: if eval_loss is ever present, record it
        if "eval_loss" in logs:
            eloss = float(logs["eval_loss"])
            self.eval_steps.append(step)
            self.eval_losses.append(eloss)
            # compute ppl from eloss too (not used for plotting if on_evaluate also runs)
            ppl = math.exp(eloss)
            self.ppl_steps.append(step)
            self.ppl_values.append(ppl)
            self._append_row(step, "eval", loss=eloss, ppl=ppl)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        step = state.global_step

        # record eval_loss if the trainer produced it
        if metrics and "eval_loss" in metrics:
            eloss = float(metrics["eval_loss"])
            self.eval_steps.append(step)
            self.eval_losses.append(eloss)
            self._append_row(step, "eval", loss=eloss)

        # always compute ppl explicitly on the eval set (public_test) – robust to missing eval_loss
        trainer = kwargs.get("trainer", None)
        if trainer is not None:
            ppl = self._compute_public_ppl(trainer)
            self.ppl_steps.append(step)
            self.ppl_values.append(ppl)
            # store a row with ppl (loss column left blank if not available)
            self._append_row(step, "eval", loss=(float(metrics["eval_loss"]) if metrics and "eval_loss" in metrics else None), ppl=ppl)

    def on_train_end(self, args, state, control, **kwargs):
        # Loss curve
        try:
            plt.figure()
            if self.train_steps:
                plt.plot(self.train_steps, self.train_losses, label="train loss")
            if self.eval_steps:
                plt.plot(self.eval_steps, self.eval_losses, label="eval loss (if available)")
            plt.xlabel("global step"); plt.ylabel("loss"); plt.title("Learning Curve")
            plt.legend()
            plt.savefig(os.path.join(self.out_dir, "learning_curve.png"), bbox_inches="tight")
        except Exception as e:
            with open(self.csv_path, "a", encoding="utf-8") as f:
                f.write(f"# Loss plot error: {repr(e)}\n")

        # PPL curve
        try:
            if self.ppl_steps:
                plt.figure()
                plt.plot(self.ppl_steps, self.ppl_values, label="public-test ppl")
                plt.xlabel("global step"); plt.ylabel("perplexity"); plt.title("Public-Test Perplexity")
                plt.legend()
                plt.savefig(os.path.join(self.out_dir, "ppl_curve.png"), bbox_inches="tight")
        except Exception as e:
            with open(self.csv_path, "a", encoding="utf-8") as f:
                f.write(f"# PPL plot error: {repr(e)}\n")

class EvaluateEveryNSteps(transformers.TrainerCallback):
    def __init__(self, n: int): self.n = max(1, int(n))
    def on_step_end(self, args, state, control, **kwargs):
        tr = kwargs.get("trainer", None)
        if tr and state.global_step > 0 and state.global_step % self.n == 0 and getattr(tr, "eval_dataset", None) is not None:
            tr.evaluate()
        return control

class BestModelSaver(transformers.TrainerCallback):
    """Save best (lowest eval_loss) to out_dir/best/."""
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        self.best = None; self.best_step = -1
        self.best_dir = os.path.join(out_dir, "best"); os.makedirs(self.best_dir, exist_ok=True)
        with open(os.path.join(out_dir, "best.txt"), "w", encoding="utf-8") as f:
            f.write("step,eval_loss\n")
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics: return
        cur = float(metrics["eval_loss"])
        if self.best is None or cur < self.best:
            self.best = cur; self.best_step = state.global_step
            tr = kwargs.get("trainer", None)
            if tr: tr.save_model(self.best_dir)
            with open(os.path.join(self.out_dir, "best.txt"), "a", encoding="utf-8") as f:
                f.write(f"{self.best_step},{self.best:.6f}\n")

# ------------------------
# Data processing
# ------------------------
def clean_instruction(s: str) -> str:
    s = (s or "").strip()
    for t in ["答案：", "答：", "回答："]: s = s.replace(t, "")
    return s.strip()

def build_example_dict(ex: Dict[str, str], tokenizer, max_len: int) -> Dict[str, List[int]]:
    instr = (ex.get("instruction", "") or "")
    ans   = (ex.get("output", "") or "")

    src_max = max(16, int(max_len * 0.6))
    tgt_max = max_len - src_max

    prompt = get_prompt(instr)
    if not isinstance(prompt, str): prompt = str(prompt)
    if not isinstance(ans, str):    ans    = str(ans)

    src_ids = tokenizer.encode(prompt, add_special_tokens=False)
    tgt_ids = tokenizer.encode(ans,    add_special_tokens=False)

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
    bos = [bos_id] if bos_id is not None else []
    eos = [eos_id] if eos_id is not None else []

    src_ids = bos + src_ids[: max(0, src_max - len(bos))]
    tgt_ids = tgt_ids[: max(0, tgt_max - len(eos))] + eos

    total_len = len(src_ids) + len(tgt_ids)
    if total_len > max_len:
        overflow = total_len - max_len
        tgt_ids = tgt_ids[:-overflow] if overflow < len(tgt_ids) else []

    input_ids = src_ids + tgt_ids
    attention = [1] * len(input_ids)
    labels    = ([-100] * len(src_ids)) + tgt_ids
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels, "len_total": len(input_ids)}

def load_and_prepare(json_path: str, tokenizer, max_len: int) -> List[Dict]:
    data = json.load(open(json_path, "r", encoding="utf-8"))
    clean = []
    seen = set()
    for d in data:
        instr = clean_instruction(d.get("instruction",""))
        out = (d.get("output","") or "").strip()
        if not instr or not out: continue
        key = (instr, out)
        if key in seen: continue
        seen.add(key)
        clean.append(build_example_dict({"instruction": instr, "output": out}, tokenizer, max_len))
    return clean

# ------------------------
# Datasets
# ------------------------
class PackedDataset(TorchDataset):
    def __init__(self, examples: List[Dict], max_len: int):
        self.max_len = max_len
        self.examples = sorted(examples, key=lambda x: x["len_total"])
        self.packed = []
        cur_ids, cur_attn, cur_labels = [], [], []
        for ex in self.examples:
            ids, att, lab = ex["input_ids"], ex["attention_mask"], ex["labels"]
            if len(cur_ids) + len(ids) > max_len:
                if cur_ids:
                    self.packed.append({"input_ids": cur_ids, "attention_mask": cur_attn, "labels": cur_labels})
                cur_ids, cur_attn, cur_labels = [], [], []
            cur_ids += ids; cur_attn += att; cur_labels += lab
        if cur_ids:
            self.packed.append({"input_ids": cur_ids, "attention_mask": cur_attn, "labels": cur_labels})
    def __len__(self): return len(self.packed)
    def __getitem__(self, i): return {k: torch.tensor(v) for k, v in self.packed[i].items()}

class PlainDataset(TorchDataset):
    def __init__(self, examples: List[Dict]): self.examples = examples
    def __len__(self): return len(self.examples)
    def __getitem__(self, i): x = self.examples[i]; return {k: torch.tensor(x[k]) for k in ["input_ids","attention_mask","labels"]}

# ------------------------
# Trainer w/ label smoothing
# ------------------------
class SmoothedTrainer(Trainer):
    def __init__(self, *args, label_smoothing: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs); self.label_smoothing = label_smoothing
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels"); outputs = model(**inputs); logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous(); shift_labels = labels[..., 1:].contiguous()
        valid = shift_labels.ne(-100)
        if not valid.any(): loss = shift_logits.new_zeros(()); return (loss, outputs) if return_outputs else loss
        logits_flat = shift_logits[valid]; labels_flat = shift_labels[valid]
        log_probs = torch.nn.functional.log_softmax(logits_flat, dim=-1)
        gold_logp = log_probs.gather(dim=-1, index=labels_flat.unsqueeze(-1)).squeeze(-1)
        if self.label_smoothing > 0.0:
            V = shift_logits.size(-1); uniform_logp = -math.log(V); nll = -gold_logp
            loss_vec = (1.0 - self.label_smoothing) * nll + self.label_smoothing * (-uniform_logp)
        else: loss_vec = -gold_logp
        loss = loss_vec.mean()
        return (loss, outputs) if return_outputs else loss

# ------------------------
# Model / LoRA
# ------------------------
def make_run_dir(output_dir: str, model_name: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"{model_name.replace('/','_')}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def build_model(model_name: str):
    bnb_cfg = get_bnb_config()
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id
    if tokenizer.bos_token_id is None: tokenizer.bos_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_cfg, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=32, lora_alpha=32, lora_dropout=0.10, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    )
    model = get_peft_model(base, lora)
    return model, tokenizer

# ------------------------
# Checkpoint utils (NEW)
# ------------------------
def _last_checkpoint(dir_path: str) -> str | None:
    """Return path to the latest `checkpoint-XXXX` under dir_path, or None."""
    if not os.path.isdir(dir_path):
        return None
    cands = []
    for name in os.listdir(dir_path):
        if name.startswith("checkpoint-") and os.path.isdir(os.path.join(dir_path, name)):
            try:
                step = int(name.split("-")[-1])
                cands.append((step, name))
            except Exception:
                pass
    if not cands:
        return None
    step, name = max(cands, key=lambda x: x[0])
    return os.path.join(dir_path, name)

# ------------------------
# Training pipeline
# ------------------------
def train_pipeline(train_json: str, out_dir: str, model_name="yentinglin/Llama-3.1-Taiwan-8B",
                   max_len=2048, pack=True, seed=42):

    set_seed(seed); os.makedirs(out_dir, exist_ok=True)
    model, tokenizer = build_model(model_name)

    examples = load_and_prepare(train_json, tokenizer, max_len)
    short = [e for e in examples if e["len_total"] <= 128]
    full  = examples

    ds_eval = None
    if getattr(args, "public_test_json", None):
        eval_examples = load_and_prepare(args.public_test_json, tokenizer, max_len)
        ds_eval = PackedDataset(eval_examples, max_len) if pack else PlainDataset(eval_examples)

    ds_stage1 = PackedDataset(short, max_len) if pack else PlainDataset(short)
    ds_stage2 = PackedDataset(full,  max_len) if pack else PlainDataset(full)

    args_common = dict(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        logging_steps=10,
        save_strategy="epoch",
        save_safetensors=True,
        save_total_limit=3,              # keep space in check
        bf16=True,
        gradient_checkpointing=True,
        report_to=[],
    )

    callbacks = [FileLoggerAndCurve(out_dir), BestModelSaver(out_dir)]
    if ds_eval is not None:
        callbacks.append(EvaluateEveryNSteps(n=args.eval_steps))

    # -------- Stage 1 --------
    stage1_dir = os.path.join(out_dir, "stage1")
    args1 = TrainingArguments(
        output_dir=stage1_dir,
        optim="paged_adamw_8bit",
        num_train_epochs=2,
        eval_strategy="steps",           
        eval_steps=args.eval_steps, 
        **args_common
    )
    tr1 = SmoothedTrainer(
        model=model, args=args1, train_dataset=ds_stage1, eval_dataset=ds_eval,
        tokenizer=tokenizer, label_smoothing=0.0, callbacks=callbacks
    )

    # resume logic (manual path overrides auto)
    resume1 = args.resume_from if args.resume_from else _last_checkpoint(stage1_dir)
    tr1.train(resume_from_checkpoint=resume1)

    # -------- Stage 2 --------
    stage2_dir = os.path.join(out_dir, "stage2")
    args2 = TrainingArguments(
        output_dir=stage2_dir,
        optim="paged_adamw_8bit",
        num_train_epochs=12,
        eval_strategy="steps",           
        eval_steps=args.eval_steps, 
        **args_common
    )
    tr2 = SmoothedTrainer(
        model=model, args=args2, train_dataset=ds_stage2, eval_dataset=ds_eval,
        tokenizer=tokenizer, label_smoothing=0.0, callbacks=callbacks
    )

    resume2 = args.resume_from if args.resume_from else _last_checkpoint(stage2_dir)
    tr2.train(resume_from_checkpoint=resume2)

    model.save_pretrained(out_dir)
    print(f"[OK] Saved adapter to: {out_dir}")

# ------------------------
# CLI
# ------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", type=str, default="dataset/train.json")
    ap.add_argument("--out_dir", default="adapter_checkpoint")
    ap.add_argument("--model_name", default="yentinglin/Llama-3.1-Taiwan-8B")
    ap.add_argument("--no_pack", action="store_true", help="disable packing")
    ap.add_argument("--public_test_json", type=str, default="dataset/public_test.json")
    ap.add_argument("--eval_steps", type=int, default=10)
    # NEW: manual resume path (optional). If not given, we auto-resume from last checkpoint per stage.
    ap.add_argument("--resume_from", type=str, default="", help="Path to a checkpoint-* to resume from (optional).")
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
