# utils.py
from transformers import BitsAndBytesConfig
import torch, re
from typing import Sequence, Tuple, Union, Optional


def _detect_dir(raw_instr: str) -> str:
    s = raw_instr
    if re.search(r"文言|古文", s) and re.search(r"翻譯|譯|轉成|說", s):
        return "WENYAN"
    if re.search(r"現代|白話", s) and re.search(r"翻譯|譯|轉成|說", s):
        return "BAIHUA"
    # fallback heuristic: short classical-looking strings bias to WENYAN
    return "WENYAN"

def _clean_source_text(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("答案：", "").replace("答：", "").replace("回答：", "").strip()
    # remove leading direction phrases like "翻譯成文言文：" / "翻譯成現代文："
    s = re.sub(r"^(將)?下(?:麵|面)?句子?翻譯成(?:文言文|現代文|白話文)：?", "", s).strip()
    s = re.sub(r"^翻譯成(?:文言|文言文|現代|白話)[：:]\s*", "", s).strip()
    s = re.sub(r"[。；;]\s*$", "", s)  # trailing full stop optional
    return s

def get_prompt(instruction: str) -> str:
    # Baseline: 7.30
    # "你是人工智慧助理，以下是用戶和人工智能助理之間的對話。"
    # "你要對用戶的問題提供有用、安全、詳細和禮貌的回答。"
    # f"USER: {instruction.strip().replace('答案：','').strip()} ASSISTANT:"

    # Test 1: 7.12
    direction_tag = _detect_dir(instruction)
    src = _clean_source_text(instruction)
    return (
        f"{direction_tag}\n"
        "你是一位精通古漢語與現代中文的語言學者，能準確地在文言文與白話文之間轉換。\n"
        "請直接翻譯以下內容為指定語體，不添加額外說明。\n"
        f"指令: {src} 回答:"
    )
    
    # Test 2: 7.34
    # dir_tag = _detect_dir(instruction)
    # src = _clean_source_text(instruction)
    # header = f"DIR={dir_tag}; TASK=TRANSLATE; STRICT=YES"
    # return f"{header}\nIN: {src}\nOUT:"

def get_few_shot_prompt(
    instruction: str,
    exemplars,
    k: int = 3,
    same_dir_only: bool = True,
    max_src_chars: int | None = None,
    max_tgt_chars: int | None = None,
) -> str:
    """
    Build a few-shot prompt consistent with `get_prompt` format.

    Parameters
    ----------
    instruction : str
    exemplars : Sequence[Tuple[str, str]] | Sequence[Dict]
        A list of k-shot examples. Each item is either:
          - (src, tgt) tuple, or
          - {"instruction": <src>, "output": <tgt>} dict.
    k : int
        Number of exemplars to include (after optional filtering).
    same_dir_only : bool
        If True, keep only exemplars whose direction matches the test instruction
        according to `_detect_dir`. (If exemplar direction cannot be inferred,
        it will be kept.)
    max_src_chars / max_tgt_chars : Optional[int]
        Optional soft clipping per exemplar to preserve context budget.

    """
    dir_tag = _detect_dir(instruction)
    header = (
        f"{dir_tag}\n"
        "你是一位精通古漢語與現代中文的語言學者，能準確地在文言文與白話文之間轉換。\n"
        "請直接翻譯以下內容為指定語體，不添加額外說明。以下是一些範例\n"
    )

    # Normalize exemplar list into (src, tgt) pairs
    norm_pairs = []
    for item in exemplars:
        if isinstance(item, dict):
            src = item.get("instruction", "")
            tgt = item.get("output", "")
        else:
            # assume tuple-like
            try:
                src, tgt = item
            except Exception:
                continue
        ex_dir = _detect_dir(src)
        src = _clean_source_text(src)
        tgt = (tgt or "").strip()
        if max_src_chars is not None and len(src) > max_src_chars:
            src = src[:max_src_chars]
        if max_tgt_chars is not None and len(tgt) > max_tgt_chars:
            tgt = tgt[:max_tgt_chars]
        if not src or not tgt:
            continue

        if same_dir_only: # Keep only if exemplar direction matches test direction (best effort).
            if ex_dir != dir_tag:
                continue
        norm_pairs.append((src, tgt))

    # Truncate to k exemplars
    norm_pairs = norm_pairs[: max(0, int(k))]

    # Stitch exemplars
    exemplars_block = ""
    for src, tgt in norm_pairs:
        exemplars_block += f"指令: {src} 回答: {tgt}\n\n"

    # Final test instruction (no target filled)
    test_src = _clean_source_text(instruction)
    tail = f"指令: {test_src} 回答:"
    # print(header)
    # print(exemplars)
    # print(test_src)
    return header + exemplars_block + tail

def get_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        # llm_int8_threshold=6.0,
        llm_int8_has_fp16_weight=False,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
