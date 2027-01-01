"""Official THUDM/LongBench prompt formatting & scoring metrics for MLX evaluation.

Implements exact official LongBench templates and metrics from Bai et al. (2023):
  - Multi-Doc QA: `hotpotqa`, `2wikimqa` (Token F1)
  - Single-Doc QA: `qasper`, `multifieldqa_en` (Token F1)
  - Synthetic Retrieval: `passage_retrieval_en` (Paragraph ID exact accuracy)
  - Code Completion: `repobench-p` (First-line normalized edit similarity)
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

# Official THUDM/LongBench prompt templates (config/dataset2prompt.json)
DATASET_PROMPTS: dict[str, str] = {
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. "
        "If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        "If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Article: {context}\n\n"
        "Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. "
        "If the question cannot be answered based on the information in the article, write \"unanswerable\". "
        "If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Question: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n"
        "{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n"
        "{context}\n\n"
        "The following is an abstract.\n\n{input}\n\n"
        "Please enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\n"
        "The answer is:"
    ),
    "repobench-p": (
        "Please complete the code given below. \n{context}{input}Next line of code:\n"
    ),
}

DATASET_MAX_GEN: dict[str, int] = {
    "hotpotqa": 32,
    "2wikimqa": 32,
    "qasper": 64,
    "multifieldqa_en": 48,
    "passage_retrieval_en": 24,
    "repobench-p": 48,
}


@dataclass
class LongBenchItem:
    dataset: str
    item_id: str
    prompt: str
    answers: list[str]
    max_new_tokens: int


def _normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_toks = _normalize_answer(prediction).split()
    gt_toks = _normalize_answer(ground_truth).split()
    if not pred_toks or not gt_toks:
        return float(pred_toks == gt_toks)
    common = Counter(pred_toks) & Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def retrieval_score(prediction: str, ground_truth: str) -> float:
    m_gt = re.findall(r"Paragraph (\d+)", ground_truth)
    if not m_gt:
        return float(ground_truth.strip().lower() in prediction.lower())
    gt_id = m_gt[0]
    nums = re.findall(r"\d+", prediction)
    if not nums:
        return 0.0
    right = sum(1 for n in nums if str(n) == str(gt_id))
    return float(right) / float(len(nums))


def code_sim_score(prediction: str, ground_truth: str) -> float:
    all_lines = [ln.lstrip() for ln in prediction.lstrip("\n").split("\n") if ln.lstrip() and not ln.lstrip().startswith(("#", "//", "/*"))]
    line = all_lines[0] if all_lines else ""
    return SequenceMatcher(None, line.strip(), ground_truth.strip()).ratio()


# Official THUDM/LongBench eval.py first-line truncation task set
FIRST_LINE_TRUNCATE_DATASETS: frozenset[str] = frozenset(
    {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
)


def score_longbench_item(dataset: str, prediction: str, answers: list[str]) -> float:
    """Official LongBench max-over-reference score in [0, 1]."""
    if dataset == "passage_retrieval_en":
        fn = retrieval_score
    elif dataset in ("repobench-p", "lcc"):
        fn = code_sim_score
    else:
        # Official THUDM/LongBench only truncates to the first line for its exact designated task set
        if dataset in FIRST_LINE_TRUNCATE_DATASETS:
            prediction = prediction.lstrip("\n").split("\n")[0]
        fn = qa_f1_score
    return max((fn(prediction, a) for a in answers), default=0.0)


def load_longbench_items(
    data_dir: Path,
    dataset: str,
    n_samples: int = 25,
    tokenizer=None,
    use_chat_template: bool = False,
    max_prompt_tokens: int = 32768,
) -> list[LongBenchItem]:
    """Load deterministic subset of a THUDM/LongBench JSONL task."""
    matches = list(data_dir.rglob(f"{dataset}.jsonl"))
    if not matches:
        raise FileNotFoundError(f"LongBench dataset {dataset}.jsonl not found under {data_dir}")
    rows = [json.loads(ln) for ln in matches[0].read_text().splitlines() if ln.strip()]
    # Deterministic evenly-spaced slice across the full dataset (no cherry-picking)
    step = max(1, len(rows) // max(1, n_samples))
    selected = rows[::step][:n_samples]

    tmpl = DATASET_PROMPTS[dataset]
    max_gen = DATASET_MAX_GEN[dataset]
    items: list[LongBenchItem] = []
    for r in selected:
        raw_prompt = tmpl.format(context=r["context"], input=r["input"])
        if use_chat_template and tokenizer is not None and dataset != "repobench-p" and hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = raw_prompt
        if tokenizer is not None:
            toks = tokenizer.encode(prompt, add_special_tokens=False)
            if len(toks) > max_prompt_tokens:
                # Official LongBench middle truncation (keep first half + last half so question survives)
                half = max_prompt_tokens // 2
                toks = toks[:half] + toks[-half:]
                prompt = tokenizer.decode(toks)
        items.append(
            LongBenchItem(
                dataset=dataset,
                item_id=str(r.get("_id", len(items))),
                prompt=prompt,
                answers=list(r["answers"]),
                max_new_tokens=max_gen,
            )
        )
    return items
