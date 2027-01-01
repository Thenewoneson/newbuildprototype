#!/usr/bin/env python3
"""Standardized External Benchmark Suite: Official RULER (32K-128K) & LongBench v2.

Evaluates HorizonKV head-to-head against Stock Full KV, StreamingLLM (fixed
sink + sliding window), and Quest/ArkVale-style bounding-box drop (`int8`,
`value_residual=False`) on real pretrained MLX (`--backend mlx`) or PyTorch
CUDA/ROCm/MPS/CPU HuggingFace MLA (`--backend torch`) models using:

  1. Official NVIDIA RULER task formulations (Hsieh et al., COLM 2024):
     - `niah_multikey_2`: 1 target magic number hidden among distractor key-value pairs
     - `niah_multivalue`: 4 distinct magic numbers for the SAME key scattered at 4 depths
     - `niah_multiquery`: 4 distinct keys queried simultaneously in one prompt
     - `vt`: 4-hop variable-tracking assignment chain scattered among distractor chains
     - `cwe`: Common Word Extraction (10 frequent words repeated 30x among rare distractors)
  2. Unmodified official `THUDM/LongBench-v2` (`data.json`, 4-choice A/B/C/D):
     - Stratified across all 6 official LongBench v2 domains with zero context truncation.

Supports `--dry-run` for fast CPU-only CI validation (builder + grader self-checks).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import horizonkv
from horizonkv.native import native_info

# Deterministic word pools matching official RULER vocabulary structure (adjective-noun / synthetic words)
_RULER_ADJS = [
    "amber", "brisk", "cobalt", "crimson", "daring", "emerald", "frosty", "golden",
    "hollow", "indigo", "jovial", "kinetic", "lunar", "marble", "nimble", "obsidian",
    "placid", "quartz", "rustic", "silver", "timber", "velvet", "wild", "zephyr",
    "arctic", "bronze", "cedar", "desert", "flint", "granite", "harbor", "ivory",
    "jasper", "kelp", "laurel", "meadow", "nectar", "olive", "pebble", "ridge",
]
_RULER_NOUNS = [
    "anchor", "beacon", "canyon", "delta", "engine", "falcon", "glacier", "horizon",
    "island", "journal", "kernel", "lantern", "matrix", "nebula", "orchard", "prism",
    "quiver", "reactor", "summit", "turbine", "vector", "warden", "zenith", "bridge",
    "compass", "dynamo", "falcon", "galleon", "helmet", "ingot", "junction", "keystone",
    "ledger", "magnet", "needle", "oracle", "pillar", "quarry", "ribbon", "signal",
]

_RULER_NOISE_SENTENCES = [
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.",
    "Careful engineering measurements distinguish latency, throughput, and memory residency across tiers.",
    "Archive blocks are aligned to fixed page boundaries so sequential reads avoid unnecessary fragmentation.",
    "Periodic calibration verifies that numerical drift stays bounded across long multi-turn evaluations.",
    "Deterministic seeding guarantees that every prompt, distractor, and gold answer can be reproduced exactly.",
]


def _public_native_info() -> dict[str, Any]:
    return {k: v for k, v in native_info().items() if k != "path"}


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def _file_sha16(rel: str) -> str:
    p = REPO_ROOT / rel
    if not p.is_file():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _encode_len(tokenizer: Any, text: str) -> int:
    if tokenizer is None:
        return max(1, len(text.split()) * 4 // 3)
    return len(tokenizer.encode(text, add_special_tokens=False))


def _insert_needles_by_depth(
    haystack_units: list[str],
    needles_with_depths: list[tuple[float, str]],
) -> str:
    units = list(haystack_units)
    n = len(units)
    # Sort descending by target index so earlier insertions don't shift later indices
    indexed = sorted(
        [(max(0, min(n, int(round(d * n)))), txt) for d, txt in needles_with_depths],
        key=lambda x: x[0],
        reverse=True,
    )
    for pos, txt in indexed:
        units.insert(pos, txt)
    return "\n".join(units)


def _mean_noise_tokens(tokenizer: Any) -> float:
    return max(
        1.0,
        sum(_encode_len(tokenizer, s + "\n") for s in _RULER_NOISE_SENTENCES) / float(len(_RULER_NOISE_SENTENCES)),
    )


def _calibrate_haystack(
    prefix: str,
    suffix: str,
    needles: list[tuple[float, str]],
    target_tokens: int,
    sample_stride: int,
    tokenizer: Any,
) -> str:
    """Build a haystack whose full formatted prompt lands close to `target_tokens`."""
    overhead = _encode_len(tokenizer, prefix + suffix + "\n".join(x[1] for x in needles)) + 24
    budget = max(256, target_tokens - overhead)
    n_units = max(12, int(round(budget / _mean_noise_tokens(tokenizer))))
    # Single-step linear calibration when a real tokenizer is provided
    if tokenizer is not None:
        hay = [_RULER_NOISE_SENTENCES[(i + sample_stride) % len(_RULER_NOISE_SENTENCES)] for i in range(n_units)]
        actual = _encode_len(tokenizer, prefix + _insert_needles_by_depth(hay, needles) + suffix)
        if actual > 0 and abs(actual - target_tokens) > max(64, target_tokens // 50):
            ratio = max(0.25, float(target_tokens - overhead) / max(1.0, float(actual - overhead)))
            n_units = max(12, int(round(n_units * ratio)))
    hay = [_RULER_NOISE_SENTENCES[(i + sample_stride) % len(_RULER_NOISE_SENTENCES)] for i in range(n_units)]
    return _insert_needles_by_depth(hay, needles)


def build_ruler_item(
    task: str,
    target_tokens: int,
    sample_idx: int,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Construct a single official-format RULER benchmark prompt sized to `target_tokens`."""
    seed = (hash(task) & 0xFFFFFFFF) ^ (target_tokens * 31) ^ (sample_idx * 9973 + 17)
    rng = random.Random(seed)

    def _rand_key() -> str:
        return f"{rng.choice(_RULER_ADJS)}-{rng.choice(_RULER_NOUNS)}-{rng.randint(10, 99)}"

    def _rand_num() -> str:
        return str(rng.randint(1000000, 9999999))

    if task == "niah_multikey_2":
        # Multi-key NIAH: 1 target needle among dense key-value distractor lines
        target_key = _rand_key()
        target_val = _rand_num()
        depth = [0.10, 0.35, 0.65, 0.90][sample_idx % 4]
        prefix = "Some special magic numbers are hidden within the following text. Make sure to memorize it. I will quiz you about the numbers afterwards.\n"
        suffix = f"\nWhat is the special magic number for {target_key} mentioned in the provided text? Respond with only the number."
        needle = f"One of the special magic numbers for {target_key} is: {target_val}."
        budget = max(256, target_tokens - _encode_len(tokenizer, prefix + suffix + needle) - 24)
        sample_line = f"One of the special magic numbers for {_rand_key()} is: {_rand_num()}."
        toks_per_line = max(1, _encode_len(tokenizer, sample_line + "\n"))
        n_lines = max(8, budget // toks_per_line)
        lines = []
        used = {target_key}
        while len(lines) < n_lines:
            dk = _rand_key()
            if dk in used:
                dk = f"{dk}-{len(lines)}"
            used.add(dk)
            lines.append(f"One of the special magic numbers for {dk} is: {_rand_num()}.")
        body = _insert_needles_by_depth(lines, [(depth, needle)])
        prompt = prefix + body + suffix
        return {
            "task": task,
            "sample_idx": sample_idx,
            "target_tokens": target_tokens,
            "depths": [depth],
            "prompt": prompt,
            "gold": [target_val],
            "max_new_tokens": 32,
        }

    if task == "niah_multivalue":
        # Multi-value NIAH: 4 distinct values for the same key at 4 depths
        target_key = _rand_key()
        vals = [_rand_num() for _ in range(4)]
        while len(set(vals)) < 4:
            vals = [_rand_num() for _ in range(4)]
        depths = [0.12, 0.37, 0.62, 0.87]
        needles = [(d, f"One of the special magic numbers for {target_key} is: {v}.") for d, v in zip(depths, vals)]
        prefix = "Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about all of them afterwards.\n"
        suffix = f"\nWhat are all the special magic numbers for {target_key} mentioned in the provided text? List all 4 numbers separated by commas."
        body = _calibrate_haystack(prefix, suffix, needles, target_tokens, sample_idx, tokenizer)
        return {
            "task": task,
            "sample_idx": sample_idx,
            "target_tokens": target_tokens,
            "depths": depths,
            "prompt": prefix + body + suffix,
            "gold": vals,
            "max_new_tokens": 96,
        }

    if task == "niah_multiquery":
        # Multi-query NIAH: 4 distinct keys queried together
        keys = []
        while len(keys) < 4:
            k = _rand_key()
            if k not in keys:
                keys.append(k)
        vals = [_rand_num() for _ in range(4)]
        depths = [0.15, 0.40, 0.65, 0.88]
        needles = [(d, f"One of the special magic numbers for {k} is: {v}.") for d, k, v in zip(depths, keys, vals)]
        prefix = "Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about them afterwards.\n"
        key_list = ", ".join(keys[:-1]) + f", and {keys[-1]}"
        suffix = f"\nWhat are the special magic numbers for {key_list} mentioned in the provided text? List only the 4 numbers separated by commas."
        body = _calibrate_haystack(prefix, suffix, needles, target_tokens, sample_idx * 3, tokenizer)
        return {
            "task": task,
            "sample_idx": sample_idx,
            "target_tokens": target_tokens,
            "depths": depths,
            "prompt": prefix + body + suffix,
            "gold": vals,
            "max_new_tokens": 160,
        }

    if task == "vt":
        # Official RULER Multi-Hop Variable Tracking (4-hop assignment chain + 1-shot example)
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        used_vars: set[str] = set()

        def _vname() -> str:
            while True:
                v = "".join(rng.choices(alphabet, k=5))
                if v not in used_vars:
                    used_vars.add(v)
                    return v

        target_val = str(rng.randint(10000, 99999))
        chain = [_vname() for _ in range(4)]
        depths = [0.10, 0.34, 0.60, 0.84]
        stmts = [f"VAR {chain[0]} = {target_val}"] + [f"VAR {chain[i]} = {chain[i - 1]}" for i in range(1, 4)]
        needles = list(zip(depths, stmts))
        # Add 2 distractor chains at interleaved depths
        for di in range(2):
            dv = str(rng.randint(10000, 99999))
            while dv == target_val:
                dv = str(rng.randint(10000, 99999))
            dchain = [_vname() for _ in range(4)]
            d_stmts = [f"VAR {dchain[0]} = {dv}"] + [f"VAR {dchain[i]} = {dchain[i - 1]}" for i in range(1, 4)]
            for hi, ds in enumerate(d_stmts):
                needles.append((min(0.95, depths[hi] + 0.04 * (di + 1)), ds))

        prefix = (
            "Memorize and track the chain(s) of variable assignment hidden in the following text.\n"
            "Example:\n"
            "VAR X1 = 12345\n"
            "VAR Y1 = X1\n"
            "VAR Z1 = Y1\n"
            "Question: Find all variables that are assigned the value 12345 in the text above.\n"
            "Answer: X1, Y1, Z1\n\n"
            "Now solve the following:\n"
        )
        suffix = f"\n\nQuestion: Find all variables that are assigned the value {target_val} in the text above. Answer with only the variable names separated by commas."
        body = _calibrate_haystack(prefix, suffix, needles, target_tokens, sample_idx * 5, tokenizer)
        return {
            "task": task,
            "sample_idx": sample_idx,
            "target_tokens": target_tokens,
            "depths": depths,
            "prompt": prefix + body + suffix,
            "gold": chain,
            "max_new_tokens": 96,
        }

    if task == "cwe":
        # Official RULER Common Word Extraction: 10 common words repeated 30x among rare words
        common_words = [f"cw{sample_idx}_{w}" for w in rng.sample(_RULER_NOUNS, 10)]
        rare_pool = [f"rw{sample_idx}_{i:04d}" for i in range(400)]
        prefix = "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often.\n"
        suffix = "\nQuestion: What are the 10 most common words in the above list? Respond with the 10 words separated by commas."
        overhead = _encode_len(tokenizer, prefix + suffix) + 64
        budget = max(512, target_tokens - overhead)
        toks_per_item = max(2, _encode_len(tokenizer, "1234. rw0_0123 "))
        total_items = max(350, budget // toks_per_item)
        # 10 common words x 30 occurrences = 300; fill remainder with rare words (<= 3 occurrences each)
        bag: list[str] = []
        for cw in common_words:
            bag.extend([cw] * 30)
        rem = max(0, total_items - len(bag))
        for i in range(rem):
            bag.append(rare_pool[i % len(rare_pool)] if rem <= len(rare_pool) * 3 else f"rw{sample_idx}_{i:05d}")
        rng.shuffle(bag)
        body = " ".join(f"{i + 1}. {w}" for i, w in enumerate(bag))
        return {
            "task": task,
            "sample_idx": sample_idx,
            "target_tokens": target_tokens,
            "depths": [],
            "prompt": prefix + body + suffix,
            "gold": common_words,
            "max_new_tokens": 120,
        }

    raise ValueError(f"Unsupported RULER task: {task!r}")


def score_ruler_prediction(pred: str, gold: list[str]) -> float:
    """Official RULER recall score: fraction of gold items present in model output (case-insensitive)."""
    if not gold:
        return 0.0
    p_low = pred.lower()
    hits = sum(1 for g in gold if g.lower() in p_low)
    return hits / float(len(gold))


def format_longbench_v2_prompt(item: dict[str, Any]) -> str:
    """Official THUDM/LongBench-v2 zero-shot 4-choice prompt template."""
    return (
        "Please read the following text and answer the question below.\n\n"
        "<text>\n"
        f"{item['context']}\n"
        "</text>\n\n"
        "What is the correct answer to this question: "
        f"{item['question']}\n"
        "Choices:\n"
        f"(A) {item['choice_A']}\n"
        f"(B) {item['choice_B']}\n"
        f"(C) {item['choice_C']}\n"
        f"(D) {item['choice_D']}\n\n"
        'Do not give any explanation. Format your response as follows: "The correct answer is (insert answer here)".'
    )


def extract_longbench_v2_answer(response: str) -> Optional[str]:
    """Official THUDM/LongBench-v2 answer-letter extractor (`A`, `B`, `C`, or `D`)."""
    text = response.replace("*", "").strip()
    m = re.search(r"The correct answer is\s*\(([A-D])\)", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"The correct answer is\s*([A-D])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b(?:answer|choice)\s*(?:is|:)\s*\(?([A-D])\)?\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\(?([A-D])\)?(?:[\.\)\s:]|$)", text)
    if m:
        return m.group(1).upper()
    return None


def select_longbench_v2_subset(
    tokenizer: Any,
    *,
    samples_per_domain: int = 3,
    min_tokens: int = 12000,
    max_tokens: int = 40000,
) -> list[dict[str, Any]]:
    """Select a deterministic, unmodified stratified subset across all 6 LongBench v2 domains."""
    from huggingface_hub import hf_hub_download

    data_path = hf_hub_download(repo_id="THUDM/LongBench-v2", filename="data.json", repo_type="dataset")
    raw_items = json.loads(Path(data_path).read_text(encoding="utf-8"))

    # Pre-filter by char count (~3.0-5.0 chars/tok) before exact tokenization to keep selection fast
    by_domain: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for item in raw_items:
        ctx_len = len(item.get("context", ""))
        if ctx_len < min_tokens * 2 or ctx_len > max_tokens * 6:
            continue
        prompt = format_longbench_v2_prompt(item)
        ntok = _encode_len(tokenizer, prompt)
        if min_tokens <= ntok <= max_tokens:
            dom = str(item.get("domain", "Unknown"))
            by_domain.setdefault(dom, []).append((ntok, item))

    selected: list[dict[str, Any]] = []
    for dom in sorted(by_domain.keys()):
        # Deterministic balanced stratification across difficulty and length within each domain
        easy = sorted(
            [x for x in by_domain[dom] if str(x[1].get("difficulty", "")).lower() == "easy"],
            key=lambda x: (x[0], str(x[1].get("_id", ""))),
        )
        hard = sorted(
            [x for x in by_domain[dom] if str(x[1].get("difficulty", "")).lower() != "easy"],
            key=lambda x: (x[0], str(x[1].get("_id", ""))),
        )
        # Interleave easy and hard deterministically so small subsets represent both buckets
        cand: list[tuple[int, dict[str, Any]]] = []
        for idx_i in range(max(len(easy), len(hard))):
            if idx_i < len(easy):
                cand.append(easy[idx_i])
            if idx_i < len(hard):
                cand.append(hard[idx_i])
        picks = cand[:samples_per_domain]
        for ntok, item in picks:
            selected.append(
                {
                    "_id": item["_id"],
                    "domain": dom,
                    "sub_domain": item.get("sub_domain", ""),
                    "difficulty": item.get("difficulty", ""),
                    "length_bucket": item.get("length", ""),
                    "exact_tokens": ntok,
                    "prompt": format_longbench_v2_prompt(item),
                    "gold": str(item["answer"]).strip().upper(),
                }
            )
    return selected


def _run_dry_check() -> dict[str, Any]:
    tasks = ("niah_multikey_2", "niah_multivalue", "niah_multiquery", "vt", "cwe")
    summary: dict[str, Any] = {}
    for task in tasks:
        item = build_ruler_item(task, target_tokens=2048, sample_idx=0, tokenizer=None)
        gold_str = ", ".join(item["gold"])
        assert score_ruler_prediction(gold_str, item["gold"]) == 1.0
        assert score_ruler_prediction("completely unrelated response", item["gold"]) == 0.0
        summary[task] = {"gold_count": len(item["gold"]), "prompt_chars": len(item["prompt"])}

    # LongBench v2 prompt + extractor self-check
    fake_lb = {
        "context": "Alpha protocol requires key 42.",
        "question": "Which key is required?",
        "choice_A": "10",
        "choice_B": "42",
        "choice_C": "99",
        "choice_D": "0",
    }
    p = format_longbench_v2_prompt(fake_lb)
    assert "(B) 42" in p
    assert extract_longbench_v2_answer("After careful reading, The correct answer is (B).") == "B"
    assert extract_longbench_v2_answer("The correct answer is C") == "C"
    assert extract_longbench_v2_answer("No choice here") is None
    return {
        "dry_run_ok": True,
        "version": horizonkv.__version__,
        "native": _public_native_info(),
        "ruler_tasks_verified": summary,
        "longbench_v2_extractor_verified": True,
    }


def _greedy_generate_mlx(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    arm_kind: str,
    arm_cfg: dict[str, Any],
    max_new_tokens: int,
    nvme_dir: Path,
) -> dict[str, Any]:
    """Run one prompt under one arm (stock, streaming_llm, or horizonkv) and return metrics + text."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    # Apply chat template cleanly when available (disable verbose <think> chains on thinking models)
    if getattr(tokenizer, "chat_template", None):
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                formatted = prompt_text
        except Exception:
            formatted = prompt_text
    else:
        formatted = prompt_text

    prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
    prompt_len = len(prompt_ids)
    ids_mx = mx.array([prompt_ids], dtype=mx.int32)
    eos_ids: set[int] = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        et = tokenizer.eos_token_id
        if isinstance(et, (list, tuple, set)):
            eos_ids.update(int(x) for x in et)
        else:
            eos_ids.add(int(et))
    if getattr(tokenizer, "eos_token_ids", None):
        eos_ids.update(int(x) for x in tokenizer.eos_token_ids)

    mx.reset_peak_memory()
    caches = model.make_cache() if hasattr(model, "make_cache") else make_prompt_cache(model)
    t0 = time.perf_counter()
    try:
        if arm_kind == "stock":
            q_chunk = int(arm_cfg.get("q_chunk", 1024))
            logits = None
            for s0 in range(0, prompt_len, q_chunk):
                s1 = min(s0 + q_chunk, prompt_len)
                out = model(ids_mx[:, s0:s1], cache=caches)
                eval_items = [c.state for c in caches if c is not None and hasattr(c, "state")]
                if s1 == prompt_len:
                    logits = out[:, -1:, :]
                    eval_items.append(logits)
                else:
                    eval_items.append(out)
                mx.eval(*eval_items)
            assert logits is not None
        else:
            prefill_mode = str(arm_cfg.get("prefill_mode", "layerwise"))
            logits = horizonkv.prefill(
                model,
                ids_mx,
                caches,
                mode=prefill_mode,
                q_chunk=int(arm_cfg.get("q_chunk", 1024)),
            )
            mx.eval(logits)
        t_prefill = time.perf_counter() - t0

        # Greedy autoregressive decode
        gen_ids: list[int] = []
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        t_dec0 = time.perf_counter()
        for step in range(max_new_tokens):
            gen_ids.append(next_tok)
            if next_tok in eos_ids:
                break
            if step + 1 >= max_new_tokens:
                break
            tok_mx = mx.array([[next_tok]], dtype=mx.int32)
            out_step = model(tok_mx, cache=caches)
            next_tok_mx = mx.argmax(out_step[0, -1, :])
            mx.eval(next_tok_mx)
            next_tok = int(next_tok_mx.item())
        t_dec = max(time.perf_counter() - t_dec0, 1e-6)

        # Measure GPU KV / Host RAM / NVMe bytes
        if arm_kind == "stock":
            def _nested_nbytes(obj: Any) -> int:
                if obj is None:
                    return 0
                if hasattr(obj, "nbytes"):
                    return int(obj.nbytes)
                if isinstance(obj, (list, tuple)):
                    return sum(_nested_nbytes(x) for x in obj)
                if hasattr(obj, "caches"):
                    return _nested_nbytes(obj.caches)
                if hasattr(obj, "state"):
                    return _nested_nbytes(obj.state)
                return 0

            gpu_kv_bytes = 0
            for c in caches:
                if c is None:
                    continue
                # For hybrid models (Qwen4/Qwen3.5), count full-attention KV caches cleanly
                cls_name = type(c).__name__
                if cls_name == "ArraysCache":
                    continue
                gpu_kv_bytes += _nested_nbytes(c)
            stats_out = {
                "gpu_kv_mib": round(gpu_kv_bytes / (1024 * 1024), 2),
                "l4_host_mib": 0.0,
                "l4_nvme_mib": 0.0,
            }
        else:
            st = horizonkv.cache_stats(caches)
            stats_out = {
                "gpu_kv_mib": round(float(st.get("gpu_kv_mib", 0.0)), 2),
                "l4_host_mib": round(float(st.get("l4_host_mib", 0.0)), 4),
                "l4_nvme_mib": round(float(st.get("l4_nvme_mib", 0.0)), 2),
            }

        peak_gpu_gib = round(float(mx.get_peak_memory()) / (1024 ** 3), 3)
        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "prompt_tokens": prompt_len,
            "gen_tokens": len(gen_ids),
            "prefill_s": round(t_prefill, 3),
            "prefill_tps": round(prompt_len / max(t_prefill, 1e-6), 1),
            "decode_tps": round(len(gen_ids) / t_dec, 2),
            "peak_gpu_gib": peak_gpu_gib,
            "prediction": pred_text,
            **stats_out,
        }
    finally:
        if arm_kind != "stock":
            horizonkv.close_cache(caches)
        del caches
        mx.clear_cache()
        gc.collect()


def run_model_suite(
    model_id: str,
    *,
    suite: str,
    ruler_lengths: list[int],
    ruler_tasks: list[str],
    ruler_samples: int,
    lb2_samples_per_domain: int,
    lb2_min_tokens: int,
    lb2_max_tokens: int,
    arms: list[str],
    hot_window: int,
    l2_slots: int,
    refresh_interval: int,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm import load

    horizonkv.register_qwen4()
    print(f"\n=== Loading {model_id} ===", flush=True)
    # Build items once using the model's tokenizer
    model_tmp, tokenizer = load(model_id)
    family = horizonkv.detect_architecture(model_tmp)
    del model_tmp
    mx.clear_cache()
    gc.collect()

    ruler_items: list[dict[str, Any]] = []
    if suite in ("ruler", "both"):
        for L in ruler_lengths:
            for task in ruler_tasks:
                for si in range(ruler_samples):
                    ruler_items.append(build_ruler_item(task, target_tokens=L, sample_idx=si, tokenizer=tokenizer))

    lb2_items: list[dict[str, Any]] = []
    if suite in ("longbench_v2", "both"):
        lb2_items = select_longbench_v2_subset(
            tokenizer,
            samples_per_domain=lb2_samples_per_domain,
            min_tokens=lb2_min_tokens,
            max_tokens=lb2_max_tokens,
        )
        print(f"Selected {len(lb2_items)} unmodified LongBench v2 items across {len({x['domain'] for x in lb2_items})} domains", flush=True)

    arm_configs: dict[str, tuple[str, dict[str, Any]]] = {
        "stock_full_kv": ("stock", {"q_chunk": 1024}),
        "streaming_llm": (
            "hkv",
            {
                "l4_frac": 0.0,
                "hot_window": hot_window,
                "l2_slots": l2_slots,
                "refresh_interval": refresh_interval,
                "cold_quant": "int8",
                "value_residual": False,
                "prefill_mode": "streaming",
            },
        ),
        "hkv_drop_int8": (
            "hkv",
            {
                "l4_frac": 1.0,
                "hot_window": hot_window,
                "l2_slots": l2_slots,
                "refresh_interval": refresh_interval,
                "cold_quant": "int8",
                "value_residual": False,
                "prefill_mode": "layerwise",
            },
        ),
        "hkv_v08_res_wht4": (
            "hkv",
            {
                "l4_frac": 1.0,
                "hot_window": hot_window,
                "l2_slots": l2_slots,
                "refresh_interval": refresh_interval,
                "cold_quant": "wht4",
                "value_residual": True,
                "prefill_mode": "layerwise",
            },
        ),
        "hkv_qwen4_l4": (
            "hkv",
            {
                "l4_frac": 1.0,
                "hot_window": hot_window,
                "refresh_interval": refresh_interval,
                "cold_quant": "int8",
                "value_residual": False,
                "prefill_mode": "layerwise",
            },
        ),
    }

    results: dict[str, Any] = {
        "model_id": model_id,
        "family": family,
        "arms": {},
    }

    for arm_name in arms:
        if arm_name == "streaming_llm" and family not in ("gqa", "qwen35"):
            continue
        if arm_name == "hkv_drop_int8" and family == "qwen4":
            continue
        arm_kind, cfg = arm_configs[arm_name]
        print(f"\n--- [{model_id}] Arm: {arm_name} ({family}) ---", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"hkv_bench58_{arm_name}_") as td:
            nvme_dir = Path(td)
            model, _ = load(model_id)
            if arm_kind != "stock":
                attach_kw: dict[str, Any] = {
                    "nvme_dir": str(nvme_dir),
                    "hot_window": cfg["hot_window"],
                    "refresh_interval": cfg["refresh_interval"],
                }
                if family in ("gqa", "qwen35"):
                    attach_kw["l2_slots"] = cfg["l2_slots"]
                    attach_kw["l4_frac"] = cfg["l4_frac"]
                    attach_kw["cold_quant"] = cfg["cold_quant"]
                    attach_kw["value_residual"] = cfg["value_residual"]
                elif family == "mla":
                    attach_kw["cold_quant"] = cfg["cold_quant"]
                    attach_kw["value_residual"] = cfg["value_residual"]
                horizonkv.attach(model, **attach_kw)

            arm_rec: dict[str, Any] = {
                "config": cfg,
                "ruler": [],
                "ruler_summary": {},
                "longbench_v2": [],
                "longbench_v2_summary": {},
            }

            # 1. RULER items
            for item in ruler_items:
                out = _greedy_generate_mlx(
                    model,
                    tokenizer,
                    item["prompt"],
                    arm_kind=arm_kind,
                    arm_cfg=cfg,
                    max_new_tokens=int(item["max_new_tokens"]),
                    nvme_dir=nvme_dir,
                )
                sc = score_ruler_prediction(out["prediction"], item["gold"])
                rec = {
                    "task": item["task"],
                    "target_tokens": item["target_tokens"],
                    "sample_idx": item["sample_idx"],
                    "depths": item["depths"],
                    "gold": item["gold"],
                    "score": round(sc, 4),
                    **out,
                }
                arm_rec["ruler"].append(rec)
                print(
                    f"  [RULER {item['target_tokens']} {item['task']} #{item['sample_idx']}] "
                    f"score={sc:.2f} | tok={out['prompt_tokens']} | kv={out['gpu_kv_mib']}MiB | "
                    f"host={out['l4_host_mib']}MiB | pf={out['prefill_tps']}t/s | dec={out['decode_tps']}t/s | pred={out['prediction'][:60]!r}",
                    flush=True,
                )

            if arm_rec["ruler"]:
                by_len: dict[str, Any] = {}
                for L in ruler_lengths:
                    sub = [r for r in arm_rec["ruler"] if r["target_tokens"] == L]
                    if not sub:
                        continue
                    task_means = {}
                    for t in ruler_tasks:
                        tsub = [r["score"] for r in sub if r["task"] == t]
                        if tsub:
                            task_means[t] = round(100.0 * float(np.mean(tsub)), 2)
                    by_len[str(L)] = {
                        "overall_pct": round(100.0 * float(np.mean([r["score"] for r in sub])), 2),
                        "by_task_pct": task_means,
                        "mean_gpu_kv_mib": round(float(np.mean([r["gpu_kv_mib"] for r in sub])), 2),
                        "mean_l4_host_mib": round(float(np.mean([r["l4_host_mib"] for r in sub])), 4),
                        "mean_l4_nvme_mib": round(float(np.mean([r["l4_nvme_mib"] for r in sub])), 2),
                        "mean_prefill_tps": round(float(np.mean([r["prefill_tps"] for r in sub])), 1),
                        "mean_decode_tps": round(float(np.mean([r["decode_tps"] for r in sub])), 2),
                        "max_peak_gpu_gib": round(float(max(r["peak_gpu_gib"] for r in sub)), 3),
                    }
                arm_rec["ruler_summary"] = by_len

            # 2. LongBench v2 items
            for item in lb2_items:
                out = _greedy_generate_mlx(
                    model,
                    tokenizer,
                    item["prompt"],
                    arm_kind=arm_kind,
                    arm_cfg=cfg,
                    max_new_tokens=128,
                    nvme_dir=nvme_dir,
                )
                extracted = extract_longbench_v2_answer(out["prediction"])
                correct = extracted == item["gold"]
                rec = {
                    "_id": item["_id"],
                    "domain": item["domain"],
                    "difficulty": item["difficulty"],
                    "gold": item["gold"],
                    "extracted": extracted,
                    "correct": correct,
                    **out,
                }
                arm_rec["longbench_v2"].append(rec)
                print(
                    f"  [LongBench-v2 {item['domain'][:18]} {out['prompt_tokens']}tok] "
                    f"gold={item['gold']} got={extracted} ok={correct} | kv={out['gpu_kv_mib']}MiB | pred={out['prediction'][:50]!r}",
                    flush=True,
                )

            if arm_rec["longbench_v2"]:
                sub = arm_rec["longbench_v2"]
                n_ok = sum(1 for r in sub if r["correct"])
                by_dom: dict[str, Any] = {}
                for dom in sorted({r["domain"] for r in sub}):
                    dsub = [r for r in sub if r["domain"] == dom]
                    dok = sum(1 for r in dsub if r["correct"])
                    by_dom[dom] = {"correct": dok, "total": len(dsub), "acc_pct": round(100.0 * dok / len(dsub), 2)}
                arm_rec["longbench_v2_summary"] = {
                    "correct": n_ok,
                    "total": len(sub),
                    "acc_pct": round(100.0 * n_ok / len(sub), 2),
                    "by_domain": by_dom,
                    "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in sub])), 1),
                    "mean_gpu_kv_mib": round(float(np.mean([r["gpu_kv_mib"] for r in sub])), 2),
                    "mean_l4_host_mib": round(float(np.mean([r["l4_host_mib"] for r in sub])), 4),
                    "mean_l4_nvme_mib": round(float(np.mean([r["l4_nvme_mib"] for r in sub])), 2),
                    "mean_prefill_tps": round(float(np.mean([r["prefill_tps"] for r in sub])), 1),
                    "mean_decode_tps": round(float(np.mean([r["decode_tps"] for r in sub])), 2),
                }

            results["arms"][arm_name] = arm_rec
            del model
            mx.clear_cache()
            gc.collect()

    return results


_TORCH_MLA_SUPPORTED_ARMS: tuple[str, ...] = (
    "stock_full_kv",
    "hkv_drop_int8",
    "hkv_v08_res_int8",
    "hkv_v08_res_wht4",
)
_MLX_DEFAULT_MODELS: tuple[str, ...] = ("mlx-community/Qwen2.5-7B-Instruct-1M-4bit",)
_MLX_DEFAULT_ARMS: tuple[str, ...] = (
    "stock_full_kv",
    "streaming_llm",
    "hkv_drop_int8",
    "hkv_v08_res_wht4",
)


def _validate_torch_arms(arms: list[str]) -> list[str]:
    if not arms:
        raise ValueError(
            f"--backend torch requires at least one arm from {list(_TORCH_MLA_SUPPORTED_ARMS)}."
        )
    unsupported = [a for a in arms if a not in _TORCH_MLA_SUPPORTED_ARMS]
    if unsupported:
        raise ValueError(
            f"Unsupported arm(s) for --backend torch: {unsupported}. "
            f"Supported Torch MLA arms: {list(_TORCH_MLA_SUPPORTED_ARMS)}."
        )
    return list(arms)


def _sync_torch_device(device: Any) -> None:
    import torch

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _resolve_torch_device(device_arg: str) -> Any:
    import torch

    req = str(device_arg).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA/ROCm is not available.")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Requested --device mps, but Apple MPS is not available.")
    return torch.device(req)


def _resolve_torch_dtype(dtype_arg: str, device: Any) -> tuple[str, Any]:
    import torch

    req = str(dtype_arg).strip().lower()
    if req == "auto":
        req = "bfloat16" if device.type == "cuda" else "float32"
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if req not in mapping:
        raise ValueError(f"Unsupported --dtype {dtype_arg!r}; choose from auto, bfloat16, float16, float32.")
    return req, mapping[req]


def _torch_hardware_provenance(device: Any, dtype_name: str) -> dict[str, Any]:
    import torch
    import transformers

    prov: dict[str, Any] = {
        "backend": "torch",
        "torch_version": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "transformers_version": transformers.__version__,
        "device": str(device),
        "dtype": dtype_name,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        prov["gpu_name"] = props.name
        gcn_arch = getattr(props, "gcnArchName", None)
        if gcn_arch:
            prov["gpu_arch"] = str(gcn_arch)
        elif hasattr(props, "major") and hasattr(props, "minor"):
            prov["gpu_arch"] = f"sm_{props.major}{props.minor}"
    return prov


def _torch_dynamic_cache_bytes(dc: Any) -> int:
    import torch

    total = 0
    if hasattr(dc, "layers") and dc.layers is not None:
        for layer in dc.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if isinstance(t, torch.Tensor):
                    total += int(t.numel() * t.element_size())
    elif hasattr(dc, "key_cache") and hasattr(dc, "value_cache"):
        for t in list(dc.key_cache) + list(dc.value_cache):
            if isinstance(t, torch.Tensor):
                total += int(t.numel() * t.element_size())
    return total


def _unwrap_hf_deepseek_mla(model: Any) -> None:
    """Restore original HF attention modules and forward method after a TorchHorizonMLASession arm."""
    from horizonkv.torch_mla import TorchHorizonMLAAttention

    inner = getattr(model, "model", None)
    for target in (inner, model):
        if target is not None and hasattr(target, "_hkv_orig_forward"):
            target.forward = target._hkv_orig_forward
            delattr(target, "_hkv_orig_forward")
            if hasattr(target, "_hkv_session_template"):
                delattr(target, "_hkv_session_template")

    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, TorchHorizonMLAAttention):
                setattr(parent, name, child.orig)

    if hasattr(model, "horizon_mla_session"):
        delattr(model, "horizon_mla_session")


def _format_prompt_with_chat_template(tokenizer: Any, prompt_text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                return prompt_text
        except Exception:
            return prompt_text
    return prompt_text


def _greedy_generate_torch(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    arm_kind: str,
    arm_cfg: dict[str, Any],
    max_new_tokens: int,
    nvme_dir: Path,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Run one prompt under one arm (stock or torch_mla) on PyTorch CUDA/ROCm/MPS/CPU."""
    import inspect

    import torch
    from transformers import DynamicCache

    from horizonkv.torch_mla import (
        prefill_torch_mla_layerwise_l4,
        wrap_hf_deepseek_mla,
    )

    formatted = _format_prompt_with_chat_template(tokenizer, prompt_text)
    prompt_ids = tokenizer.encode(formatted, add_special_tokens=False)
    prompt_len = len(prompt_ids)
    ids_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)

    eos_ids: set[int] = set()
    if getattr(tokenizer, "eos_token_id", None) is not None:
        et = tokenizer.eos_token_id
        if isinstance(et, (list, tuple, set)):
            eos_ids.update(int(x) for x in et)
        else:
            eos_ids.add(int(et))
    if getattr(tokenizer, "eos_token_ids", None):
        eos_ids.update(int(x) for x in tokenizer.eos_token_ids)

    params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in params else "past_key_values"

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    session: Any = None
    run_dir: Optional[Path] = None
    try:
        if arm_kind == "stock":
            _unwrap_hf_deepseek_mla(model)
            cache_obj: Any = DynamicCache()
        else:
            run_dir = Path(tempfile.mkdtemp(prefix="item_", dir=str(nvme_dir)))
            session = wrap_hf_deepseek_mla(
                model,
                disk_dir=run_dir,
                sink=int(arm_cfg.get("sink", 16)),
                hot_window=int(arm_cfg.get("hot_window", 512)),
                device=device,
                dtype=dtype,
                refresh_interval=int(arm_cfg.get("refresh_interval", 16)),
                sbox_size=int(arm_cfg.get("sbox_size", 8)),
                tier_policy=str(arm_cfg.get("tier_policy", "nvme")),
                cold_quant=str(arm_cfg.get("cold_quant", "int8")),
                value_residual=bool(arm_cfg.get("value_residual", False)),
                async_prefetch=bool(arm_cfg.get("async_prefetch", True)),
                unlink_on_close=True,
                overwrite=True,
            )
            cache_obj = session

        q_chunk = max(1, int(arm_cfg.get("q_chunk", 1024)))
        prefill_mode = str(arm_cfg.get("prefill_mode", "layerwise"))
        extra_prefill_kw: dict[str, Any] = {}
        if "logits_to_keep" in params:
            extra_prefill_kw["logits_to_keep"] = 1
        elif "num_logits_to_keep" in params:
            extra_prefill_kw["num_logits_to_keep"] = 1

        _sync_torch_device(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            if arm_kind != "stock" and prefill_mode == "layerwise":
                out_lw = prefill_torch_mla_layerwise_l4(
                    model, ids_t, cache_obj, chunk_q=q_chunk, return_last_only=True
                )
                last_logits = out_lw[0, -1, :].detach().to(dtype=torch.float32).clone()
                del out_lw
            else:
                last_logits = None
                for s0 in range(0, prompt_len, q_chunk):
                    s1 = min(s0 + q_chunk, prompt_len)
                    out = model(
                        ids_t[:, s0:s1],
                        **{cache_kw: cache_obj, "use_cache": True, **extra_prefill_kw},
                    )
                    if s1 == prompt_len:
                        # Clone the 1D last-token slice so deleting `out` immediately frees full-chunk logits storage.
                        last_logits = out.logits[0, -1, :].detach().to(dtype=torch.float32).clone()
                    del out
                assert last_logits is not None
        _sync_torch_device(device)
        t_prefill = time.perf_counter() - t0

        # Count only timed autoregressive decode forwards (unlike the legacy MLX loop,
        # the first token produced by prefill is excluded so immediate EOS reports 0.0 tok/s).
        gen_ids: list[int] = []
        decode_steps = 0
        next_tok = int(torch.argmax(last_logits).item())
        _sync_torch_device(device)
        t_dec0 = time.perf_counter()
        with torch.no_grad():
            for step in range(max_new_tokens):
                gen_ids.append(next_tok)
                if next_tok in eos_ids:
                    break
                if step + 1 >= max_new_tokens:
                    break
                tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                out_step = model(tok_t, **{cache_kw: cache_obj, "use_cache": True})
                decode_steps += 1
                next_tok = int(torch.argmax(out_step.logits[0, -1, :]).item())
                del out_step
        _sync_torch_device(device)
        t_dec = max(time.perf_counter() - t_dec0, 1e-6)
        decode_tps = round(decode_steps / t_dec, 2) if decode_steps > 0 else 0.0

        if arm_kind == "stock":
            gpu_kv_bytes = _torch_dynamic_cache_bytes(cache_obj)
            stats_out = {
                "gpu_kv_mib": round(gpu_kv_bytes / (1024 * 1024), 2),
                "l4_host_mib": 0.0,
                "l4_nvme_mib": 0.0,
            }
        else:
            st = session.stats()
            stats_out = {
                "gpu_kv_mib": round(float(st.get("gpu_kv_bytes", 0)) / (1024 * 1024), 2),
                "l4_host_mib": round(float(st.get("host_bytes", 0)) / (1024 * 1024), 4),
                "l4_nvme_mib": round(float(st.get("disk_bytes", 0)) / (1024 * 1024), 2),
            }

        peak_gpu_available = bool(device.type == "cuda" and torch.cuda.is_available())
        peak_gpu_gib: Optional[float] = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3), 3)
            if peak_gpu_available
            else None
        )

        pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "prompt_tokens": prompt_len,
            "gen_tokens": len(gen_ids),
            "decode_steps": decode_steps,
            "prefill_s": round(t_prefill, 3),
            "prefill_tps": round(prompt_len / max(t_prefill, 1e-6), 1),
            "decode_tps": decode_tps,
            "peak_gpu_gib": peak_gpu_gib,
            "peak_gpu_gib_available": peak_gpu_available,
            "prediction": pred_text,
            **stats_out,
        }
    finally:
        if session is not None:
            session.close()
        _unwrap_hf_deepseek_mla(model)
        if run_dir is not None:
            import shutil

            shutil.rmtree(run_dir, ignore_errors=True)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def run_model_suite_torch(
    model_id: str,
    *,
    suite: str,
    ruler_lengths: list[int],
    ruler_tasks: list[str],
    ruler_samples: int,
    lb2_samples_per_domain: int,
    lb2_min_tokens: int,
    lb2_max_tokens: int,
    arms: list[str],
    hot_window: int,
    refresh_interval: int,
    device_arg: str = "auto",
    dtype_arg: str = "auto",
    q_chunk: int = 1024,
    prefill_mode: str = "layerwise",
    trust_remote_code: bool = False,
    model_override: Optional[Any] = None,
    tokenizer_override: Optional[Any] = None,
    lb2_items_override: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate a HuggingFace PyTorch MLA model on official RULER and LongBench v2."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    validated_arms = _validate_torch_arms(arms)
    device = _resolve_torch_device(device_arg)
    dtype_name, dtype = _resolve_torch_dtype(dtype_arg, device)
    prov = _torch_hardware_provenance(device, dtype_name)

    print(f"\n=== Loading {model_id} (backend=torch, device={device}, dtype={dtype_name}) ===", flush=True)
    if tokenizer_override is not None:
        tokenizer = tokenizer_override
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=bool(trust_remote_code))

    if model_override is not None:
        model = model_override.to(device=device, dtype=dtype).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=bool(trust_remote_code)
        )
        model = model.to(device=device, dtype=dtype).eval()

    ruler_items: list[dict[str, Any]] = []
    if suite in ("ruler", "both"):
        for L in ruler_lengths:
            for task in ruler_tasks:
                for si in range(ruler_samples):
                    ruler_items.append(build_ruler_item(task, target_tokens=L, sample_idx=si, tokenizer=tokenizer))

    lb2_items: list[dict[str, Any]] = []
    if suite in ("longbench_v2", "both"):
        if lb2_items_override is not None:
            lb2_items = list(lb2_items_override)
        else:
            lb2_items = select_longbench_v2_subset(
                tokenizer,
                samples_per_domain=lb2_samples_per_domain,
                min_tokens=lb2_min_tokens,
                max_tokens=lb2_max_tokens,
            )
        print(
            f"Selected {len(lb2_items)} LongBench v2 items across {len({x['domain'] for x in lb2_items})} domains",
            flush=True,
        )

    arm_configs: dict[str, tuple[str, dict[str, Any]]] = {
        "stock_full_kv": ("stock", {"q_chunk": q_chunk}),
        "hkv_drop_int8": (
            "torch_mla",
            {
                "hot_window": hot_window,
                "refresh_interval": refresh_interval,
                "cold_quant": "int8",
                "value_residual": False,
                "prefill_mode": prefill_mode,
                "q_chunk": q_chunk,
                "sbox_size": 8,
                "tier_policy": "nvme",
            },
        ),
        "hkv_v08_res_int8": (
            "torch_mla",
            {
                "hot_window": hot_window,
                "refresh_interval": refresh_interval,
                "cold_quant": "int8",
                "value_residual": True,
                "prefill_mode": prefill_mode,
                "q_chunk": q_chunk,
                "sbox_size": 8,
                "tier_policy": "nvme",
            },
        ),
        "hkv_v08_res_wht4": (
            "torch_mla",
            {
                "hot_window": hot_window,
                "refresh_interval": refresh_interval,
                "cold_quant": "wht4",
                "value_residual": True,
                "prefill_mode": prefill_mode,
                "q_chunk": q_chunk,
                "sbox_size": 8,
                "tier_policy": "nvme",
            },
        ),
    }

    results: dict[str, Any] = {
        "model_id": model_id,
        "family": "torch_mla",
        "hardware": prov,
        "arms": {},
    }

    for arm_name in validated_arms:
        arm_kind, cfg = arm_configs[arm_name]
        print(f"\n--- [{model_id}] Arm: {arm_name} (torch_mla / {device}) ---", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"hkv_bench58_torch_{arm_name}_") as td:
            nvme_dir = Path(td)
            arm_rec: dict[str, Any] = {
                "config": cfg,
                "ruler": [],
                "ruler_summary": {},
                "longbench_v2": [],
                "longbench_v2_summary": {},
            }

            for item in ruler_items:
                out = _greedy_generate_torch(
                    model,
                    tokenizer,
                    item["prompt"],
                    arm_kind=arm_kind,
                    arm_cfg=cfg,
                    max_new_tokens=int(item["max_new_tokens"]),
                    nvme_dir=nvme_dir,
                    device=device,
                    dtype=dtype,
                )
                sc = score_ruler_prediction(out["prediction"], item["gold"])
                arm_rec["ruler"].append(
                    {
                        "task": item["task"],
                        "target_tokens": item["target_tokens"],
                        "sample_idx": item["sample_idx"],
                        "depths": item["depths"],
                        "gold": item["gold"],
                        "score": round(sc, 4),
                        **out,
                    }
                )
                print(
                    f"  [RULER {item['target_tokens']} {item['task']} #{item['sample_idx']}] "
                    f"score={sc:.2f} | tok={out['prompt_tokens']} | kv={out['gpu_kv_mib']}MiB | "
                    f"host={out['l4_host_mib']}MiB | pf={out['prefill_tps']}t/s | dec={out['decode_tps']}t/s",
                    flush=True,
                )

            if arm_rec["ruler"]:
                by_len: dict[str, Any] = {}
                for L in ruler_lengths:
                    sub = [r for r in arm_rec["ruler"] if r["target_tokens"] == L]
                    if not sub:
                        continue
                    task_means = {}
                    for t in ruler_tasks:
                        tsub = [r["score"] for r in sub if r["task"] == t]
                        if tsub:
                            task_means[t] = round(100.0 * float(np.mean(tsub)), 2)
                    avail_peaks = [
                        float(r["peak_gpu_gib"])
                        for r in sub
                        if r.get("peak_gpu_gib_available") and r.get("peak_gpu_gib") is not None
                    ]
                    by_len[str(L)] = {
                        "overall_pct": round(100.0 * float(np.mean([r["score"] for r in sub])), 2),
                        "by_task_pct": task_means,
                        "mean_gpu_kv_mib": round(float(np.mean([r["gpu_kv_mib"] for r in sub])), 2),
                        "mean_l4_host_mib": round(float(np.mean([r["l4_host_mib"] for r in sub])), 4),
                        "mean_l4_nvme_mib": round(float(np.mean([r["l4_nvme_mib"] for r in sub])), 2),
                        "mean_prefill_tps": round(float(np.mean([r["prefill_tps"] for r in sub])), 1),
                        "mean_decode_tps": round(float(np.mean([r["decode_tps"] for r in sub])), 2),
                        "max_peak_gpu_gib": round(max(avail_peaks), 3) if avail_peaks else None,
                    }
                arm_rec["ruler_summary"] = by_len

            for item in lb2_items:
                out = _greedy_generate_torch(
                    model,
                    tokenizer,
                    item["prompt"],
                    arm_kind=arm_kind,
                    arm_cfg=cfg,
                    max_new_tokens=128,
                    nvme_dir=nvme_dir,
                    device=device,
                    dtype=dtype,
                )
                extracted = extract_longbench_v2_answer(out["prediction"])
                correct = extracted == item["gold"]
                arm_rec["longbench_v2"].append(
                    {
                        "_id": item["_id"],
                        "domain": item["domain"],
                        "difficulty": item["difficulty"],
                        "gold": item["gold"],
                        "extracted": extracted,
                        "correct": correct,
                        **out,
                    }
                )
                print(
                    f"  [LongBench-v2 {item['domain'][:18]} {out['prompt_tokens']}tok] "
                    f"gold={item['gold']} got={extracted} ok={correct} | kv={out['gpu_kv_mib']}MiB",
                    flush=True,
                )

            if arm_rec["longbench_v2"]:
                sub = arm_rec["longbench_v2"]
                n_ok = sum(1 for r in sub if r["correct"])
                by_dom: dict[str, Any] = {}
                for dom in sorted({r["domain"] for r in sub}):
                    dsub = [r for r in sub if r["domain"] == dom]
                    dok = sum(1 for r in dsub if r["correct"])
                    by_dom[dom] = {"correct": dok, "total": len(dsub), "acc_pct": round(100.0 * dok / len(dsub), 2)}
                arm_rec["longbench_v2_summary"] = {
                    "correct": n_ok,
                    "total": len(sub),
                    "acc_pct": round(100.0 * n_ok / len(sub), 2),
                    "by_domain": by_dom,
                    "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in sub])), 1),
                    "mean_gpu_kv_mib": round(float(np.mean([r["gpu_kv_mib"] for r in sub])), 2),
                    "mean_l4_host_mib": round(float(np.mean([r["l4_host_mib"] for r in sub])), 4),
                    "mean_l4_nvme_mib": round(float(np.mean([r["l4_nvme_mib"] for r in sub])), 2),
                    "mean_prefill_tps": round(float(np.mean([r["prefill_tps"] for r in sub])), 1),
                    "mean_decode_tps": round(float(np.mean([r["decode_tps"] for r in sub])), 2),
                }

            results["arms"][arm_name] = arm_rec

    if model_override is None:
        del model
        gc.collect()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="HorizonKV Standardized External Benchmark Suite (RULER & LongBench v2)")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only self-check of task builders and graders.")
    ap.add_argument(
        "--backend",
        choices=("mlx", "torch"),
        default="mlx",
        help="Execution backend: 'mlx' (Apple Silicon / MLX-CUDA) or 'torch' (PyTorch CUDA/ROCm/MPS/CPU HF MLA).",
    )
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="PyTorch device (--backend torch).")
    ap.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="PyTorch dtype (--backend torch).",
    )
    ap.add_argument("--q-chunk", type=int, default=1024, help="Prefill chunk size (--backend torch).")
    ap.add_argument(
        "--prefill-mode",
        choices=("layerwise", "streaming"),
        default="layerwise",
        help="HorizonKV prefill mode (--backend torch).",
    )
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Explicitly allow HuggingFace remote code when loading models/tokenizers (--backend torch).",
    )
    ap.add_argument("--suite", choices=("ruler", "longbench_v2", "both"), default="both")
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs to evaluate sequentially (defaults to Qwen2.5-7B MLX for --backend mlx; required for --backend torch).",
    )
    ap.add_argument("--ruler-lengths", nargs="+", type=int, default=[32768])
    ap.add_argument(
        "--ruler-tasks",
        nargs="+",
        default=["niah_multikey_2", "niah_multivalue", "niah_multiquery", "vt", "cwe"],
    )
    ap.add_argument("--ruler-samples", type=int, default=2, help="Samples per (length, task) pair.")
    ap.add_argument("--lb2-samples-per-domain", type=int, default=2, help="LongBench v2 items per official domain (6 domains total).")
    ap.add_argument("--lb2-min-tokens", type=int, default=12000)
    ap.add_argument("--lb2-max-tokens", type=int, default=36000)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=None,
        help="Evaluation arms (backend-specific defaults when omitted).",
    )
    ap.add_argument("--hot-window", type=int, default=512)
    ap.add_argument("--l2-slots", type=int, default=256)
    ap.add_argument("--refresh-interval", type=int, default=16)
    ap.add_argument("--out", type=str, default=None, help="Output JSON receipt path.")
    args = ap.parse_args()

    if args.dry_run:
        rep = _run_dry_check()
        print(json.dumps(rep, indent=2))
        return 0

    if args.backend == "torch":
        if not args.models:
            ap.error("--backend torch requires an explicit HuggingFace MLA checkpoint via --models <model_id>.")
        resolved_models = list(args.models)
        try:
            resolved_arms = _validate_torch_arms(
                list(_TORCH_MLA_SUPPORTED_ARMS) if args.arms is None else list(args.arms)
            )
        except ValueError as exc:
            ap.error(str(exc))
    else:
        resolved_models = list(_MLX_DEFAULT_MODELS) if args.models is None else list(args.models)
        resolved_arms = list(_MLX_DEFAULT_ARMS) if args.arms is None else list(args.arms)

    t_all = time.perf_counter()
    report: dict[str, Any] = {
        "benchmark": "horizonkv_ruler_longbench_v2",
        "version": horizonkv.__version__,
        "git_sha": _git_sha(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "native": _public_native_info(),
        "source_fingerprints": {
            "scripts/58_bench_ruler_longbench_v2.py": _file_sha16("scripts/58_bench_ruler_longbench_v2.py"),
            "horizonkv/attach.py": _file_sha16("horizonkv/attach.py"),
            "horizonkv/gqa_cache.py": _file_sha16("horizonkv/gqa_cache.py"),
            "horizonkv/mla.py": _file_sha16("horizonkv/mla.py"),
            "horizonkv/torch_mla.py": _file_sha16("horizonkv/torch_mla.py"),
            "palimpsest/mlx_x0/l4_archive.py": _file_sha16("palimpsest/mlx_x0/l4_archive.py"),
            "palimpsest/mlx_x0/qwen4_hkv.py": _file_sha16("palimpsest/mlx_x0/qwen4_hkv.py"),
        },
        "backend": args.backend,
        "suite": args.suite,
        "ruler_lengths": args.ruler_lengths,
        "ruler_tasks": args.ruler_tasks,
        "ruler_samples_per_task": args.ruler_samples,
        "lb2_samples_per_domain": args.lb2_samples_per_domain,
        "models": [],
    }

    for mid in resolved_models:
        if args.backend == "torch":
            mres = run_model_suite_torch(
                mid,
                suite=args.suite,
                ruler_lengths=args.ruler_lengths,
                ruler_tasks=args.ruler_tasks,
                ruler_samples=args.ruler_samples,
                lb2_samples_per_domain=args.lb2_samples_per_domain,
                lb2_min_tokens=args.lb2_min_tokens,
                lb2_max_tokens=args.lb2_max_tokens,
                arms=resolved_arms,
                hot_window=args.hot_window,
                refresh_interval=args.refresh_interval,
                device_arg=args.device,
                dtype_arg=args.dtype,
                q_chunk=args.q_chunk,
                prefill_mode=args.prefill_mode,
                trust_remote_code=args.trust_remote_code,
            )
        else:
            mres = run_model_suite(
                mid,
                suite=args.suite,
                ruler_lengths=args.ruler_lengths,
                ruler_tasks=args.ruler_tasks,
                ruler_samples=args.ruler_samples,
                lb2_samples_per_domain=args.lb2_samples_per_domain,
                lb2_min_tokens=args.lb2_min_tokens,
                lb2_max_tokens=args.lb2_max_tokens,
                arms=resolved_arms,
                hot_window=args.hot_window,
                l2_slots=args.l2_slots,
                refresh_interval=args.refresh_interval,
            )
        report["models"].append(mres)

    report["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved receipt to {out_p} (wall={report['total_wall_s']} s)", flush=True)
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
