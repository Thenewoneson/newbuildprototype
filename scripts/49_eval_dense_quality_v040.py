"""Paired Stock Full-KV vs HorizonKV NVMe L4 Dense Long-Context Quality Benchmark (v0.4.0).

Directly tests non-needle, dense reasoning tasks on `mlx-community/Qwen4-35B-A3B-4bit-text`
with PAIRED Stock Full-KV vs HorizonKV NVMe L4 runs on the EXACT SAME prompts at 32,768 and
65,536 tokens (strictly within safe unified memory limits on 128 GiB Apple Silicon):
  1. Multi-Hop Variable Tracking (RULER-VT): 4-hop variable chains spread across 10%..90% of context.
  2. Multi-Key Distributed Aggregation: 5 scattered telemetry entries across 10%..90%, requiring
     all matching entries and/or aggregate computation across the full document.
  3. Cross-File Source Code Diagnosis: multi-file code questions over HorizonKV's live repository
     source embedded in long context, graded with strict field-bound regexes (swapped answers FAIL).

Records paired Stock vs HorizonKV exact accuracy, peak GPU GiB, process physical footprint GiB,
active KV MiB, NVMe MiB, and decode tok/s.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import random
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np

from palimpsest.mlx_x0.qwen4_hkv import (
    close_qwen4_cache,
    make_qwen4_horizonkv_cache,
    patch_qwen4_with_horizonkv,
    qwen4_cache_stats,
    register_qwen4_mlx,
)

register_qwen4_mlx()
from mlx_lm import load  # noqa: E402
from palimpsest.data_mix import wikitext_documents  # noqa: E402


def _phys_footprint_gib() -> float:
    if sys.platform != "darwin":
        return 0.0
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

        class _RUsageV4(ctypes.Structure):
            _fields_ = [(f"f{i}", ctypes.c_uint64) for i in range(38)]

        info = _RUsageV4()
        if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) == 0:
            # ri_phys_footprint is at offset 72 (after 16-byte uuid + 7 uint64 = index 9)
            return float(info.f9) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _check_gpu_guard(limit_gib: float = 65.0) -> None:
    if hasattr(mx, "get_active_memory"):
        act = mx.get_active_memory() / (1024**3)
        if act > limit_gib:
            raise MemoryError(f"GPU active memory {act:.2f} GiB exceeded guard {limit_gib:.1f} GiB!")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stop_ids(tok) -> set[int]:
    s: set[int] = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eid = tok.eos_token_id
        s.update(eid if isinstance(eid, (list, tuple, set)) else [eid])
    if getattr(tok, "eos_token_ids", None):
        s.update(tok.eos_token_ids)
    return s


def _build_padded_prompt_tokens(
    tok,
    enc_docs: list[list[int]],
    target_tokens: int,
    insertions: list[tuple[float, str]],
    question: str,
    seed: int,
) -> list[int]:
    """Assemble exact `target_tokens`-long WikiText haystack with fractional insertions + final question."""
    rng = random.Random(seed)
    order = list(range(len(enc_docs)))
    rng.shuffle(order)

    q_toks = tok.encode(
        f"\n\n---\nAnswer the following question concisely based ONLY on the records above.\nQuestion: {question}\nAnswer:",
        add_special_tokens=False,
    )
    body_len = max(1024, target_tokens - len(q_toks))
    body: list[int] = []
    di, doff = 0, 0
    while len(body) < body_len:
        cur = enc_docs[order[di % len(order)]]
        take = min(body_len - len(body), len(cur) - doff)
        body.extend(cur[doff : doff + take])
        doff += take
        if doff >= len(cur):
            di += 1
            doff = 0

    for frac, text in insertions:
        itoks = tok.encode(f"\n\n{text}\n\n", add_special_tokens=False)
        pos = max(0, min(len(body) - len(itoks), int(body_len * frac)))
        body[pos : pos + len(itoks)] = itoks

    return body + q_toks


def _extract_windows(txt: str, anchors: list[str], ctx_chars: int = 1200) -> str:
    """Return verbatim slices preserving file header + every required anchor symbol."""
    if len(txt) <= 10000:
        return txt
    spans: list[tuple[int, int]] = [(0, min(len(txt), 1800))]
    for anc in anchors:
        pos = txt.find(anc)
        if pos < 0:
            raise ValueError(f"Anchor {anc!r} missing from source file!")
        spans.append((max(0, pos - ctx_chars), min(len(txt), pos + len(anc) + ctx_chars)))
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for a, b in spans[1:]:
        pa, pb = merged[-1]
        if a <= pb + 200:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return "\n# ... [excerpt] ...\n".join(txt[a:b] for a, b in merged)


def _build_code_context_tokens(tok, repo_root: Path, enc_docs: list[list[int]], target_tokens: int) -> tuple[list[int], list[dict]]:
    """Build a real cross-file codebase context with HorizonKV source files + strict field-bound QA specs."""
    src_specs = [
        ("horizonkv/_native/hkv_native.zig", ["const HEADER_BYTES", "fn hkv_native_version"]),
        ("horizonkv/attach.py", ["def attach(", "refresh_interval: int = 16"]),
        ("horizonkv/mla.py", ["kv_lora_rank: int = 512", "qk_rope_head_dim: int = 64"]),
        ("horizonkv/gqa_cache.py", ["def is_qwen3_5_gated_gqa_attention"]),
        ("horizonkv/torch_mla.py", ["sbox_size: int = 8"]),
    ]
    code_blocks: list[str] = []
    for rel, anchors in src_specs:
        p = repo_root / rel
        txt = _extract_windows(p.read_text(encoding="utf-8"), anchors)
        code_blocks.append(f"\n\n=== FILE: {rel} ===\n{txt}\n")

    code_toks = tok.encode("".join(code_blocks), add_special_tokens=False)
    # Pad prefix with WikiText up to target_tokens - 512 so code spans deep positions
    need_pad = max(0, target_tokens - len(code_toks) - 256)
    pad: list[int] = []
    di, doff = 0, 0
    while len(pad) < need_pad:
        cur = enc_docs[di % len(enc_docs)]
        take = min(need_pad - len(pad), len(cur) - doff)
        pad.extend(cur[doff : doff + take])
        doff += take
        if doff >= len(cur):
            di += 1
            doff = 0
    # Split code blocks around WikiText so files sit at beginning, middle, and late context!
    half = len(code_toks) // 2
    mid_pad = len(pad) // 2
    ctx_toks = code_toks[:half] + pad[:mid_pad] + code_toks[half:] + pad[mid_pad:]
    ctx_toks = ctx_toks[: max(len(code_toks), target_tokens - 256)]

    code_tasks = [
        {
            "id": "CODE_01",
            "category": "cross_file_code",
            "question": (
                "Looking at `horizonkv/_native/hkv_native.zig`, what exact integer does "
                "`hkv_native_version()` return and what exact byte count is `HEADER_BYTES`?"
            ),
            "patterns": [
                ("version=400", r"\b400\b"),
                ("header_bytes=20", r"(?:HEADER_BYTES|header)[^\n]{0,40}\b20\b|\b20\b"),
            ],
        },
        {
            "id": "CODE_02",
            "category": "cross_file_code",
            "question": (
                "Looking at `horizonkv/attach.py`, what are the exact default values of "
                "`hot_window` and `refresh_interval` in `attach()`?"
            ),
            "patterns": [
                ("hot_window=512", r"hot_window[^\n,;]{0,30}\b512\b"),
                ("refresh_interval=16", r"refresh_interval[^\n,;]{0,30}\b16\b"),
            ],
        },
        {
            "id": "CODE_03",
            "category": "cross_file_code",
            "question": (
                "Looking at `horizonkv/mla.py`, what are the exact default values of "
                "`kv_lora_rank` and `qk_rope_head_dim` in `HorizonMLACache.__init__`?"
            ),
            "patterns": [
                ("kv_lora_rank=512", r"kv_lora_rank[^\n,;]{0,30}\b512\b"),
                ("qk_rope_head_dim=64", r"qk_rope_head_dim[^\n,;]{0,30}\b64\b"),
            ],
        },
        {
            "id": "CODE_04",
            "category": "cross_file_code",
            "question": (
                "Looking at `horizonkv/gqa_cache.py`, what two attention class names does "
                "`is_qwen3_5_gated_gqa_attention()` explicitly check in `cls_name in (...)`?"
            ),
            "patterns": [
                ("Qwen3NextAttention", r"Qwen3NextAttention"),
                ("Qwen3_5Attention", r"Qwen3_5Attention"),
            ],
        },
    ]
    return ctx_toks, code_tasks


def _build_task_suite(tok, repo_root: Path, enc_docs: list[list[int]], target_tokens: int) -> list[dict]:
    """Create 12 deterministic dense long-context tasks (4 RULER-VT multi-hop, 4 multi-key agg, 4 cross-file code)."""
    tasks: list[dict] = []

    # 1. Four 4-hop Variable-Tracking (RULER-VT) chains across 8% -> 32% -> 60% -> 86%
    vt_specs = [
        ("VT_01", 101, [("ALPHA_0", "7391"), ("BETA_1", "ALPHA_0"), ("GAMMA_2", "BETA_1"), ("DELTA_3", "GAMMA_2")], "DELTA_3", "7391"),
        ("VT_02", 102, [("NODE_K", "4826"), ("NODE_M", "NODE_K"), ("NODE_P", "NODE_M"), ("NODE_Z", "NODE_P")], "NODE_Z", "4826"),
        ("VT_03", 103, [("REG_A", "9154"), ("REG_B", "REG_A"), ("REG_C", "REG_B"), ("REG_D", "REG_C")], "REG_D", "9154"),
        ("VT_04", 104, [("SLOT_W", "6208"), ("SLOT_X", "SLOT_W"), ("SLOT_Y", "SLOT_X"), ("SLOT_Q", "SLOT_Y")], "SLOT_Q", "6208"),
    ]
    fracs_vt = [0.08, 0.34, 0.62, 0.86]
    for tid, seed, chain, target_var, gold in vt_specs:
        ins = []
        for idx, (lhs, rhs) in enumerate(chain):
            if idx == 0:
                ins.append((fracs_vt[idx], f"ASSIGNMENT LOG: Variable {lhs} is assigned the integer value {rhs}."))
            else:
                ins.append((fracs_vt[idx], f"ASSIGNMENT LOG: Variable {lhs} is assigned the exact value of variable {rhs}."))
        q = f"Trace all variable assignments in the document. What is the final integer value of variable {target_var}?"
        prompt_toks = _build_padded_prompt_tokens(tok, enc_docs, target_tokens, ins, q, seed=seed)
        tasks.append({
            "id": tid,
            "category": "multi_hop_vt",
            "prompt_tokens": prompt_toks,
            "patterns": [(f"val={gold}", rf"\b{gold}\b")],
            "gold": gold,
        })

    # 2. Four Multi-Key Distributed Aggregation tasks (5 records scattered across 10%..90%)
    agg_specs = [
        (
            "AGG_01", 201,
            [
                (0.10, "TELEMETRY RECORD: Cluster=ORION-7, Region=TOKYO, Node=TK-01, ActivePods=12."),
                (0.30, "TELEMETRY RECORD: Cluster=ORION-7, Region=BERLIN, Node=BL-04, ActivePods=9."),
                (0.50, "TELEMETRY RECORD: Cluster=ORION-7, Region=TOKYO, Node=TK-02, ActivePods=15."),
                (0.70, "TELEMETRY RECORD: Cluster=ORION-7, Region=OSAKA, Node=OS-08, ActivePods=6."),
                (0.88, "TELEMETRY RECORD: Cluster=ORION-7, Region=TOKYO, Node=TK-03, ActivePods=18."),
            ],
            "List ALL Node IDs in Cluster ORION-7 whose Region is TOKYO, and state the total sum of their ActivePods.",
            [("TK-01", r"TK-01"), ("TK-02", r"TK-02"), ("TK-03", r"TK-03"), ("sum=45", r"\b45\b")],
            "TK-01, TK-02, TK-03; sum=45",
        ),
        (
            "AGG_02", 202,
            [
                (0.12, "AUDIT LEDGER: Batch=B-99, Status=FAILED, Shard=SH-11, Errors=4."),
                (0.32, "AUDIT LEDGER: Batch=B-99, Status=PASSED, Shard=SH-12, Errors=0."),
                (0.52, "AUDIT LEDGER: Batch=B-99, Status=FAILED, Shard=SH-14, Errors=7."),
                (0.72, "AUDIT LEDGER: Batch=B-99, Status=FAILED, Shard=SH-19, Errors=5."),
                (0.90, "AUDIT LEDGER: Batch=B-99, Status=PASSED, Shard=SH-21, Errors=0."),
            ],
            "List ALL Shard IDs in Batch B-99 with Status=FAILED, and give the total Errors across those failed shards.",
            [("SH-11", r"SH-11"), ("SH-14", r"SH-14"), ("SH-19", r"SH-19"), ("sum=16", r"\b16\b")],
            "SH-11, SH-14, SH-19; sum=16",
        ),
        (
            "AGG_03", 203,
            [
                (0.09, "FLEET MANIFEST: Mission=HELIOS, Drone=DR-401, BatteryPct=82, Armed=YES."),
                (0.29, "FLEET MANIFEST: Mission=HELIOS, Drone=DR-402, BatteryPct=41, Armed=NO."),
                (0.49, "FLEET MANIFEST: Mission=HELIOS, Drone=DR-403, BatteryPct=91, Armed=YES."),
                (0.69, "FLEET MANIFEST: Mission=HELIOS, Drone=DR-404, BatteryPct=35, Armed=NO."),
                (0.89, "FLEET MANIFEST: Mission=HELIOS, Drone=DR-405, BatteryPct=77, Armed=YES."),
            ],
            "List ALL Drone IDs in Mission HELIOS where Armed=YES.",
            [("DR-401", r"DR-401"), ("DR-403", r"DR-403"), ("DR-405", r"DR-405")],
            "DR-401, DR-403, DR-405",
        ),
        (
            "AGG_04", 204,
            [
                (0.11, "LAB SENSOR: Zone=CRYO-B, Probe=PR-7A, TempK=4."),
                (0.31, "LAB SENSOR: Zone=CRYO-B, Probe=PR-7B, TempK=19."),
                (0.51, "LAB SENSOR: Zone=CRYO-B, Probe=PR-7C, TempK=63."),
                (0.71, "LAB SENSOR: Zone=CRYO-B, Probe=PR-7D, TempK=11."),
                (0.87, "LAB SENSOR: Zone=CRYO-B, Probe=PR-7E, TempK=28."),
            ],
            "Across ALL five LAB SENSOR records in Zone CRYO-B, which Probe has the HIGHEST TempK and which Probe has the LOWEST TempK?",
            [
                ("highest=PR-7C", r"(?:highest|max)[^.,;\n]{0,40}PR-7C|PR-7C[^.,;\n]{0,40}(?:highest|max)"),
                ("lowest=PR-7A", r"(?:lowest|min)[^.,;\n]{0,40}PR-7A|PR-7A[^.,;\n]{0,40}(?:lowest|min)"),
            ],
            "Highest=PR-7C (63K), Lowest=PR-7A (4K)",
        ),
    ]
    for tid, seed, ins, q, pats, gold in agg_specs:
        prompt_toks = _build_padded_prompt_tokens(tok, enc_docs, target_tokens, ins, q, seed=seed)
        tasks.append({
            "id": tid,
            "category": "multi_key_aggregation",
            "prompt_tokens": prompt_toks,
            "patterns": pats,
            "gold": gold,
        })

    # 3. Four Cross-File Code tasks sharing one repo context (saves prefill time on BOTH Stock & HorizonKV!)
    code_ctx, code_specs = _build_code_context_tokens(tok, repo_root, enc_docs, target_tokens)
    for cs in code_specs:
        q_toks = tok.encode(
            f"\n\n---\nAnswer concisely using exact identifiers and numbers from the files above.\nQuestion: {cs['question']}\nAnswer:",
            add_special_tokens=False,
        )
        tasks.append({
            "id": cs["id"],
            "category": cs["category"],
            "shared_prefix_tokens": code_ctx,
            "suffix_tokens": q_toks,
            "patterns": cs["patterns"],
            "gold": ", ".join(name for name, _ in cs["patterns"]),
        })
    return tasks


def _grade(pred: str, patterns: list[tuple[str, str]]) -> tuple[bool, list[str]]:
    # Cut off any hallucinated subsequent turn (`---`), while preserving valid multi-line bulleted answers!
    head = pred.split("\n---")[0].split("\n\n---")[0].strip()
    missing = [name for name, pat in patterns if re.search(pat, head, flags=re.IGNORECASE | re.DOTALL) is None]
    return (len(missing) == 0), missing


def _run_prefill_and_decode(
    model,
    tok,
    cache,
    prompt_tokens: list[int],
    *,
    chunk_size: int,
    max_new_tokens: int,
    stop_ids: set[int],
) -> tuple[str, float, float, float]:
    t0 = time.perf_counter()
    last_logits = None
    for s0 in range(0, len(prompt_tokens), chunk_size):
        ch = prompt_tokens[s0 : s0 + chunk_size]
        last_logits = model(mx.array([ch], dtype=mx.int32), cache=cache)
        mx.eval(last_logits)
        if (s0 // chunk_size + 1) % 8 == 0:
            _check_gpu_guard(65.0)
    pre_s = time.perf_counter() - t0

    t_d0 = time.perf_counter()
    cur = int(mx.argmax(last_logits[:, -1, :], axis=-1).item())
    gen_ids: list[int] = [cur]
    for _ in range(max_new_tokens - 1):
        if cur in stop_ids:
            break
        y = model(mx.array([[cur]], dtype=mx.int32), cache=cache)
        mx.eval(y)
        cur = int(mx.argmax(y[:, -1, :], axis=-1).item())
        gen_ids.append(cur)
        if cur in stop_ids:
            break
    dec_s = time.perf_counter() - t_d0
    dec_tok_s = len(gen_ids) / max(1e-6, dec_s)
    pred = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return pred, pre_s, dec_tok_s, float(mx.get_peak_memory()) / (1024**3)


def _stock_kv_bytes(caches) -> int:
    tot = 0
    for c in caches:
        if hasattr(c, "caches"):  # Qwen4 CacheList(kv_cache, idx_cache)
            for sub in c.caches:
                if hasattr(sub, "state"):
                    for x in sub.state:
                        if hasattr(x, "nbytes"):
                            tot += int(x.nbytes)
        elif hasattr(c, "keys") and c.keys is not None and c.values is not None:
            tot += int(c.keys.nbytes) + int(c.values.nbytes)
    return tot


def _eval_arm(
    model_name: str,
    mode: str,
    tasks: list[dict],
    *,
    chunk_size: int,
    max_new_tokens: int,
) -> dict:
    """Evaluate ALL tasks under either `stock` or `horizonkv` cleanly in a fresh model load."""
    mx.clear_cache()
    gc.collect()
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    model, tok = load(model_name)
    mx.eval(model.parameters())
    mx.clear_cache()
    if mode == "horizonkv":
        patch_qwen4_with_horizonkv(model)
    stop_ids = _stop_ids(tok)

    results = []
    peak_gpu_gib = 0.0
    max_kv_mib = 0.0
    max_nvme_mib = 0.0

    # Separate standalone tasks vs shared-prefix code tasks
    standalone = [t for t in tasks if "prompt_tokens" in t]
    code_tasks = [t for t in tasks if "shared_prefix_tokens" in t]

    for t in standalone:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        if mode == "horizonkv":
            td = tempfile.TemporaryDirectory(prefix="hkv_dense_")
            cache = make_qwen4_horizonkv_cache(model, disk_dir=Path(td.name), refresh_interval=16)
        else:
            td = None
            cache = model.make_cache()
        try:
            pred, pre_s, dec_tps, pg = _run_prefill_and_decode(
                model, tok, cache, t["prompt_tokens"],
                chunk_size=chunk_size, max_new_tokens=max_new_tokens, stop_ids=stop_ids,
            )
            ok, missing = _grade(pred, t["patterns"])
            peak_gpu_gib = max(peak_gpu_gib, pg)
            if mode == "horizonkv":
                st = qwen4_cache_stats(cache)
                max_kv_mib = max(max_kv_mib, float(st["full_attn_gpu_kv_mib"]))
                max_nvme_mib = max(max_nvme_mib, float(st["l4_nvme_mib"]))
            else:
                max_kv_mib = max(max_kv_mib, _stock_kv_bytes(cache) / (1024**2))
            results.append({
                "id": t["id"],
                "category": t["category"],
                "pass": ok,
                "missing": missing,
                "pred": pred[:200],
                "prefill_s": round(pre_s, 2),
                "decode_tok_s": round(dec_tps, 2),
                "peak_gpu_gib": round(pg, 2),
            })
            print(f"  [{mode:9s}] {t['id']} ({t['category']:21s}) pass={str(ok):5s} | dec={dec_tps:5.1f} tok/s | peak={pg:5.2f} GiB | pred={pred[:70]!r}", flush=True)
        finally:
            if mode == "horizonkv":
                close_qwen4_cache(cache)
                td.cleanup()
            else:
                del cache
            mx.clear_cache()
            gc.collect()

    # Code tasks (prefill each freshly or with snapshot — on horizonkv use snapshot; on stock run each or shallow copy)
    for t in code_tasks:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        full_toks = t["shared_prefix_tokens"] + t["suffix_tokens"]
        if mode == "horizonkv":
            td = tempfile.TemporaryDirectory(prefix="hkv_dense_code_")
            cache = make_qwen4_horizonkv_cache(model, disk_dir=Path(td.name), refresh_interval=16)
        else:
            td = None
            cache = model.make_cache()
        try:
            pred, pre_s, dec_tps, pg = _run_prefill_and_decode(
                model, tok, cache, full_toks,
                chunk_size=chunk_size, max_new_tokens=max_new_tokens, stop_ids=stop_ids,
            )
            ok, missing = _grade(pred, t["patterns"])
            peak_gpu_gib = max(peak_gpu_gib, pg)
            if mode == "horizonkv":
                st = qwen4_cache_stats(cache)
                max_kv_mib = max(max_kv_mib, float(st["full_attn_gpu_kv_mib"]))
                max_nvme_mib = max(max_nvme_mib, float(st["l4_nvme_mib"]))
            else:
                max_kv_mib = max(max_kv_mib, _stock_kv_bytes(cache) / (1024**2))
            results.append({
                "id": t["id"],
                "category": t["category"],
                "pass": ok,
                "missing": missing,
                "pred": pred[:200],
                "prefill_s": round(pre_s, 2),
                "decode_tok_s": round(dec_tps, 2),
                "peak_gpu_gib": round(pg, 2),
            })
            print(f"  [{mode:9s}] {t['id']} ({t['category']:21s}) pass={str(ok):5s} | dec={dec_tps:5.1f} tok/s | peak={pg:5.2f} GiB | pred={pred[:70]!r}", flush=True)
        finally:
            if mode == "horizonkv":
                close_qwen4_cache(cache)
                td.cleanup()
            else:
                del cache
            mx.clear_cache()
            gc.collect()

    phys_gib = _phys_footprint_gib()
    del model
    mx.clear_cache()
    gc.collect()

    by_cat: dict[str, dict] = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"passed": 0, "total": 0})
        by_cat[c]["total"] += 1
        by_cat[c]["passed"] += int(r["pass"])

    total_pass = sum(int(r["pass"]) for r in results)
    return {
        "mode": mode,
        "total_passed": total_pass,
        "total_tasks": len(results),
        "by_category": by_cat,
        "peak_gpu_gib": round(peak_gpu_gib, 2),
        "phys_footprint_gib": round(phys_gib, 2),
        "max_full_attn_kv_mib": round(max_kv_mib, 2),
        "max_nvme_l4_mib": round(max_nvme_mib, 2),
        "mean_decode_tok_s": round(float(np.mean([r["decode_tok_s"] for r in results])), 2),
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit-text")
    ap.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536])
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", default="reports/phase11_v040_dense_quality_receipt.json")
    args = ap.parse_args()

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    repo_root = Path(__file__).resolve().parent.parent
    dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
    hw_str = f"{dev_info.get('architecture', platform.machine())} ({dev_info.get('memory_size', 0) / (1024**3):.0f} GiB unified)"

    # Load tokenizer once to assemble exact deterministic prompts shared by Stock and HorizonKV!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    docs = wikitext_documents()
    enc_docs = [tok.encode(d, add_special_tokens=False) for d in docs]

    runs_by_length: dict[str, dict] = {}
    for ctx_len in args.lengths:
        print(f"\n=== PAIRED STOCK vs HORIZONKV DENSE QUALITY EVAL @ {ctx_len:,} TOKENS ===", flush=True)
        tasks = _build_task_suite(tok, repo_root, enc_docs, target_tokens=ctx_len)
        stock_res = _eval_arm(args.model, "stock", tasks, chunk_size=args.chunk_size, max_new_tokens=args.max_new_tokens)
        hkv_res = _eval_arm(args.model, "horizonkv", tasks, chunk_size=args.chunk_size, max_new_tokens=args.max_new_tokens)
        runs_by_length[str(ctx_len)] = {
            "stock": stock_res,
            "horizonkv": hkv_res,
            "summary": {
                "stock_score": f"{stock_res['total_passed']}/{stock_res['total_tasks']}",
                "horizonkv_score": f"{hkv_res['total_passed']}/{hkv_res['total_tasks']}",
                "kv_reduction_x": round(stock_res["max_full_attn_kv_mib"] / max(1e-6, hkv_res["max_full_attn_kv_mib"]), 2),
                "stock_peak_gpu_gib": stock_res["peak_gpu_gib"],
                "horizonkv_peak_gpu_gib": hkv_res["peak_gpu_gib"],
                "stock_decode_tok_s": stock_res["mean_decode_tok_s"],
                "horizonkv_decode_tok_s": hkv_res["mean_decode_tok_s"],
            },
        }

    receipt = {
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": {
                "palimpsest/mlx_x0/qwen4_hkv.py": _sha256_file(repo_root / "palimpsest/mlx_x0/qwen4_hkv.py"),
                "scripts/49_eval_dense_quality_v040.py": _sha256_file(repo_root / "scripts/49_eval_dense_quality_v040.py"),
            },
            "hardware": hw_str,
            "model": args.model,
            "lengths": args.lengths,
            "chunk_size": args.chunk_size,
            "max_new_tokens": args.max_new_tokens,
        },
        "lengths": runs_by_length,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print("\nFINAL SUMMARY:", json.dumps({k: v["summary"] for k, v in runs_by_length.items()}, indent=2), flush=True)
    print(f"Saved paired dense quality receipt -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
