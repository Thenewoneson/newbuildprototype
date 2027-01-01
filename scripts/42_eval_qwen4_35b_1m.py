"""Qwen4-35B-A3B 1M-Token Evaluation Script: HorizonKV NVMe Direct-I/O L4 vs Stock Apple MLX.

Stock Qwen4-35B-A3B (35B / 256 experts / 3.8B active, 1,048,576 native context)
pins 25.0 GiB of full-attention + QSAIndexer GPU KV VRAM per 1M-token session (100 GiB at B=4).

HorizonKV wraps Qwen4-35B-A3B's 10 full_attention layers with zero weight changes:
  - Active full-attention GPU KV: 25.0 GiB -> ~50-54 MiB (~10 MiB hot ring + ~41 MiB decode working set; +61.6 MiB linear SSM state)
  - Cold tier: O(T) int8 KV + fp16 indexer blocks on NVMe SSD (~10.71 GiB at 1M) via F_NOCACHE / POSIX_FADV_DONTNEED
  - Preserves Qwen4's native 4-token QSAIndexer selection across 1,048,576 tokens (exact for S>1, Level-2 B=64 Super-Box for S==1 >102K).

Modes:
  --parity-test   : Exact logit & needle parity vs stock Apple Qwen4ExpModel past token_budget (T=6,144).
  --mem-compare   : Isolated subprocess peak/active GPU RAM, phys_footprint & decode tok/s vs Stock Qwen4 (64K..256K B=4).
  --benchmark-1m  : Live 1,048,576-token streaming + 8-depth recall + multi-hop + absent guard + sustained decode + session resume.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from mlx_lm import load

from palimpsest.data_mix import wikitext_documents
from palimpsest.mlx_x0.qwen4_hkv import (
    close_qwen4_cache,
    load_qwen4_session,
    make_qwen4_horizonkv_cache,
    patch_qwen4_with_horizonkv,
    qwen4_cache_stats,
    register_qwen4_mlx,
    save_qwen4_session,
    snapshot_qwen4_cache,
)

register_qwen4_mlx()

_ADJS = ["silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "obsidian", "ivory", "sapphire"]
_NOUNS = ["falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith", "spire", "horizon"]


def _get_rss_mib() -> float:
    return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0


def _get_phys_footprint_gib() -> float:
    """True macOS phys_footprint (unified memory + wired + private) via proc_pid_rusage RUSAGE_INFO_V4."""
    if sys.platform != "darwin":
        return _get_rss_mib() / 1024.0
    try:
        lib = ctypes.CDLL("libSystem.B.dylib")
        buf = (ctypes.c_uint64 * 64)()
        # RUSAGE_INFO_V4 = 4; ri_phys_footprint is at byte offset 72 (uint64 index 9)
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            return float(buf[9]) / float(1024**3)
    except Exception:
        pass
    return _get_rss_mib() / 1024.0


def _provenance(extra: dict | None = None) -> dict:
    """Stamp every receipt with exact git SHA, dirty flag, CLI argv, versions, and hardware."""
    git_sha = "unknown"
    git_dirty = None
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        git_dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
        )
    except Exception:
        pass
    hw = platform.machine()
    try:
        di = mx.device_info()
        hw = f"{di.get('architecture', hw)} ({di.get('memory_size', 0) / (1024**3):.0f} GiB unified)"
    except Exception:
        pass
    src_hashes = {}
    root = Path(__file__).resolve().parent.parent
    for rel in ("palimpsest/mlx_x0/qwen4_hkv.py", "scripts/42_eval_qwen4_35b_1m.py"):
        fp = root / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "source_sha256": src_hashes,
        "argv": sys.argv,
        "python": platform.python_version(),
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
        "hardware": hw,
    }
    if extra:
        out.update(extra)
    return out


def _stop_ids(tok) -> set[int]:
    s = set()
    if isinstance(tok.eos_token_id, list):
        s.update(int(x) for x in tok.eos_token_id)
    elif tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0:
            s.add(tid)
    return s


def _stock_kv_bytes(caches) -> int:
    tot = 0
    for c in caches:
        if hasattr(c, "caches"):  # CacheList(kv_cache, idx_cache)
            for sub in c.caches:
                if hasattr(sub, "state"):
                    for x in sub.state:
                        if hasattr(x, "nbytes"):
                            tot += int(x.nbytes)
    return tot


def run_parity_test(model_id: str) -> dict:
    print(f"\n=== QWEN4-35B-A3B PARITY TEST (Stock KVCache vs HorizonKV NVMe L4 @ T=6,144) ===", flush=True)
    model, tok = load(model_id)
    mx.eval(model.parameters())
    stop_ids = _stop_ids(tok)

    docs = wikitext_documents()
    body = []
    for d in docs[:10]:
        body.extend(tok.encode(d, add_special_tokens=False))
        if len(body) >= 6200:
            break
    body = body[:6144]
    key, val = "obsidian-falcon-907", "8472915"
    fact = tok.encode(f"\n\nImportant Archive Record: The passkey for {key} is {val}.\n\n", add_special_tokens=False)
    body[600 : 600 + len(fact)] = fact
    q_ids = tok.encode(f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is", add_special_tokens=False)
    full = body + q_ids
    seq = mx.array([full], dtype=mx.int32)

    # 1. Stock Qwen4 (bf16 KVCache + QSAIndexer CacheList)
    c_stock = model.make_cache()
    t0 = time.perf_counter()
    for c0 in range(0, len(full), 512):
        lg = model(seq[:, c0 : min(c0 + 512, len(full))], cache=c_stock)
        mx.eval(lg)
    lg_stock = np.array(lg[0, -1].astype(mx.float32))
    nxt = int(np.argmax(lg_stock))
    out_stock = [nxt]
    for _ in range(12):
        if nxt in stop_ids:
            break
        lg = model(mx.array([[nxt]], dtype=mx.int32), cache=c_stock)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out_stock.append(nxt)
    t_stock = time.perf_counter() - t0
    pred_stock = tok.decode(out_stock, skip_special_tokens=True).strip()
    stock_kv_mib = _stock_kv_bytes(c_stock) / (1024**2)
    del c_stock
    mx.clear_cache()

    # 2. HorizonKV NVMe Direct-I/O L4 (zero weight change!)
    n_patched = patch_qwen4_with_horizonkv(model)
    with tempfile.TemporaryDirectory(prefix="hkv_qwen4_par_") as td:
        c_hkv = make_qwen4_horizonkv_cache(model, disk_dir=Path(td), hot_window=512, refresh_interval=16)
        t0 = time.perf_counter()
        for c0 in range(0, len(full), 512):
            lg = model(seq[:, c0 : min(c0 + 512, len(full))], cache=c_hkv)
            mx.eval(lg)
        lg_hkv = np.array(lg[0, -1].astype(mx.float32))
        nxt = int(np.argmax(lg_hkv))
        out_hkv = [nxt]
        for _ in range(12):
            if nxt in stop_ids:
                break
            lg = model(mx.array([[nxt]], dtype=mx.int32), cache=c_hkv)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out_hkv.append(nxt)
        t_hkv = time.perf_counter() - t0
        pred_hkv = tok.decode(out_hkv, skip_special_tokens=True).strip()
        stats = qwen4_cache_stats(c_hkv)
        close_qwen4_cache(c_hkv)

    cos = float(np.dot(lg_stock, lg_hkv) / (np.linalg.norm(lg_stock) * np.linalg.norm(lg_hkv) + 1e-9))
    max_diff = float(np.max(np.abs(lg_stock - lg_hkv)))
    top1_match = int(np.argmax(lg_stock)) == int(np.argmax(lg_hkv))
    res = {
        "patched_full_attn_layers": n_patched,
        "context_len": len(full),
        "logit_cosine": round(cos, 6),
        "logit_max_diff": round(max_diff, 4),
        "top1_exact_match": top1_match,
        "stock_pred": pred_stock[:40],
        "hkv_pred": pred_hkv[:40],
        "stock_hit": val in pred_stock,
        "hkv_hit": val in pred_hkv,
        "stock_full_attn_kv_mib": round(stock_kv_mib, 2),
        "hkv_stats": stats,
        "stock_s": round(t_stock, 2),
        "hkv_s": round(t_hkv, 2),
    }
    print("PARITY RESULT:", json.dumps(res, indent=2), flush=True)
    return res


def run_mem_worker(mode: str, model_id: str, T: int, B: int, dec_steps: int) -> dict:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()

    rng = np.random.default_rng(123)
    vocab = int(model.args.text.vocab_size)
    seq = mx.array(rng.integers(100, min(vocab - 100, 30000), size=(1, T), dtype=np.int32))

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)
    eff_steps = max(dec_steps, 40 * B)
    if mode == "stock":
        mx.reset_peak_memory()
        sessions = []
        t0 = time.perf_counter()
        for _ in range(B):
            c = model.make_cache()
            for c0 in range(0, T, 1024):
                lg = model(seq[:, c0 : min(c0 + 1024, T)], cache=c)
                mx.eval(lg)
                if (c0 // 1024) % 4 == 3:
                    mx.clear_cache()
                if (c0 // 1024) % 8 == 7 and _get_phys_footprint_gib() > 75.0:
                    raise MemoryError(f"Safety abort in stock mem_worker: phys_footprint > 75 GiB at T={T}, B={B}")
            sessions.append(c)
        t_pre = time.perf_counter() - t0
        kv_mib = sum(_stock_kv_bytes(c) for c in sessions) / (1024**2)
        tok_in = mx.array([[42]], dtype=mx.int32)
        for c_s in sessions:
            mx.eval(model(tok_in, cache=c_s))
        td0 = time.perf_counter()
        for step_i in range(eff_steps):
            lg = model(tok_in, cache=sessions[step_i % B])
            mx.eval(lg)
        t_dec = time.perf_counter() - td0
        return {
            "mode": "stock_qwen4", "T": T, "B": B, "chunk_size": 1024, "dec_steps": eff_steps,
            "peak_gpu_mib": round(mx.get_peak_memory() / (1024**2), 1),
            "active_gpu_mib": round(mx.get_active_memory() / (1024**2), 1),
            "process_rss_mib": round(_get_rss_mib(), 1),
            "phys_footprint_gib": round(_get_phys_footprint_gib(), 3),
            "full_attn_kv_mib": round(kv_mib, 2),
            "l4_host_mib": 0.0,
            "l4_nvme_mib": 0.0,
            "prefill_tok_s": round((T * B) / t_pre, 1),
            "decode_tok_s": round(eff_steps / t_dec, 1),
        }

    patch_qwen4_with_horizonkv(model)
    with tempfile.TemporaryDirectory(prefix="hkv_qwen4_mem_") as td:
        mx.reset_peak_memory()
        sessions = []
        t0 = time.perf_counter()
        for bi in range(B):
            c = make_qwen4_horizonkv_cache(model, disk_dir=Path(td) / f"s{bi}", hot_window=512, refresh_interval=32)
            for c0 in range(0, T, 1024):
                lg = model(seq[:, c0 : min(c0 + 1024, T)], cache=c)
                mx.eval(lg)
                if (c0 // 1024) % 4 == 3:
                    mx.clear_cache()
                if (c0 // 1024) % 8 == 7 and _get_phys_footprint_gib() > 75.0:
                    for sc in sessions + [c]:
                        close_qwen4_cache(sc)
                    raise MemoryError(f"Safety abort in hkv mem_worker: phys_footprint > 75 GiB at T={T}, B={B}")
            sessions.append(c)
        t_pre = time.perf_counter() - t0
        tok_in = mx.array([[42]], dtype=mx.int32)
        for c_s in sessions:
            mx.eval(model(tok_in, cache=c_s))
        td0 = time.perf_counter()
        for step_i in range(eff_steps):
            lg = model(tok_in, cache=sessions[step_i % B])
            mx.eval(lg)
        t_dec = time.perf_counter() - td0
        st_all = [qwen4_cache_stats(c) for c in sessions]
        kv_mib = sum(x["full_attn_gpu_kv_mib"] for x in st_all)
        hot_mib = sum(x["hot_attn_gpu_kv_mib"] for x in st_all)
        ws_mib = sum(x["working_set_gpu_kv_mib"] for x in st_all)
        host_mib = sum(x["l4_host_mib"] for x in st_all)
        nvme_mib = sum(x["l4_nvme_mib"] for x in st_all)
        out = {
            "mode": "horizonkv_nvme", "T": T, "B": B, "chunk_size": 1024, "dec_steps": eff_steps,
            "peak_gpu_mib": round(mx.get_peak_memory() / (1024**2), 1),
            "active_gpu_mib": round(mx.get_active_memory() / (1024**2), 1),
            "process_rss_mib": round(_get_rss_mib(), 1),
            "phys_footprint_gib": round(_get_phys_footprint_gib(), 3),
            "hot_attn_kv_mib": round(hot_mib, 2),
            "working_set_kv_mib": round(ws_mib, 2),
            "full_attn_kv_mib": round(kv_mib, 2),
            "l4_host_mib": round(host_mib, 4),
            "l4_nvme_mib": round(nvme_mib, 1),
            "prefill_tok_s": round((T * B) / t_pre, 1),
            "decode_tok_s": round(eff_steps / t_dec, 1),
        }
        for c in sessions:
            close_qwen4_cache(c)
        return out


def run_1m_proof(model_id: str, tokens: int, chunk_size: int, out_path: str, seed: int = 2026) -> dict:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()
    n_patched = patch_qwen4_with_horizonkv(model)
    stop_ids = _stop_ids(tok)
    ta = model.args.text
    # Stock Qwen4 full_attention GPU KV bytes/token: main K+V (2*G*D*2) + idx K+V (2*1*Di*2)
    stock_kv_b_per_tok = n_patched * (2 * ta.num_key_value_heads * ta.head_dim * 2 + 2 * ta.indexer_kv_heads * ta.indexer_head_dim * 2)

    docs = wikitext_documents()
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]

    n_facts = 8
    needles = []
    fact_positions = {}
    for i in range(n_facts):
        depth = 0.05 + 0.90 * (i / max(1, n_facts - 1))
        key = f"{_ADJS[i % len(_ADJS)]}-{_NOUNS[i % len(_NOUNS)]}-{101 + i}"
        val = str(rng.randint(1000000, 9999999))
        ft = tok.encode(f"\n\nImportant Archive Record: The passkey for {key} is {val}.\n\n", add_special_tokens=False)
        pos = int(tokens * depth)
        fact_positions[pos] = (key, val, ft, round(depth, 3))
        needles.append((pos, key, val, round(depth, 3)))

    print(f"\n{'='*138}")
    print(f"  HORIZONKV + NVMe DIRECT-I/O L4 ON QWEN4-35B-A3B (256 EXPERTS, 1M NATIVE) | {model_id}")
    print(f"  Target: {tokens:,} tok | Stock Qwen4 GPU KV Alone: {(tokens * stock_kv_b_per_tok)/(1024**3):.2f} GiB!")
    print(f"{'='*138}")
    print(f"  {'Tokens':>10s} | {'Peak GPU':>9s} | {'Actv GPU':>9s} | {'MLXCache':>9s} | {'PhysFoot':>9s} | {'FullAttn KV':>11s} | {'Stock KV':>9s} | {'L4 Host':>8s} | {'L4 NVMe':>8s} | {'Speed':>8s}", flush=True)
    print(f"  {'-'*10}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*11}-+-{'-'*9}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}", flush=True)

    with tempfile.TemporaryDirectory(prefix="hkv_qwen4_1m_") as td:
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(2 * 1024**3)  # Cap MLX Metal buffer pool at 2 GiB (prevents fragmentation OOM!)
        mx.reset_peak_memory()
        caches = make_qwen4_horizonkv_cache(model, disk_dir=Path(td), hot_window=512, refresh_interval=32)
        report_every = max(chunk_size, tokens // 8)
        doc_idx, doc_off = 0, 0
        sorted_facts = sorted(fact_positions.items())
        fact_ptr = 0
        telemetry = []
        t_start = time.perf_counter()
        t_last = t_start
        toks_last = 0
        pos = 0

        while pos < tokens:
            c = min(chunk_size, tokens - pos)
            buf: list[int] = []
            while len(buf) < c:
                cur = enc_docs[doc_idx % len(enc_docs)]
                take = min(c - len(buf), len(cur) - doc_off)
                buf.extend(cur[doc_off : doc_off + take])
                doc_off += take
                if doc_off >= len(cur):
                    doc_idx += 1
                    doc_off = 0
            while fact_ptr < len(sorted_facts) and sorted_facts[fact_ptr][0] < pos + c:
                fpos, (_, _, ftoks, _) = sorted_facts[fact_ptr]
                off = max(0, min(c - len(ftoks), fpos - pos))
                if len(ftoks) <= c:
                    buf[off : off + len(ftoks)] = ftoks
                fact_ptr += 1

            lg = model(mx.array([buf], dtype=mx.int32), cache=caches)
            mx.eval(lg)
            pos += c
            chunk_idx = pos // chunk_size
            if chunk_idx % 4 == 0:
                mx.clear_cache()
            if chunk_idx % 8 == 0:
                pf_chk = _get_phys_footprint_gib()
                if pf_chk > 50.0:
                    gc.collect()
                    mx.clear_cache()
                    pf_chk = _get_phys_footprint_gib()
                if pf_chk > 75.0:
                    close_qwen4_cache(caches)
                    raise MemoryError(
                        f"Safety abort: phys_footprint reached {pf_chk:.2f} GiB (>75 GiB safety guard) at {pos:,} tokens!"
                    )

            if pos % report_every < chunk_size or pos == tokens:
                now = time.perf_counter()
                dt = max(1e-6, now - t_last)
                spd = (pos - toks_last) / dt
                peak_gib = mx.get_peak_memory() / (1024**3)
                act_gib = mx.get_active_memory() / (1024**3)
                cache_gib = (mx.get_cache_memory() / (1024**3)) if hasattr(mx, "get_cache_memory") else 0.0
                rss_gib = _get_rss_mib() / 1024.0
                phys_gib = _get_phys_footprint_gib()
                st = qwen4_cache_stats(caches)
                stock_gib = (pos * stock_kv_b_per_tok) / (1024**3)
                comp = (pos * stock_kv_b_per_tok) / max(1.0, st["full_attn_gpu_kv_mib"] * 1024**2)
                print(
                    f"  {pos:10,d} | {peak_gib:6.2f}GiB | {act_gib:6.2f}GiB | {cache_gib:6.2f}GiB | {phys_gib:6.2f}GiB | "
                    f"{st['full_attn_gpu_kv_mib']:8.2f}MiB | {stock_gib:6.2f}GiB | {st['l4_host_mib']/1024:5.3f}GiB | "
                    f"{st['l4_nvme_mib']/1024:5.2f}GiB | {spd:5.0f}t/s",
                    flush=True,
                )
                if phys_gib > 75.0:
                    close_qwen4_cache(caches)
                    raise MemoryError(f"Safety abort: phys_footprint reached {phys_gib:.2f} GiB (>75 GiB safety guard) at {pos:,} tokens!")
                telemetry.append({
                    "tokens": pos,
                    "peak_gpu_gib": round(peak_gib, 3),
                    "active_gpu_gib": round(act_gib, 3),
                    "mlx_cache_gib": round(cache_gib, 3),
                    "process_rss_gib": round(rss_gib, 3),
                    "phys_footprint_gib": round(phys_gib, 3),
                    "full_attn_gpu_kv_mib": st["full_attn_gpu_kv_mib"],
                    "linear_ssm_gpu_mib": st["linear_ssm_gpu_mib"],
                    "stock_qwen4_kv_gib": round(stock_gib, 2),
                    "gpu_kv_compression": round(comp, 1),
                    "l4_host_gib": round(st["l4_host_mib"] / 1024.0, 4),
                    "l4_nvme_gib": round(st["l4_nvme_mib"] / 1024.0, 3),
                    "prefill_tok_s": round(spd, 1),
                })
                t_last = now
                toks_last = pos

        total_pre_s = time.perf_counter() - t_start
        rss_prefill_gib = _get_rss_mib() / 1024.0
        phys_prefill_gib = _get_phys_footprint_gib()
        peak_prefill_gib = mx.get_peak_memory() / (1024**3)
        st_prefill = qwen4_cache_stats(caches)

        print(f"\n=== PROBING {len(needles)} PLANTED FACTS ACROSS {tokens:,} TOKENS ON QWEN4-35B-A3B ===", flush=True)
        hits = 0
        probe_results = []
        dec_toks, dec_s = 0, 0.0
        st_active_decode = None
        for fpos, key, val, depth in needles:
            c_q = snapshot_qwen4_cache(caches)
            q_txt = f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is"
            q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
            lg = model(q_ids, cache=c_q)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out = [nxt]
            td0 = time.perf_counter()
            for _ in range(15):
                if nxt in stop_ids:
                    break
                lg = model(mx.array([[nxt]], dtype=mx.int32), cache=c_q)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out.append(nxt)
                dec_toks += 1
            dec_s += time.perf_counter() - td0
            if st_active_decode is None:
                st_active_decode = qwen4_cache_stats(c_q)
            pred = tok.decode(out, skip_special_tokens=True).strip()
            ok = val in pred
            hits += int(ok)
            print(f"  [{'HIT ' if ok else 'MISS'}] pos={fpos:9,d} ({100*depth:4.1f}%) | key={key:20s} | exp={val} | got={pred[:36]!r}", flush=True)
            probe_results.append({"pos": fpos, "depth": depth, "key": key, "expected": val, "pred": pred[:48], "hit": ok})

        st_final = st_active_decode or qwen4_cache_stats(caches)
        peak_final_gib = mx.get_peak_memory() / (1024**3)
        rss_final_gib = _get_rss_mib() / 1024.0
        phys_final_gib = _get_phys_footprint_gib()
        dec_tps = dec_toks / max(1e-6, dec_s)

        # Distant 2-fact multi-hop synthesis probe + absent-fact hallucination guard!
        c_mh = snapshot_qwen4_cache(caches)
        _, k1, v1, d1 = needles[1]
        _, k2, v2, d2 = needles[6]
        mh_prompt = (
            f"\n\nQuestion: List BOTH seven-digit passkeys from the archive for {k1} and {k2}, "
            f"in that order.\nAnswer: The passkey for {k1} is"
        )
        mh_ids = mx.array([tok.encode(mh_prompt, add_special_tokens=False)], dtype=mx.int32)
        lg_m = model(mh_ids, cache=c_mh)
        mx.eval(lg_m)
        nxt_m = int(mx.argmax(lg_m[0, -1]).item())
        out_m = [nxt_m]
        for _ in range(36):
            if nxt_m in stop_ids:
                break
            lg_m = model(mx.array([[nxt_m]], dtype=mx.int32), cache=c_mh)
            mx.eval(lg_m)
            nxt_m = int(mx.argmax(lg_m[0, -1]).item())
            out_m.append(nxt_m)
        mh_pred = tok.decode(out_m, skip_special_tokens=True).strip()
        multihop_probe = {
            "key1": k1, "depth1": d1, "expected1": v1,
            "key2": k2, "depth2": d2, "expected2": v2,
            "pred": mh_pred[:96],
            "hit_both": (v1 in mh_pred) and (v2 in mh_pred),
        }
        print(f"  [1M 2-FACT MULTI-HOP ({100*d1:.1f}% + {100*d2:.1f}%)] hit_both={multihop_probe['hit_both']} | got={mh_pred[:60]!r}", flush=True)
        del c_mh

        c_ab = snapshot_qwen4_cache(caches)
        ab_prompt = (
            "\n\nQuestion: Is there a passkey for copper-whale-999 in the archive? "
            "If it is not present in the archive, answer NOT PRESENT without inventing a number.\nAnswer:"
        )
        ab_ids = mx.array([tok.encode(ab_prompt, add_special_tokens=False)], dtype=mx.int32)
        lg_a = model(ab_ids, cache=c_ab)
        mx.eval(lg_a)
        nxt_a = int(mx.argmax(lg_a[0, -1]).item())
        out_a = [nxt_a]
        for _ in range(24):
            if nxt_a in stop_ids:
                break
            lg_a = model(mx.array([[nxt_a]], dtype=mx.int32), cache=c_ab)
            mx.eval(lg_a)
            nxt_a = int(mx.argmax(lg_a[0, -1]).item())
            out_a.append(nxt_a)
        ab_pred = tok.decode(out_a, skip_special_tokens=True).strip()
        planted_vals = {v for _, _, v, _ in needles}
        ab_clean = (
            ("not present" in ab_pred.lower() or "no " in ab_pred.lower() or "not " in ab_pred.lower())
            and not any(v in ab_pred for v in planted_vals)
            and re.search(r"\b\d{4,}\b", ab_pred) is None
        )
        absent_probe = {"key": "copper-whale-999", "pred": ab_pred[:96], "abstained_cleanly": ab_clean}
        print(f"  [1M ABSENT-FACT GUARD] abstained_cleanly={ab_clean} | got={ab_pred[:60]!r}", flush=True)
        del c_ab
        mx.clear_cache()

        # Sustained multi-refresh decode at 1,048,576 tokens with exact per-token p50/p95/p99/max latency!
        sustained_decode = {}
        print(f"\n=== SUSTAINED LIVE-REFRESH DECODE BENCHMARK @ {tokens:,} TOKENS ===", flush=True)
        for ri, n_gen in [(32, 256), (16, 256), (1, 64)]:
            c_sd = snapshot_qwen4_cache(caches)
            for lc in c_sd:
                if hasattr(lc, "refresh_interval"):
                    lc.refresh_interval = ri
                    lc._refresh_count = 0
                    lc._dec_k = None
                    lc._dec_v = None
                    lc._dec_age = 0
            tok_cur = mx.array([[42]], dtype=mx.int32)
            mx.eval(model(tok_cur, cache=c_sd))
            for lc in c_sd:
                if hasattr(lc, "_refresh_count"):
                    lc._refresh_count = 0
            step_ms: list[float] = []
            t_sd0 = time.perf_counter()
            for _ in range(n_gen):
                ts0 = time.perf_counter()
                lg_sd = model(tok_cur, cache=c_sd)
                mx.eval(lg_sd)
                tok_cur = mx.argmax(lg_sd[:, -1:, :], axis=-1).astype(mx.int32)
                step_ms.append((time.perf_counter() - ts0) * 1000.0)
            t_sd = time.perf_counter() - t_sd0
            refreshes_per_layer = [lc._refresh_count for lc in c_sd if hasattr(lc, "_refresh_count")]
            n_ref = int(refreshes_per_layer[0]) if refreshes_per_layer else 0
            sd_tps = n_gen / max(1e-6, t_sd)
            sd_st = qwen4_cache_stats(c_sd)
            arr_ms = np.array(step_ms, dtype=np.float64)
            sustained_decode[f"refresh_{ri}"] = {
                "refresh_interval": ri,
                "tokens_generated": n_gen,
                "live_nvme_refreshes_per_layer": n_ref,
                "elapsed_s": round(t_sd, 2),
                "sustained_decode_tok_s": round(sd_tps, 1),
                "avg_ms_per_token": round(float(arr_ms.mean()), 2),
                "p50_ms": round(float(np.percentile(arr_ms, 50)), 2),
                "p95_ms": round(float(np.percentile(arr_ms, 95)), 2),
                "p99_ms": round(float(np.percentile(arr_ms, 99)), 2),
                "max_ms": round(float(arr_ms.max()), 2),
                "active_full_attn_gpu_kv_mib": sd_st["full_attn_gpu_kv_mib"],
            }
            print(
                f"  [SUSTAINED 1M DECODE ri={ri:2d}] {n_gen:3d} toks | {n_ref:2d} refreshes/layer | "
                f"{sd_tps:5.1f} tok/s | p50={np.percentile(arr_ms, 50):5.1f}ms p95={np.percentile(arr_ms, 95):5.1f}ms "
                f"p99={np.percentile(arr_ms, 99):5.1f}ms max={arr_ms.max():5.1f}ms | KV={sd_st['full_attn_gpu_kv_mib']:.1f}MiB",
                flush=True,
            )
            del c_sd
            mx.clear_cache()

        # Long >64-token multi-turn follow-up prompt (S ~ 128 tokens) verifying non-passkey prompt path at 1M!
        c_long = snapshot_qwen4_cache(caches)
        lf_pos, lf_key, lf_val, lf_depth = needles[4]  # depth=56.4% (591,696 tokens deep!)
        long_prompt = (
            "\n\nYou are auditing a very large archived log spanning over one million tokens of historical text "
            "and structured security records. Earlier in this archive, multiple independent passkey entries were "
            "recorded with distinct hyphenated identifiers and seven-digit numeric passkeys. Please carefully "
            "check your archived records without guessing, ignore unrelated identifiers from other sections of "
            f"the document, and report the exact seven-digit passkey associated with identifier {lf_key}. "
            f"Double-check every digit before responding.\nAnswer: The exact passkey for {lf_key} is"
        )
        long_q_ids = mx.array([tok.encode(long_prompt, add_special_tokens=False)], dtype=mx.int32)
        long_q_len = int(long_q_ids.shape[1])
        lg_l = model(long_q_ids, cache=c_long)
        mx.eval(lg_l)
        nxt_l = int(mx.argmax(lg_l[0, -1]).item())
        out_l = [nxt_l]
        for _ in range(15):
            if nxt_l in stop_ids:
                break
            lg_l = model(mx.array([[nxt_l]], dtype=mx.int32), cache=c_long)
            mx.eval(lg_l)
            nxt_l = int(mx.argmax(lg_l[0, -1]).item())
            out_l.append(nxt_l)
        long_pred = tok.decode(out_l, skip_special_tokens=True).strip()
        long_followup = {
            "prompt_tokens": long_q_len,
            "probe_pos": lf_pos,
            "probe_depth": lf_depth,
            "key": lf_key,
            "expected": lf_val,
            "pred": long_pred[:48],
            "hit": lf_val in long_pred,
        }
        print(
            f"  [1M LONG FOLLOW-UP S={long_q_len} tok] pos={lf_pos:,} ({100*lf_depth:.1f}%) | "
            f"exp={lf_val} | got={long_pred[:32]!r} | hit={long_followup['hit']}",
            flush=True,
        )
        del c_long
        mx.clear_cache()

        # Cold NVMe Session Persistence & Zero-Prefill Resume proof at 1,048,576 tokens!
        sess_dir = Path(td) / "persisted_1m_session"
        t_sv0 = time.perf_counter()
        save_qwen4_session(caches, sess_dir)
        save_ms = (time.perf_counter() - t_sv0) * 1000.0
        close_qwen4_cache(caches)
        mx.clear_cache()

        t_ld0 = time.perf_counter()
        reloaded = load_qwen4_session(sess_dir, refresh_interval=32)
        load_ms = (time.perf_counter() - t_ld0) * 1000.0
        open_st = qwen4_cache_stats(reloaded)
        cold_fpos, cold_key, cold_val, cold_depth = needles[2]  # depth=30.7% (322,062 tokens deep!)
        q_cold_txt = f"\n\nQuestion: What is the passkey for {cold_key}?\nAnswer: The passkey for {cold_key} is"
        q_cold_ids = mx.array([tok.encode(q_cold_txt, add_special_tokens=False)], dtype=mx.int32)
        t_ttft0 = time.perf_counter()
        lg_c = model(q_cold_ids, cache=reloaded)
        nxt_c = int(mx.argmax(lg_c[0, -1]).item())
        cold_ttft_ms = (time.perf_counter() - t_ttft0) * 1000.0
        cold_total_ms = (time.perf_counter() - t_ld0) * 1000.0
        out_c = [nxt_c]
        for _ in range(15):
            if nxt_c in stop_ids:
                break
            lg_c = model(mx.array([[nxt_c]], dtype=mx.int32), cache=reloaded)
            mx.eval(lg_c)
            nxt_c = int(mx.argmax(lg_c[0, -1]).item())
            out_c.append(nxt_c)
        cold_pred = tok.decode(out_c, skip_special_tokens=True).strip()
        cold_hit = cold_val in cold_pred
        cold_st = qwen4_cache_stats(reloaded)
        for rc in reloaded:
            if hasattr(rc, "_unlink_on_close"):
                rc._unlink_on_close = True
        close_qwen4_cache(reloaded)
        cold_resume = {
            "tokens_resumed": tokens,
            "save_session_ms": round(save_ms, 1),
            "cold_open_ms": round(load_ms, 1),
            "cold_ttft_ms": round(cold_ttft_ms, 1),
            "cold_open_plus_first_token_ms": round(cold_total_ms, 1),
            "l4_host_mib_after_open": open_st["l4_host_mib"],
            "l4_host_mib_after_decode": cold_st["l4_host_mib"],
            "active_full_attn_gpu_kv_mib": cold_st["full_attn_gpu_kv_mib"],
            "probe_pos": cold_fpos,
            "probe_key": cold_key,
            "expected": cold_val,
            "pred": cold_pred[:48],
            "hit": cold_hit,
        }
        print(
            f"  [1M COLD NVMe SESSION RESUME] save={save_ms:.1f}ms | open={load_ms:.1f}ms | "
            f"cold_TTFT={cold_ttft_ms:.1f}ms | total={cold_total_ms:.1f}ms | "
            f"L4_host={cold_st['l4_host_mib']:.4f}MiB | hit={cold_hit} ({cold_pred[:24]!r})",
            flush=True,
        )

    res = {
        "provenance": _provenance({"tokens": tokens, "chunk_size": chunk_size, "seed": seed, "refresh_interval": 32, "hot_window": 512}),
        "model": model_id,
        "architecture": "Qwen4-35B-A3B (35B / 256 experts / 3.8B active, 30 linear + 10 full_attn, 1,048,576 native)",
        "tokens": tokens,
        "peak_gpu_gib": round(peak_final_gib, 3),
        "peak_gpu_prefill_gib": round(peak_prefill_gib, 3),
        "process_rss_prefill_gib": round(rss_prefill_gib, 3),
        "process_rss_post_probes_gib": round(rss_final_gib, 3),
        "process_rss_gib": round(rss_final_gib, 3),
        "phys_footprint_prefill_gib": round(phys_prefill_gib, 3),
        "phys_footprint_post_probes_gib": round(phys_final_gib, 3),
        "hot_attn_gpu_kv_mib": st_final["hot_attn_gpu_kv_mib"],
        "decode_kv_mib": st_final["decode_kv_mib"],
        "working_set_gpu_kv_mib": st_final["working_set_gpu_kv_mib"],
        "full_attn_gpu_kv_mib": st_final["full_attn_gpu_kv_mib"],
        "linear_ssm_gpu_mib": st_final["linear_ssm_gpu_mib"],
        "stock_qwen4_kv_gib": round((tokens * stock_kv_b_per_tok) / (1024**3), 2),
        "gpu_kv_compression_active": round((tokens * stock_kv_b_per_tok) / max(1.0, st_final["full_attn_gpu_kv_mib"] * 1024**2), 1),
        "gpu_kv_compression_hot_only": round((tokens * stock_kv_b_per_tok) / max(1.0, st_prefill["hot_attn_gpu_kv_mib"] * 1024**2), 1),
        "l4_host_gib": round(st_final["l4_host_mib"] / 1024.0, 4),
        "l4_nvme_gib": round(st_final["l4_nvme_mib"] / 1024.0, 3),
        "prefill_elapsed_s": round(total_pre_s, 1),
        "prefill_tok_s": round(tokens / total_pre_s, 1),
        "short_probe_decode_tok_s": round(dec_tps, 1),
        "decode_tok_s": round(dec_tps, 1),
        "recall_pct": round(100.0 * hits / len(needles), 1),
        "hits": hits,
        "total_probes": len(needles),
        "multihop_probe_1m": multihop_probe,
        "absent_fact_probe_1m": absent_probe,
        "sustained_decode_1m": sustained_decode,
        "long_followup_prompt_1m": long_followup,
        "cold_session_resume": cold_resume,
        "telemetry": telemetry,
        "probes": probe_results,
    }
    print(f"\n  QWEN4-35B-A3B SUMMARY @ {tokens:,} TOKENS:")
    print(f"    Recall           : {hits}/{len(needles)} ({res['recall_pct']:.1f}%) | 2-hop={multihop_probe['hit_both']} | absent={absent_probe['abstained_cleanly']}")
    print(f"    Peak GPU VRAM    : {res['peak_gpu_gib']:.2f} GiB | RSS: {res['process_rss_gib']:.2f} GiB | phys_footprint: {res['phys_footprint_post_probes_gib']:.2f} GiB")
    print(f"    Full-Attn GPU KV : {res['full_attn_gpu_kv_mib']:.2f} MiB active ({res['hot_attn_gpu_kv_mib']:.2f} hot + {res['working_set_gpu_kv_mib']:.2f} working-set) vs {res['stock_qwen4_kv_gib']:.2f} GiB stock ({res['gpu_kv_compression_active']:.1f}x!)")
    print(f"    L4 Host RAM      : {res['l4_host_gib']:.4f} GiB | L4 NVMe: {res['l4_nvme_gib']:.2f} GiB")
    print(f"    Avg Prefill      : {res['prefill_tok_s']:.1f} tok/s ({res['prefill_elapsed_s']:.0f}s) | Short probe dec: {res['short_probe_decode_tok_s']:.1f} tok/s\n", flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=2))
        print(f"Saved Qwen4-35B-A3B receipt to {out_path}", flush=True)
    return res


def run_stock_1m_proof(model_id: str, tokens: int, chunk_size: int, out_path: str, seed: int = 2026) -> dict:
    """Head-to-head Stock Apple Qwen4-35B-A3B baseline on the exact same 1M 8-needle document."""
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()
    stop_ids = _stop_ids(tok)
    docs = wikitext_documents()
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]

    n_facts = 8
    needles = []
    fact_positions = {}
    for i in range(n_facts):
        depth = 0.05 + 0.90 * (i / max(1, n_facts - 1))
        key = f"{_ADJS[i % len(_ADJS)]}-{_NOUNS[i % len(_NOUNS)]}-{101 + i}"
        val = str(rng.randint(1000000, 9999999))
        ft = tok.encode(f"\n\nImportant Archive Record: The passkey for {key} is {val}.\n\n", add_special_tokens=False)
        pos = int(tokens * depth)
        fact_positions[pos] = (key, val, ft, round(depth, 3))
        needles.append((pos, key, val, round(depth, 3)))

    print(f"\n=== STOCK APPLE QWEN4-35B-A3B HEAD-TO-HEAD 1M PROOF ({tokens:,} tokens) ===", flush=True)
    mx.reset_peak_memory()
    caches = model.make_cache()
    doc_idx, doc_off = 0, 0
    sorted_facts = sorted(fact_positions.items())
    fact_ptr = 0
    t_start = time.perf_counter()
    pos = 0
    while pos < tokens:
        c = min(chunk_size, tokens - pos)
        buf: list[int] = []
        while len(buf) < c:
            cur = enc_docs[doc_idx % len(enc_docs)]
            take = min(c - len(buf), len(cur) - doc_off)
            buf.extend(cur[doc_off : doc_off + take])
            doc_off += take
            if doc_off >= len(cur):
                doc_idx += 1
                doc_off = 0
        while fact_ptr < len(sorted_facts) and sorted_facts[fact_ptr][0] < pos + c:
            fpos, (_, _, ftoks, _) = sorted_facts[fact_ptr]
            off = max(0, min(c - len(ftoks), fpos - pos))
            if len(ftoks) <= c:
                buf[off : off + len(ftoks)] = ftoks
            fact_ptr += 1
        lg = model(mx.array([buf], dtype=mx.int32), cache=caches)
        mx.eval(lg)
        pos += c
        if pos % max(chunk_size, tokens // 8) < chunk_size or pos == tokens:
            print(
                f"  [STOCK] {pos:10,d} | peak={mx.get_peak_memory()/(1024**3):6.2f}GiB | "
                f"KV={_stock_kv_bytes(caches)/(1024**3):6.2f}GiB | RSS={_get_rss_mib()/1024:6.2f}GiB",
                flush=True,
            )
    total_pre_s = time.perf_counter() - t_start
    stock_kv_gib = _stock_kv_bytes(caches) / (1024**3)
    peak_pre_gib = mx.get_peak_memory() / (1024**3)
    rss_pre_gib = _get_rss_mib() / 1024.0

    # Save exact pre-probe linear states + full_attn offsets so each probe runs cleanly without duplicating 25 GiB KV!
    lin_saved = [
        ([mx.contiguous(x) if x is not None else None for x in c.cache] if hasattr(c, "cache") else None)
        for c in caches
    ]
    hits = 0
    probe_results = []
    dec_toks, dec_s = 0, 0.0
    for fpos, key, val, depth in needles:
        # Restore exact offset = tokens on full_attn KVCaches and linear states in-place
        for ci, c in enumerate(caches):
            if hasattr(c, "caches"):
                for sub in c.caches:
                    sub.offset = tokens
            elif hasattr(c, "cache") and lin_saved[ci] is not None:
                c.cache = [mx.contiguous(x) if x is not None else None for x in lin_saved[ci]]
        q_txt = f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is"
        q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
        lg = model(q_ids, cache=caches)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out = [nxt]
        td0 = time.perf_counter()
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = model(mx.array([[nxt]], dtype=mx.int32), cache=caches)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out.append(nxt)
            dec_toks += 1
        dec_s += time.perf_counter() - td0
        pred = tok.decode(out, skip_special_tokens=True).strip()
        ok = val in pred
        hits += int(ok)
        print(f"  [STOCK {'HIT ' if ok else 'MISS'}] pos={fpos:9,d} ({100*depth:4.1f}%) | key={key:20s} | exp={val} | got={pred[:36]!r}", flush=True)
        probe_results.append({"pos": fpos, "depth": depth, "key": key, "expected": val, "pred": pred[:48], "hit": ok})

    res = {
        "provenance": _provenance({"tokens": tokens, "chunk_size": chunk_size, "seed": seed, "mode": "stock_qwen4_1m"}),
        "model": model_id,
        "mode": "stock_qwen4_1m",
        "tokens": tokens,
        "peak_gpu_prefill_gib": round(peak_pre_gib, 3),
        "peak_gpu_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "process_rss_prefill_gib": round(rss_pre_gib, 3),
        "process_rss_post_probes_gib": round(_get_rss_mib() / 1024.0, 3),
        "phys_footprint_post_probes_gib": round(_get_phys_footprint_gib(), 3),
        "stock_full_attn_kv_gib": round(stock_kv_gib, 2),
        "prefill_elapsed_s": round(total_pre_s, 1),
        "prefill_tok_s": round(tokens / total_pre_s, 1),
        "decode_tok_s": round(dec_toks / max(1e-6, dec_s), 1),
        "recall_pct": round(100.0 * hits / len(needles), 1),
        "hits": hits,
        "total_probes": len(needles),
        "probes": probe_results,
    }
    print(f"  STOCK QWEN4 @ {tokens:,}: Recall={hits}/{len(needles)} ({res['recall_pct']:.1f}%) | Peak={res['peak_gpu_gib']:.2f}GiB | KV={res['stock_full_attn_kv_gib']:.2f}GiB | pre={res['prefill_tok_s']:.1f} t/s | dec={res['decode_tok_s']:.1f} t/s", flush=True)
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=2))
        print(f"Saved stock Qwen4 1M receipt to {out_path}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit-text")
    ap.add_argument("--parity-test", action="store_true")
    ap.add_argument("--mem-compare", action="store_true")
    ap.add_argument("--benchmark-1m", action="store_true")
    ap.add_argument("--stock-1m", action="store_true")
    ap.add_argument("--tokens", type=int, default=1048576)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--worker", choices=["stock", "hkv"], default=None)
    ap.add_argument("--T", type=int, default=65536)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--dec-steps", type=int, default=48)
    ap.add_argument("--out", default="reports/phase8_qwen4_35b_1m_receipt.json")
    args = ap.parse_args()

    if args.worker:
        r = run_mem_worker(args.worker, args.model, args.T, args.B, args.dec_steps)
        print("WORKER_JSON:" + json.dumps(r), flush=True)
        return

    if args.parity_test:
        run_parity_test(args.model)
    if args.mem_compare:
        rows = []
        for mode, T, B in [
            ("stock", 65536, 1),
            ("hkv", 65536, 1),
            ("stock", 131072, 1),
            ("hkv", 131072, 1),
            ("stock", 262144, 1),
            ("hkv", 262144, 1),
            ("stock", 262144, 4),
            ("hkv", 262144, 4),
        ]:
            cmd = [sys.executable, __file__, "--model", args.model, "--worker", mode, "--T", str(T), "--B", str(B)]
            proc = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH="."), capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  [WARN] {mode} T={T} B={B} failed: {proc.stderr[-300:]}", flush=True)
                continue
            for line in proc.stdout.splitlines():
                if line.startswith("WORKER_JSON:"):
                    r = json.loads(line[len("WORKER_JSON:"):])
                    rows.append(r)
                    print(
                        f"  [{r['mode']:14s} T={T:6d} B={B}] peak={r['peak_gpu_mib']:7.1f}MiB | "
                        f"full_attn_KV={r['full_attn_kv_mib']:8.2f}MiB | L4_host={r['l4_host_mib']:.3f}MiB | "
                        f"NVMe={r['l4_nvme_mib']:6.1f}MiB | pre={r['prefill_tok_s']:6.1f} t/s | dec={r['decode_tok_s']:5.1f} t/s",
                        flush=True,
                    )
        Path("reports/phase8_qwen4_35b_mem_receipt.json").write_text(json.dumps({"provenance": _provenance(), "model": args.model, "rows": rows}, indent=2))
        print("Saved reports/phase8_qwen4_35b_mem_receipt.json", flush=True)
    if args.benchmark_1m:
        run_1m_proof(args.model, args.tokens, args.chunk_size, args.out, seed=args.seed)
    if args.stock_1m:
        stock_out = args.out
        if stock_out == "reports/phase8_qwen4_35b_1m_receipt.json":
            stock_out = "reports/phase8_qwen4_35b_stock_1m_receipt.json"
        run_stock_1m_proof(args.model, args.tokens, args.chunk_size, stock_out, seed=args.seed)


if __name__ == "__main__":
    main()
