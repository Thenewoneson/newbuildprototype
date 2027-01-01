"""HorizonKV v0.3.0 Pre-Registered Full-Scale A/B Benchmark Suite (Strictly OOM-Guarded).

Measures HorizonKV v0.3.0 head-to-head against v0.2.1 on identical Qwen4-35B-A3B state
up to 1,048,576 tokens:

  1. Exact Causal Zero-Copy Metal Prefill (0 -> --tokens):
     - Zero-copy packed uint8 -> Metal .view() KV dequantization, O(N) L2 bitmap+LUT gather,
       single-pass fused sparse attention (no temporal QBox by default after empirical 0.0%
       pruning measurement on 128-D normalized QSAIndexer keys).
     - Live prefix-invariance causality proof at --tokens (mutating suffix 512..1023 of an
       S=1024 chunk must yield 0.000000 max logit delta on prefix 0..511).

  2. Staggered Double-Buffered Async NVMe Prefetch (`v0.2.1 sync` vs `v0.3.0 staggered async`):
     - Exact same NVMe L4 session, 15s thermal settle, repeated control arm at end to rule out
       thermal/order drift.
     - 256 sustained decode tokens at ri=32 and ri=16 recording tok/s, p50, p95, p99, max,
       p99/p50 tail ratio, async_prefetch_hits, async_prefetch_wait_ms, and raw per-step ms.

  3. Full Accuracy & Multi-Turn Verification under v0.3.0:
     - 8-depth passkey needles (5%-95%), 2-fact multi-hop, absent-fact guard, S>64 follow-up,
       and optional cold NVMe session save/reload/TTFT (when free disk > 18 GiB).

Safety:
  - Enforces mx.set_cache_limit(2 GiB), periodic mx.clear_cache(), and hard 65 GiB phys_footprint abort.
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
import shutil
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
    HorizonQwen4Attention,
    HorizonQwen4LayerCache,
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


def _get_phys_footprint_gib() -> float:
    if sys.platform != "darwin":
        return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / (1024**2)
    try:
        lib = ctypes.CDLL("libSystem.B.dylib")
        buf = (ctypes.c_uint64 * 64)()
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            return float(buf[9]) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _get_lifetime_max_phys_footprint_gib() -> float:
    if sys.platform != "darwin":
        return _get_phys_footprint_gib()
    try:
        lib = ctypes.CDLL("libSystem.B.dylib")
        buf = (ctypes.c_uint64 * 64)()
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            return float(buf[30]) / float(1024**3)
    except Exception:
        pass
    return 0.0


def _check_oom_guard(phase: str, caches=None, limit_gib: float = 65.0) -> float:
    pf = _get_phys_footprint_gib()
    if pf > 50.0:
        gc.collect()
        mx.clear_cache()
        pf = _get_phys_footprint_gib()
    if pf > limit_gib:
        if caches is not None:
            close_qwen4_cache(caches)
        raise MemoryError(f"Hard {limit_gib:.0f} GiB safety abort during {phase} (PhysFoot={pf:.2f} GiB)")
    return pf


def _provenance(extra: dict | None = None) -> dict:
    root = Path(__file__).resolve().parent.parent
    src_hashes = {}
    for rel in ("palimpsest/mlx_x0/qwen4_hkv.py", "horizonkv/qbox.py", "scripts/46_bench_v030_breakthroughs.py"):
        fp = root / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    hw = platform.machine()
    try:
        di = mx.device_info()
        hw = f"{di.get('architecture', hw)} ({di.get('memory_size', 0) / (1024**3):.0f} GiB unified)"
    except Exception:
        pass
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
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


def _set_qbox_enabled(model, enabled: bool) -> list[HorizonQwen4Attention]:
    layers = []
    for layer in model.layers:
        if isinstance(getattr(layer, "self_attn", None), HorizonQwen4Attention):
            sa = layer.self_attn
            sa.use_certified_qbox = enabled
            sa._qbox_sboxes_total = 0
            sa._qbox_sboxes_pruned = 0
            sa._qbox_calls = 0
            layers.append(sa)
    return layers


def _run_sustained_arm(
    model,
    base_caches,
    *,
    refresh_interval: int,
    n_gen: int,
    async_prefetch: bool,
    staggered: bool,
) -> dict:
    c_sd = snapshot_qwen4_cache(base_caches)
    full_layers = [lc for lc in c_sd if isinstance(lc, HorizonQwen4LayerCache)]
    n_full = max(1, len(full_layers))
    for j, lc in enumerate(full_layers):
        lc._drain_prefetch()
        lc.refresh_interval = refresh_interval
        lc.async_prefetch = async_prefetch
        lc.refresh_phase = ((j * refresh_interval) // n_full) if staggered else 0
        lc._refresh_count = 0
        lc._async_prefetch_hits = 0
        lc._async_prefetch_wait_ms = 0.0
        lc._dec_k = None
        lc._dec_v = None
        lc._dec_age = 0

    # 1 warmup decode token to populate initial _dec_k/_dec_v.
    # Start unstaggered at _dec_age=1 and staggered at _dec_age=1+(j*ri)//n_full so EVERY arm
    # executes EXACTLY equal layer refreshes over 256 tokens (80 @ ri=32, 160 @ ri=16)!
    tok_cur = mx.array([[42]], dtype=mx.int32)
    mx.eval(model(tok_cur, cache=c_sd))
    for j, lc in enumerate(full_layers):
        lc._drain_prefetch()
        lc._refresh_count = 0
        lc._async_prefetch_hits = 0
        lc._async_prefetch_wait_ms = 0.0
        lc.flush_phase = j
        if staggered:
            lc._dec_age = 1 + (j * refresh_interval) // n_full
        else:
            lc._dec_age = 1

    step_ms: list[float] = []
    t0 = time.perf_counter()
    for _ in range(n_gen):
        ts0 = time.perf_counter()
        lg = model(tok_cur, cache=c_sd)
        mx.eval(lg)
        tok_cur = mx.argmax(lg[:, -1:, :], axis=-1).astype(mx.int32)
        step_ms.append((time.perf_counter() - ts0) * 1000.0)
    elapsed = time.perf_counter() - t0
    st = qwen4_cache_stats(c_sd)
    total_ref = sum(lc._refresh_count for lc in full_layers)
    total_hits = sum(lc._async_prefetch_hits for lc in full_layers)
    total_wait = sum(lc._async_prefetch_wait_ms for lc in full_layers)
    close_qwen4_cache(c_sd)
    mx.clear_cache()

    arr = np.array(step_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p90 = float(np.percentile(arr, 90))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mx_ms = float(arr.max())
    return {
        "refresh_interval": refresh_interval,
        "async_prefetch": async_prefetch,
        "staggered": staggered,
        "tokens_generated": n_gen,
        "total_layer_refreshes": int(total_ref),
        "async_prefetch_hits": int(total_hits),
        "async_prefetch_wait_ms_total": round(total_wait, 2),
        "async_prefetch_wait_ms_per_hit": round(total_wait / max(1, total_hits), 3),
        "elapsed_s": round(elapsed, 3),
        "sustained_decode_tok_s": round(n_gen / max(1e-6, elapsed), 2),
        "avg_ms_per_token": round(float(arr.mean()), 2),
        "p50_ms": round(p50, 2),
        "p90_ms": round(p90, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "max_ms": round(mx_ms, 2),
        "p99_over_p50": round(p99 / max(1e-6, p50), 2),
        "active_full_attn_gpu_kv_mib": st["full_attn_gpu_kv_mib"],
        "hot_attn_gpu_kv_mib": st["hot_attn_gpu_kv_mib"],
        "decode_kv_mib": st["decode_kv_mib"],
        "step_ms": [round(x, 2) for x in step_ms],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit-text")
    ap.add_argument("--tokens", type=int, default=1048576)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--settle-s", type=float, default=15.0)
    ap.add_argument("--bench-qbox", action="store_true")
    ap.add_argument("--out", default="reports/phase10_v030_1m_receipt.json")
    args = ap.parse_args()

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    model, tok = load(args.model)
    mx.eval(model.parameters())
    mx.clear_cache()
    patch_qwen4_with_horizonkv(model)
    _set_qbox_enabled(model, False)
    stop_ids = _stop_ids(tok)

    docs = wikitext_documents()
    rng = random.Random(args.seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]

    needles = []
    fact_positions = {}
    for i in range(8):
        depth = 0.05 + 0.90 * (i / 7.0)
        key = f"{_ADJS[i]}-{_NOUNS[i]}-{101 + i}"
        val = str(rng.randint(1000000, 9999999))
        ft = tok.encode(f"\n\nImportant Archive Record: The passkey for {key} is {val}.\n\n", add_special_tokens=False)
        pos = int(args.tokens * depth)
        fact_positions[pos] = (key, val, ft, round(depth, 3))
        needles.append((pos, key, val, round(depth, 3)))

    print(f"\n=== HORIZONKV v0.3.0 FULL-SCALE BENCHMARK ({args.tokens:,} TOKENS, OOM-GUARDED <= 65 GiB) ===", flush=True)
    checkpoints_target = sorted({p for p in (65536, 131072, 262144, 524288, 786432, args.tokens) if p <= args.tokens})
    next_cp_idx = 0
    prefill_checkpoints = []

    with tempfile.TemporaryDirectory(prefix="hkv_v030_") as td:
        mx.reset_peak_memory()
        caches = make_qwen4_horizonkv_cache(model, disk_dir=Path(td), hot_window=512, refresh_interval=32)

        doc_idx, doc_off = 0, 0
        sorted_facts = sorted(fact_positions.items())
        fact_ptr = 0
        pos = 0
        t_pre0 = time.perf_counter()
        while pos < args.tokens:
            c = min(args.chunk_size, args.tokens - pos)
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
            if (pos // args.chunk_size) % 4 == 0:
                mx.clear_cache()
            if (pos // args.chunk_size) % 8 == 0:
                pf = _get_phys_footprint_gib()
                if pf > 50.0:
                    gc.collect()
                    mx.clear_cache()
                    pf = _get_phys_footprint_gib()
                if pf > 65.0:
                    close_qwen4_cache(caches)
                    raise MemoryError(f"Hard 65 GiB safety abort at {pos:,} tokens (PhysFoot={pf:.2f} GiB)")
            while next_cp_idx < len(checkpoints_target) and pos >= checkpoints_target[next_cp_idx]:
                el = time.perf_counter() - t_pre0
                st_cp = qwen4_cache_stats(caches)
                cp_rec = {
                    "tokens": pos,
                    "elapsed_s": round(el, 1),
                    "cum_prefill_tok_s": round(pos / max(1e-6, el), 1),
                    "peak_gpu_gib": round(mx.get_peak_memory() / (1024**3), 3),
                    "phys_footprint_gib": round(_get_phys_footprint_gib(), 3),
                    "hot_attn_gpu_kv_mib": st_cp["hot_attn_gpu_kv_mib"],
                    "l4_host_mib": st_cp["l4_host_mib"],
                    "l4_nvme_mib": st_cp["l4_nvme_mib"],
                }
                prefill_checkpoints.append(cp_rec)
                print(
                    f"  [PREFILL {pos:9,d}] {el:6.1f}s ({cp_rec['cum_prefill_tok_s']:6.1f} tok/s) | "
                    f"Peak={cp_rec['peak_gpu_gib']:.2f}GiB | PhysFoot={cp_rec['phys_footprint_gib']:.2f}GiB | "
                    f"HotKV={cp_rec['hot_attn_gpu_kv_mib']:.2f}MiB | NVMe={cp_rec['l4_nvme_mib']:.1f}MiB",
                    flush=True,
                )
                next_cp_idx += 1
        t_pre = time.perf_counter() - t_pre0
        prefill_stats = qwen4_cache_stats(caches)

        # LIVE INTRA-BLOCK + INTER-BLOCK CAUSALITY PROOF AT FULL CONTEXT
        # Mutate 510..1023 (splits 4-token block 127 mid-block!): prefix 0..509 MUST have 0.000000 max logit diff!
        print(f"\n=== CAUSALITY PREFIX-INVARIANCE PROOF @ {args.tokens:,} TOKENS (S=1024, INTRA-BLOCK SPLIT 510) ===", flush=True)
        _check_oom_guard("causality_proof", caches)
        probe_a = list(enc_docs[0][:1024])
        if len(probe_a) < 1024:
            probe_a = (probe_a * (1024 // max(1, len(probe_a)) + 1))[:1024]
        probe_b = list(probe_a)
        for k_i in range(510, 1024):
            probe_b[k_i] = (probe_b[k_i] + 137) % max(1000, int(tok.vocab_size) - 10)
        c_ca = snapshot_qwen4_cache(caches)
        t_c0 = time.perf_counter()
        lg_ca = model(mx.array([probe_a], dtype=mx.int32), cache=c_ca)
        mx.eval(lg_ca)
        chunk_at_ctx_ms = (time.perf_counter() - t_c0) * 1000.0
        pref_a = np.array(lg_ca[0, :510].astype(mx.float32))
        close_qwen4_cache(c_ca)
        mx.clear_cache()

        c_cb = snapshot_qwen4_cache(caches)
        lg_cb = model(mx.array([probe_b], dtype=mx.int32), cache=c_cb)
        mx.eval(lg_cb)
        pref_b = np.array(lg_cb[0, :510].astype(mx.float32))
        close_qwen4_cache(c_cb)
        mx.clear_cache()

        causality_max_diff = float(np.max(np.abs(pref_a - pref_b)))
        causality_proof = {
            "context_tokens": args.tokens,
            "chunk_size": 1024,
            "mutated_from_idx": 510,
            "prefix_checked": 510,
            "tests_intra_block_split": True,
            "chunk_latency_ms": round(chunk_at_ctx_ms, 1),
            "chunk_tok_s": round(1024.0 / max(1e-6, chunk_at_ctx_ms / 1000.0), 1),
            "prefix_max_abs_logit_diff": causality_max_diff,
            "strictly_causal": bool(causality_max_diff == 0.0),
        }
        print("  [CAUSALITY PROOF]", json.dumps(causality_proof, indent=2), flush=True)

        qbox_ab = None
        if args.bench_qbox:
            c_qb = snapshot_qwen4_cache(caches)
            qbox_layers = _set_qbox_enabled(model, True)
            t0 = time.perf_counter()
            lg_qb = model(mx.array([probe_a], dtype=mx.int32), cache=c_qb)
            mx.eval(lg_qb)
            t_qb_ms = (time.perf_counter() - t0) * 1000.0
            qb_pref = np.array(lg_qb[0, :510].astype(mx.float32))
            sb_tot = sum(sa._qbox_sboxes_total for sa in qbox_layers)
            sb_pr = sum(sa._qbox_sboxes_pruned for sa in qbox_layers)
            _set_qbox_enabled(model, False)
            close_qwen4_cache(c_qb)
            mx.clear_cache()
            qbox_ab = {
                "brute_force_ms": round(chunk_at_ctx_ms, 1),
                "certified_qbox_ms": round(t_qb_ms, 1),
                "sboxes_total": int(sb_tot),
                "sboxes_pruned": int(sb_pr),
                "sboxes_pruned_pct": round(100.0 * sb_pr / max(1, sb_tot), 2),
                "logit_max_diff": float(np.max(np.abs(pref_a - qb_pref))),
            }

        # Thermal settle before decode A/B so prefill heat does not bias early vs late arms!
        if args.settle_s > 0:
            print(f"\nSettling {args.settle_s:.0f}s before sustained decode A/B...", flush=True)
            gc.collect()
            mx.clear_cache()
            time.sleep(args.settle_s)

        # EXP 1: Same-Binary Un-Confounded Decode A/B @ FULL CONTEXT (equal refreshes across ALL arms + repeated control!)
        print(f"\n=== EXP 1: SAME-BINARY ASYNC STAGGERED NVMe PREFETCH A/B DECODE @ {args.tokens:,} TOKENS ===", flush=True)
        decode_ab = {}
        arms = [
            ("sync_unstaggered_ri32", 32, False, False),
            ("sync_staggered_ri32", 32, False, True),
            ("async_staggered_ri32", 32, True, True),
            ("sync_unstaggered_ri16", 16, False, False),
            ("sync_staggered_ri16", 16, False, True),
            ("async_staggered_ri16", 16, True, True),
            ("sync_unstaggered_ri32_repeat", 32, False, False),
        ]
        for label, ri, apf, stag in arms:
            _check_oom_guard(f"decode_ab:{label}", caches)
            r = _run_sustained_arm(
                model, caches, refresh_interval=ri, n_gen=args.n_gen, async_prefetch=apf, staggered=stag
            )
            decode_ab[label] = r
            print(
                f"  [{label:28s}] {r['sustained_decode_tok_s']:5.1f} tok/s | ref={r['total_layer_refreshes']:3d} | "
                f"p50={r['p50_ms']:5.1f}ms p95={r['p95_ms']:5.1f}ms p99={r['p99_ms']:5.1f}ms max={r['max_ms']:5.1f}ms | "
                f"p99/p50={r['p99_over_p50']:.2f}x | hits={r['async_prefetch_hits']} wait={r['async_prefetch_wait_ms_per_hit']:.2f}ms",
                flush=True,
            )

        # EXP 2: Full Accuracy Verification under v0.3.0 (8/8 needles + 2-hop + absent + S>64 follow-up!)
        print(f"\n=== EXP 2: v0.3.0 ACCURACY & MULTI-TURN VERIFICATION ({args.tokens:,} TOKENS) ===", flush=True)
        hits = 0
        probes = []
        for fpos, key, val, depth in needles:
            c_q = snapshot_qwen4_cache(caches)
            q_ids = mx.array([tok.encode(f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is", add_special_tokens=False)], dtype=mx.int32)
            lg = model(q_ids, cache=c_q)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out = [nxt]
            for _ in range(15):
                if nxt in stop_ids:
                    break
                lg = model(mx.array([[nxt]], dtype=mx.int32), cache=c_q)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out.append(nxt)
            pred = tok.decode(out, skip_special_tokens=True).strip()
            ok = val in pred
            hits += int(ok)
            probes.append({"pos": fpos, "depth": depth, "key": key, "expected": val, "pred": pred[:48], "hit": ok})
            close_qwen4_cache(c_q)
            print(f"  [{'HIT ' if ok else 'MISS'}] pos={fpos:9,d} ({100*depth:4.1f}%) | exp={val} | got={pred[:32]!r}", flush=True)

        # 2-hop & absent guard & S>64 follow-up under v0.3.0
        c_mh = snapshot_qwen4_cache(caches)
        p1, k1, v1, _ = needles[1]
        p2, k2, v2, _ = needles[6]
        mh_ids = mx.array([tok.encode(f"\n\nQuestion: List BOTH seven-digit passkeys from the archive for {k1} and {k2}, in that order.\nAnswer: The passkey for {k1} is", add_special_tokens=False)], dtype=mx.int32)
        lg_m = model(mh_ids, cache=c_mh)
        mx.eval(lg_m)
        nxt = int(mx.argmax(lg_m[0, -1]).item())
        out_m = [nxt]
        for _ in range(36):
            if nxt in stop_ids:
                break
            lg_m = model(mx.array([[nxt]], dtype=mx.int32), cache=c_mh)
            mx.eval(lg_m)
            nxt = int(mx.argmax(lg_m[0, -1]).item())
            out_m.append(nxt)
        mh_pred = tok.decode(out_m, skip_special_tokens=True).strip()
        mh_ok = (v1 in mh_pred) and (v2 in mh_pred)
        close_qwen4_cache(c_mh)

        c_ab = snapshot_qwen4_cache(caches)
        ab_ids = mx.array([tok.encode("\n\nQuestion: Is there a passkey for copper-whale-999 in the archive? If it is not present in the archive, answer NOT PRESENT without inventing a number.\nAnswer:", add_special_tokens=False)], dtype=mx.int32)
        lg_a = model(ab_ids, cache=c_ab)
        mx.eval(lg_a)
        nxt = int(mx.argmax(lg_a[0, -1]).item())
        out_a = [nxt]
        for _ in range(24):
            if nxt in stop_ids:
                break
            lg_a = model(mx.array([[nxt]], dtype=mx.int32), cache=c_ab)
            mx.eval(lg_a)
            nxt = int(mx.argmax(lg_a[0, -1]).item())
            out_a.append(nxt)
        ab_pred = tok.decode(out_a, skip_special_tokens=True).strip()
        planted_vals = {v for _, _, v, _ in needles}
        ab_ok = (
            ("not present" in ab_pred.lower() or "no " in ab_pred.lower() or "not " in ab_pred.lower())
            and not any(v in ab_pred for v in planted_vals)
            and re.search(r"\b\d{4,}\b", ab_pred) is None
        )
        close_qwen4_cache(c_ab)

        c_lf = snapshot_qwen4_cache(caches)
        _, k_lf, v_lf, _ = needles[3]
        lf_prompt = (
            "\n\nContext verification note: please carefully review the archived records from earlier in this "
            "conversation. Multiple entries were recorded across the full document span with hyphenated "
            "codewords and seven-digit numeric passkeys. Ignore all distractor encyclopedic paragraphs and "
            "retrieve the exact original record without guessing or fabricating digits.\n"
            f"Question: What is the exact seven-digit passkey for {k_lf}?\nAnswer: The passkey for {k_lf} is"
        )
        lf_toks = tok.encode(lf_prompt, add_special_tokens=False)
        lg_lf = model(mx.array([lf_toks], dtype=mx.int32), cache=c_lf)
        mx.eval(lg_lf)
        nxt = int(mx.argmax(lg_lf[0, -1]).item())
        out_lf = [nxt]
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg_lf = model(mx.array([[nxt]], dtype=mx.int32), cache=c_lf)
            mx.eval(lg_lf)
            nxt = int(mx.argmax(lg_lf[0, -1]).item())
            out_lf.append(nxt)
        lf_pred = tok.decode(out_lf, skip_special_tokens=True).strip()
        lf_ok = v_lf in lf_pred
        close_qwen4_cache(c_lf)
        print(f"  [2-HOP ({p2-p1:,} apart)] hit={mh_ok} | [ABSENT] ok={ab_ok} | [LONG S={len(lf_toks)}] hit={lf_ok}", flush=True)

        # Optional cold NVMe session save/open/TTFT when disk headroom permits
        cold_resume = None
        free_gib = shutil.disk_usage(td).free / (1024**3)
        if free_gib > (prefill_stats["l4_nvme_mib"] / 1024.0 + 4.0):
            sdir = Path(td) / "saved_session"
            t_sv0 = time.perf_counter()
            save_qwen4_session(caches, sdir, model_id=args.model)
            save_s = time.perf_counter() - t_sv0
            t_op0 = time.perf_counter()
            reloaded = load_qwen4_session(sdir, expected_model_id=args.model, async_prefetch=True)
            open_ms = (time.perf_counter() - t_op0) * 1000.0
            _, k_r, v_r, _ = needles[2]
            rq = mx.array([tok.encode(f"\n\nQuestion: What is the passkey for {k_r}?\nAnswer: The passkey for {k_r} is", add_special_tokens=False)], dtype=mx.int32)
            t_q0 = time.perf_counter()
            lg_r = model(rq, cache=reloaded)
            mx.eval(lg_r)
            ttft_ms = (time.perf_counter() - t_q0) * 1000.0
            nxt = int(mx.argmax(lg_r[0, -1]).item())
            out_r = [nxt]
            for _ in range(15):
                if nxt in stop_ids:
                    break
                lg_r = model(mx.array([[nxt]], dtype=mx.int32), cache=reloaded)
                mx.eval(lg_r)
                nxt = int(mx.argmax(lg_r[0, -1]).item())
                out_r.append(nxt)
            r_pred = tok.decode(out_r, skip_special_tokens=True).strip()
            close_qwen4_cache(reloaded)
            shutil.rmtree(sdir, ignore_errors=True)
            cold_resume = {
                "save_s": round(save_s, 2),
                "cold_open_ms": round(open_ms, 2),
                "cold_query_ms": round(ttft_ms, 1),
                "cold_session_ttft_ms": round(open_ms + ttft_ms, 1),
                "cold_hit": bool(v_r in r_pred),
            }
            print("  [COLD RESUME]", json.dumps(cold_resume), flush=True)

        peak_gib = mx.get_peak_memory() / (1024**3)
        phys_gib = _get_phys_footprint_gib()
        lifetime_max_phys_gib = _get_lifetime_max_phys_footprint_gib()
        close_qwen4_cache(caches)

    receipt = {
        "provenance": _provenance({"tokens": args.tokens, "chunk_size": args.chunk_size, "n_gen": args.n_gen, "seed": args.seed}),
        "model": args.model,
        "tokens": args.tokens,
        "peak_gpu_gib": round(peak_gib, 3),
        "phys_footprint_gib": round(phys_gib, 3),
        "lifetime_max_phys_footprint_gib": round(lifetime_max_phys_gib, 3),
        "prefill_elapsed_s": round(t_pre, 1),
        "prefill_tok_s": round(args.tokens / max(1e-6, t_pre), 1),
        "prefill_cache_stats": prefill_stats,
        "prefill_checkpoints": prefill_checkpoints,
        "causality_proof": causality_proof,
        "certified_qbox_ab": qbox_ab,
        "async_prefetch_decode_ab": decode_ab,
        "recall_hits": hits,
        "recall_total": len(needles),
        "multihop_distance_tokens": int(p2 - p1),
        "multihop_hit_both": mh_ok,
        "absent_abstained_cleanly": ab_ok,
        "long_followup_prompt_tokens": len(lf_toks),
        "long_followup_hit": lf_ok,
        "cold_resume": cold_resume,
        "probes": probes,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved v0.3.0 receipt -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
