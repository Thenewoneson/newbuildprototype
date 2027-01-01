"""End-to-end Qwen/Qwen2.5-7B (131,072 native ctx) evaluation at 32K-128K:
  - Same-context quality (prose NLL & KL at 2K, 8K, 32K; RULER / NIAH at 16K, 32K, 64K, 128K)
    measured DIRECTLY against untouched pristine Qwen/Qwen2.5-7B teacher.
  - Head-to-head vs matched-memory (<= 28.5 MiB) Streaming-PyramidKV, Streaming-SnapKV, H2O, StreamingLLM.
  - Both bf16-weight X2 AND composed native-int4-weight X2 measured against untouched bf16 teacher.
  - Real hardware peak memory (mx.get_peak_memory) and wall-clock prefill/decode tok/s measured
    in isolated subprocesses at exact 32K, 64K, and 128K context lengths (B=1 and multi-stream accounting).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.data_mix import wikitext_documents
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.baselines import (
    BaselineConfig,
    StreamingBaselineMLXModel,
    pyramid_layer_allocation,
)
from palimpsest.mlx_x0.engine import (
    PalimpsestMLXModel,
    X0Config,
    load_delta_x2_npz,
    make_default_layer_params,
)
from palimpsest.mlx_x0.ruler import build_ruler_suite, score_prediction


def quantize_qwen2_mixed_int4(model, group_size: int = 64) -> None:
    """Native MLX int4 quantization on transformer linears + int8 on embed_tokens & lm_head."""
    def pred(path: str, module):
        if isinstance(module, nn.Embedding):
            return {"bits": 8, "group_size": group_size}
        if isinstance(module, nn.Linear):
            if "lm_head" in path:
                return {"bits": 8, "group_size": group_size}
            return {"bits": 4, "group_size": group_size}
        return False

    nn.quantize(model, class_predicate=pred)
    mx.eval(model.parameters())


def build_long_prose_streams(tokenizer, seq_len: int, starts: list[int]) -> list[mx.array]:
    docs = wikitext_documents()
    out = []
    for st_idx in starts:
        toks: list[int] = []
        di = st_idx
        while len(toks) < seq_len:
            toks.extend(tokenizer.encode(docs[di % len(docs)], add_special_tokens=False))
            di += 1
        out.append(mx.array([toks[:seq_len]], dtype=mx.int32))
    return out


def teacher_tail_logits(teacher, ids: mx.array, eval_start: int, chunk: int = 2048) -> mx.array:
    T = ids.shape[1]
    cache = make_prompt_cache(teacher)
    for c in cache:
        c.step = T + 64
    chunks = []
    for c0 in range(0, T, chunk):
        c1 = min(c0 + chunk, T)
        lg = teacher(ids[:, c0:c1], cache=cache)
        if c1 > eval_start:
            chunks.append(lg[:, max(0, eval_start - c0) :, :].astype(mx.float32))
        mx.eval(lg)
    return mx.concatenate(chunks, axis=1)


def measure_isolated_memory_and_speed(
    model_id: str,
    head_profiles: str,
    adm_gates: str,
    delta_npz: str,
    total_group_slots: int,
    lengths: list[int],
    use_delta: bool = False,
    concurrent_b: int = 5,
) -> dict:
    """Launch clean isolated subprocesses to measure true hardware mx.get_peak_memory() & speed.

    Measures both single-stream (B=1) at every length AND multi-session concurrent serving
    (B=concurrent_b resident 128K states) in clean isolated processes.
    """
    results = {}
    runs = [(L, 1) for L in lengths]
    if concurrent_b > 1 and max(lengths) >= 131072:
        runs.append((131072, concurrent_b))

    for mode in ("teacher_bf16_fullkv", "x2_bf16", "x2_int4"):
        results[mode] = {}
        for L, B_sess in runs:
            key = str(L) if B_sess == 1 else f"{L}_B{B_sess}"
            code = f"""
import copy, json, time, mlx.core as mx, mlx.nn as nn
from pathlib import Path
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache
from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.engine import PalimpsestMLXModel, X0Config, load_delta_x2_npz, make_default_layer_params

def quantize_qwen2_mixed_int4(model, group_size=64):
    def pred(p, m):
        if isinstance(m, nn.Embedding): return {{'bits': 8, 'group_size': group_size}}
        if isinstance(m, nn.Linear): return {{'bits': 8 if 'lm_head' in p else 4, 'group_size': group_size}}
        return False
    nn.quantize(model, class_predicate=pred)

def clone_kv_cache(src_cache):
    out = []
    for c in src_cache:
        nc = KVCache()
        nc.step = c.step
        nc.offset = c.offset
        z_k = mx.zeros((1,), dtype=c.keys.dtype)
        z_v = mx.zeros((1,), dtype=c.values.dtype)
        nc.keys = c.keys + z_k
        nc.values = c.values + z_v
        mx.eval(nc.keys, nc.values)
        out.append(nc)
    return out

def clone_x2_states(src_states):
    out = []
    for st in src_states:
        ns = copy.copy(st)
        for attr in ("S", "S_adm", "sink_k", "sink_v", "ring_k", "ring_v", "ring_pos", "ring_ep", "ring_hh", "_bank_raw_k"):
            arr = getattr(st, attr)
            if isinstance(arr, mx.array) and arr.size > 0:
                setattr(ns, attr, arr + mx.zeros((1,), dtype=arr.dtype))
        for lattr in ("ep_k", "ep_v", "ep_ks", "ep_vs", "ep_pos", "ep_score", "hh_k", "hh_v", "hh_ks", "hh_vs", "hh_pos", "hh_score"):
            lst = getattr(st, lattr)
            setattr(ns, lattr, [None if x is None else (x + mx.zeros((1,), dtype=x.dtype)) for x in lst])
        mx.eval(*ns.eval_tensors())
        out.append(ns)
    return out

model, tok = load({model_id!r})
if {mode!r} == "x2_int4":
    quantize_qwen2_mixed_int4(model, group_size=64)
mx.eval(model.parameters())
mx.clear_cache()
mx.reset_peak_memory()

L = {L}
B_sess = {B_sess}
ids = mx.array([[100 + (i % 5000) for i in range(L)]], dtype=mx.int32)

t0 = time.perf_counter()
if {mode!r} == "teacher_bf16_fullkv":
    cache = make_prompt_cache(model)
    for c in cache:
        c.step = L + 64  # pre-allocate exact capacity once: eliminates O(T^2) memcpy thrashing!
    for c0 in range(0, L, 2048):
        c1 = min(c0 + 2048, L)
        lg = model(ids[:, c0:c1], cache=cache)
        mx.eval(lg)
    t_pre = time.perf_counter() - t0
    nxt0 = int(mx.argmax(lg[0, -1]).item())
    caches = [cache]
    last_toks = [nxt0]
    for _ in range(B_sess - 1):
        caches.append(clone_kv_cache(cache))
        last_toks.append(nxt0)
    t1 = time.perf_counter()
    n_dec = 32 if B_sess == 1 else 8
    for _ in range(n_dec):
        for s in range(B_sess):
            lg = model(mx.array([[last_toks[s]]], dtype=mx.int32), cache=caches[s])
            mx.eval(lg)
            last_toks[s] = int(mx.argmax(lg[0, -1]).item())
    t_dec = time.perf_counter() - t1
    kv_bytes = sum(c.state[0].nbytes + c.state[1].nbytes for cc in caches for c in cc)
else:
    n_layers = len(model.model.layers)
    n_q = model.model.layers[0].self_attn.n_heads
    n_kv = model.model.layers[0].self_attn.n_kv_heads
    d_h = model.args.hidden_size // n_q
    gates = load_admission_gates(Path({adm_gates!r}), n_layers)
    dp = Path({delta_npz!r})
    use_d = bool({use_delta!r} and dp.exists())
    if use_d:
        params = load_delta_x2_npz(dp, n_layers, adm_gates=gates, min_rel_reduction=0.10)
    else:
        params = make_default_layer_params(n_layers, n_q, n_kv, d_h)
        for li in range(n_layers):
            params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(Path({head_profiles!r}), None, n_kv=n_kv, total_group_slots={total_group_slots}, ret_weight=1.0, min_k=64, max_k=10240, power=1.5)
    k_ep = [[int(round(k * 0.88)) for k in row] for row in plan["k_per_group"]]
    k_hh = [[k - e for k, e in zip(row, erow)] for row, erow in zip(plan["k_per_group"], k_ep)]
    cfg = X0Config([64]*n_layers, k_ep, k_hh, sink=16, nov_mode="none", ep_score_mode="gate", span_pool_k=9, span_pool_alpha=0.06, use_delta=use_d, delta_gain_scale=0.35, use_sharp=False, state_dtype=mx.bfloat16, l2_bits=8)
    eng = PalimpsestMLXModel(model, params, cfg)
    lg, st0 = eng.prefill_and_eval_tail(ids, eval_start=L - 1, chunk_size=512)
    t_pre = time.perf_counter() - t0
    nxt0 = int(mx.argmax(lg[0, -1]).item())
    states_list = [st0]
    last_toks = [nxt0]
    for _ in range(B_sess - 1):
        states_list.append(clone_x2_states(st0))
        last_toks.append(nxt0)
    t1 = time.perf_counter()
    n_dec = 32 if B_sess == 1 else 8
    for _ in range(n_dec):
        for s in range(B_sess):
            lg = eng.forward_chunk(mx.array([[last_toks[s]]], dtype=mx.int32), states_list[s], return_logits=True, logits_from=0)
            mx.eval(lg)
            last_toks[s] = int(mx.argmax(lg[0, -1]).item())
    t_dec = time.perf_counter() - t1
    kv_bytes = sum(eng.total_state_bytes(st) for st in states_list)

peak_bytes = mx.get_peak_memory()
active_bytes = mx.get_active_memory()
print("MEM_JSON:" + json.dumps({{
    "sessions": B_sess,
    "peak_mib": round(peak_bytes / (1024**2), 1),
    "active_mib": round(active_bytes / (1024**2), 1),
    "kv_state_mib": round(kv_bytes / (1024**2), 2),
    "prefill_s_per_session": round(t_pre, 2),
    "prefill_tok_s": round(L / t_pre, 1),
    "decode_tok_s": round((n_dec * B_sess) / t_dec, 1),
}}))
"""
            env = {**__import__("os").environ, "PYTHONPATH": "."}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("MEM_JSON:")][-1]
            rec = json.loads(line.split("MEM_JSON:", 1)[1])
            results[mode][key] = rec
            print(f"  [MEM/SPD] {mode:20s} @ {L//1024:3d}K B={B_sess}: peak={rec['peak_mib']:7.1f}MiB active={rec['active_mib']:7.1f}MiB kv={rec['kv_state_mib']:8.2f}MiB | prefill={rec['prefill_tok_s']:6.1f} tok/s ({rec['prefill_s_per_session']}s) | decode={rec['decode_tok_s']:5.1f} tok/s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--head-profiles", default="reports/head_profiles_7b_v2.json")
    ap.add_argument("--adm-gates", default="runs/phase5_7b/adm_gates_v3.npz")
    ap.add_argument("--delta-npz", default="runs/phase5_7b/delta_x2.npz")
    ap.add_argument("--use-delta", action="store_true")
    ap.add_argument("--total-group-slots", type=int, default=93000)
    ap.add_argument("--concurrent-b", type=int, default=5)
    ap.add_argument("--out", default="reports/phase5_7b_32k_128k_receipt.json")
    ap.add_argument("--prose-lengths", default="2304,8192,32768")
    ap.add_argument("--ruler-lengths", default="16384,32768,65536,131072")
    ap.add_argument("--mem-lengths", default="32768,65536,131072")
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    def save_checkpoint():
        out_p.write_text(json.dumps({
            "model": args.model,
            "use_delta": use_delta,
            "total_group_slots": args.total_group_slots,
            "memory_and_speed": mem_res,
            "prose": prose_res,
            "ruler": ruler_res,
        }, indent=2))

    # 1. Isolated real hardware peak memory & speed benchmarks FIRST (clean RAM before loading teacher+student!)
    print("=== 1. ISOLATED HARDWARE PEAK MEMORY & SPEED (Qwen2.5-7B) ===", flush=True)
    mem_lens = [int(x) for x in args.mem_lengths.split(",") if x.strip()]
    prose_res: dict = {}
    ruler_res: dict = {}
    use_delta = bool(args.use_delta and Path(args.delta_npz).exists())
    mem_res = measure_isolated_memory_and_speed(
        args.model, args.head_profiles, args.adm_gates, args.delta_npz, args.total_group_slots,
        mem_lens, use_delta=use_delta, concurrent_b=args.concurrent_b,
    )
    save_checkpoint()

    # 2. Load pristine teacher + X2 bf16 + X2 int4 + matched-memory baselines
    teacher, tok = load(args.model)
    n_layers = len(teacher.model.layers)
    n_q = teacher.model.layers[0].self_attn.n_heads
    n_kv = teacher.model.layers[0].self_attn.n_kv_heads
    d_h = teacher.args.hidden_size // n_q

    gates = load_admission_gates(Path(args.adm_gates), n_layers)
    dp = Path(args.delta_npz)
    use_delta = bool(args.use_delta and dp.exists())
    if use_delta:
        params = load_delta_x2_npz(dp, n_layers, adm_gates=gates, min_rel_reduction=0.10)
    else:
        params = make_default_layer_params(n_layers, n_q, n_kv, d_h)
        for li in range(n_layers):
            params[li].adm_gate = gates[li]

    plan = compile_kv_group_allocation(
        Path(args.head_profiles), None, n_kv=n_kv, total_group_slots=args.total_group_slots,
        ret_weight=1.0, min_k=64, max_k=10240, power=1.5,
    )
    k_ep = [[int(round(k * 0.88)) for k in row] for row in plan["k_per_group"]]
    k_hh = [[k - e for k, e in zip(row, erow)] for row, erow in zip(plan["k_per_group"], k_ep)]
    x2_cfg = X0Config(
        [64] * n_layers, k_ep, k_hh, sink=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=use_delta, delta_gain_scale=0.35, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8,
    )
    x2_bf16 = PalimpsestMLXModel(teacher, params, x2_cfg)

    model_int4, _ = load(args.model)
    quantize_qwen2_mixed_int4(model_int4, group_size=64)
    x2_int4 = PalimpsestMLXModel(model_int4, params, x2_cfg)

    # Exact byte-matched <= 28.25 MiB streaming baselines (same sink=16 AND int8 L2 encoding -> 830 slots/layer = 28.22 MiB!)
    k_uni = [830] * n_layers
    k_pyr = pyramid_layer_allocation(n_layers, 830 * n_layers)
    methods = {
        "PALIMPSEST-X2 bf16 (28.2MiB)": x2_bf16,
        "PALIMPSEST-X2 int4 (28.2MiB)": x2_int4,
        "H2O-int8 (28.2MiB, K=830)": StreamingBaselineMLXModel(teacher, BaselineConfig("h2o", [64] * n_layers, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-PyramidKV-int8 (28.2MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_pyramidkv", [64] * n_layers, k_pyr, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-SnapKV-int8 (28.2MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_snapkv", [64] * n_layers, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "StreamingLLM (28.1MiB, W=496)": StreamingBaselineMLXModel(teacher, BaselineConfig("streamingllm", [496] * n_layers, [0] * n_layers, sink=16, state_dtype=mx.bfloat16)),
    }

    # 3. Direct same-context prose evaluation at 2K, 8K, 32K vs untouched pristine Qwen2.5-7B teacher!
    for T in [int(x) for x in args.prose_lengths.split(",") if x.strip()]:
        starts = [2, 3, 4] if T <= 8192 else [2, 12]
        streams = build_long_prose_streams(tok, T, starts)
        ev0 = T - 257
        t_refs = []
        for ids in streams:
            tl = teacher_tail_logits(teacher, ids, ev0)[0, :-1]
            tn = nn.losses.cross_entropy(tl, ids[0, ev0 + 1 :], reduction="mean").item()
            t_refs.append((tl, tn))
        mx.clear_cache()
        prose_res[str(T)] = {}
        print(f"\n=== 2. Qwen2.5-7B HELD-OUT PROSE @ T={T} ({len(streams)} streams) ===", flush=True)
        for name, eng in methods.items():
            ds, kls = [], []
            t0 = time.perf_counter()
            sb = 0
            for idx, ids in enumerate(streams):
                sl, st = eng.eval_decode_tail(ids, eval_start=ev0, prefill_chunk=512)
                sb = eng.total_state_bytes(st)
                sl_e = sl[0, :-1]
                sn = nn.losses.cross_entropy(sl_e, ids[0, ev0 + 1 :], reduction="mean").item()
                tl_e, tn = t_refs[idx]
                pt = mx.softmax(tl_e, axis=-1)
                kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl_e, axis=-1) - nn.log_softmax(sl_e, axis=-1)), axis=-1)).item()
                ds.append(100.0 * (sn / tn - 1.0))
                kls.append(kl)
            rec = {
                "mean_delta_pct": round(float(np.mean(ds)), 2),
                "mean_kl": round(float(np.mean(kls)), 4),
                "per_doc_pct": [round(x, 2) for x in ds],
                "state_mib": round(sb / (1024**2), 2),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            prose_res[str(T)][name] = rec
            print(f"  {name:34s}: mean={rec['mean_delta_pct']:+6.2f}% KL={rec['mean_kl']:.4f} docs={rec['per_doc_pct']} | {rec['state_mib']:.2f}MiB | {rec['elapsed_s']}s", flush=True)
        save_checkpoint()

    # 4. RULER / NIAH at 16K, 32K, 64K, 128K!
    for L in [int(x) for x in args.ruler_lengths.split(",") if x.strip()]:
        if L <= 32768:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=3, n_mvniah=2, n_vt=2, n_mtniah=2)
        elif L == 65536:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=2, n_mvniah=0, n_vt=0, n_mtniah=2)
        else:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=0, n_mvniah=0, n_vt=0, n_mtniah=1)
        ruler_res[str(L)] = {}
        print(f"\n=== 3. Qwen2.5-7B RULER @ {L//1024}K ({len(cases)} cases) ===", flush=True)
        # Pristine full-KV teacher ceiling at this exact context length
        t_cases = [cases[0], cases[2], cases[4], cases[-1]] if (L >= 131072 and len(cases) >= 6) else cases
        t_by: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        for c in t_cases:
            p_ids = mx.array([tok.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
            max_tok = 36 if c.task == "MV-NIAH" else 16
            cache = make_prompt_cache(teacher)
            for cc in cache:
                cc.step = p_ids.shape[1] + 256
            for c0 in range(0, p_ids.shape[1], 2048):
                lg = teacher(p_ids[:, c0 : min(c0 + 2048, p_ids.shape[1])], cache=cache)
                mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out = [nxt]
            for _ in range(max_tok - 1):
                lg = teacher(mx.array([[nxt]], dtype=mx.int32), cache=cache)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out.append(nxt)
            sc1 = score_prediction(tok.decode(out), c.expected)
            if c.task == "MT-NIAH":
                t_by.setdefault("MT-T1", []).append(sc1)
                t2 = mx.array([tok.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                lg = teacher(t2, cache=cache)
                mx.eval(lg)
                nxt2 = int(mx.argmax(lg[0, -1]).item())
                out2 = [nxt2]
                for _ in range(15):
                    lg = teacher(mx.array([[nxt2]], dtype=mx.int32), cache=cache)
                    mx.eval(lg)
                    nxt2 = int(mx.argmax(lg[0, -1]).item())
                    out2.append(nxt2)
                t_by.setdefault("MT-T2", []).append(score_prediction(tok.decode(out2), c.turn2_expected))
            else:
                t_by.setdefault(c.task, []).append(sc1)
            del cache
            mx.clear_cache()
        t_sum = {k: round(100.0 * float(np.mean(v)), 1) for k, v in t_by.items()}
        t_ov = round(float(np.mean(list(t_sum.values()))), 1)
        ruler_res[str(L)]["Teacher full-KV (bf16)"] = {"tasks_pct": t_sum, "overall_pct": t_ov, "elapsed_s": round(time.perf_counter() - t0, 1)}
        print(f"  {'Teacher full-KV (bf16)':34s}: avg={t_ov:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in t_sum.items()) + f" | {ruler_res[str(L)]['Teacher full-KV (bf16)']['elapsed_s']}s", flush=True)

        for name, eng in methods.items():
            # Always keep X2 bf16, X2 int4, Stream-PyramidKV-int8, Stream-SnapKV-int8 at ALL lengths (16K..128K)!
            # Skip StreamingLLM and H2O at >=64K once proven 0% at 16K/32K to save wall clock.
            if L >= 65536 and ("StreamingLLM" in name or "H2O" in name):
                continue
            by_task: dict[str, list[float]] = {}
            t0 = time.perf_counter()
            for c in cases:
                p_ids = mx.array([tok.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
                max_tok = 36 if c.task == "MV-NIAH" else 16
                gen, st = eng.generate(p_ids, max_new_tokens=max_tok, chunk_size=512)
                sc1 = score_prediction(tok.decode(gen), c.expected)
                if c.task == "MT-NIAH":
                    by_task.setdefault("MT-T1", []).append(sc1)
                    t2 = mx.array([tok.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                    l2, st = eng.prefill_and_eval_tail(t2, eval_start=t2.shape[1] - 1, chunk_size=512, states=st)
                    nxt2 = int(mx.argmax(l2[0, -1]).item())
                    out2 = [nxt2]
                    for _ in range(15):
                        l2 = eng.forward_chunk(mx.array([[nxt2]], dtype=mx.int32), st, return_logits=True, logits_from=0)
                        mx.eval(l2)
                        nxt2 = int(mx.argmax(l2[0, -1]).item())
                        out2.append(nxt2)
                    by_task.setdefault("MT-T2", []).append(score_prediction(tok.decode(out2), c.turn2_expected))
                else:
                    by_task.setdefault(c.task, []).append(sc1)
            summary = {k: round(100.0 * float(np.mean(v)), 1) for k, v in by_task.items()}
            overall = round(float(np.mean(list(summary.values()))), 1)
            ruler_res[str(L)][name] = {"tasks_pct": summary, "overall_pct": overall, "elapsed_s": round(time.perf_counter() - t0, 1)}
            t_str = " ".join(f"{k}={v:5.1f}%" for k, v in summary.items())
            print(f"  {name:34s}: avg={overall:5.1f}% | {t_str} | {ruler_res[str(L)][name]['elapsed_s']}s", flush=True)
        save_checkpoint()

    save_checkpoint()
    print(f"\nSaved Qwen2.5-7B 32K-128K receipt to {out_p}", flush=True)


if __name__ == "__main__":
    main()
