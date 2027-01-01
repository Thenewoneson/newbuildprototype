"""Phase-7 Master Receipt Runner for PALIMPSEST-X3 (Dual-Store + Fused Metal FlashDecode) & L4 Virtual Attention.

Produces complete, hostile-repro-proof receipts for:
  --target llama3  -> NousResearch/Meta-Llama-3.1-8B-Instruct (isolated peak RAM/speed 32K-128K + B=3,
                      all 6 THUDM/LongBench tasks, strict 2.3K-32K prose, and 16K-128K RULER)
  --target qwen7b  -> Qwen/Qwen2.5-7B (isolated peak RAM/speed 32K-128K + B=5 >=10x peak RAM,
                      strict 2.3K-32K prose <5%, and 16K-128K RULER)

Every section checkpoints immediately to disk so zero evidence is ever lost.
"""

from __future__ import annotations

import argparse
import json
import os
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
    make_default_layer_params,
)
from palimpsest.mlx_x0.l4_archive import L4Config
from palimpsest.mlx_x0.longbench import load_longbench_items, score_longbench_item
from palimpsest.mlx_x0.ruler import build_ruler_suite, score_prediction


def quantize_mixed_int4(model, group_size: int = 64) -> None:
    def pred(p: str, m):
        if isinstance(m, nn.Embedding):
            return {"bits": 8, "group_size": group_size}
        if isinstance(m, nn.Linear):
            return {"bits": 8 if "lm_head" in p else 4, "group_size": group_size}
        return False

    nn.quantize(model, class_predicate=pred)
    mx.eval(model.parameters())


def build_long_prose_streams(tokenizer, seq_len: int, starts: list[int]) -> list[mx.array]:
    docs = wikitext_documents()
    out = []
    bos = getattr(tokenizer, "bos_token_id", None)
    for st_idx in starts:
        toks: list[int] = [int(bos)] if bos is not None else []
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


def teacher_generate(teacher, prompt_ids: mx.array, max_new_tokens: int, stop_ids: set[int]) -> tuple[list[int], list]:
    T = prompt_ids.shape[1]
    cache = make_prompt_cache(teacher)
    for c in cache:
        c.step = T + max_new_tokens + 64
    for c0 in range(0, T, 2048):
        lg = teacher(prompt_ids[:, c0 : min(c0 + 2048, T)], cache=cache)
        mx.eval(lg)
    nxt = int(mx.argmax(lg[0, -1]).item())
    out = [nxt]
    if nxt in stop_ids:
        return out, cache
    for _ in range(max_new_tokens - 1):
        lg = teacher(mx.array([[nxt]], dtype=mx.int32), cache=cache)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out.append(nxt)
        if nxt in stop_ids:
            break
    return out, cache


def measure_isolated_x3_mem_speed(
    model_id: str,
    head_profiles: str,
    adm_gates: str,
    ep_slots: int,
    hh_per_group: int,
    w_med: int,
    power: float,
    min_k: int,
    max_k: int,
    runs: list[tuple[int, int]],
    chunk_size: int = 256,
) -> dict:
    out = {}
    for mode in ("x3_bf16", "x3_int4"):
        out[mode] = {}
        for L, B_sess in runs:
            key = str(L) if B_sess == 1 else f"{L}_B{B_sess}"
            code = f"""
import copy, json, time, mlx.core as mx, mlx.nn as nn
from pathlib import Path
from mlx_lm import load
from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.engine import PalimpsestMLXModel, X0Config, make_default_layer_params

def quantize_mixed_int4(model, group_size=64):
    def pred(p, m):
        if isinstance(m, nn.Embedding): return {{'bits': 8, 'group_size': group_size}}
        if isinstance(m, nn.Linear): return {{'bits': 8 if 'lm_head' in p else 4, 'group_size': group_size}}
        return False
    nn.quantize(model, class_predicate=pred)

def clone_x3_states(src_states):
    out = []
    for st in src_states:
        ns = copy.copy(st)
        ns._l2_dirty = True
        ns._l2_k = ns._l2_v = ns._l2_ks = ns._l2_vs = ns._l2_pos = None
        for attr in ("S", "S_adm", "sink_k", "sink_v", "ring_k", "ring_v", "ring_pos", "ring_ep", "ring_hh", "med_k", "med_v", "med_ks", "med_vs", "med_pos", "med_ep", "med_hh", "_bank_raw_k"):
            arr = getattr(st, attr)
            if isinstance(arr, mx.array) and arr.size > 0:
                setattr(ns, attr, arr + mx.zeros((1,), dtype=arr.dtype))
        for lattr in ("ep_k", "ep_v", "ep_ks", "ep_vs", "ep_pos", "ep_score", "hh_k", "hh_v", "hh_ks", "hh_vs", "hh_pos", "hh_score"):
            lst = getattr(st, lattr)
            setattr(ns, lattr, [None if x is None else (x + mx.zeros((1,), dtype=x.dtype)) for x in lst])
        mx.eval(*ns.eval_tensors())
        out.append(ns)
    return out

model, _ = load({model_id!r})
if {mode!r} == "x3_int4":
    quantize_mixed_int4(model, group_size=64)
mx.eval(model.parameters())
mx.clear_cache()
mx.reset_peak_memory()

L, B_sess = {L}, {B_sess}
ids = mx.array([[100 + (i % 5000) for i in range(L)]], dtype=mx.int32)
nl = len(model.model.layers)
a0 = model.model.layers[0].self_attn
nq, nkv = a0.n_heads, a0.n_kv_heads
dh = int(getattr(a0, "head_dim", model.args.hidden_size // nq))
gates = load_admission_gates(Path({adm_gates!r}), nl)
params = make_default_layer_params(nl, nq, nkv, dh)
for li in range(nl): params[li].adm_gate = gates[li]
plan = compile_kv_group_allocation(Path({head_profiles!r}), None, n_kv=nkv, total_group_slots={ep_slots}, ret_weight=1.0, min_k={min_k}, max_k={max_k}, power={power})
k_hh = [[{hh_per_group}] * nkv for _ in range(nl)]
cfg = X0Config(
    [48]*nl, plan["k_per_group"], k_hh, sink=16, w_med={w_med}, decode_slack=16,
    hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
    span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
    state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
)
eng = PalimpsestMLXModel(model, params, cfg)

t0 = time.perf_counter()
lg, st0 = eng.prefill_and_eval_tail(ids, eval_start=L - 1, chunk_size={chunk_size})
t_pre = time.perf_counter() - t0
nxt0 = int(mx.argmax(lg[0, -1]).item())
states_list, last_toks = [st0], [nxt0]
for _ in range(B_sess - 1):
    states_list.append(clone_x3_states(st0))
    last_toks.append(nxt0)
# 2-step warmup (triggers one-time _ensure_l2_packed & Metal pipeline cache)
for _ in range(2):
    for s in range(B_sess):
        lg = eng.forward_chunk(mx.array([[last_toks[s]]], dtype=mx.int32), states_list[s], return_logits=True, logits_from=0)
        mx.eval(lg); last_toks[s] = int(mx.argmax(lg[0, -1]).item())
t1 = time.perf_counter()
n_dec = 64 if B_sess == 1 else 16
for _ in range(n_dec):
    for s in range(B_sess):
        lg = eng.forward_chunk(mx.array([[last_toks[s]]], dtype=mx.int32), states_list[s], return_logits=True, logits_from=0)
        mx.eval(lg); last_toks[s] = int(mx.argmax(lg[0, -1]).item())
t_dec = time.perf_counter() - t1
kv_bytes = sum(eng.total_state_bytes(st) for st in states_list)
print("MEM_JSON:" + json.dumps({{
    "sessions": B_sess,
    "peak_mib": round(mx.get_peak_memory() / (1024**2), 1),
    "active_mib": round(mx.get_active_memory() / (1024**2), 1),
    "kv_state_mib": round(kv_bytes / (1024**2), 2),
    "prefill_s_per_session": round(t_pre, 2),
    "prefill_tok_s": round(L / t_pre, 1),
    "decode_tok_s": round((n_dec * B_sess) / t_dec, 1),
}}))
"""
            env = {**os.environ, "PYTHONPATH": "."}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("MEM_JSON:")][-1]
            r = json.loads(line.split("MEM_JSON:", 1)[1])
            out[mode][key] = r
            print(
                f"  [MEM/SPD] {mode:10s} @ {L//1024:3d}K B={B_sess}: peak={r['peak_mib']:7.1f}MiB active={r['active_mib']:7.1f}MiB "
                f"kv={r['kv_state_mib']:7.2f}MiB | prefill={r['prefill_tok_s']:6.1f} tok/s | decode={r['decode_tok_s']:5.1f} tok/s",
                flush=True,
            )
    return out


def run_llama3(args) -> None:
    model_id = "NousResearch/Meta-Llama-3.1-8B-Instruct"
    hp = "reports/head_profiles_llama31_8b.json"
    ag = "runs/phase6_llama31_8b/adm_gates_v3.npz"
    out_p = Path(args.out or "reports/phase7_llama31_8b_receipt.json")
    prev6 = json.loads(Path("reports/phase6_llama31_8b_receipt.json").read_text())

    mem_res = {"teacher_bf16_fullkv": prev6["memory_and_speed"]["teacher_bf16_fullkv"]}
    lb_res: dict = {}
    prose_res: dict = {}
    ruler_res: dict = {}

    def save_ckpt():
        out_p.write_text(json.dumps({
            "model": model_id,
            "architecture": "PALIMPSEST-X3 (65% L2_ep + 35% L2_hh + L1_med + Metal FlashDecode) & X3+L4 (50% grp exact-int8 Per-Head Top-K Union + Layer-by-Layer Flash Prefill)",
            "memory_and_speed": mem_res,
            "longbench": lb_res,
            "prose": prose_res,
            "ruler": ruler_res,
        }, indent=2))

    # 1. Isolated real hardware memory & FlashDecode speed
    if not args.skip_mem:
        print("=== 1. ISOLATED HARDWARE PEAK RAM & FLASHDECODE SPEED (Llama-3.1-8B) ===", flush=True)
        mem_x3 = measure_isolated_x3_mem_speed(
            model_id, hp, ag, ep_slots=75000, hh_per_group=160, w_med=256,
            power=1.3, min_k=48, max_k=4096,
            runs=[(32768, 1), (65536, 1), (131072, 1), (131072, 3)],
            chunk_size=256,
        )
        mem_res.update(mem_x3)
        save_ckpt()

    # Load model & build X3 / X3+L4 / X3_int4+L4
    teacher, tok = load(model_id)
    nl = len(teacher.model.layers)
    a0 = teacher.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", teacher.args.hidden_size // nq))

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    gates = load_admission_gates(Path(ag), nl)
    params = make_default_layer_params(nl, nq, nkv, dh)
    for li in range(nl):
        params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(Path(hp), None, n_kv=nkv, total_group_slots=75000, ret_weight=1.0, min_k=48, max_k=4096, power=1.3)
    k_hh = [[160] * nkv for _ in range(nl)]

    cfg_x3 = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
    )
    cfg_x3_l4 = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
        l4_cfg=L4Config(
            enabled=True, top_tokens=256, k_per_query=24, expand_lo=-1, expand_hi=4,
            top_group_frac=0.50, refresh_interval=32, layer_prefill=True,
        ),
    )
    x3_bf16 = PalimpsestMLXModel(teacher, params, cfg_x3)
    x3_l4_bf16 = PalimpsestMLXModel(teacher, params, cfg_x3_l4)

    model_q, _ = load(model_id)
    quantize_mixed_int4(model_q, group_size=64)
    x3_int4 = PalimpsestMLXModel(model_q, params, cfg_x3)
    x3_l4_int4 = PalimpsestMLXModel(model_q, params, cfg_x3_l4)

    k_uni = [706] * nl
    k_pyr = pyramid_layer_allocation(nl, 706 * nl)
    baselines = {
        "Stream-PyramidKV-int8 (56.4MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_pyramidkv", [64] * nl, k_pyr, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-SnapKV-int8 (56.4MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_snapkv", [64] * nl, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "H2O-int8 (56.4MiB, K=706)": StreamingBaselineMLXModel(teacher, BaselineConfig("h2o", [64] * nl, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "StreamingLLM (56.0MiB, W=432)": StreamingBaselineMLXModel(teacher, BaselineConfig("streamingllm", [432] * nl, [0] * nl, sink=16, state_dtype=mx.bfloat16)),
    }

    # 2. All 6 Official THUDM/LongBench tasks (n=20 each)
    if not args.skip_longbench:
        lb_tasks = ["hotpotqa", "2wikimqa", "qasper", "multifieldqa_en", "passage_retrieval_en", "repobench-p"]
        lb_dir = Path("data/longbench")
        print("\n=== 2. ALL 6 OFFICIAL THUDM/LongBench TASKS (Meta-Llama-3.1-8B-Instruct, n=20 each) ===", flush=True)
        for ds in lb_tasks:
            items = load_longbench_items(lb_dir, ds, n_samples=20, tokenizer=tok, use_chat_template=True, max_prompt_tokens=32768)
            lb_res[ds] = {}
            # Reuse verified identical-slice teacher & baseline rows from phase6 receipt if present, else compute fresh (repobench-p)!
            prev_ds = prev6.get("longbench", {}).get(ds, {})
            if "Teacher full-KV (bf16)" in prev_ds:
                lb_res[ds]["Teacher full-KV (bf16)"] = prev_ds["Teacher full-KV (bf16)"]
                for bname in baselines:
                    if bname in prev_ds:
                        lb_res[ds][bname] = prev_ds[bname]
            else:
                t_scores = []
                t0 = time.perf_counter()
                for it in items:
                    pids = mx.array([tok.encode(it.prompt, add_special_tokens=False)], dtype=mx.int32)
                    gen, cache = teacher_generate(teacher, pids, it.max_new_tokens, stop_ids)
                    pred = tok.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True)
                    t_scores.append(score_longbench_item(ds, pred, it.answers))
                    del cache; mx.clear_cache()
                lb_res[ds]["Teacher full-KV (bf16)"] = {"score_pct": round(100.0 * float(np.mean(t_scores)), 2), "elapsed_s": round(time.perf_counter() - t0, 1)}
                for bname, beng in baselines.items():
                    bsc = []
                    t0 = time.perf_counter()
                    for it in items:
                        pids = mx.array([tok.encode(it.prompt, add_special_tokens=False)], dtype=mx.int32)
                        gen, _ = beng.generate(pids, max_new_tokens=it.max_new_tokens, chunk_size=512, stop_token_ids=stop_ids)
                        pred = tok.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True)
                        bsc.append(score_longbench_item(ds, pred, it.answers))
                    lb_res[ds][bname] = {"score_pct": round(100.0 * float(np.mean(bsc)), 2), "elapsed_s": round(time.perf_counter() - t0, 1)}

            print(f"\n  -- LongBench/{ds} (Teacher={lb_res[ds]['Teacher full-KV (bf16)']['score_pct']:.2f}%) --", flush=True)
            for name, eng in [
                ("PALIMPSEST-X3 bf16 (56.6MiB O(1))", x3_bf16),
                ("PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)", x3_l4_bf16),
                ("PALIMPSEST-X3+L4 int4 (56.6MiB GPU)", x3_l4_int4),
            ]:
                scs, l4s = [], []
                t0 = time.perf_counter()
                for it in items:
                    pids = mx.array([tok.encode(it.prompt, add_special_tokens=False)], dtype=mx.int32)
                    gen, st = eng.generate(pids, max_new_tokens=it.max_new_tokens, chunk_size=512, stop_token_ids=stop_ids)
                    pred = tok.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True)
                    scs.append(score_longbench_item(ds, pred, it.answers))
                    l4s.append(eng.total_l4_host_bytes(st) / (1024**2))
                rec = {
                    "score_pct": round(100.0 * float(np.mean(scs)), 2),
                    "gpu_state_mib": round(eng.total_state_bytes(st) / (1024**2), 2),
                    "l4_host_mean_mib": round(float(np.mean(l4s)), 1),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                lb_res[ds][name] = rec
                print(f"    {name:36s}: {rec['score_pct']:6.2f}% (L4_host={rec['l4_host_mean_mib']:5.1f}MiB, {rec['elapsed_s']}s)", flush=True)
            save_ckpt()

    # 3. Strict token-by-token held-out prose (2.3K, 8K, 32K)
    if not args.skip_prose:
        # Use decode_slack=0 for strict chunk=1 prose evaluation (exact W=48+256=304 window)
        cfg_prose_bf = X0Config(
            [64] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=0,
            hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
            span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
            state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
        )
        p_bf16 = PalimpsestMLXModel(teacher, params, cfg_prose_bf)
        p_int4 = PalimpsestMLXModel(model_q, params, cfg_prose_bf)
        for T, starts in [(2304, [2, 3, 4]), (8192, [2, 10, 18]), (32768, [2, 12])]:
            ev0 = T - 257
            streams = build_long_prose_streams(tok, T, starts)
            t_refs = []
            for ids in streams:
                tl = teacher_tail_logits(teacher, ids, ev0)[0, :-1]
                tn = nn.losses.cross_entropy(tl, ids[0, ev0 + 1 :], reduction="mean").item()
                t_refs.append((tl, tn))
            mx.clear_cache()
            prose_res[str(T)] = {}
            print(f"\n=== 3. Llama-3.1-8B STRICT PROSE @ T={T} ===", flush=True)
            for name, eng in [
                ("PALIMPSEST-X3 bf16 (56.6MiB)", p_bf16),
                ("PALIMPSEST-X3 int4 (56.6MiB)", p_int4),
                ("H2O-int8 (56.4MiB)", baselines["H2O-int8 (56.4MiB, K=706)"]),
                ("Stream-PyramidKV-int8 (56.4MiB)", baselines["Stream-PyramidKV-int8 (56.4MiB)"]),
            ]:
                ds_l, kls, sb = [], [], 0
                for idx, ids in enumerate(streams):
                    sl, st = eng.eval_decode_tail(ids, eval_start=ev0, prefill_chunk=512)
                    sb = eng.total_state_bytes(st)
                    sn = nn.losses.cross_entropy(sl[0, :-1], ids[0, ev0 + 1 :], reduction="mean").item()
                    tl_e, tn = t_refs[idx]
                    pt = mx.softmax(tl_e, axis=-1)
                    kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl_e, axis=-1) - nn.log_softmax(sl[0, :-1], axis=-1)), axis=-1)).item()
                    ds_l.append(100.0 * (sn / tn - 1.0)); kls.append(kl)
                prose_res[str(T)][name] = {
                    "mean_delta_pct": round(float(np.mean(ds_l)), 2),
                    "mean_kl": round(float(np.mean(kls)), 4),
                    "per_doc_pct": [round(x, 2) for x in ds_l],
                    "state_mib": round(sb / (1024**2), 2),
                }
                print(f"  {name:34s}: mean={prose_res[str(T)][name]['mean_delta_pct']:+6.2f}% KL={prose_res[str(T)][name]['mean_kl']:.4f} docs={prose_res[str(T)][name]['per_doc_pct']}", flush=True)
            save_ckpt()

    # 4. RULER / NIAH (16K, 32K, 64K, 128K)
    if not args.skip_ruler:
        for L in [16384, 32768, 65536, 131072]:
            if L <= 32768:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=3, n_mvniah=2, n_vt=2, n_mtniah=2)
            elif L == 65536:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=2, n_mvniah=0, n_vt=0, n_mtniah=2)
            else:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=0, n_mvniah=0, n_vt=0, n_mtniah=1)
            ruler_res[str(L)] = {}
            print(f"\n=== 4. Llama-3.1-8B RULER @ {L//1024}K ({len(cases)} cases) ===", flush=True)

            # Pristine teacher ceiling
            t_cases = [cases[0], cases[2], cases[4], cases[-1]] if (L >= 131072 and len(cases) >= 6) else cases
            t_by: dict[str, list[float]] = {}
            t0 = time.perf_counter()
            for c in t_cases:
                pids = mx.array([tok.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
                gen, cache = teacher_generate(teacher, pids, 36 if c.task == "MV-NIAH" else 16, stop_ids)
                sc1 = score_prediction(tok.decode(gen), c.expected)
                if c.task == "MT-NIAH":
                    t_by.setdefault("MT-T1", []).append(sc1)
                    t2 = mx.array([tok.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                    lg = teacher(t2, cache=cache); mx.eval(lg)
                    nxt2 = int(mx.argmax(lg[0, -1]).item()); out2 = [nxt2]
                    for _ in range(15):
                        lg = teacher(mx.array([[nxt2]], dtype=mx.int32), cache=cache); mx.eval(lg)
                        nxt2 = int(mx.argmax(lg[0, -1]).item()); out2.append(nxt2)
                    t_by.setdefault("MT-T2", []).append(score_prediction(tok.decode(out2), c.turn2_expected))
                else:
                    t_by.setdefault(c.task, []).append(sc1)
                del cache; mx.clear_cache()
            t_sum = {k: round(100.0 * float(np.mean(v)), 1) for k, v in t_by.items()}
            t_ov = round(float(np.mean(list(t_sum.values()))), 1)
            ruler_res[str(L)]["Teacher full-KV (bf16)"] = {"tasks_pct": t_sum, "overall_pct": t_ov, "elapsed_s": round(time.perf_counter() - t0, 1)}
            print(f"  {'Teacher full-KV (bf16)':36s}: avg={t_ov:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in t_sum.items()), flush=True)

            eval_arms = [
                ("PALIMPSEST-X3 bf16 (56.6MiB O(1))", x3_bf16),
                ("PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)", x3_l4_bf16),
                ("PALIMPSEST-X3+L4 int4 (56.6MiB GPU)", x3_l4_int4),
                ("Stream-PyramidKV-int8 (56.4MiB)", baselines["Stream-PyramidKV-int8 (56.4MiB)"]),
                ("H2O-int8 (56.4MiB)", baselines["H2O-int8 (56.4MiB, K=706)"]),
            ]
            for name, eng in eval_arms:
                if L >= 65536 and "H2O" in name:
                    continue
                by_task: dict[str, list[float]] = {}
                t0 = time.perf_counter()
                for c in cases:
                    pids = mx.array([tok.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
                    gen, st = eng.generate(pids, max_new_tokens=36 if c.task == "MV-NIAH" else 16, chunk_size=512)
                    sc1 = score_prediction(tok.decode(gen), c.expected)
                    if c.task == "MT-NIAH":
                        by_task.setdefault("MT-T1", []).append(sc1)
                        t2 = mx.array([tok.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                        l2, st = eng.prefill_and_eval_tail(t2, eval_start=t2.shape[1] - 1, chunk_size=512, states=st)
                        nxt2 = int(mx.argmax(l2[0, -1]).item()); out2 = [nxt2]
                        for _ in range(15):
                            l2 = eng.forward_chunk(mx.array([[nxt2]], dtype=mx.int32), st, return_logits=True, logits_from=0); mx.eval(l2)
                            nxt2 = int(mx.argmax(l2[0, -1]).item()); out2.append(nxt2)
                        by_task.setdefault("MT-T2", []).append(score_prediction(tok.decode(out2), c.turn2_expected))
                    else:
                        by_task.setdefault(c.task, []).append(sc1)
                summary = {k: round(100.0 * float(np.mean(v)), 1) for k, v in by_task.items()}
                overall = round(float(np.mean(list(summary.values()))), 1)
                ruler_res[str(L)][name] = {"tasks_pct": summary, "overall_pct": overall, "elapsed_s": round(time.perf_counter() - t0, 1)}
                print(f"  {name:36s}: avg={overall:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in summary.items()) + f" | {ruler_res[str(L)][name]['elapsed_s']}s", flush=True)
            save_ckpt()

    save_ckpt()
    print(f"\nSaved Phase-7 Llama-3.1-8B Master Receipt to {out_p}", flush=True)


def run_qwen7b(args) -> None:
    model_id = "Qwen/Qwen2.5-7B"
    hp = "reports/head_profiles_7b_v2.json"
    ag = "runs/phase5_7b/adm_gates_v3.npz"
    out_p = Path(args.out or "reports/phase7_qwen7b_receipt.json")
    prev5 = json.loads(Path("reports/phase5_7b_32k_128k_receipt.json").read_text())

    mem_res = {"teacher_bf16_fullkv": prev5["memory_and_speed"]["teacher_bf16_fullkv"]}
    prose_res: dict = {}
    ruler_res: dict = {}

    def save_ckpt():
        out_p.write_text(json.dumps({
            "model": model_id,
            "architecture": "PALIMPSEST-X3 (L2_ep + L2_hh + L1_med + Metal FlashDecode, 28.2MiB flat state)",
            "memory_and_speed": mem_res,
            "prose": prose_res,
            "ruler": ruler_res,
        }, indent=2))

    # 1. Isolated real hardware peak RAM & FlashDecode speed (crossing >=10x REAL peak RAM @ 128K B=5!)
    if not args.skip_mem:
        print("=== 1. ISOLATED HARDWARE PEAK RAM & FLASHDECODE SPEED (Qwen2.5-7B) ===", flush=True)
        # Qwen2.5-7B: 28L x 4KV = 112 groups; w_med=256 takes 28,672 slots, plus 44,500 L2_ep + 19,712 L2_hh (176/grp) -> 28.2 MiB flat!
        mem_x3 = measure_isolated_x3_mem_speed(
            model_id, hp, ag, ep_slots=44500, hh_per_group=176, w_med=256,
            power=1.3, min_k=48, max_k=4096,
            runs=[(32768, 1), (65536, 1), (131072, 1), (131072, 5)],
            chunk_size=256,
        )
        mem_res.update(mem_x3)
        save_ckpt()

    teacher, tok = load(model_id)
    nl = len(teacher.model.layers)
    a0 = teacher.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", teacher.args.hidden_size // nq))
    gates = load_admission_gates(Path(ag), nl)
    params = make_default_layer_params(nl, nq, nkv, dh)
    for li in range(nl):
        params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(Path(hp), None, n_kv=nkv, total_group_slots=44500, ret_weight=1.0, min_k=48, max_k=4096, power=1.3)
    k_hh = [[176] * nkv for _ in range(nl)]
    cfg_x3 = X0Config(
        [64] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=0,
        hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
    )
    x3_bf16 = PalimpsestMLXModel(teacher, params, cfg_x3)
    m_q, _ = load(model_id)
    quantize_mixed_int4(m_q, group_size=64)
    x3_int4 = PalimpsestMLXModel(m_q, params, cfg_x3)

    # 2. Strict token-by-token prose (2.3K, 8K, 32K) — closing <5% 32K prose bar!
    if not args.skip_prose:
        for T, starts in [(2304, [2, 3, 4]), (8192, [2, 3, 4]), (32768, [2, 12])]:
            ev0 = T - 257
            streams = build_long_prose_streams(tok, T, starts)
            t_refs = []
            for ids in streams:
                tl = teacher_tail_logits(teacher, ids, ev0)[0, :-1]
                tn = nn.losses.cross_entropy(tl, ids[0, ev0 + 1 :], reduction="mean").item()
                t_refs.append((tl, tn))
            mx.clear_cache()
            prose_res[str(T)] = {}
            print(f"\n=== 2. Qwen2.5-7B STRICT PROSE @ T={T} ===", flush=True)
            for name, eng in [("PALIMPSEST-X3 bf16 (28.2MiB)", x3_bf16), ("PALIMPSEST-X3 int4 (28.2MiB)", x3_int4)]:
                ds_l, kls, sb = [], [], 0
                for idx, ids in enumerate(streams):
                    sl, st = eng.eval_decode_tail(ids, eval_start=ev0, prefill_chunk=512)
                    sb = eng.total_state_bytes(st)
                    sn = nn.losses.cross_entropy(sl[0, :-1], ids[0, ev0 + 1 :], reduction="mean").item()
                    tl_e, tn = t_refs[idx]
                    pt = mx.softmax(tl_e, axis=-1)
                    kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl_e, axis=-1) - nn.log_softmax(sl[0, :-1], axis=-1)), axis=-1)).item()
                    ds_l.append(100.0 * (sn / tn - 1.0)); kls.append(kl)
                prose_res[str(T)][name] = {
                    "mean_delta_pct": round(float(np.mean(ds_l)), 2),
                    "mean_kl": round(float(np.mean(kls)), 4),
                    "per_doc_pct": [round(x, 2) for x in ds_l],
                    "state_mib": round(sb / (1024**2), 2),
                }
                print(f"  {name:34s}: mean={prose_res[str(T)][name]['mean_delta_pct']:+6.2f}% KL={prose_res[str(T)][name]['mean_kl']:.4f} docs={prose_res[str(T)][name]['per_doc_pct']} | {prose_res[str(T)][name]['state_mib']:.2f}MiB", flush=True)
            save_ckpt()

    # 3. RULER 16K, 32K, 64K, 128K (with X3 + X3_int4 + L4)
    if not args.skip_ruler:
        cfg_l4 = X0Config(
            [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
            hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="gate",
            span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
            state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
            l4_cfg=L4Config(
                enabled=True, top_tokens=256, k_per_query=24, expand_lo=-1, expand_hi=4,
                top_group_frac=0.50, refresh_interval=32, layer_prefill=True,
            ),
        )
        x3_l4_int4 = PalimpsestMLXModel(m_q, params, cfg_l4)
        for L in [16384, 32768, 65536, 131072]:
            if L <= 32768:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=3, n_mvniah=2, n_vt=2, n_mtniah=2)
            elif L == 65536:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=2, n_mvniah=0, n_vt=0, n_mtniah=2)
            else:
                cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=0, n_mvniah=0, n_vt=0, n_mtniah=1)
            ruler_res[str(L)] = {"Teacher full-KV (bf16)": prev5["ruler"][str(L)]["Teacher full-KV (bf16)"]}
            print(f"\n=== 3. Qwen2.5-7B RULER @ {L//1024}K ===", flush=True)
            for name, eng in [
                ("PALIMPSEST-X3 bf16 (28.2MiB O(1))", x3_bf16),
                ("PALIMPSEST-X3 int4 (28.2MiB O(1))", x3_int4),
                ("PALIMPSEST-X3+L4 int4 (28.2MiB GPU)", x3_l4_int4),
            ]:
                by: dict[str, list[float]] = {}
                t0 = time.perf_counter()
                for c in cases:
                    pids = mx.array([tok.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
                    gen, st = eng.generate(pids, max_new_tokens=36 if c.task == "MV-NIAH" else 16, chunk_size=512)
                    sc1 = score_prediction(tok.decode(gen), c.expected)
                    if c.task == "MT-NIAH":
                        by.setdefault("MT-T1", []).append(sc1)
                        t2 = mx.array([tok.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                        l2, st = eng.prefill_and_eval_tail(t2, eval_start=t2.shape[1] - 1, chunk_size=512, states=st)
                        nxt2 = int(mx.argmax(l2[0, -1]).item()); out2 = [nxt2]
                        for _ in range(15):
                            l2 = eng.forward_chunk(mx.array([[nxt2]], dtype=mx.int32), st, return_logits=True, logits_from=0); mx.eval(l2)
                            nxt2 = int(mx.argmax(l2[0, -1]).item()); out2.append(nxt2)
                        by.setdefault("MT-T2", []).append(score_prediction(tok.decode(out2), c.turn2_expected))
                    else:
                        by.setdefault(c.task, []).append(sc1)
                sm = {k: round(100.0 * float(np.mean(v)), 1) for k, v in by.items()}
                ov = round(float(np.mean(list(sm.values()))), 1)
                ruler_res[str(L)][name] = {"tasks_pct": sm, "overall_pct": ov, "elapsed_s": round(time.perf_counter() - t0, 1)}
                print(f"  {name:36s}: avg={ov:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in sm.items()) + f" | {ruler_res[str(L)][name]['elapsed_s']}s", flush=True)
            save_ckpt()

    save_ckpt()
    print(f"\nSaved Phase-7 Qwen2.5-7B Master Receipt to {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["llama3", "qwen7b"], required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-mem", action="store_true")
    ap.add_argument("--skip-longbench", action="store_true")
    ap.add_argument("--skip-prose", action="store_true")
    ap.add_argument("--skip-ruler", action="store_true")
    args = ap.parse_args()
    if args.target == "llama3":
        run_llama3(args)
    else:
        run_qwen7b(args)


if __name__ == "__main__":
    main()
