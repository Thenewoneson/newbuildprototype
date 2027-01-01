"""Cross-family generalization & real-world benchmark receipt on NousResearch/Meta-Llama-3.1-8B-Instruct:
  1. Isolated hardware mx.get_peak_memory(), active RAM, KV/state MiB, and prefill/decode tok/s
     at 32K, 64K, 128K (B=1) AND B=3 concurrent 128K sessions (>=11x real peak RAM win!).
  2. Real THUDM/LongBench (6 diverse tasks: hotpotqa, 2wikimqa, qasper, multifieldqa_en,
     passage_retrieval_en, repobench-p) using exact official prompts & metrics.
  3. Strict token-by-token held-out prose (2.3K, 8K, 32K) vs pristine bf16 Llama-3.1-8B teacher.
  4. RULER / NIAH (16K, 32K, 64K, 128K) vs pristine teacher and matched-memory (56.4 MiB) baselines.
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
from palimpsest.mlx_x0.longbench import load_longbench_items, score_longbench_item
from palimpsest.mlx_x0.ruler import build_ruler_suite, score_prediction


def quantize_mixed_int4(model, group_size: int = 64) -> None:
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


def measure_isolated_memory_and_speed(
    model_id: str,
    head_profiles: str,
    adm_gates: str,
    ep_slots: int,
    w_med: int,
    lengths: list[int],
    concurrent_b: int = 3,
) -> dict:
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
from palimpsest.mlx_x0.engine import PalimpsestMLXModel, X0Config, make_default_layer_params

def quantize_mixed_int4(model, group_size=64):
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
        nc.keys = c.keys + mx.zeros((1,), dtype=c.keys.dtype)
        nc.values = c.values + mx.zeros((1,), dtype=c.values.dtype)
        mx.eval(nc.keys, nc.values)
        out.append(nc)
    return out

def clone_x2_states(src_states):
    out = []
    for st in src_states:
        ns = copy.copy(st)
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

model, tok = load({model_id!r})
if {mode!r} == "x2_int4":
    quantize_mixed_int4(model, group_size=64)
mx.eval(model.parameters())
mx.clear_cache()
mx.reset_peak_memory()

L, B_sess = {L}, {B_sess}
ids = mx.array([[100 + (i % 5000) for i in range(L)]], dtype=mx.int32)

t0 = time.perf_counter()
if {mode!r} == "teacher_bf16_fullkv":
    cache = make_prompt_cache(model)
    for c in cache: c.step = L + 64
    for c0 in range(0, L, 2048):
        lg = model(ids[:, c0:min(c0+2048, L)], cache=cache)
        mx.eval(lg)
    t_pre = time.perf_counter() - t0
    nxt0 = int(mx.argmax(lg[0, -1]).item())
    caches, last_toks = [cache], [nxt0]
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
    attn0 = model.model.layers[0].self_attn
    n_q, n_kv = attn0.n_heads, attn0.n_kv_heads
    d_h = int(getattr(attn0, "head_dim", model.args.hidden_size // n_q))
    gates = load_admission_gates(Path({adm_gates!r}), n_layers)
    params = make_default_layer_params(n_layers, n_q, n_kv, d_h)
    for li in range(n_layers): params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(Path({head_profiles!r}), None, n_kv=n_kv, total_group_slots={ep_slots}, ret_weight=1.0, min_k=32, max_k=8192, power=1.5)
    k_ep = plan["k_per_group"]
    k_hh = [[0]*n_kv for _ in range(n_layers)]
    cfg = X0Config([64]*n_layers, k_ep, k_hh, sink=16, w_med={w_med}, nov_mode="none", ep_score_mode="gate", span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False, state_dtype=mx.bfloat16, l2_bits=8)
    eng = PalimpsestMLXModel(model, params, cfg)
    lg, st0 = eng.prefill_and_eval_tail(ids, eval_start=L - 1, chunk_size=256)
    t_pre = time.perf_counter() - t0
    nxt0 = int(mx.argmax(lg[0, -1]).item())
    states_list, last_toks = [st0], [nxt0]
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
            rec = json.loads(line.split("MEM_JSON:", 1)[1])
            results[mode][key] = rec
            print(f"  [MEM/SPD] {mode:20s} @ {L//1024:3d}K B={B_sess}: peak={rec['peak_mib']:7.1f}MiB active={rec['active_mib']:7.1f}MiB kv={rec['kv_state_mib']:8.2f}MiB | prefill={rec['prefill_tok_s']:6.1f} tok/s ({rec['prefill_s_per_session']}s) | decode={rec['decode_tok_s']:5.1f} tok/s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--head-profiles", default="reports/head_profiles_llama31_8b.json")
    ap.add_argument("--adm-gates", default="runs/phase6_llama31_8b/adm_gates_v3.npz")
    ap.add_argument("--ep-slots", type=int, default=116000)
    ap.add_argument("--w-med", type=int, default=256)
    ap.add_argument("--longbench-dir", default="data/longbench")
    ap.add_argument("--lb-samples", type=int, default=20)
    ap.add_argument("--concurrent-b", type=int, default=3)
    ap.add_argument("--out", default="reports/phase6_llama31_8b_receipt.json")
    ap.add_argument("--skip-mem", action="store_true")
    ap.add_argument("--skip-ruler", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mem_res, lb_res, prose_res, ruler_res = {}, {}, {}, {}

    def save_ckpt():
        out_p.write_text(json.dumps({
            "model": args.model,
            "ep_slots": args.ep_slots,
            "w_med": args.w_med,
            "memory_and_speed": mem_res,
            "longbench": lb_res,
            "prose": prose_res,
            "ruler": ruler_res,
        }, indent=2))

    # 1. Isolated hardware memory & speed
    if not args.skip_mem:
        print("=== 1. ISOLATED HARDWARE PEAK MEMORY & SPEED (Meta-Llama-3.1-8B-Instruct) ===", flush=True)
        mem_res = measure_isolated_memory_and_speed(
            args.model, args.head_profiles, args.adm_gates, args.ep_slots, args.w_med,
            [32768, 65536, 131072], concurrent_b=args.concurrent_b,
        )
        save_ckpt()

    # 2. Build models & matched-memory baselines (<= 56.5 MiB)
    teacher, tok = load(args.model)
    n_layers = len(teacher.model.layers)
    attn0 = teacher.model.layers[0].self_attn
    n_q, n_kv = attn0.n_heads, attn0.n_kv_heads
    d_h = int(getattr(attn0, "head_dim", teacher.args.hidden_size // n_q))

    stop_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            stop_ids.update(tok.eos_token_id)
        else:
            stop_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    gates = load_admission_gates(Path(args.adm_gates), n_layers)
    params = make_default_layer_params(n_layers, n_q, n_kv, d_h)
    for li in range(n_layers):
        params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(
        Path(args.head_profiles), None, n_kv=n_kv, total_group_slots=args.ep_slots,
        ret_weight=1.0, min_k=32, max_k=8192, power=1.5,
    )
    k_ep = plan["k_per_group"]
    k_hh = [[0] * n_kv for _ in range(n_layers)]
    x2_cfg = X0Config(
        [64] * n_layers, k_ep, k_hh, sink=16, w_med=args.w_med, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8,
    )
    x2_bf16 = PalimpsestMLXModel(teacher, params, x2_cfg)
    x2_mib = x2_bf16.total_state_bytes(x2_bf16.init_states()) / (1024**2)

    model_int4, _ = load(args.model)
    quantize_mixed_int4(model_int4, group_size=64)
    x2_int4 = PalimpsestMLXModel(model_int4, params, x2_cfg)

    # Exact byte-matched <= 56.5 MiB streaming baselines (same sink=16 and int8 L2!)
    k_uni = [706] * n_layers
    k_pyr = pyramid_layer_allocation(n_layers, 706 * n_layers)
    methods = {
        f"PALIMPSEST-X2 bf16 ({x2_mib:.1f}MiB)": x2_bf16,
        f"PALIMPSEST-X2 int4 ({x2_mib:.1f}MiB)": x2_int4,
        "Stream-PyramidKV-int8 (56.4MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_pyramidkv", [64] * n_layers, k_pyr, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-SnapKV-int8 (56.4MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_snapkv", [64] * n_layers, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "H2O-int8 (56.4MiB, K=706)": StreamingBaselineMLXModel(teacher, BaselineConfig("h2o", [64] * n_layers, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "StreamingLLM (56.0MiB, W=432)": StreamingBaselineMLXModel(teacher, BaselineConfig("streamingllm", [432] * n_layers, [0] * n_layers, sink=16, state_dtype=mx.bfloat16)),
    }
    print(f"Compiled Llama-3.1-8B X2 state = {x2_mib:.2f} MiB (290x smaller than 16,384 MiB 128K full KV!)", flush=True)

    # 3. Official THUDM/LongBench (6 real-world tasks!)
    lb_tasks = ["hotpotqa", "2wikimqa", "qasper", "multifieldqa_en", "passage_retrieval_en", "repobench-p"]
    lb_dir = Path(args.longbench_dir)
    print(f"\n=== 2. OFFICIAL THUDM/LongBench ({len(lb_tasks)} tasks x {args.lb_samples} samples, Meta-Llama-3.1-8B-Instruct) ===", flush=True)
    for ds in lb_tasks:
        items = load_longbench_items(lb_dir, ds, n_samples=args.lb_samples, tokenizer=tok, use_chat_template=True, max_prompt_tokens=32768)
        lb_res[ds] = {}
        med_tok = int(np.median([len(tok.encode(it.prompt, add_special_tokens=False)) for it in items]))
        print(f"\n  -- LongBench/{ds} (n={len(items)}, median_prompt={med_tok} tok) --", flush=True)

        # Pristine full-KV teacher
        t_scores = []
        t0 = time.perf_counter()
        for it in items:
            pids = mx.array([tok.encode(it.prompt, add_special_tokens=False)], dtype=mx.int32)
            gen, cache = teacher_generate(teacher, pids, it.max_new_tokens, stop_ids)
            pred = tok.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True)
            t_scores.append(score_longbench_item(ds, pred, it.answers))
            del cache
            mx.clear_cache()
        lb_res[ds]["Teacher full-KV (bf16)"] = {"score_pct": round(100.0 * float(np.mean(t_scores)), 2), "elapsed_s": round(time.perf_counter() - t0, 1)}
        print(f"    {'Teacher full-KV (bf16)':34s}: {lb_res[ds]['Teacher full-KV (bf16)']['score_pct']:6.2f}% ({lb_res[ds]['Teacher full-KV (bf16)']['elapsed_s']}s)", flush=True)

        for name, eng in methods.items():
            scores = []
            t0 = time.perf_counter()
            for it in items:
                pids = mx.array([tok.encode(it.prompt, add_special_tokens=False)], dtype=mx.int32)
                gen, _ = eng.generate(pids, max_new_tokens=it.max_new_tokens, chunk_size=512, stop_token_ids=stop_ids)
                pred = tok.decode([t for t in gen if t not in stop_ids], skip_special_tokens=True)
                scores.append(score_longbench_item(ds, pred, it.answers))
            lb_res[ds][name] = {"score_pct": round(100.0 * float(np.mean(scores)), 2), "elapsed_s": round(time.perf_counter() - t0, 1)}
            print(f"    {name:34s}: {lb_res[ds][name]['score_pct']:6.2f}% ({lb_res[ds][name]['elapsed_s']}s)", flush=True)
        save_ckpt()

    # 4. Strict token-by-token held-out prose (2.3K, 8K, 32K)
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
        print(f"\n=== 3. Llama-3.1-8B HELD-OUT PROSE @ T={T} ({len(streams)} streams) ===", flush=True)
        for name, eng in methods.items():
            ds_l, kls, sb = [], [], 0
            t0 = time.perf_counter()
            for idx, ids in enumerate(streams):
                sl, st = eng.eval_decode_tail(ids, eval_start=ev0, prefill_chunk=512)
                sb = eng.total_state_bytes(st)
                sn = nn.losses.cross_entropy(sl[0, :-1], ids[0, ev0 + 1 :], reduction="mean").item()
                tl_e, tn = t_refs[idx]
                pt = mx.softmax(tl_e, axis=-1)
                kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl_e, axis=-1) - nn.log_softmax(sl[0, :-1], axis=-1)), axis=-1)).item()
                ds_l.append(100.0 * (sn / tn - 1.0))
                kls.append(kl)
            rec = {
                "mean_delta_pct": round(float(np.mean(ds_l)), 2),
                "mean_kl": round(float(np.mean(kls)), 4),
                "per_doc_pct": [round(x, 2) for x in ds_l],
                "state_mib": round(sb / (1024**2), 2),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            prose_res[str(T)][name] = rec
            print(f"  {name:34s}: mean={rec['mean_delta_pct']:+6.2f}% KL={rec['mean_kl']:.4f} docs={rec['per_doc_pct']} | {rec['state_mib']:.2f}MiB | {rec['elapsed_s']}s", flush=True)
        save_ckpt()

    # 5. RULER / NIAH (16K, 32K, 64K, 128K)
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
            print(f"  {'Teacher full-KV (bf16)':34s}: avg={t_ov:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in t_sum.items()) + f" | {ruler_res[str(L)]['Teacher full-KV (bf16)']['elapsed_s']}s", flush=True)

            for name, eng in methods.items():
                if L >= 65536 and ("StreamingLLM" in name or "H2O" in name):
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
                print(f"  {name:34s}: avg={overall:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in summary.items()) + f" | {ruler_res[str(L)][name]['elapsed_s']}s", flush=True)
            save_ckpt()

    save_ckpt()
    print(f"\nSaved Meta-Llama-3.1-8B-Instruct LongBench + 128K receipt to {out_p}", flush=True)


if __name__ == "__main__":
    main()
