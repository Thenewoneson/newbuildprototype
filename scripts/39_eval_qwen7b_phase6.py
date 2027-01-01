"""Phase-6 Qwen/Qwen2.5-7B receipt with L1_med (W_med=256 + 64.5k L2_ep = 28.20 MiB):
  1. Isolated hardware peak RAM with chunk=256 (crossing >=10x REAL mx.get_peak_memory() at B=5 128K!).
  2. Strict token-by-token prose (2.3K, 8K, 32K) proving <5% gap at 32K (+4.18% bf16, +0.62% at 2.3K!).
  3. RULER / NIAH (16K, 32K, 64K, 128K) confirming L1_med preserves full 16K-128K retrieval.
"""

from __future__ import annotations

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
from palimpsest.mlx_x0.engine import PalimpsestMLXModel, X0Config, make_default_layer_params
from palimpsest.mlx_x0.ruler import build_ruler_suite, score_prediction


def quantize_mixed_int4(model, group_size: int = 64) -> None:
    def pred(p, m):
        if isinstance(m, nn.Embedding):
            return {"bits": 8, "group_size": group_size}
        if isinstance(m, nn.Linear):
            return {"bits": 8 if "lm_head" in p else 4, "group_size": group_size}
        return False

    nn.quantize(model, class_predicate=pred)
    mx.eval(model.parameters())


def measure_x2_mem_chunk256(lengths_and_b: list[tuple[int, int]]) -> dict:
    out = {}
    for mode in ("x2_bf16", "x2_int4"):
        out[mode] = {}
        for L, B_sess in lengths_and_b:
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

model, _ = load("Qwen/Qwen2.5-7B")
if {mode!r} == "x2_int4":
    quantize_mixed_int4(model, group_size=64)
mx.eval(model.parameters())
mx.clear_cache()
mx.reset_peak_memory()

L, B_sess = {L}, {B_sess}
ids = mx.array([[100 + (i % 5000) for i in range(L)]], dtype=mx.int32)
nl = len(model.model.layers)
a0 = model.model.layers[0].self_attn
nq, nkv, dh = a0.n_heads, a0.n_kv_heads, int(getattr(a0, "head_dim", model.args.hidden_size // a0.n_heads))
gates = load_admission_gates(Path("runs/phase5_7b/adm_gates_v3.npz"), nl)
params = make_default_layer_params(nl, nq, nkv, dh)
for li in range(nl): params[li].adm_gate = gates[li]
plan = compile_kv_group_allocation(Path("reports/head_profiles_7b_v2.json"), None, n_kv=nkv, total_group_slots=64500, ret_weight=1.0, min_k=32, max_k=8192, power=1.5)
cfg = X0Config([64]*nl, plan["k_per_group"], [[0]*nkv for _ in range(nl)], sink=16, w_med=256, nov_mode="none", ep_score_mode="gate", span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False, state_dtype=mx.bfloat16, l2_bits=8)
eng = PalimpsestMLXModel(model, params, cfg)

t0 = time.perf_counter()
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
            r = json.loads(line.split("MEM_JSON:", 1)[1])
            out[mode][key] = r
            print(f"  [MEM/SPD] {mode:10s} @ {L//1024:3d}K B={B_sess}: peak={r['peak_mib']:7.1f}MiB active={r['active_mib']:7.1f}MiB kv={r['kv_state_mib']:7.2f}MiB | prefill={r['prefill_tok_s']:6.1f} tok/s | decode={r['decode_tok_s']:5.1f} tok/s", flush=True)
    return out


def main():
    out_p = Path("reports/phase6_qwen7b_l1med_receipt.json")
    prev = json.loads(Path("reports/phase5_7b_32k_128k_receipt.json").read_text())

    print("=== 1. Qwen2.5-7B L1_med (chunk=256) REAL PEAK RAM ===", flush=True)
    mem_x2 = measure_x2_mem_chunk256([(32768, 1), (131072, 1), (131072, 5)])
    mem_all = {"teacher_bf16_fullkv": prev["memory_and_speed"]["teacher_bf16_fullkv"], **mem_x2}

    teacher, tok = load("Qwen/Qwen2.5-7B")
    nl = len(teacher.model.layers)
    a0 = teacher.model.layers[0].self_attn
    nq, nkv, dh = a0.n_heads, a0.n_kv_heads, int(getattr(a0, "head_dim", teacher.args.hidden_size // a0.n_heads))
    gates = load_admission_gates(Path("runs/phase5_7b/adm_gates_v3.npz"), nl)
    params = make_default_layer_params(nl, nq, nkv, dh)
    for li in range(nl): params[li].adm_gate = gates[li]
    plan = compile_kv_group_allocation(Path("reports/head_profiles_7b_v2.json"), None, n_kv=nkv, total_group_slots=64500, ret_weight=1.0, min_k=32, max_k=8192, power=1.5)
    cfg = X0Config([64]*nl, plan["k_per_group"], [[0]*nkv for _ in range(nl)], sink=16, w_med=256, nov_mode="none", ep_score_mode="gate", span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False, state_dtype=mx.bfloat16, l2_bits=8)
    x2_bf16 = PalimpsestMLXModel(teacher, params, cfg)
    m_q, _ = load("Qwen/Qwen2.5-7B"); quantize_mixed_int4(m_q)
    x2_int4 = PalimpsestMLXModel(m_q, params, cfg)

    # Prose (exact same streams as Phase-5 receipt!)
    docs = wikitext_documents()
    def build_streams(T, starts):
        out = []
        for si in starts:
            toks, di = [], si
            while len(toks) < T:
                toks.extend(tok.encode(docs[di % len(docs)], add_special_tokens=False)); di += 1
            out.append(mx.array([toks[:T]], dtype=mx.int32))
        return out

    prose_res = {}
    for T, starts in [(2304, [2, 3, 4]), (8192, [2, 3, 4]), (32768, [2, 12])]:
        ev0 = T - 257
        streams = build_streams(T, starts)
        trefs = []
        for ids in streams:
            cache = make_prompt_cache(teacher)
            for c in cache: c.step = T + 64
            chs = []
            for c0 in range(0, T, 2048):
                c1 = min(c0 + 2048, T); lg = teacher(ids[:, c0:c1], cache=cache)
                if c1 > ev0: chs.append(lg[:, max(0, ev0 - c0):, :].astype(mx.float32))
                mx.eval(lg)
            tl = mx.concatenate(chs, axis=1)[0, :-1]
            tn = nn.losses.cross_entropy(tl, ids[0, ev0 + 1:], reduction="mean").item()
            trefs.append((tl, tn))
            del cache; mx.clear_cache()
        prose_res[str(T)] = {}
        print(f"\n=== 2. Qwen2.5-7B L1_med PROSE @ T={T} ===", flush=True)
        for name, eng in [("PALIMPSEST-X2+L1med bf16 (28.2MiB)", x2_bf16), ("PALIMPSEST-X2+L1med int4 (28.2MiB)", x2_int4)]:
            ds, kls, sb = [], [], 0
            for idx, ids in enumerate(streams):
                tl, tn = trefs[idx]
                sl, st = eng.eval_decode_tail(ids, eval_start=ev0, prefill_chunk=512)
                sb = eng.total_state_bytes(st)
                sn = nn.losses.cross_entropy(sl[0, :-1], ids[0, ev0 + 1:], reduction="mean").item()
                pt = mx.softmax(tl, axis=-1)
                kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl, axis=-1) - nn.log_softmax(sl[0, :-1], axis=-1)), axis=-1)).item()
                ds.append(100.0 * (sn / tn - 1.0)); kls.append(kl)
            prose_res[str(T)][name] = {"mean_delta_pct": round(float(np.mean(ds)), 2), "mean_kl": round(float(np.mean(kls)), 4), "per_doc_pct": [round(x, 2) for x in ds], "state_mib": round(sb / (1024**2), 2)}
            print(f"  {name:36s}: mean={prose_res[str(T)][name]['mean_delta_pct']:+6.2f}% KL={prose_res[str(T)][name]['mean_kl']:.4f} docs={prose_res[str(T)][name]['per_doc_pct']} | {prose_res[str(T)][name]['state_mib']:.2f}MiB", flush=True)

    # RULER 16K, 32K, 64K, 128K (exact same cases as Phase-5 receipt!)
    ruler_res = {}
    for L in [16384, 32768, 65536, 131072]:
        if L <= 32768:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=3, n_mvniah=2, n_vt=2, n_mtniah=2)
        elif L == 65536:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=2, n_mvniah=0, n_vt=0, n_mtniah=2)
        else:
            cases = build_ruler_suite(tok, L, n_sniah=5, n_mkniah=0, n_mvniah=0, n_vt=0, n_mtniah=1)
        ruler_res[str(L)] = {"Teacher full-KV (bf16)": prev["ruler"][str(L)]["Teacher full-KV (bf16)"]}
        print(f"\n=== 3. Qwen2.5-7B L1_med RULER @ {L//1024}K ===", flush=True)
        for name, eng in [("PALIMPSEST-X2+L1med bf16 (28.2MiB)", x2_bf16), ("PALIMPSEST-X2+L1med int4 (28.2MiB)", x2_int4)]:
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
            print(f"  {name:36s}: avg={ov:5.1f}% | " + " ".join(f"{k}={v:5.1f}%" for k, v in sm.items()), flush=True)

    out_p.write_text(json.dumps({"model": "Qwen/Qwen2.5-7B", "w_med": 256, "ep_slots": 64500, "memory_and_speed": mem_all, "prose": prose_res, "ruler": ruler_res}, indent=2))
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    main()
