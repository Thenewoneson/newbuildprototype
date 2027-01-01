"""Anti-Saturation Stress Benchmark: Multi-Fact Recall Under Bounded GPU KV Budgets.

Embeds N in {50, 200, 500} independent random (entity, 7-digit code) facts uniformly
across a 65,536-token held-out WikiText-2 document, prefills once, then probes 20 needles
spanning depths 5%..95% against the exact same post-prefill state.

Compares head-to-head on Meta-Llama-3.1-8B-Instruct:
  - Stream-PyramidKV-int8 (56.4 MiB flat GPU)
  - H2O-int8 (56.4 MiB flat GPU)
  - HorizonKV GPU-only (56.6 MiB flat GPU, 0 MiB host — strict O(1) capacity curve)
  - HorizonKV + L4 (56.6 MiB flat GPU + RAM or NVMe Direct-I/O cold archive)
  - Teacher full-KV bf16 (8,192 MiB GPU KV ceiling)
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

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

# Strictly disjoint entity vocabulary (never seen during admission-gate training)
_ADJS = [
    "silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "iron",
    "obsidian", "ivory", "sapphire", "ochre", "vermilion", "marble", "azure", "jade",
    "arctic", "solar", "lunar", "coral", "basalt", "opal", "bronze", "onyx",
]
_NOUNS = [
    "falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith",
    "spire", "horizon", "tundra", "eclipse", "bastion", "pendulum", "solstice", "cipher",
    "vertex", "matrix", "vector", "beacon", "turbine", "glider", "phoenix", "nebula",
]


def build_dense_needle_document(
    tokenizer,
    context_len: int,
    n_needles: int,
    seed: int = 2026,
) -> tuple[list[int], list[tuple[str, str, float]]]:
    """Build a context_len-token held-out WikiText doc with n_needles independent random facts."""
    docs = wikitext_documents()
    rng = random.Random(seed + n_needles * 31)
    order = list(range(len(docs)))
    rng.shuffle(order)
    toks: list[int] = []
    idx = 0
    while len(toks) < context_len + 512:
        toks.extend(tokenizer.encode(docs[order[idx % len(order)]], add_special_tokens=False))
        idx += 1
    body = list(toks[:context_len])
    if getattr(tokenizer, "bos_token_id", None) is not None:
        body = [int(tokenizer.bos_token_id)] + body[:-1]

    needles: list[tuple[str, str, float]] = []
    used_keys: set[str] = set()
    margin = 128
    span = context_len - 2 * margin
    for i in range(n_needles):
        while True:
            k = f"{rng.choice(_ADJS)}-{rng.choice(_NOUNS)}-{i + 101}"
            if k not in used_keys:
                used_keys.add(k)
                break
        v = str(rng.randint(1000000, 9999999))
        fact = f"\n\nRecord #{i + 1}: The vault passkey for {k} is {v}.\n\n"
        f_toks = tokenizer.encode(fact, add_special_tokens=False)
        depth = (i + 0.5) / n_needles
        pos = margin + int(span * depth)
        pos = max(margin, min(context_len - margin - len(f_toks), pos))
        body[pos : pos + len(f_toks)] = f_toks
        needles.append((k, v, round(depth, 4)))
    return body, needles


def shallow_snapshot_x0(states):
    """Fast lightweight snapshot of ring/med/t so 20 independent queries probe the exact post-prefill state."""
    snaps = []
    for st in states:
        ns = copy.copy(st)
        ns.ep_k = list(st.ep_k); ns.ep_v = list(st.ep_v)
        ns.ep_ks = list(st.ep_ks); ns.ep_vs = list(st.ep_vs)
        ns.ep_pos = list(st.ep_pos); ns.ep_score = list(st.ep_score)
        ns.hh_k = list(st.hh_k); ns.hh_v = list(st.hh_v)
        ns.hh_ks = list(st.hh_ks); ns.hh_vs = list(st.hh_vs)
        ns.hh_pos = list(st.hh_pos); ns.hh_score = list(st.hh_score)
        # Share L4 read-only archives (query suffix fits inside ring+slack without mutating L4!)
        ns.l4_archives = st.l4_archives
        snaps.append(ns)
    return snaps


def shallow_snapshot_baseline(states):
    return [copy.copy(st) for st in states]


def probe_x0_engine(eng: PalimpsestMLXModel, tok, doc_toks: list[int], probe_needles: list[tuple[str, str, float]], stop_ids: set[int]) -> dict:
    doc_ids = mx.array([doc_toks], dtype=mx.int32)
    t0 = time.perf_counter()
    if eng.cfg.l4_cfg is not None and eng.cfg.l4_cfg.enabled and eng.cfg.l4_cfg.layer_prefill:
        states = eng.prefill_layerwise_l4(doc_ids)
    else:
        states = eng.init_states()
        for c0 in range(0, len(doc_toks), 512):
            c1 = min(c0 + 512, len(doc_toks))
            eng.forward_chunk(doc_ids[:, c0:c1], states, return_logits=False)
            ev = []
            for s in states:
                ev.extend(s.eval_tensors())
            mx.eval(*ev)
    t_pre = time.perf_counter() - t0
    gpu_mib = eng.total_state_bytes(states) / (1024**2)
    l4_mib = eng.total_l4_host_bytes(states) / (1024**2)
    l4_disk_mib = eng.total_l4_disk_bytes(states) / (1024**2)
    rss_mib = float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0

    hits = 0
    t_q0 = time.perf_counter()
    dec_toks = 0
    l4_lens = [[a.n_tok if a is not None else 0 for a in st.l4_archives] for st in states]
    for k, v, _ in probe_needles:
        st_q = shallow_snapshot_x0(states)
        q_txt = f"\n\nQuestion: What is the vault passkey for {k}?\nAnswer: The vault passkey for {k} is"
        q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
        lg, st_q = eng.prefill_and_eval_tail(q_ids, eval_start=q_ids.shape[1] - 1, chunk_size=256, states=st_q)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out = [nxt]
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = eng.forward_chunk(mx.array([[nxt]], dtype=mx.int32), st_q, return_logits=True, logits_from=0)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out.append(nxt)
            dec_toks += 1
        for st, lens in zip(states, l4_lens):
            for a, n0 in zip(st.l4_archives, lens):
                if a is not None:
                    a.truncate(n0)
        pred = tok.decode(out, skip_special_tokens=True)
        if v in pred:
            hits += 1
    t_q = time.perf_counter() - t_q0
    rss_post_mib = float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0
    eng.close_l4(states)
    return {
        "recall_pct": round(100.0 * hits / len(probe_needles), 1),
        "hits": hits,
        "total_probes": len(probe_needles),
        "gpu_state_mib": round(gpu_mib, 2),
        "l4_host_mib": round(l4_mib, 3),
        "l4_disk_mib": round(l4_disk_mib, 2),
        "process_rss_mib": round(rss_mib, 1),
        "process_rss_post_query_mib": round(rss_post_mib, 1),
        "prefill_tok_s": round(len(doc_toks) / t_pre, 1),
        "query_s_total": round(t_q, 2),
    }


def probe_baseline_engine(eng: StreamingBaselineMLXModel, tok, doc_toks: list[int], probe_needles: list[tuple[str, str, float]], stop_ids: set[int]) -> dict:
    doc_ids = mx.array([doc_toks], dtype=mx.int32)
    t0 = time.perf_counter()
    states = eng.init_states()
    for c0 in range(0, len(doc_toks), 512):
        c1 = min(c0 + 512, len(doc_toks))
        eng.forward_chunk(doc_ids[:, c0:c1], states, return_logits=False)
        ev = []
        for s in states:
            ev.extend([s.sink_k, s.sink_v, s.ring_k, s.ring_v, s.ring_pos, s.ring_sc, s.st_k, s.st_v, s.st_pos, s.st_sc])
            if s.l2_int8:
                ev.extend([s.st_ks, s.st_vs])
        mx.eval(*ev)
    t_pre = time.perf_counter() - t0
    gpu_mib = eng.total_state_bytes(states) / (1024**2)

    hits = 0
    t_q0 = time.perf_counter()
    for k, v, _ in probe_needles:
        st_q = shallow_snapshot_baseline(states)
        q_txt = f"\n\nQuestion: What is the vault passkey for {k}?\nAnswer: The vault passkey for {k} is"
        q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
        lg, st_q = eng.prefill_and_eval_tail(q_ids, eval_start=q_ids.shape[1] - 1, chunk_size=256, states=st_q)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out = [nxt]
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = eng.forward_chunk(mx.array([[nxt]], dtype=mx.int32), st_q, return_logits=True, logits_from=0)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out.append(nxt)
        pred = tok.decode(out, skip_special_tokens=True)
        if v in pred:
            hits += 1
    t_q = time.perf_counter() - t_q0
    return {
        "recall_pct": round(100.0 * hits / len(probe_needles), 1),
        "hits": hits,
        "total_probes": len(probe_needles),
        "gpu_state_mib": round(gpu_mib, 2),
        "l4_host_mib": 0.0,
        "prefill_tok_s": round(len(doc_toks) / t_pre, 1),
        "query_s_total": round(t_q, 2),
    }


def probe_teacher(model, tok, doc_toks: list[int], probe_needles: list[tuple[str, str, float]], stop_ids: set[int]) -> dict:
    doc_ids = mx.array([doc_toks], dtype=mx.int32)
    T = len(doc_toks)
    t0 = time.perf_counter()
    cache = make_prompt_cache(model)
    for c in cache:
        c.step = T + 128
    for c0 in range(0, T, 2048):
        lg = model(doc_ids[:, c0 : min(c0 + 2048, T)], cache=cache)
        mx.eval(lg)
    t_pre = time.perf_counter() - t0
    kv_mib = sum(c.state[0].nbytes + c.state[1].nbytes for c in cache) / (1024**2)

    hits = 0
    t_q0 = time.perf_counter()
    for k, v, _ in probe_needles:
        # Reset offset to T cleanly (reusing exact prefilled prefix buffer in-place!)
        for c in cache:
            c.offset = T
        q_txt = f"\n\nQuestion: What is the vault passkey for {k}?\nAnswer: The vault passkey for {k} is"
        q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
        lg = model(q_ids, cache=cache)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out = [nxt]
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = model(mx.array([[nxt]], dtype=mx.int32), cache=cache)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out.append(nxt)
        pred = tok.decode(out, skip_special_tokens=True)
        if v in pred:
            hits += 1
    t_q = time.perf_counter() - t_q0
    del cache
    mx.clear_cache()
    return {
        "recall_pct": round(100.0 * hits / len(probe_needles), 1),
        "hits": hits,
        "total_probes": len(probe_needles),
        "gpu_state_mib": round(kv_mib, 2),
        "l4_host_mib": 0.0,
        "prefill_tok_s": round(T / t_pre, 1),
        "query_s_total": round(t_q, 2),
    }


def _collect_provenance() -> dict:
    def _git(args: list[str]) -> str:
        try:
            return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""

    sha = _git(["rev-parse", "HEAD"])
    dirty = bool(_git(["status", "--porcelain"])) if sha else None
    try:
        import mlx_lm

        mlx_lm_ver = getattr(mlx_lm, "__version__", "unknown")
    except Exception:
        mlx_lm_ver = "unknown"
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": sha or "unknown",
        "git_dirty": dirty,
        "argv": list(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": mlx_lm_ver,
        "numpy": np.__version__,
    }


def _zero_calibration_tomography_plan(
    n_layers: int,
    n_kv: int,
    total_group_slots: int = 75000,
    min_k: int = 48,
    max_k: int = 4096,
) -> dict:
    """On-the-fly depth-prioritized KV group allocation when precomputed head profiles are unavailable."""
    center = 0.55 * max(1, n_layers - 1)
    sigma = max(1.0, 0.25 * n_layers)
    weights = [
        [float(np.exp(-0.5 * ((li - center) / sigma) ** 2) + 0.15) for _ in range(n_kv)]
        for li in range(n_layers)
    ]
    w_sum = sum(sum(row) for row in weights)
    base_total = n_layers * n_kv * min_k
    extra = max(0, total_group_slots - base_total)
    k_per_group = [
        [
            min(max_k, max(min_k, int(round(min_k + extra * (weights[li][g] / w_sum)))))
            for g in range(n_kv)
        ]
        for li in range(n_layers)
    ]
    return {"n_layers": n_layers, "n_kv": n_kv, "k_per_group": k_per_group, "source": "zero_calibration_depth_prior"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--head-profiles", default="reports/head_profiles_llama31_8b.json")
    ap.add_argument(
        "--adm-gates",
        "--gate-path",
        dest="gate_path",
        default=None,
        help="Optional learned admission gate checkpoint (.npz). Defaults to runs/phase6_llama31_8b/adm_gates_v3.npz if present, else zero-calibration mode.",
    )
    ap.add_argument("--context-len", type=int, default=65536)
    ap.add_argument("--n-probes", type=int, default=20)
    ap.add_argument("--nvme-l4-only", action="store_true", help="Benchmark NVMe Direct-I/O L4 (0 MiB host RAM) at N=500")
    ap.add_argument("--densities", type=str, default="50,200,500")
    ap.add_argument("--out", default="reports/phase7_anti_saturation_receipt.json")
    args = ap.parse_args()

    model, tok = load(args.model)
    nl = len(model.model.layers)
    a0 = model.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", model.args.hidden_size // nq))

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    params = make_default_layer_params(nl, nq, nkv, dh)
    default_gate_path = Path("runs/phase6_llama31_8b/adm_gates_v3.npz")
    resolved_gate_path = Path(args.gate_path) if args.gate_path else (default_gate_path if default_gate_path.is_file() else None)
    if resolved_gate_path is not None and resolved_gate_path.is_file():
        gates = load_admission_gates(resolved_gate_path, nl)
        for li in range(nl):
            params[li].adm_gate = gates[li]
        ep_score_mode = "gate"
        nov_mode = "none"
        span_pool_k = 9
        span_pool_alpha = 0.06
        gate_mode = f"learned:{resolved_gate_path}"
    else:
        if args.gate_path:
            print(
                f"[WARN] Admission gate checkpoint not found at {args.gate_path}; "
                "defaulting to zero-calibration admission (nov_mode='kept', ep_score_mode='nov_only').",
                flush=True,
            )
        else:
            print(
                "[INFO] No learned admission gate checkpoint present; "
                "running standalone zero-calibration admission (nov_mode='kept', ep_score_mode='nov_only').",
                flush=True,
            )
        ep_score_mode = "nov_only"
        nov_mode = "kept"
        span_pool_k = 1
        span_pool_alpha = 0.0
        gate_mode = "zero_calibration_nov_only"

    hp_path = Path(args.head_profiles) if args.head_profiles else None
    if hp_path is not None and hp_path.is_file():
        plan = compile_kv_group_allocation(
            hp_path, None, n_kv=nkv, total_group_slots=75000,
            ret_weight=1.0, min_k=48, max_k=4096, power=1.3,
        )
        tomography_mode = f"file:{hp_path}"
    else:
        print(
            f"[WARN] Head profile file not found at {args.head_profiles}; "
            "using on-the-fly zero-calibration depth-prioritized tomography allocation.",
            flush=True,
        )
        plan = _zero_calibration_tomography_plan(nl, nkv, total_group_slots=75000, min_k=48, max_k=4096)
        tomography_mode = "zero_calibration_depth_prior"

    k_hh = [[160] * nkv for _ in range(nl)]

    cfg_x3 = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode=nov_mode, ep_score_mode=ep_score_mode,
        span_pool_k=span_pool_k, span_pool_alpha=span_pool_alpha, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
    )
    cfg_x3_l4 = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode=nov_mode, ep_score_mode=ep_score_mode,
        span_pool_k=span_pool_k, span_pool_alpha=span_pool_alpha, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
        l4_cfg=L4Config(
            enabled=True, top_tokens=256, k_per_query=32, expand_lo=-1, expand_hi=4,
            top_group_frac=0.50, refresh_interval=32, layer_prefill=True,
        ),
    )

    x3 = PalimpsestMLXModel(model, params, cfg_x3)
    x3_l4 = PalimpsestMLXModel(model, params, cfg_x3_l4)
    k_uni = [706] * nl
    k_pyr = pyramid_layer_allocation(nl, 706 * nl)
    h2o = StreamingBaselineMLXModel(model, BaselineConfig("h2o", [64] * nl, k_uni, sink=16, state_dtype=mx.bfloat16, l2_bits=8))
    pyr = StreamingBaselineMLXModel(model, BaselineConfig("streaming_pyramidkv", [64] * nl, k_pyr, sink=16, state_dtype=mx.bfloat16, l2_bits=8))

    densities = [int(x) for x in args.densities.split(",") if x.strip()]
    provenance = _collect_provenance()
    if args.nvme_l4_only:
        with tempfile.TemporaryDirectory(prefix="hkv_nvme_l4_") as td:
            cfg_nvme = X0Config(
                [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
                hh_decay=0.98, hh_agg="mean", nov_mode=nov_mode, ep_score_mode=ep_score_mode,
                span_pool_k=span_pool_k, span_pool_alpha=span_pool_alpha, use_delta=False, use_sharp=False,
                state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
                l4_cfg=L4Config(
                    enabled=True, top_tokens=256, k_per_query=32, expand_lo=-1, expand_hi=4,
                    top_group_frac=0.50, refresh_interval=32, layer_prefill=True,
                    disk_dir=Path(td), box_block_size=16, box_top_blocks=64,
                ),
            )
            x3_nvme = PalimpsestMLXModel(model, params, cfg_nvme)
            out_data = {
                "model": args.model,
                "context_len": args.context_len,
                "n_probes": args.n_probes,
                "mode": "nvme_direct_io_box_bound",
                "gate_mode": gate_mode,
                "tomography_mode": tomography_mode,
                "provenance": provenance,
                "densities": {},
            }
            for n_needles in densities:
                doc_toks, needles = build_dense_needle_document(tok, args.context_len, n_needles)
                step = max(1, n_needles // args.n_probes)
                probes = needles[::step][: args.n_probes]
                r = probe_x0_engine(x3_nvme, tok, doc_toks, probes, stop_ids)
                out_data["densities"][str(n_needles)] = {"HKV+L4-NVMe (O(1) GPU+Host RAM)": r}
                print(
                    f"  [NVMe L4 N={n_needles:3d}] recall={r['recall_pct']:5.1f}% ({r['hits']:2d}/{len(probes)}) | "
                    f"GPU_KV={r['gpu_state_mib']:5.1f}MiB | L4_host={r['l4_host_mib']:.3f}MiB | "
                    f"L4_NVMe={r['l4_disk_mib']:6.1f}MiB | RSS={r['process_rss_mib']:.1f}->{r['process_rss_post_query_mib']:.1f}MiB | "
                    f"prefill={r['prefill_tok_s']:6.1f} tok/s | query_total={r['query_s_total']:.2f}s",
                    flush=True,
                )
            Path(args.out).write_text(json.dumps(out_data, indent=2))
            print(f"Saved NVMe L4 anti-saturation receipt to {args.out}", flush=True)
        return

    out_data = {
        "model": args.model,
        "context_len": args.context_len,
        "n_probes": args.n_probes,
        "gate_mode": gate_mode,
        "tomography_mode": tomography_mode,
        "provenance": provenance,
        "densities": {},
    }
    for n_needles in densities:
        doc_toks, needles = build_dense_needle_document(tok, args.context_len, n_needles)
        # Evenly spaced 20 probes across all depths [0..n_needles-1]
        step = max(1, n_needles // args.n_probes)
        probes = needles[::step][: args.n_probes]
        print(f"\n=== ANTI-SATURATION BENCHMARK: T={args.context_len:,} tok | N={n_needles} INDEPENDENT RANDOM FACTS (probing {len(probes)}) ===", flush=True)
        res_d = {}
        res_d["Teacher full-KV (bf16)"] = probe_teacher(model, tok, doc_toks, probes, stop_ids)
        print(f"  {'Teacher full-KV (bf16)':28s}: {res_d['Teacher full-KV (bf16)']['recall_pct']:5.1f}% ({res_d['Teacher full-KV (bf16)']['hits']:2d}/{len(probes)}) | GPU_KV={res_d['Teacher full-KV (bf16)']['gpu_state_mib']:7.1f}MiB", flush=True)

        for name, eng in [("PALIMPSEST-X3+L4 (56MiB GPU)", x3_l4), ("PALIMPSEST-X3 (56MiB O(1))", x3)]:
            r = probe_x0_engine(eng, tok, doc_toks, probes, stop_ids)
            res_d[name] = r
            print(f"  {name:28s}: {r['recall_pct']:5.1f}% ({r['hits']:2d}/{len(probes)}) | GPU={r['gpu_state_mib']:5.1f}MiB L4_host={r['l4_host_mib']:6.1f}MiB | prefill={r['prefill_tok_s']:6.1f} tok/s", flush=True)

        for name, eng in [("H2O-int8 (56.4MiB)", h2o), ("Stream-PyramidKV-int8", pyr)]:
            r = probe_baseline_engine(eng, tok, doc_toks, probes, stop_ids)
            res_d[name] = r
            print(f"  {name:28s}: {r['recall_pct']:5.1f}% ({r['hits']:2d}/{len(probes)}) | GPU={r['gpu_state_mib']:5.1f}MiB", flush=True)

        out_data["densities"][str(n_needles)] = res_d
        Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved anti-saturation receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
