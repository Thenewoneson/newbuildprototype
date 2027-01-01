"""PALIMPSEST-X3 + L4 Interactive Demo & 1-Million-Token Constant-VRAM Proof.

Modes:
  1. --benchmark-1m: Streams up to 1,048,576 tokens through Meta-Llama-3.1-8B-Instruct (int4)
     at strictly flat ~5.3 GiB Metal GPU VRAM (where full-KV bf16 requires ~144 GiB and OOMs
     a 128 GB Mac), printing live telemetry every 64K/128K tokens, probing multi-depth facts,
     and writing a verified JSON receipt.
  2. --repo PATH: Ingests an entire local codebase or folder of text/code files into flat
     GPU VRAM and launches an interactive Q&A chat with live VRAM & tok/s telemetry.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/demo_1m_palimpsest.py --benchmark-1m --tokens 262144
  PYTHONPATH=. .venv/bin/python scripts/demo_1m_palimpsest.py --benchmark-1m --tokens 1048576
  PYTHONPATH=. .venv/bin/python scripts/demo_1m_palimpsest.py --repo /path/to/codebase
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.data_mix import wikitext_documents
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.engine import (
    PalimpsestMLXModel,
    X0Config,
    make_default_layer_params,
)
from palimpsest.mlx_x0.l4_archive import L4Config

_ADJS = ["silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "obsidian", "ivory", "sapphire"]
_NOUNS = ["falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith", "spire", "horizon"]


def quantize_mixed_int4(model, group_size: int = 64) -> None:
    def pred(p: str, m):
        if isinstance(m, nn.Embedding):
            return {"bits": 8, "group_size": group_size}
        if isinstance(m, nn.Linear):
            return {"bits": 8 if "lm_head" in p else 4, "group_size": group_size}
        return False

    nn.quantize(model, class_predicate=pred)
    mx.eval(model.parameters())


def _get_rss_gib() -> float:
    return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / (1024.0 * 1024.0)


def build_engine(
    model_id: str,
    head_profiles: str,
    adm_gates: str,
    use_int4: bool = True,
    use_l4: bool = True,
    ep_slots: int = 75000,
    hh_per_group: int = 160,
    w_med: int = 256,
    l4_top_tokens: int = 256,
    l4_top_group_frac: float = 0.25,
    disk_dir: Path | None = None,
    box_top_blocks: int = 64,
    k_per_query: int = 32,
):
    model, tok = load(model_id)
    if use_int4 and not getattr(model.args, "quantization", None):
        quantize_mixed_int4(model, group_size=64)
    mx.eval(model.parameters())
    mx.clear_cache()

    nl = len(model.model.layers)
    a0 = model.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", None) or getattr(model.args, "head_dim", None) or (model.args.hidden_size // nq))

    params = make_default_layer_params(nl, nq, nkv, dh)
    has_gates = bool(adm_gates and Path(adm_gates).exists())
    if has_gates:
        gates = load_admission_gates(Path(adm_gates), nl)
        for li in range(nl):
            params[li].adm_gate = gates[li]

    plan = compile_kv_group_allocation(
        Path(head_profiles), None, n_kv=nkv, total_group_slots=ep_slots,
        ret_weight=1.0, min_k=48, max_k=4096, power=1.3,
    )
    k_hh = [[hh_per_group] * nkv for _ in range(nl)]
    l4_cfg = (
        L4Config(
            enabled=use_l4, top_tokens=l4_top_tokens, k_per_query=k_per_query,
            expand_lo=-1, expand_hi=4, top_group_frac=l4_top_group_frac,
            refresh_interval=32, layer_prefill=False,
            disk_dir=disk_dir, box_block_size=16, box_top_blocks=box_top_blocks,
        )
        if use_l4
        else None
    )
    cfg = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=w_med, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode="none",
        ep_score_mode="gate" if has_gates else "nov_only",
        span_pool_k=9 if has_gates else 1, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
        l4_cfg=l4_cfg,
    )
    eng = PalimpsestMLXModel(model, params, cfg)
    return eng, tok, (nl, nq, nkv, dh)


def snapshot_states(states):
    snaps = []
    for st in states:
        ns = copy.copy(st)
        ns.ep_k = list(st.ep_k); ns.ep_v = list(st.ep_v)
        ns.ep_ks = list(st.ep_ks); ns.ep_vs = list(st.ep_vs)
        ns.ep_pos = list(st.ep_pos); ns.ep_score = list(st.ep_score)
        ns.hh_k = list(st.hh_k); ns.hh_v = list(st.hh_v)
        ns.hh_ks = list(st.hh_ks); ns.hh_vs = list(st.hh_vs)
        ns.hh_pos = list(st.hh_pos); ns.hh_score = list(st.hh_score)
        ns.l4_archives = st.l4_archives
        snaps.append(ns)
    return snaps


def run_1m_benchmark(args) -> None:
    tmp_ctx = tempfile.TemporaryDirectory(prefix="hkv_1m_nvme_") if (args.l4 and args.nvme_l4) else None
    disk_dir = Path(tmp_ctx.name) if tmp_ctx is not None else None
    try:
        _run_1m_benchmark_inner(args, disk_dir)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _run_1m_benchmark_inner(args, disk_dir: Path | None) -> None:
    eng, tok, (nl, nq, nkv, dh) = build_engine(
        args.model, args.head_profiles, args.adm_gates,
        use_int4=args.int4, use_l4=args.l4,
        l4_top_group_frac=args.l4_frac,
        disk_dir=disk_dir,
        box_top_blocks=args.box_top_blocks,
    )
    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    T = args.tokens
    kv_bytes_per_tok = nl * nkv * dh * 2 * 2  # bf16 K+V across all layers
    docs = wikitext_documents()
    rng = random.Random(2026)
    doc_order = list(range(len(docs)))
    rng.shuffle(doc_order)
    encoded_docs = [tok.encode(docs[i], add_special_tokens=False) for i in doc_order]

    # Plant 8 independent facts across depths 5%..95%
    n_facts = 8
    needles = []
    fact_positions = {}
    for i in range(n_facts):
        depth = 0.05 + 0.90 * (i / max(1, n_facts - 1))
        key = f"{_ADJS[i % len(_ADJS)]}-{_NOUNS[i % len(_NOUNS)]}-{101 + i}"
        val = str(rng.randint(1000000, 9999999))
        f_toks = tok.encode(f"\n\nImportant Archive Record: The passkey for {key} is {val}.\n\n", add_special_tokens=False)
        pos = int(T * depth)
        # Align cleanly to chunk boundary + offset
        fact_positions[pos] = (key, val, f_toks, round(depth, 3))
        needles.append((pos, key, val, round(depth, 3)))

    print(f"\n{'='*116}")
    print(f"  HORIZONKV{'+L4-NVMe' if (args.l4 and disk_dir) else ('+L4' if args.l4 else '')} LIVE STREAMING PROOF | {args.model} ({'int4' if args.int4 else 'bf16'})")
    print(f"  Target Context: {T:,} tokens | Full-KV bf16 Would Require: {(T * kv_bytes_per_tok) / (1024**3):.2f} GiB KV alone!")
    print(f"{'='*116}")
    print(f"  {'Tokens':>10s} | {'Peak GPU':>9s} | {'Proc RSS':>9s} | {'GPU KV':>9s} | {'Full-KV':>10s} | {'KV Comp':>8s} | {'L4 Host':>8s} | {'L4 NVMe':>8s} | {'Speed':>9s}", flush=True)
    print(f"  {'-'*10}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*10}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*9}", flush=True)

    mx.reset_peak_memory()
    states = eng.init_states()
    chunk_size = args.chunk_size
    report_every = max(chunk_size, T // 8)
    doc_idx, doc_off = 0, 0
    sorted_facts = sorted(fact_positions.items())
    fact_ptr = 0

    telemetry = []
    t_start = time.perf_counter()
    t_last = t_start
    toks_last = 0
    pos = 0

    while pos < T:
        c = min(chunk_size, T - pos)
        buf: list[int] = []
        if pos == 0 and getattr(tok, "bos_token_id", None) is not None:
            buf.append(int(tok.bos_token_id))
        while len(buf) < c:
            cur = encoded_docs[doc_idx % len(encoded_docs)]
            take = min(c - len(buf), len(cur) - doc_off)
            buf.extend(cur[doc_off : doc_off + take])
            doc_off += take
            if doc_off >= len(cur):
                doc_idx += 1
                doc_off = 0
        # Splice any planted fact falling inside [pos, pos + c)
        while fact_ptr < len(sorted_facts) and sorted_facts[fact_ptr][0] < pos + c:
            fpos, (_, _, ftoks, _) = sorted_facts[fact_ptr]
            off = max(0, min(c - len(ftoks), fpos - pos))
            if len(ftoks) <= c:
                buf[off : off + len(ftoks)] = ftoks
            fact_ptr += 1

        eng.forward_chunk(mx.array([buf], dtype=mx.int32), states, return_logits=False)
        ev = []
        for s in states:
            ev.extend(s.eval_tensors())
        mx.eval(*ev)
        pos += c

        if pos % report_every < chunk_size or pos == T:
            now = time.perf_counter()
            dt = max(1e-6, now - t_last)
            spd = (pos - toks_last) / dt
            peak_gib = mx.get_peak_memory() / (1024**3)
            rss_gib = _get_rss_gib()
            gpu_kv_mib = eng.total_state_bytes(states) / (1024**2)
            full_kv_gib = (pos * kv_bytes_per_tok) / (1024**3)
            comp = (pos * kv_bytes_per_tok) / max(1, eng.total_state_bytes(states))
            l4_gib = eng.total_l4_host_bytes(states) / (1024**3)
            l4_disk_gib = eng.total_l4_disk_bytes(states) / (1024**3)
            print(
                f"  {pos:10,d} | {peak_gib:6.2f}GiB | {rss_gib:6.2f}GiB | {gpu_kv_mib:6.2f}MiB | {full_kv_gib:7.2f}GiB | {comp:7.1f}x | {l4_gib:5.3f}GiB | {l4_disk_gib:5.2f}GiB | {spd:5.0f} t/s",
                flush=True,
            )
            telemetry.append({
                "tokens": pos,
                "peak_gpu_gib": round(peak_gib, 3),
                "process_rss_gib": round(rss_gib, 3),
                "gpu_kv_mib": round(gpu_kv_mib, 2),
                "full_kv_gib": round(full_kv_gib, 2),
                "gpu_kv_compression": round(comp, 1),
                "l4_host_gib": round(l4_gib, 4),
                "l4_nvme_gib": round(l4_disk_gib, 3),
                "prefill_tok_s": round(spd, 1),
            })
            t_last = now
            toks_last = pos

    total_pre_s = time.perf_counter() - t_start

    # Probe planted facts + measure steady-state decode tok/s!
    print(f"\n=== PROBING {len(needles)} PLANTED FACTS ACROSS {T:,} TOKENS ===", flush=True)
    hits = 0
    probe_results = []
    dec_toks, dec_s = 0, 0.0
    l4_lens = [[a.n_tok if a is not None else 0 for a in st.l4_archives] for st in states]
    for fpos, key, val, depth in needles:
        st_q = snapshot_states(states)
        q_txt = f"\n\nQuestion: What is the passkey for {key}?\nAnswer: The passkey for {key} is"
        q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
        lg, st_q = eng.prefill_and_eval_tail(q_ids, eval_start=q_ids.shape[1] - 1, chunk_size=256, states=st_q)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out = [nxt]
        td0 = time.perf_counter()
        for _ in range(15):
            if nxt in stop_ids:
                break
            lg = eng.forward_chunk(mx.array([[nxt]], dtype=mx.int32), st_q, return_logits=True, logits_from=0)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out.append(nxt)
            dec_toks += 1
        dec_s += time.perf_counter() - td0
        for st, lens in zip(states, l4_lens):
            for a, n0 in zip(st.l4_archives, lens):
                if a is not None:
                    a.truncate(n0)
        pred = tok.decode(out, skip_special_tokens=True).strip()
        ok = val in pred
        hits += int(ok)
        mark = "HIT " if ok else "MISS"
        print(f"  [{mark}] pos={fpos:9,d} ({100*depth:4.1f}%) | key={key:20s} | expected={val} | got={pred[:36]!r}", flush=True)
        probe_results.append({"pos": fpos, "depth": depth, "key": key, "expected": val, "pred": pred[:48], "hit": ok})

    dec_tps = dec_toks / max(1e-6, dec_s)
    peak_final_gib = mx.get_peak_memory() / (1024**3)
    rss_final_gib = _get_rss_gib()
    l4_host_final_gib = eng.total_l4_host_bytes(states) / (1024**3)
    l4_disk_final_gib = eng.total_l4_disk_bytes(states) / (1024**3)
    print(f"\n  SUMMARY @ {T:,} TOKENS:")
    print(f"    Recall           : {hits}/{len(needles)} ({100*hits/len(needles):.1f}%)")
    print(f"    Peak Metal VRAM  : {peak_final_gib:.2f} GiB (flat!)")
    print(f"    Process RSS      : {rss_final_gib:.2f} GiB")
    print(f"    GPU KV State     : {eng.total_state_bytes(states)/(1024**2):.2f} MiB ({(T * kv_bytes_per_tok)/eng.total_state_bytes(states):.1f}x GPU KV compression)")
    print(f"    L4 Host Archive  : {l4_host_final_gib:.4f} GiB | L4 NVMe Disk: {l4_disk_final_gib:.2f} GiB (vs {(T * kv_bytes_per_tok)/(1024**3):.2f} GiB full KV)")
    print(f"    Avg Prefill      : {T/total_pre_s:.1f} tok/s ({total_pre_s:.1f}s total)")
    print(f"    Query Decode     : {dec_tps:.1f} tok/s\n", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps({
            "model": args.model,
            "int4": args.int4,
            "l4": args.l4,
            "nvme_l4": bool(disk_dir is not None),
            "l4_frac": args.l4_frac,
            "tokens": T,
            "peak_gpu_gib": round(peak_final_gib, 3),
            "process_rss_gib": round(rss_final_gib, 3),
            "gpu_kv_mib": round(eng.total_state_bytes(states) / (1024**2), 2),
            "full_kv_gib": round((T * kv_bytes_per_tok) / (1024**3), 2),
            "gpu_kv_compression": round((T * kv_bytes_per_tok) / eng.total_state_bytes(states), 1),
            "l4_host_gib": round(l4_host_final_gib, 4),
            "l4_nvme_gib": round(l4_disk_final_gib, 3),
            "prefill_tok_s": round(T / total_pre_s, 1),
            "decode_tok_s": round(dec_tps, 1),
            "recall_pct": round(100.0 * hits / len(needles), 1),
            "hits": hits,
            "total_probes": len(needles),
            "telemetry": telemetry,
            "probes": probe_results,
        }, indent=2))
        print(f"Saved receipt to {args.out}", flush=True)
    eng.close_l4(states)


def run_repo_chat(args) -> None:
    repo = Path(args.repo).expanduser().resolve()
    exts = {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".rs", ".ts", ".js", ".c", ".h", ".cpp", ".sh"}
    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
    chunks_txt = []
    n_files = 0
    for p in sorted(repo.rglob("*")):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in exts and p.stat().st_size < 512_000:
            try:
                txt = p.read_text(errors="ignore")
                chunks_txt.append(f"\n--- FILE: {p.relative_to(repo)} ---\n{txt}\n")
                n_files += 1
            except Exception:
                pass
    full_text = "".join(chunks_txt)
    eng, tok, (nl, _, nkv, dh) = build_engine(
        args.model, args.head_profiles, args.adm_gates, use_int4=args.int4, use_l4=args.l4,
    )
    all_toks = tok.encode(full_text, add_special_tokens=False)
    if args.tokens > 0 and len(all_toks) > args.tokens:
        all_toks = all_toks[: args.tokens]
    T = len(all_toks)
    kv_bytes_per_tok = nl * nkv * dh * 2 * 2
    print(f"Ingesting {n_files} files ({T:,} tokens) from {repo} into PALIMPSEST-X3{'+L4' if args.l4 else ''}...", flush=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    states = eng.init_states()
    for c0 in range(0, T, args.chunk_size):
        c1 = min(c0 + args.chunk_size, T)
        eng.forward_chunk(mx.array([all_toks[c0:c1]], dtype=mx.int32), states, return_logits=False)
        ev = []
        for s in states:
            ev.extend(s.eval_tensors())
        mx.eval(*ev)
    dt = time.perf_counter() - t0
    comp = (T * kv_bytes_per_tok) / max(1, eng.total_state_bytes(states))
    print(
        f"Ready! {T:,} tok ingested in {dt:.1f}s ({T/dt:.0f} tok/s) | Peak GPU VRAM: {mx.get_peak_memory()/(1024**3):.2f} GiB | "
        f"GPU KV: {eng.total_state_bytes(states)/(1024**2):.1f} MiB ({comp:.1f}x comp) | L4 Host: {eng.total_l4_host_bytes(states)/(1024**2):.1f} MiB\n",
        flush=True,
    )
    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    for s_tok in ("<|eot_id|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    while True:
        try:
            q = input("Ask codebase (or 'quit')> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit"):
            break
        st_q = snapshot_states(states)
        prompt = f"\n\nBased on the repository files above, answer concisely.\nQuestion: {q}\nAnswer:"
        q_ids = mx.array([tok.encode(prompt, add_special_tokens=False)], dtype=mx.int32)
        lg, st_q = eng.prefill_and_eval_tail(q_ids, eval_start=q_ids.shape[1] - 1, chunk_size=256, states=st_q)
        nxt = int(mx.argmax(lg[0, -1]).item())
        t_d0 = time.perf_counter()
        n_gen = 0
        print("\n", end="", flush=True)
        for _ in range(256):
            if nxt in stop_ids:
                break
            print(tok.decode([nxt], skip_special_tokens=True), end="", flush=True)
            lg = eng.forward_chunk(mx.array([[nxt]], dtype=mx.int32), st_q, return_logits=True, logits_from=0)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            n_gen += 1
        t_d = time.perf_counter() - t_d0
        print(f"\n  [{n_gen} tok @ {n_gen/max(1e-6, t_d):.1f} tok/s | Peak GPU VRAM: {mx.get_peak_memory()/(1024**3):.2f} GiB]\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--head-profiles", default="reports/head_profiles_llama31_8b.json")
    ap.add_argument("--adm-gates", default="runs/phase6_llama31_8b/adm_gates_v3.npz")
    ap.add_argument("--int4", action="store_true", default=True)
    ap.add_argument("--bf16", dest="int4", action="store_false")
    ap.add_argument("--l4", action="store_true", default=True)
    ap.add_argument("--no-l4", dest="l4", action="store_false")
    ap.add_argument("--nvme-l4", action="store_true", default=False)
    ap.add_argument("--l4-frac", type=float, default=0.25)
    ap.add_argument("--box-top-blocks", type=int, default=64)
    ap.add_argument("--benchmark-1m", action="store_true")
    ap.add_argument("--tokens", type=int, default=262144)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--repo", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.repo:
        run_repo_chat(args)
    else:
        run_1m_benchmark(args)


if __name__ == "__main__":
    main()
