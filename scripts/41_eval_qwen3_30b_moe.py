"""Phase-8 Frontier 30.5B Sparse MoE Receipt: HorizonKV + NVMe Direct-I/O L4 on Qwen3-30B-A3B-Instruct-2507.

Zero-retraining retrofit of a 30.5B-parameter, 128-expert (3.3B active), 48-layer, 4-KV-head Sparse MoE
with 262,144-token native context:
  1. Isolated real-hardware peak RAM (`mx.get_peak_memory()`), active RAM, OS RSS, prefill tok/s, and
     single-dispatch Metal `int8` FlashDecode speed across 64K, 128K, 256K, and batched 128K B=4 / 256K B=3.
  2. Multi-depth needle retrieval at 64K, 128K, and 256K (262,144 tokens) with NVMe Direct-I/O L4
     (O(1) ~42 MiB GPU KV + <0.5 MiB permanent host RAM).
  3. Strict chunk=1 held-out WikiText-2 prose perplexity at 2.3K and 8K vs full-KV Teacher.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.data_mix import wikitext_documents
from palimpsest.mlx_x0.engine import (
    PalimpsestMLXModel,
    X0Config,
    make_default_layer_params,
)
from palimpsest.mlx_x0.l4_archive import L4Config

_ADJS = ["silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "obsidian", "ivory", "sapphire"]
_NOUNS = ["falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith", "spire", "horizon"]


def _get_rss_mib() -> float:
    return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0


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


def _build_hkv_moe(
    model,
    head_profiles: Path,
    use_l4: bool = False,
    disk_dir: Path | None = None,
    layer_prefill: bool = True,
    l4_frac: float = 0.50,
) -> PalimpsestMLXModel:
    nl = len(model.model.layers)
    a0 = model.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", None) or getattr(model.args, "head_dim", None) or (model.args.hidden_size // nq))
    params = make_default_layer_params(nl, nq, nkv, dh)

    # Budget ~42 MiB flat GPU KV across 48 layers x 4 KV groups (=192 groups total!)
    plan = compile_kv_group_allocation(
        head_profiles, None, n_kv=nkv, total_group_slots=56000,
        ret_weight=1.0, min_k=48, max_k=4096, power=1.3,
    )
    k_hh = [[160] * nkv for _ in range(nl)]
    l4_cfg = (
        L4Config(
            enabled=True, top_tokens=256, k_per_query=32, expand_lo=-1, expand_hi=4,
            top_group_frac=l4_frac, refresh_interval=32, layer_prefill=layer_prefill,
            disk_dir=disk_dir, box_block_size=16, box_top_blocks=64,
        )
        if use_l4
        else None
    )
    cfg = X0Config(
        [48] * nl, plan["k_per_group"], k_hh, sink=16, w_med=256, decode_slack=16,
        hh_decay=0.98, hh_agg="mean", nov_mode="none", ep_score_mode="nov_only",
        span_pool_k=1, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=True,
        l4_cfg=l4_cfg,
    )
    return PalimpsestMLXModel(model, params, cfg)


def run_mem_worker(mode: str, model_id: str, head_profiles: str, T: int, B: int, dec_steps: int) -> dict:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()
    nl = len(model.model.layers)
    a0 = model.model.layers[0].self_attn
    nq, nkv = a0.n_heads, a0.n_kv_heads
    dh = int(getattr(a0, "head_dim", None) or getattr(model.args, "head_dim", None) or (model.args.hidden_size // nq))

    rng = np.random.default_rng(123)
    vocab = int(getattr(model.args, "vocab_size", 151936))
    seq = mx.array(rng.integers(100, min(vocab - 100, 30000), size=(1, T), dtype=np.int32))

    if mode == "teacher":
        mx.reset_peak_memory()
        caches = []
        t0 = time.perf_counter()
        for _ in range(B):
            c = make_prompt_cache(model)
            for layer_c in c:
                layer_c.step = T + dec_steps + 16
            for c0 in range(0, T, 2048):
                lg = model(seq[:, c0 : min(c0 + 2048, T)], cache=c)
                mx.eval(lg)
            caches.append(c)
        t_pre = time.perf_counter() - t0
        kv_bytes = sum(lc.state[0].nbytes + lc.state[1].nbytes for c in caches for lc in c)
        # Steady-state decode speed (B=1 session, matching standard interactive decode!)
        c0_dec = caches[0]
        tok_in = mx.array([[42]], dtype=mx.int32)
        for _ in range(3):
            mx.eval(model(tok_in, cache=c0_dec))
        td0 = time.perf_counter()
        for _ in range(dec_steps):
            lg = model(tok_in, cache=c0_dec)
            mx.eval(lg)
        t_dec = time.perf_counter() - td0
        peak_mib = mx.get_peak_memory() / (1024**2)
        act_mib = mx.get_active_memory() / (1024**2)
        rss_mib = _get_rss_mib()
        return {
            "mode": mode, "T": T, "B": B,
            "peak_mib": round(peak_mib, 1), "active_mib": round(act_mib, 1),
            "rss_mib": round(rss_mib, 1),
            "kv_mib": round(kv_bytes / (1024**2), 2),
            "prefill_tok_s": round((T * B) / t_pre, 1),
            "decode_tok_s": round(dec_steps / t_dec, 1),
        }

    # HKV O(1) mode
    eng = _build_hkv_moe(model, Path(head_profiles), use_l4=False)
    mx.reset_peak_memory()
    sessions = []
    t0 = time.perf_counter()
    for _ in range(B):
        st = eng.init_states()
        for c0 in range(0, T, 512):
            eng.forward_chunk(seq[:, c0 : min(c0 + 512, T)], st, return_logits=False)
            ev = []
            for s in st:
                ev.extend(s.eval_tensors())
            mx.eval(*ev)
        sessions.append(st)
    t_pre = time.perf_counter() - t0
    kv_bytes = sum(eng.total_state_bytes(st) for st in sessions)

    st0 = sessions[0]
    tok_in = mx.array([[42]], dtype=mx.int32)
    for _ in range(3):
        lg = eng.forward_chunk(tok_in, st0, return_logits=True, logits_from=0)
        mx.eval(lg)
    td0 = time.perf_counter()
    for _ in range(dec_steps):
        lg = eng.forward_chunk(tok_in, st0, return_logits=True, logits_from=0)
        mx.eval(lg)
    t_dec = time.perf_counter() - td0
    peak_mib = mx.get_peak_memory() / (1024**2)
    act_mib = mx.get_active_memory() / (1024**2)
    rss_mib = _get_rss_mib()
    return {
        "mode": mode, "T": T, "B": B,
        "peak_mib": round(peak_mib, 1), "active_mib": round(act_mib, 1),
        "rss_mib": round(rss_mib, 1),
        "kv_mib": round(kv_bytes / (1024**2), 2),
        "prefill_tok_s": round((T * B) / t_pre, 1),
        "decode_tok_s": round(dec_steps / t_dec, 1),
    }


def _snapshot(states):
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


def run_recall_and_prose(model_id: str, head_profiles: str) -> dict:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    stop_ids = _stop_ids(tok)
    docs = wikitext_documents()
    rng = random.Random(2026)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]

    # 1. Strict chunk=1 held-out prose PPL at 2.3K and 8K
    prose_toks: list[int] = []
    for d in enc_docs:
        prose_toks.extend(d)
        if len(prose_toks) >= 9000:
            break
    prose_res = {}
    eng_o1 = _build_hkv_moe(model, Path(head_profiles), use_l4=False)
    for t_len in [2304, 8192]:
        eval_n = 512
        seq = mx.array([prose_toks[:t_len]], dtype=mx.int32)
        eval_start = t_len - eval_n - 1
        # Teacher exact NLL
        c = make_prompt_cache(model)
        for lc in c:
            lc.step = t_len + 16
        for c0 in range(0, eval_start, 1024):
            mx.eval(model(seq[:, c0 : min(c0 + 1024, eval_start)], cache=c))
        t_lgs = []
        for p in range(eval_start, t_len - 1):
            lg = model(seq[:, p : p + 1], cache=c).astype(mx.float32)
            mx.eval(lg)
            t_lgs.append(lg[0, 0])
        t_logits = mx.stack(t_lgs, axis=0)
        targets = seq[0, eval_start + 1 : t_len]
        t_lse = mx.logsumexp(t_logits, axis=-1)
        t_nll = float(mx.mean(t_lse - mx.take_along_axis(t_logits, targets[:, None], axis=-1)[:, 0]).item())
        del c
        mx.clear_cache()

        # HKV strict chunk=1 NLL
        h_logits, _ = eng_o1.eval_decode_tail(seq, eval_start=eval_start, prefill_chunk=512)
        h_l = h_logits[0, :-1].astype(mx.float32)
        h_lse = mx.logsumexp(h_l, axis=-1)
        h_nll = float(mx.mean(h_lse - mx.take_along_axis(h_l, targets[:, None], axis=-1)[:, 0]).item())
        t_ppl, h_ppl = float(np.exp(t_nll)), float(np.exp(h_nll))
        dpct = 100.0 * (h_ppl / t_ppl - 1.0)
        prose_res[f"{t_len}"] = {
            "teacher_ppl": round(t_ppl, 3), "hkv_ppl": round(h_ppl, 3), "delta_ppl_pct": round(dpct, 2),
        }
        print(f"  [MoE Prose T={t_len}] Teacher PPL={t_ppl:.3f} | HKV PPL={h_ppl:.3f} ({dpct:+.2f}%)", flush=True)

    # 2. Multi-depth NIAH & dense multi-fact recall at 64K, 128K, and 256K (262,144 native!) with NVMe L4
    recall_res = {}
    for ctx_len, n_needles, n_probes, use_layer_pre in [
        (65536, 50, 10, True),
        (131072, 10, 10, True),
        (262144, 8, 8, False),   # 256K streaming O(T) + NVMe L4!
    ]:
        body: list[int] = []
        di = 0
        while len(body) < ctx_len + 256:
            body.extend(enc_docs[di % len(enc_docs)])
            di += 1
        body = body[:ctx_len]
        margin = 128
        span = ctx_len - 2 * margin
        needles = []
        for i in range(n_needles):
            k = f"{_ADJS[i % len(_ADJS)]}-{_NOUNS[(i // len(_ADJS) + i) % len(_NOUNS)]}-{201 + i}"
            v = str(rng.randint(1000000, 9999999))
            fact = f"\n\nRecord #{i + 1}: The vault passkey for {k} is {v}.\n\n"
            ft = tok.encode(fact, add_special_tokens=False)
            depth = (i + 0.5) / n_needles
            pos = max(margin, min(ctx_len - margin - len(ft), margin + int(span * depth)))
            body[pos : pos + len(ft)] = ft
            needles.append((k, v, round(depth, 3)))
        step = max(1, n_needles // n_probes)
        probes = needles[::step][:n_probes]

        with tempfile.TemporaryDirectory(prefix="hkv_moe_nvme_") as td:
            eng = _build_hkv_moe(
                model, Path(head_profiles), use_l4=True,
                disk_dir=Path(td), layer_prefill=use_layer_pre, l4_frac=0.50,
            )
            doc_ids = mx.array([body], dtype=mx.int32)
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            if use_layer_pre:
                states = eng.prefill_layerwise_l4(doc_ids)
            else:
                states = eng.init_states()
                for c0 in range(0, ctx_len, 512):
                    eng.forward_chunk(doc_ids[:, c0 : min(c0 + 512, ctx_len)], states, return_logits=False)
                    ev = []
                    for s in states:
                        ev.extend(s.eval_tensors())
                    mx.eval(*ev)
            t_pre = time.perf_counter() - t0
            gpu_mib = eng.total_state_bytes(states) / (1024**2)
            host_mib = eng.total_l4_host_bytes(states) / (1024**2)
            disk_mib = eng.total_l4_disk_bytes(states) / (1024**2)
            peak_mib = mx.get_peak_memory() / (1024**2)
            rss_mib = _get_rss_mib()

            l4_lens = [[a.n_tok if a is not None else 0 for a in st.l4_archives] for st in states]
            hits = 0
            dec_toks, dec_s = 0, 0.0
            for k, v, _ in probes:
                st_q = _snapshot(states)
                q_txt = f"\n\nQuestion: What is the vault passkey for {k}?\nAnswer: The vault passkey for {k} is"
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
                ok = v in pred
                if ok:
                    hits += 1
                print(f"    [{'HIT ' if ok else 'MISS'}] key={k:22s} exp={v} got={pred[:36]!r}", flush=True)
            eng.close_l4(states)
            del states
            mx.clear_cache()

            rec_pct = round(100.0 * hits / len(probes), 1)
            dec_tps = round(dec_toks / max(dec_s, 1e-6), 1)
            recall_res[f"{ctx_len}_N{n_needles}"] = {
                "context_len": ctx_len, "n_needles": n_needles, "n_probes": len(probes),
                "prefill_mode": "layerwise_flash" if use_layer_pre else "streaming_o1",
                "recall_pct": rec_pct, "hits": hits,
                "gpu_kv_mib": round(gpu_mib, 2), "l4_host_mib": round(host_mib, 3),
                "l4_nvme_mib": round(disk_mib, 1), "peak_gpu_mib": round(peak_mib, 1),
                "process_rss_mib": round(rss_mib, 1),
                "prefill_tok_s": round(ctx_len / t_pre, 1), "decode_tok_s": dec_tps,
            }
            print(
                f"  [MoE NVMe-L4 T={ctx_len:,} N={n_needles}] recall={rec_pct:5.1f}% ({hits}/{len(probes)}) | "
                f"GPU_KV={gpu_mib:5.1f}MiB | L4_host={host_mib:.3f}MiB | NVMe={disk_mib:6.1f}MiB | "
                f"pre={ctx_len/t_pre:6.1f} t/s | dec={dec_tps:5.1f} t/s",
                flush=True,
            )

    return {"prose_strict_chunk1": prose_res, "recall_nvme_l4": recall_res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit")
    ap.add_argument("--head-profiles", default="reports/head_profiles_qwen3_30b_moe.json")
    ap.add_argument("--out", default="reports/phase8_qwen3_30b_moe_receipt.json")
    ap.add_argument("--worker", choices=["teacher", "hkv"], default=None)
    ap.add_argument("--T", type=int, default=65536)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--dec-steps", type=int, default=48)
    args = ap.parse_args()

    if args.worker:
        res = run_mem_worker(args.worker, args.model, args.head_profiles, args.T, args.B, args.dec_steps)
        print("WORKER_JSON:" + json.dumps(res), flush=True)
        return

    print(f"\n=== PHASE-8 FRONTIER 30.5B SPARSE MoE RECEIPT: {args.model} ===", flush=True)
    mem_results = []
    # Isolated subprocesses for exact mx.get_peak_memory() & FlashDecode speed
    configs = [
        ("teacher", 65536, 1),
        ("hkv", 65536, 1),
        ("teacher", 131072, 1),
        ("hkv", 131072, 1),
        ("teacher", 262144, 1),
        ("hkv", 262144, 1),
        ("teacher", 131072, 4),
        ("hkv", 131072, 4),
    ]
    for mode, T, B in configs:
        cmd = [
            sys.executable, __file__,
            "--model", args.model, "--head-profiles", args.head_profiles,
            "--worker", mode, "--T", str(T), "--B", str(B),
        ]
        env = dict(os.environ, PYTHONPATH=".")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  [WARN] {mode} T={T} B={B} failed: {proc.stderr[-300:]}", flush=True)
            continue
        for line in proc.stdout.splitlines():
            if line.startswith("WORKER_JSON:"):
                r = json.loads(line[len("WORKER_JSON:"):])
                mem_results.append(r)
                print(
                    f"  [{mode:7s} T={T:6d} B={B}] peak={r['peak_mib']:7.1f}MiB | active={r['active_mib']:7.1f}MiB | "
                    f"KV={r['kv_mib']:8.2f}MiB | pre={r['prefill_tok_s']:6.1f} t/s | dec={r['decode_tok_s']:5.1f} t/s",
                    flush=True,
                )

    qual = run_recall_and_prose(args.model, args.head_profiles)
    payload = {
        "model": args.model,
        "architecture": "Qwen3-30B-A3B-Instruct-2507 (30.5B total, 128 experts, 3.3B active, 48L, 32Q/4KV, 256K native)",
        "isolated_hardware_memory_and_speed": mem_results,
        **qual,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Phase-8 30B Sparse MoE receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
