"""Phase-9 DeepSeek MLA Live Hardware Receipt: HorizonKV NVMe Direct-I/O L4 on DeepSeek-Coder-V2-Lite-Instruct.

Stock mlx-lm expands DeepSeek MLA's `kv_b_proj` and pins 16-head expanded K/V in GPU VRAM
(27 layers x 16 heads x (192 + 128) x 2B = 276 KiB/tok -> 17.3 GiB at 64K, 34.6 GiB at 128K!).

HorizonKV (`horizonkv.attach(model)`) stores ONLY the compressed MLA latent `(c_KV: 512, k_pe: 64)`
in `O(1)` GPU L0/L1_hot (~16 MiB total across all 27 layers) + Darwin `F_NOCACHE` NVMe Direct-I/O
`B=16` exact Min-Max Box-Bound `int8` blocks (`0.000 MiB` permanent host RAM), using exact
matrix-absorbed latent scoring (`q_nope @ W_UK @ c_KV^T + q_pe @ k_pe^T`)!
"""

from __future__ import annotations

import argparse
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
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

import horizonkv
from palimpsest.data_mix import wikitext_documents

_ADJS = ["silver", "crimson", "emerald", "golden", "frost", "shadow", "crystal", "obsidian", "ivory", "sapphire"]
_NOUNS = ["falcon", "prism", "voyager", "summit", "canyon", "comet", "nexus", "monolith", "spire", "horizon"]


def _get_rss_mib() -> float:
    return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0


def _stock_kv_mib(caches) -> float:
    tot = 0
    for c in caches:
        if hasattr(c, "nbytes"):
            tot += int(c.nbytes)
        elif hasattr(c, "state"):
            for x in c.state:
                if hasattr(x, "nbytes"):
                    tot += int(x.nbytes)
    return tot / (1024**2)


def run_worker(mode: str, model_id: str, T: int, B: int, dec_steps: int) -> dict:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    mx.clear_cache()

    rng = np.random.default_rng(77)
    vocab = int(getattr(model.args, "vocab_size", 102400))
    seq = mx.array(rng.integers(100, min(vocab - 100, 30000), size=(1, T), dtype=np.int32))

    if mode == "stock":
        mx.reset_peak_memory()
        sessions = []
        t0 = time.perf_counter()
        for _ in range(B):
            c = make_prompt_cache(model)
            for c0 in range(0, T, 512):
                lg = model(seq[:, c0 : min(c0 + 512, T)], cache=c)
                mx.eval(lg)
            sessions.append(c)
        t_pre = time.perf_counter() - t0
        kv_mib = sum(_stock_kv_mib(c) for c in sessions)
        c0_dec = sessions[0]
        tok_in = mx.array([[42]], dtype=mx.int32)
        for _ in range(3):
            mx.eval(model(tok_in, cache=c0_dec))
        td0 = time.perf_counter()
        for _ in range(dec_steps):
            lg = model(tok_in, cache=c0_dec)
            mx.eval(lg)
        t_dec = time.perf_counter() - td0
        return {
            "mode": "stock_mla", "T": T, "B": B,
            "peak_gpu_mib": round(mx.get_peak_memory() / (1024**2), 1),
            "active_gpu_mib": round(mx.get_active_memory() / (1024**2), 1),
            "process_rss_mib": round(_get_rss_mib(), 1),
            "gpu_kv_mib": round(kv_mib, 2),
            "l4_host_mib": 0.0, "l4_nvme_mib": 0.0,
            "prefill_tok_s": round((T * B) / t_pre, 1),
            "decode_tok_s": round(dec_steps / t_dec, 1),
        }

    with tempfile.TemporaryDirectory(prefix="hkv_mla_mem_") as td:
        horizonkv.attach(model, nvme_dir=td, hot_window=512, refresh_interval=32)
        mx.reset_peak_memory()
        sessions = []
        t0 = time.perf_counter()
        for bi in range(B):
            # Unique per-session subdir via attach override or direct make_mla_horizonkv_cache
            from horizonkv.mla import make_mla_horizonkv_cache
            c = make_mla_horizonkv_cache(model, disk_dir=Path(td) / f"s{bi}", hot_window=512, refresh_interval=32)
            for c0 in range(0, T, 512):
                lg = model(seq[:, c0 : min(c0 + 512, T)], cache=c)
                mx.eval(lg)
                if (c0 // 512) % 16 == 15:
                    mx.clear_cache()
            sessions.append(c)
        t_pre = time.perf_counter() - t0
        eff_steps = max(dec_steps, 40 * B)
        tok_in = mx.array([[42]], dtype=mx.int32)
        for c_s in sessions:
            mx.eval(model(tok_in, cache=c_s))
        td0 = time.perf_counter()
        for step_i in range(eff_steps):
            lg = model(tok_in, cache=sessions[step_i % B])
            mx.eval(lg)
        t_dec = time.perf_counter() - td0
        st_all = [horizonkv.cache_stats(c) for c in sessions]
        kv_mib = sum(s["gpu_kv_mib"] for s in st_all)
        hot_mib = sum(s.get("hot_kv_mib", s["gpu_kv_mib"]) for s in st_all)
        ws_mib = sum(s.get("working_set_kv_mib", 0.0) for s in st_all)
        host_mib = sum(s["l4_host_mib"] for s in st_all)
        nvme_mib = sum(s["l4_nvme_mib"] for s in st_all)
        out = {
            "mode": "horizonkv_mla_nvme", "T": T, "B": B, "dec_steps": eff_steps,
            "peak_gpu_mib": round(mx.get_peak_memory() / (1024**2), 1),
            "active_gpu_mib": round(mx.get_active_memory() / (1024**2), 1),
            "process_rss_mib": round(_get_rss_mib(), 1),
            "hot_kv_mib": round(hot_mib, 2),
            "working_set_kv_mib": round(ws_mib, 2),
            "gpu_kv_mib": round(kv_mib, 2),
            "l4_host_mib": round(host_mib, 4),
            "l4_nvme_mib": round(nvme_mib, 1),
            "prefill_tok_s": round((T * B) / t_pre, 1),
            "decode_tok_s": round(eff_steps / t_dec, 1),
        }
        for c in sessions:
            horizonkv.close_cache(c)
        return out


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
    import hashlib

    root = Path(__file__).resolve().parent.parent
    src_hashes = {}
    for rel in ("horizonkv/mla.py", "horizonkv/attach.py", "scripts/43_eval_deepseek_mla.py"):
        fp = root / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": sha or "unknown",
        "git_dirty": dirty,
        "source_sha256": src_hashes,
        "argv": list(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": mlx_lm_ver,
        "numpy": np.__version__,
    }


def _build_recall_corpora(tok, ctx_lens: list[int], n_needles: int = 8, seed: int = 2026) -> dict[int, tuple[list[int], list[tuple[str, str, float]]]]:
    """Build deterministic shared WikiText + passkey corpora so Stock and HorizonKV probe identical inputs."""
    docs = wikitext_documents()
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]
    corpora: dict[int, tuple[list[int], list[tuple[str, str, float]]]] = {}
    for T in ctx_lens:
        body: list[int] = []
        if getattr(tok, "bos_token_id", None) is not None:
            body.append(int(tok.bos_token_id))
        di = 0
        while len(body) < T + 256:
            body.extend(enc_docs[di % len(enc_docs)])
            di += 1
        body = body[:T]
        margin = 128
        span = T - 2 * margin
        needles: list[tuple[str, str, float]] = []
        for i in range(n_needles):
            k = f"{_ADJS[i % len(_ADJS)]}-{_NOUNS[i % len(_NOUNS)]}-{301 + i}"
            v = str(rng.randint(1000000, 9999999))
            ft = tok.encode(f"\n\nRecord #{i + 1}: The passkey for {k} is {v}.\n\n", add_special_tokens=False)
            depth = (i + 0.5) / n_needles
            pos = max(margin, min(T - margin - len(ft), margin + int(span * depth)))
            body[pos : pos + len(ft)] = ft
            needles.append((k, v, round(depth, 3)))
        corpora[T] = (body, needles)
    return corpora


def _stop_ids_for_tokenizer(tok) -> set[int]:
    stop_ids: set[int] = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(int(x) for x in tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))
    return stop_ids


def run_stock_recall_test(
    model,
    tok,
    corpora: dict[int, tuple[list[int], list[tuple[str, str, float]]]],
) -> dict:
    """Measure unpatched Stock mlx-lm MLA recall + per-probe predictions on the exact same needles."""
    stop_ids = _stop_ids_for_tokenizer(tok)
    results: dict[str, dict] = {}
    for T, (body, needles) in corpora.items():
        seq = mx.array([body], dtype=mx.int32)
        caches = make_prompt_cache(model)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        for c0 in range(0, T, 1024):
            lg = model(seq[:, c0 : min(c0 + 1024, T)], cache=caches)
            mx.eval(lg)
        t_pre = time.perf_counter() - t0
        kv_mib = _stock_kv_mib(caches)
        peak_mib = mx.get_peak_memory() / (1024**2)

        hits = 0
        probes_out: list[dict] = []
        for k, v, depth in needles:
            for c in caches:
                if hasattr(c, "trim") and c.offset > T:
                    c.trim(c.offset - T)
                else:
                    c.offset = T
            q_txt = f"\n\nQuestion: What is the passkey for {k}?\nAnswer: The passkey for {k} is"
            q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
            lg = model(q_ids, cache=caches)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out = [nxt]
            for _ in range(15):
                if nxt in stop_ids:
                    break
                lg = model(mx.array([[nxt]], dtype=mx.int32), cache=caches)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out.append(nxt)
            pred = tok.decode(out, skip_special_tokens=True).strip()
            ok = v in pred
            hits += int(ok)
            probes_out.append({"depth": depth, "key": k, "expected": v, "pred": pred[:64], "hit": ok})
            print(f"    [STOCK MLA T={T} {'HIT ' if ok else 'MISS'}] depth={depth:.2f} key={k:22s} exp={v} got={pred[:32]!r}", flush=True)

        del caches
        mx.clear_cache()
        results[str(T)] = {
            "tokens": T,
            "hits": hits,
            "total_probes": len(needles),
            "recall_pct": round(100.0 * hits / len(needles), 1),
            "gpu_kv_mib": round(kv_mib, 2),
            "peak_gpu_mib": round(peak_mib, 1),
            "prefill_tok_s": round(T / t_pre, 1),
            "probes": probes_out,
        }
        print(
            f"  [Stock MLA Recall T={T:,}] {hits}/{len(needles)} ({results[str(T)]['recall_pct']}%) | "
            f"GPU_KV={kv_mib:.1f}MiB | pre={T/t_pre:.1f} t/s",
            flush=True,
        )
    return results


def run_recall_test(model_id: str, ctx_lens: list[int]) -> tuple[dict, dict]:
    model, tok = load(model_id)
    mx.eval(model.parameters())
    stop_ids = _stop_ids_for_tokenizer(tok)
    corpora = _build_recall_corpora(tok, ctx_lens)

    # 1. Measure genuine Stock baseline recall BEFORE patching model with HorizonKV!
    stock_results = run_stock_recall_test(model, tok, corpora)

    # 2. Patch model with HorizonKV NVMe L4 and evaluate on the exact same corpora!
    with tempfile.TemporaryDirectory(prefix="hkv_mla_rec_") as td:
        horizonkv.attach(model, nvme_dir=td, hot_window=512, refresh_interval=32)
        results = {}
        for T in ctx_lens:
            body, needles = corpora[T]
            from horizonkv.mla import make_mla_horizonkv_cache, prefill_mla_layerwise_l4
            caches = make_mla_horizonkv_cache(
                model, disk_dir=Path(td) / f"T{T}", hot_window=512, refresh_interval=16,
                box_top_blocks=128, top_tokens=512, k_per_query=32,
            )
            seq = mx.array([body], dtype=mx.int32)
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            prefill_mla_layerwise_l4(model, seq, caches, q_chunk=1024)
            t_pre = time.perf_counter() - t0
            st = horizonkv.cache_stats(caches)
            peak_mib = mx.get_peak_memory() / (1024**2)

            # Probe all 8 planted needles using exact rollback!
            saved_state = [
                (
                    c.offset,
                    c.hot_start,
                    c.n_sink,
                    c._n_cold,
                    mx.contiguous(c.hot_c),
                    mx.contiguous(c.hot_pe),
                    mx.contiguous(c.hot_pos),
                )
                for c in caches
            ]
            hits = 0
            probes_out: list[dict] = []
            for k, v, depth in needles:
                q_txt = f"\n\nQuestion: What is the passkey for {k}?\nAnswer: The passkey for {k} is"
                q_ids = mx.array([tok.encode(q_txt, add_special_tokens=False)], dtype=mx.int32)
                lg = model(q_ids, cache=caches)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out = [nxt]
                for _ in range(15):
                    if nxt in stop_ids:
                        break
                    lg = model(mx.array([[nxt]], dtype=mx.int32), cache=caches)
                    mx.eval(lg)
                    nxt = int(mx.argmax(lg[0, -1]).item())
                    out.append(nxt)
                pred = tok.decode(out, skip_special_tokens=True).strip()
                ok = v in pred
                hits += int(ok)
                probes_out.append({"depth": depth, "key": k, "expected": v, "pred": pred[:64], "hit": ok})
                print(f"    [MLA T={T} {'HIT ' if ok else 'MISS'}] depth={depth:.2f} key={k:22s} exp={v} got={pred[:32]!r}", flush=True)
                # Restore exact post-prefill state (zero bf16->int8 drift on L1_hot!)
                for ci, c in enumerate(caches):
                    off, hstart, nsink, ncold, hc, hpe, hpos = saved_state[ci]
                    c._truncate_cold(ncold)
                    c.offset = off
                    c.hot_start = hstart
                    c.n_sink = nsink
                    c.hot_c = mx.contiguous(hc)
                    c.hot_pe = mx.contiguous(hpe)
                    c.hot_pos = mx.contiguous(hpos)
                    c._dec_c = None
                    c._dec_pe = None
                    c._dec_age = 0

            # Verify cold NVMe save_session -> close -> load_session resume!
            cold_res = None
            sdir = Path(td) / f"mla_sess_{T}"
            t_sv = time.perf_counter()
            horizonkv.save_session(caches, sdir)
            sv_ms = (time.perf_counter() - t_sv) * 1000.0
            horizonkv.close_cache(caches)
            t_ld = time.perf_counter()
            reloaded = horizonkv.load_session(sdir)
            ld_ms = (time.perf_counter() - t_ld) * 1000.0
            open_st = horizonkv.cache_stats(reloaded)
            ck, cv, cd = needles[len(needles) // 2]  # mid-document needle (~50% depth, not easiest tail!)
            q_c = mx.array([tok.encode(f"\n\nQuestion: What is the passkey for {ck}?\nAnswer: The passkey for {ck} is", add_special_tokens=False)], dtype=mx.int32)
            t_tf = time.perf_counter()
            lg = model(q_c, cache=reloaded)
            mx.eval(lg)
            ttft_ms = (time.perf_counter() - t_tf) * 1000.0
            nxt = int(mx.argmax(lg[0, -1]).item())
            out = [nxt]
            for _ in range(15):
                if nxt in stop_ids:
                    break
                lg = model(mx.array([[nxt]], dtype=mx.int32), cache=reloaded)
                mx.eval(lg)
                nxt = int(mx.argmax(lg[0, -1]).item())
                out.append(nxt)
            cpred = tok.decode(out, skip_special_tokens=True).strip()
            cst = horizonkv.cache_stats(reloaded)
            for rc in reloaded:
                rc._unlink_on_close = True
            horizonkv.close_cache(reloaded)
            cold_res = {
                "tokens_resumed": T,
                "save_ms": round(sv_ms, 1),
                "cold_open_ms": round(ld_ms, 1),
                "cold_ttft_ms": round(ttft_ms, 1),
                "l4_host_mib_after_open": open_st["l4_host_mib"],
                "l4_host_mib_after_decode": cst["l4_host_mib"],
                "active_gpu_kv_mib": cst["gpu_kv_mib"],
                "probe_depth": cd,
                "probe_key": ck,
                "expected": cv,
                "pred": cpred[:64],
                "hit": cv in cpred,
            }
            print(
                f"  [MLA COLD NVMe RESUME T={T:,}] save={sv_ms:.1f}ms | open={ld_ms:.1f}ms | "
                f"cold_TTFT={ttft_ms:.1f}ms | L4_host={cst['l4_host_mib']:.4f}MiB | hit={cold_res['hit']} ({cpred[:20]!r})",
                flush=True,
            )

            results[str(T)] = {
                "tokens": T, "prefill_mode": "layerwise_flash_mla_nvme",
                "recall_pct": round(100.0 * hits / len(needles), 1),
                "hits": hits, "total_probes": len(needles),
                "peak_gpu_mib": round(peak_mib, 1),
                "gpu_kv_mib": st["gpu_kv_mib"],
                "l4_host_mib": st["l4_host_mib"],
                "l4_nvme_mib": st["l4_nvme_mib"],
                "prefill_tok_s": round(T / t_pre, 1),
                "probes": probes_out,
            }
            if cold_res is not None:
                results[str(T)]["cold_session_resume"] = cold_res
            print(f"  [MLA Recall T={T:,}] {hits}/{len(needles)} ({results[str(T)]['recall_pct']}%) | GPU_KV={st['gpu_kv_mib']:.2f}MiB | L4_host={st['l4_host_mib']:.4f}MiB | NVMe={st['l4_nvme_mib']:.1f}MiB | pre={T/t_pre:.1f} t/s", flush=True)
    return results, stock_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx")
    ap.add_argument("--worker", choices=["stock", "hkv"], default=None)
    ap.add_argument("--T", type=int, default=32768)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--dec-steps", type=int, default=48)
    ap.add_argument("--out", default="reports/phase9_deepseek_mla_receipt.json")
    args = ap.parse_args()

    if args.worker:
        r = run_worker(args.worker, args.model, args.T, args.B, args.dec_steps)
        print("WORKER_JSON:" + json.dumps(r), flush=True)
        return

    print(f"\n=== PHASE-9 DEEPSEEK MLA LIVE HARDWARE RECEIPT: {args.model} ===", flush=True)
    mem_rows = []
    for mode, T, B in [
        ("stock", 32768, 1),
        ("hkv", 32768, 1),
        ("stock", 65536, 1),
        ("hkv", 65536, 1),
        ("stock", 131072, 1),
        ("hkv", 131072, 1),
        ("hkv", 131072, 4),
    ]:
        cmd = [sys.executable, __file__, "--model", args.model, "--worker", mode, "--T", str(T), "--B", str(B)]
        proc = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH="."), capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  [WARN] {mode} T={T} B={B} failed: {proc.stderr[-300:]}", flush=True)
            continue
        for line in proc.stdout.splitlines():
            if line.startswith("WORKER_JSON:"):
                r = json.loads(line[len("WORKER_JSON:"):])
                mem_rows.append(r)
                print(
                    f"  [{r['mode']:18s} T={T:6d} B={B}] peak={r['peak_gpu_mib']:7.1f}MiB | "
                    f"GPU_KV={r['gpu_kv_mib']:8.2f}MiB | L4_host={r['l4_host_mib']:.4f}MiB | "
                    f"NVMe={r['l4_nvme_mib']:6.1f}MiB | pre={r['prefill_tok_s']:6.1f} t/s | dec={r['decode_tok_s']:5.1f} t/s",
                    flush=True,
                )

    rec, stock_rec = run_recall_test(args.model, [16384, 65536])
    payload = {
        "model": args.model,
        "architecture": "DeepSeek-Coder-V2-Lite (16B / 64 experts / 2.4B active, 27L MLA kv_lora_rank=512 + k_pe=64, 128K native)",
        "provenance": _collect_provenance(),
        "isolated_hardware_memory_and_speed": mem_rows,
        "recall_nvme_l4": rec,
        "stock_baseline_recall": stock_rec,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"Saved DeepSeek MLA receipt to {args.out}", flush=True)


if __name__ == "__main__":
    main()
