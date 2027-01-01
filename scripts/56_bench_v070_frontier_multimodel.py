#!/usr/bin/env python3
"""HorizonKV v0.7.0 Multi-Architecture Real-Weights Frontier Benchmark & Receipt Generator.

Evaluates HorizonKV v0.7.0 LIVE end-to-end (`horizonkv.attach` + `horizonkv.prefill` +
`wrap_hf_deepseek_mla`) across ALL FOUR attention families on 100% unique non-repeating
dense Python + Zig source code from this repository (zero corpus wrap-around):

  1. Real Absorbed MLA: `mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`
     (27 layers, kv_lora_rank=512, qk_rope_head_dim=64, T=16,384, 32 unseen eval tokens):
     compares Stock Full KV vs live NVMe `int8` Drop, `int8` Zero-Drop Latent Residual
     (0 B extra value storage!), `wht4` + Latent Residual (3.89x vs fp16 `.mla.blk`),
     `wht3` + Latent Residual (5.14x vs fp16 `.mla.blk`), and `wht4` with Gibbs
     Variational Calibration (`refresh_interval=16`).
  2. Real Dense 32-Head MHA (non-pow2 head_dim=96): `mlx-community/Phi-3.5-mini-instruct-4bit`
     (32 layers x 32 KV heads = 1,024 live NVMe KV groups, T=8,192, 32 unseen eval tokens):
     compares Stock Full KV vs live NVMe `int8` Drop, `int8` Value Residual,
     `wht4` + Value Residual (chunked `96=64+32` WHT, 3.69x vs fp16 `.blk`), and
     `wht3` + Value Residual (4.80x vs fp16 `.blk`).
  3. Real GQA (head_dim=128): `mlx-community/Qwen2.5-7B-Instruct-1M-4bit`
     (28 layers x 4 KV heads, T=8,192, 32 unseen eval tokens):
     compares Stock Full KV vs live NVMe `int8` Drop, `int8` Value Residual,
     `wht4` + Value Residual (3.76x vs fp16 `.blk`), and `wht3` + Value Residual
     (4.92x vs fp16 `.blk`).
  4. PyTorch/MPS DeepSeek-V3 MLA (`TorchHorizonMLACache` + `wrap_hf_deepseek_mla`):
     measures exact per-layer DeepSeek-V3 (`d_c=512, d_pe=64`) NVMe storage, 8/8 needle
     recall, and `validate_session_handoff` across `int8`, `wht4`, and `wht3` (with exact
     60L x 1M DeepSeek-V3 cold archive sizing), plus live 8-layer `DeepseekV3ForCausalLM`
     logit parity on MPS/CPU and Theorem 2b tightened bound verification.

Supports `--dry-run` for fast CPU-only CI validation without model weights.
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import horizonkv
from horizonkv.eps_attention import certified_eps_exact_attention, pack_moment_boxes
from horizonkv.handoff import validate_session_handoff
from horizonkv.native import native_info


def _public_native_info() -> dict[str, Any]:
    """Return native Zig capability summary without local filesystem paths."""
    return {k: v for k, v in native_info().items() if k != "path"}


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def _file_sha16(rel: str) -> str:
    p = REPO_ROOT / rel
    if not p.is_file():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _load_repo_code_corpus() -> tuple[str, int]:
    paths = sorted(
        set(
            glob.glob(str(REPO_ROOT / "horizonkv" / "*.py"))
            + glob.glob(str(REPO_ROOT / "horizonkv" / "_native" / "*.zig"))
            + glob.glob(str(REPO_ROOT / "palimpsest" / "**" / "*.py"), recursive=True)
            + glob.glob(str(REPO_ROOT / "tests" / "*.py"))
            + glob.glob(str(REPO_ROOT / "scripts" / "*.py"))
        )
    )
    chunks = []
    for p in paths:
        rel = Path(p).relative_to(REPO_ROOT)
        chunks.append(f"# FILE: {rel}\n" + Path(p).read_text(encoding="utf-8", errors="ignore"))
    return "\n\n".join(chunks), len(paths)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - float(x.max())
    e = np.exp(x)
    return e / max(float(e.sum()), 1e-300)


def _eval_logits_metrics(
    lg_list: list[np.ndarray],
    ref_list: list[np.ndarray],
    target_ids: list[int],
) -> dict[str, Any]:
    cos_l, kl_l, mae_l, maxd_l, nll_l, ref_nll_l = [], [], [], [], [], []
    top1_hits = 0
    for lg, ref, tgt in zip(lg_list, ref_list, target_ids):
        p_ref = _softmax_np(ref)
        p_hat = _softmax_np(lg)
        cos = float(
            np.dot(lg.astype(np.float64), ref.astype(np.float64))
            / max(float(np.linalg.norm(lg.astype(np.float64)) * np.linalg.norm(ref.astype(np.float64))), 1e-12)
        )
        kl = float(np.sum(p_ref * np.log(np.maximum(p_ref, 1e-30) / np.maximum(p_hat, 1e-30))))
        mae = float(np.mean(np.abs(lg - ref)))
        maxd = float(np.max(np.abs(lg - ref)))
        nll = float(-math.log(max(float(p_hat[tgt]), 1e-30)))
        ref_nll = float(-math.log(max(float(p_ref[tgt]), 1e-30)))
        cos_l.append(cos)
        kl_l.append(kl)
        mae_l.append(mae)
        maxd_l.append(maxd)
        nll_l.append(nll)
        ref_nll_l.append(ref_nll)
        if int(np.argmax(lg)) == int(np.argmax(ref)):
            top1_hits += 1
    mean_nll = float(np.mean(nll_l))
    ref_mean_nll = float(np.mean(ref_nll_l))
    return {
        "n_tokens": len(lg_list),
        "mean_logit_cosine": round(float(np.mean(cos_l)), 6),
        "min_logit_cosine": round(float(np.min(cos_l)), 6),
        "mean_kl_divergence": round(float(np.mean(kl_l)), 6),
        "mean_logit_mae": round(float(np.mean(mae_l)), 5),
        "max_logit_diff": round(float(np.max(maxd_l)), 5),
        "top1_match_vs_stock": f"{top1_hits}/{len(lg_list)}",
        "top1_match_count": top1_hits,
        "ppl": round(float(math.exp(mean_nll)), 4),
        "stock_ppl": round(float(math.exp(ref_mean_nll)), 4),
        "delta_ppl": round(float(math.exp(mean_nll) - math.exp(ref_mean_nll)), 4),
    }


def _run_theorem2b_check() -> dict[str, Any]:
    rng = np.random.default_rng(7070)
    B, nb, dim = 16, 64, 128
    scale = 1.0 / math.sqrt(dim)
    mu_k = rng.normal(0.0, 5.0, size=(dim,)).astype(np.float32)
    k_raw = mu_k[None, None, :] + rng.normal(0.0, 0.35, size=(nb, B, dim)).astype(np.float32)
    v_raw = rng.normal(0.0, 0.8, size=(nb, B, dim)).astype(np.float32)
    k_c = k_raw - mu_k[None, None, :]
    boxes = pack_moment_boxes(k_c, v_raw)
    k_hot = k_c[-2:].reshape(-1, dim)
    v_hot = v_raw[-2:].reshape(-1, dim)
    k_all = np.concatenate([k_c.reshape(-1, dim), k_hot], axis=0)
    v_all = np.concatenate([v_raw.reshape(-1, dim), v_hot], axis=0)

    def _fetch(bi: int) -> tuple[np.ndarray, np.ndarray]:
        return k_c[bi], v_raw[bi]

    n_trials = 24
    holds = 0
    actuals, certs = [], []
    for _ in range(n_trials):
        q = rng.normal(0.0, 0.7, size=(dim,)).astype(np.float32)
        sc = (k_all.astype(np.float64) @ q.astype(np.float64)) * scale
        sc -= sc.max()
        p = np.exp(sc)
        p /= p.sum()
        exact_o = (p @ v_all.astype(np.float64)).astype(np.float32)
        res = certified_eps_exact_attention(
            q, boxes, _fetch, attn_scale=scale, hot_k=k_hot, hot_v=v_hot,
            eps_out=0.05, min_blocks=2, max_blocks=8, use_value_residual=True,
        )
        act = float(np.linalg.norm(res.output.astype(np.float64) - exact_o.astype(np.float64)))
        if act <= res.certified_l2_bound + 1e-4:
            holds += 1
        actuals.append(act)
        certs.append(res.certified_l2_bound)
    return {
        "trials": n_trials,
        "theorem2b_holds": holds,
        "violation_rate": round(1.0 - holds / n_trials, 6),
        "mean_actual_l2": round(float(np.mean(actuals)), 6),
        "mean_certified_l2_bound": round(float(np.mean(certs)), 4),
        "max_certified_l2_bound": round(float(np.max(certs)), 4),
    }


def _run_torch_deepseek_v3_arm(t_scale_tokens: int = 16384, dry_run: bool = False) -> dict[str, Any]:
    """Measure real PyTorch DeepSeek-V3 (d_c=512, d_pe=64) NVMe footprint + 8/8 needle recall + MPS/CPU model parity."""
    import torch
    import transformers
    from horizonkv.torch_mla import TorchHorizonMLACache, TorchHorizonMLASession, wrap_hf_deepseek_mla

    d_c, d_pe = 512, 64
    B = 16
    n_tok = 1024 if dry_run else int(t_scale_tokens)
    sink, hot_window = 16, 512
    rng = np.random.default_rng(7071)
    mu_c = rng.normal(0.0, 2.5, size=(d_c,)).astype(np.float32)
    c_all = (mu_c[None, :] + rng.normal(0.0, 0.45, size=(n_tok, d_c))).astype(np.float32)
    pe_all = rng.normal(0.0, 0.35, size=(n_tok, d_pe)).astype(np.float32)

    # Plant 8 needles spread across the cold archive [sink, n_tok - hot_window)
    n_cold_exp = max(0, n_tok - sink - hot_window)
    needle_positions = [
        sink + int((i + 0.5) * n_cold_exp / 8.0) for i in range(8)
    ]
    needles_c = [mu_c + rng.normal(0.0, 2.2, size=(d_c,)).astype(np.float32) for _ in range(8)]
    needles_pe = [rng.normal(0.0, 2.2, size=(d_pe,)).astype(np.float32) for _ in range(8)]
    for pos_i, nc, np_ in zip(needle_positions, needles_c, needles_pe):
        c_all[pos_i] = nc
        pe_all[pos_i] = np_

    c_t = torch.from_numpy(c_all).to(torch.bfloat16)
    pe_t = torch.from_numpy(pe_all).to(torch.bfloat16)
    fp16_cold_bytes = n_cold_exp * (d_c + d_pe) * 2
    fp16_60l_1m_gib = (60 * 1_000_000 * (d_c + d_pe) * 2) / (1024.0 ** 3)

    codec_results: dict[str, Any] = {}
    for cq in ("int8", "wht4", "wht3"):
        with tempfile.TemporaryDirectory(prefix=f"hkv_v070_t_{cq}_") as td:
            cache = TorchHorizonMLACache(
                kv_lora_rank=d_c,
                qk_rope_head_dim=d_pe,
                sink=sink,
                hot_window=hot_window,
                device="cpu",
                dtype=torch.bfloat16,
                disk_path=Path(td) / "L00",
                box_block_size=B,
                box_top_blocks=48,
                top_tokens=256,
                refresh_interval=1,
                cold_quant=cq,
                value_residual=(cq != "int8"),
            )
            try:
                t_ing0 = time.perf_counter()
                for s0 in range(0, n_tok, 2048):
                    s1 = min(s0 + 2048, n_tok)
                    cache.update(c_t[s0:s1], pe_t[s0:s1])
                ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

                hits = 0
                q_lat_ms: list[float] = []
                for pos_i, nc, np_ in zip(needle_positions, needles_c, needles_pe):
                    qa = torch.from_numpy((nc - mu_c)[None, None, None, :]).to(torch.bfloat16)
                    qp = torch.from_numpy(np_[None, None, None, :]).to(torch.bfloat16)
                    tq0 = time.perf_counter()
                    _, _, rpos = cache.fetch_active_latents(qa, qp, return_positions=True)
                    q_lat_ms.append((time.perf_counter() - tq0) * 1000.0)
                    if pos_i in set(rpos.tolist()):
                        hits += 1

                blk_b = cache.blk_disk_bytes()
                box_b = cache.box_disk_bytes()
                sbox_b = cache.sbox_disk_bytes()
                tot_b = cache.disk_bytes()
                b_per_tok_blk = blk_b / max(1, cache.n_blocks * B)
                b_per_tok_tot = tot_b / max(1, cache.n_blocks * B)

                # Save + handoff contract verification
                sdir = Path(td) / "saved"
                cache.save_session(sdir, model_fingerprint=f"deepseek-v3-{cq}")
                vinfo = validate_session_handoff(
                    sdir, expected_family="torch_mla", expected_model_fingerprint=f"deepseek-v3-{cq}"
                )

                codec_results[cq] = {
                    "n_cold_tokens": cache.n_cold,
                    "n_blocks": cache.n_blocks,
                    "blk_disk_bytes": blk_b,
                    "box_disk_bytes": box_b,
                    "sbox_disk_bytes": sbox_b,
                    "total_disk_bytes": tot_b,
                    "blk_bytes_per_token": round(b_per_tok_blk, 2),
                    "total_bytes_per_token": round(b_per_tok_tot, 2),
                    "blk_compression_vs_fp16": round(fp16_cold_bytes / max(1, blk_b), 2),
                    "total_compression_vs_fp16": round(fp16_cold_bytes / max(1, tot_b), 2),
                    "projected_60l_1m_blk_gib": round((60 * 1_000_000 * b_per_tok_blk) / (1024.0 ** 3), 2),
                    "projected_60l_1m_total_gib": round((60 * 1_000_000 * b_per_tok_tot) / (1024.0 ** 3), 2),
                    "needle_recall": f"{hits}/8",
                    "needle_hits": hits,
                    "mean_query_ms": round(float(np.mean(q_lat_ms)), 3),
                    "ingest_ms": round(ingest_ms, 2),
                    "handoff_valid": bool(vinfo["valid"]),
                }
            finally:
                cache.close()

    # Live multi-layer HF DeepseekV3ForCausalLM on MPS (if available) or CPU
    dev = "mps" if (not dry_run and torch.backends.mps.is_available()) else "cpu"
    n_layers_hf = 2 if dry_run else 8
    t_hf = 192 if dry_run else 1024
    eval_n_hf = 4 if dry_run else 16
    cfg = transformers.DeepseekV3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=n_layers_hf,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=64,
        q_lora_rank=64,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=32,
        first_k_dense_replace=n_layers_hf,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        max_position_embeddings=2048,
    )
    torch.manual_seed(7072)
    model_stock = transformers.DeepseekV3ForCausalLM(cfg).to(device=dev, dtype=torch.float32).eval()
    ids_hf = torch.randint(0, 512, (1, t_hf + eval_n_hf), device=dev, dtype=torch.long)

    # Stock full-KV reference logits
    with torch.no_grad():
        ref_out = model_stock(ids_hf, use_cache=False)
        ref_lgs = [ref_out.logits[0, t_hf - 1 + j].detach().cpu().numpy() for j in range(eval_n_hf)]
    targets_hf = [int(ids_hf[0, t_hf + j].item()) for j in range(eval_n_hf)]

    hf_arms: dict[str, Any] = {}
    for arm_name, cq, vres in (
        ("torch_mla_drop_int8", "int8", False),
        ("torch_mla_res_int8", "int8", True),
        ("torch_mla_res_wht4", "wht4", True),
        ("torch_mla_res_wht3", "wht3", True),
    ):
        torch.manual_seed(7072)
        m_arm = transformers.DeepseekV3ForCausalLM(cfg).to(device=dev, dtype=torch.float32).eval()
        m_arm.load_state_dict(model_stock.state_dict())
        with tempfile.TemporaryDirectory(prefix=f"hkv_hf_{arm_name}_") as td:
            sess = wrap_hf_deepseek_mla(
                m_arm,
                disk_dir=Path(td) / "nvme",
                sink=8,
                hot_window=64,
                device=dev,
                dtype=torch.float32,
                box_block_size=16,
                box_top_blocks=4,
                top_tokens=32,
                k_per_query=8,
                expand_lo=0,
                expand_hi=0,
                refresh_interval=1,
                async_prefetch=False,
                cold_quant=cq,
                value_residual=vres,
            )
            try:
                with torch.no_grad():
                    # Prefill prefix in chunks
                    for s0 in range(0, t_hf - 1, 128):
                        s1 = min(s0 + 128, t_hf - 1)
                        m_arm(ids_hf[:, s0:s1], past_key_values=sess, use_cache=True)
                    arm_lgs = []
                    for j in range(eval_n_hf):
                        tok_in = ids_hf[:, t_hf - 1 + j : t_hf + j]
                        o = m_arm(tok_in, past_key_values=sess, use_cache=True)
                        arm_lgs.append(o.logits[0, -1].detach().cpu().numpy())
                metrics = _eval_logits_metrics(arm_lgs, ref_lgs, targets_hf)
                metrics["cold_quant"] = cq
                metrics["value_residual"] = vres
                metrics["blk_disk_bytes"] = sum(l.blk_disk_bytes() for l in sess.layers)
                metrics["total_disk_bytes"] = sum(l.disk_bytes() for l in sess.layers)
                hf_arms[arm_name] = metrics
            finally:
                sess.close()
        del m_arm
    del model_stock
    gc.collect()

    return {
        "deepseek_v3_single_layer_scale": {
            "d_c": d_c,
            "d_pe": d_pe,
            "box_block_size": B,
            "total_tokens": n_tok,
            "cold_tokens": n_cold_exp,
            "fp16_60l_1m_gib": round(fp16_60l_1m_gib, 2),
            "codecs": codec_results,
        },
        "hf_deepseek_v3_live": {
            "device": dev,
            "num_layers": n_layers_hf,
            "prefix_tokens": t_hf,
            "eval_tokens": eval_n_hf,
            "arms": hf_arms,
        },
    }


def _run_mlx_live_model_arm(
    model_id: str,
    *,
    prefix_tokens: int,
    eval_tokens: int,
    arms_spec: list[dict[str, Any]],
    corpus_text: str,
    hot_window: int = 512,
    l2_slots: int = 256,
    l4_frac: float = 1.0,
) -> dict[str, Any]:
    """Run stock full-KV vs live `horizonkv.attach` NVMe arms on one real cached MLX model."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    print(f"\n[v0.7.0] Loading real model {model_id} (prefix={prefix_tokens}, eval={eval_tokens})...", flush=True)
    t_load0 = time.perf_counter()
    model_stock, tok = mlx_load(model_id)
    ids_full = tok.encode(corpus_text)
    need = prefix_tokens + eval_tokens
    if len(ids_full) < need:
        raise RuntimeError(f"Corpus too short for {model_id}: {len(ids_full)} < {need} (zero wrap allowed!)")
    ids = ids_full[:need]
    prefix_ids = ids[:prefix_tokens]
    eval_ids = ids[prefix_tokens : prefix_tokens + eval_tokens]
    print(
        f"  Loaded in {time.perf_counter() - t_load0:.1f}s | unique corpus={len(ids_full)} toks (0 wraps)",
        flush=True,
    )

    # 1. Exact stock full-KV reference logits
    from mlx_lm.models.cache import make_prompt_cache

    t_ref0 = time.perf_counter()
    stock_cache = make_prompt_cache(model_stock)
    pref_arr = mx.array([prefix_ids], dtype=mx.int32)
    q_chunk = 512
    ref_first = None
    for s0 in range(0, prefix_tokens, q_chunk):
        s1 = min(s0 + q_chunk, prefix_tokens)
        out = model_stock(pref_arr[:, s0:s1], cache=stock_cache)
        if s1 == prefix_tokens:
            ref_first = out[0, -1].astype(mx.float32)
            mx.eval(ref_first, *[c.state for c in stock_cache])
        else:
            mx.eval(out, *[c.state for c in stock_cache])
        mx.clear_cache()

    assert ref_first is not None
    ref_lgs = [np.array(ref_first, dtype=np.float32)]
    for j in range(eval_tokens - 1):
        out_j = model_stock(mx.array([[eval_ids[j]]], dtype=mx.int32), cache=stock_cache)
        lg_j = out_j[0, -1].astype(mx.float32)
        mx.eval(lg_j, *[c.state for c in stock_cache])
        ref_lgs.append(np.array(lg_j, dtype=np.float32))
    stock_sec = time.perf_counter() - t_ref0
    stock_kv_bytes = 0
    for c in stock_cache:
        if hasattr(c, "nbytes") and int(getattr(c, "nbytes", 0)) > 0:
            stock_kv_bytes += int(c.nbytes)
        else:
            for st_arr in (getattr(c, "state", None) or ()):
                if hasattr(st_arr, "nbytes"):
                    stock_kv_bytes += int(st_arr.nbytes)
    del stock_cache
    mx.clear_cache()
    gc.collect()
    print(f"  Stock full-KV done in {stock_sec:.1f}s | stock_kv={stock_kv_bytes / (1024**2):.2f} MiB", flush=True)

    # Free stock model reference before re-attaching clean copies? No, attach wraps layers in-place
    # with zero weight copies, and we can keep model_stock as our single weights object since
    # horizonkv.attach(..., value_residual=..., cold_quant=...) re-binds model.make_cache cleanly!
    arms_out: dict[str, Any] = {}
    for spec in arms_spec:
        arm_name = str(spec["name"])
        cq = str(spec["cold_quant"])
        vres = bool(spec["value_residual"])
        ri = int(spec["refresh_interval"])
        with tempfile.TemporaryDirectory(prefix=f"hkv_v070_{arm_name}_") as td:
            horizonkv.attach(
                model_stock,
                nvme_dir=Path(td) / "nvme",
                hot_window=hot_window,
                l2_slots=l2_slots,
                l4_frac=l4_frac,
                refresh_interval=ri,
                value_residual=vres,
                cold_quant=cq,
            )
            caches = model_stock.make_cache()
            try:
                t_a0 = time.perf_counter()
                # Prefill prefix[:-1] via zero-drift layerwise Flash L4 prefill so prefix[-1]
                # is evaluated on the exact L == 1 live decode/retrieval path (including residual!)
                horizonkv.prefill(model_stock, prefix_ids[:-1], caches, mode="layerwise", q_chunk=512)
                mx.clear_cache()

                # Evaluate exact same 32 positions: prefix[-1] -> eval[0], eval[0] -> eval[1], ...
                arm_lgs: list[np.ndarray] = []
                eval_stream = [prefix_ids[-1]] + list(eval_ids[:-1])
                t_dec0 = time.perf_counter()
                for tok_in in eval_stream:
                    o = model_stock(mx.array([[tok_in]], dtype=mx.int32), cache=caches)
                    lg = o[0, -1].astype(mx.float32)
                    mx.eval(lg)
                    arm_lgs.append(np.array(lg, dtype=np.float32))
                dec_sec = time.perf_counter() - t_dec0
                tot_sec = time.perf_counter() - t_a0

                cs = horizonkv.cache_stats(caches)
                # Compute exact `.blk` vs `.box` disk breakdown
                blk_bytes = 0
                box_bytes = 0
                for c in caches:
                    if hasattr(c, "_n_blocks") and hasattr(c, "_disk_blk_bytes"):
                        blk_bytes += int(c._n_blocks * c._disk_blk_bytes)
                        box_bytes += int(c._n_blocks * c._disk_box_bytes)
                    elif hasattr(c, "layer_state"):
                        for a in getattr(c.layer_state, "l4_archives", ()):
                            if a is not None and a.is_disk:
                                blk_bytes += int(a._n_blocks * a._disk_blk_bytes)
                                box_bytes += int(a._n_blocks * a._disk_box_bytes)

                m = _eval_logits_metrics(arm_lgs, ref_lgs, eval_ids)
                m.update(
                    {
                        "cold_quant": cq,
                        "value_residual": vres,
                        "refresh_interval": ri,
                        "gpu_kv_mib": round(float(cs["gpu_kv_mib"]), 2),
                        "host_l4_mib": round(float(cs["l4_host_mib"]), 2),
                        "nvme_blk_mib": round(blk_bytes / (1024.0 ** 2), 2),
                        "nvme_box_mib": round(box_bytes / (1024.0 ** 2), 2),
                        "nvme_total_mib": round(float(cs["l4_nvme_mib"]), 2),
                        "dropped_kv_tokens": int(cs.get("dropped_kv_tokens", 0)),
                        "decode_tok_s": round(len(eval_stream) / max(dec_sec, 1e-6), 2),
                        "elapsed_sec": round(tot_sec, 2),
                    }
                )
                arms_out[arm_name] = m
                print(
                    f"  [{arm_name:18s}] cos={m['mean_logit_cosine']:.6f} KL={m['mean_kl_divergence']:.5f} "
                    f"MAE={m['mean_logit_mae']:.4f} top1={m['top1_match_vs_stock']} PPL={m['ppl']:.4f} "
                    f"(stock={m['stock_ppl']:.4f}) | blk={m['nvme_blk_mib']:.1f}MiB tot={m['nvme_total_mib']:.1f}MiB "
                    f"gpu={m['gpu_kv_mib']:.1f}MiB ({m['decode_tok_s']:.1f} tok/s)",
                    flush=True,
                )
            finally:
                horizonkv.close_cache(caches)
                del caches
                mx.clear_cache()
                gc.collect()

    del model_stock, tok
    mx.clear_cache()
    gc.collect()
    return {
        "model_id": model_id,
        "prefix_tokens": prefix_tokens,
        "eval_tokens": eval_tokens,
        "hot_window": hot_window,
        "l2_slots": l2_slots,
        "l4_frac": l4_frac,
        "corpus_unique_tokens": len(ids_full),
        "corpus_wraps": 0,
        "stock_kv_mib": round(stock_kv_bytes / (1024.0 ** 2), 2),
        "stock_elapsed_sec": round(stock_sec, 2),
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HorizonKV v0.7.0 3-Architecture + PyTorch Frontier Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU-only CI validation without HF model downloads")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "v070_frontier_multimodel_receipt.json",
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    if args.dry_run:
        t2b = _run_theorem2b_check()
        torch_res = _run_torch_deepseek_v3_arm(t_scale_tokens=1024, dry_run=True)
        out = {
            "dry_run_ok": True,
            "version": horizonkv.__version__,
            "native": _public_native_info(),
            "theorem2b": t2b,
            "torch_deepseek_v3": torch_res,
            "elapsed_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
        }
        print(json.dumps(out, indent=2))
        assert t2b["theorem2b_holds"] == t2b["trials"]
        for cq in ("int8", "wht4", "wht3"):
            assert torch_res["deepseek_v3_single_layer_scale"]["codecs"][cq]["needle_hits"] == 8
            assert torch_res["deepseek_v3_single_layer_scale"]["codecs"][cq]["handoff_valid"] is True
        return

    corpus_text, n_files = _load_repo_code_corpus()
    print(f"[v0.7.0] Loaded {n_files} unique repo code files ({len(corpus_text):,} chars).", flush=True)

    t2b = _run_theorem2b_check()
    print(
        f"[v0.7.0] Theorem 2b: {t2b['theorem2b_holds']}/{t2b['trials']} holds | "
        f"mean_act={t2b['mean_actual_l2']:.5f} mean_cert={t2b['mean_certified_l2_bound']:.3f}",
        flush=True,
    )

    # Arm 1: Real Absorbed MLA (DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx, 27L, T=16,384)
    mla_res = _run_mlx_live_model_arm(
        "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx",
        prefix_tokens=16384,
        eval_tokens=32,
        hot_window=512,
        l2_slots=0,
        l4_frac=1.0,
        corpus_text=corpus_text,
        arms_spec=[
            {"name": "mla_drop_int8", "cold_quant": "int8", "value_residual": False, "refresh_interval": 1},
            {"name": "mla_res_int8", "cold_quant": "int8", "value_residual": True, "refresh_interval": 1},
            {"name": "mla_res_wht4", "cold_quant": "wht4", "value_residual": True, "refresh_interval": 1},
            {"name": "mla_res_wht3", "cold_quant": "wht3", "value_residual": True, "refresh_interval": 1},
            {"name": "mla_res_wht4_ri16", "cold_quant": "wht4", "value_residual": True, "refresh_interval": 16},
        ],
    )

    # Arm 2: Real Dense 32-Head MHA (Phi-3.5-mini-instruct-4bit, 32L x 32H, dim=96, T=8,192)
    mha_res = _run_mlx_live_model_arm(
        "mlx-community/Phi-3.5-mini-instruct-4bit",
        prefix_tokens=8192,
        eval_tokens=32,
        hot_window=512,
        l2_slots=256,
        l4_frac=1.0,
        corpus_text=corpus_text,
        arms_spec=[
            {"name": "mha_drop_int8", "cold_quant": "int8", "value_residual": False, "refresh_interval": 16},
            {"name": "mha_res_int8", "cold_quant": "int8", "value_residual": True, "refresh_interval": 16},
            {"name": "mha_res_wht4", "cold_quant": "wht4", "value_residual": True, "refresh_interval": 16},
            {"name": "mha_res_wht3", "cold_quant": "wht3", "value_residual": True, "refresh_interval": 16},
        ],
    )

    # Arm 3: Real GQA (Qwen2.5-7B-Instruct-1M-4bit, 28L x 4H, dim=128, T=8,192)
    gqa_res = _run_mlx_live_model_arm(
        "mlx-community/Qwen2.5-7B-Instruct-1M-4bit",
        prefix_tokens=8192,
        eval_tokens=32,
        hot_window=512,
        l2_slots=256,
        l4_frac=1.0,
        corpus_text=corpus_text,
        arms_spec=[
            {"name": "gqa_drop_int8", "cold_quant": "int8", "value_residual": False, "refresh_interval": 16},
            {"name": "gqa_res_int8", "cold_quant": "int8", "value_residual": True, "refresh_interval": 16},
            {"name": "gqa_res_wht4", "cold_quant": "wht4", "value_residual": True, "refresh_interval": 16},
            {"name": "gqa_res_wht3", "cold_quant": "wht3", "value_residual": True, "refresh_interval": 16},
        ],
    )

    # Arm 4: PyTorch DeepSeek-V3 Scale (d_c=512, d_pe=64, 60L x 1M sizing) + Live 8-Layer MPS/CPU HF Model
    print("\n[v0.7.0] Running PyTorch DeepSeek-V3 scale + 8-layer HF MPS/CPU arm...", flush=True)
    torch_res = _run_torch_deepseek_v3_arm(t_scale_tokens=16384, dry_run=False)

    receipt = {
        "benchmark": "horizonkv_v070_frontier_multimodel_real_weights",
        "version": "0.7.0",
        "git_sha": _git_sha(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "native": _public_native_info(),
        "source_hashes": {
            "horizonkv/mla.py": _file_sha16("horizonkv/mla.py"),
            "horizonkv/torch_mla.py": _file_sha16("horizonkv/torch_mla.py"),
            "horizonkv/gqa_cache.py": _file_sha16("horizonkv/gqa_cache.py"),
            "horizonkv/eps_attention.py": _file_sha16("horizonkv/eps_attention.py"),
            "horizonkv/wht_quant.py": _file_sha16("horizonkv/wht_quant.py"),
            "palimpsest/mlx_x0/l4_archive.py": _file_sha16("palimpsest/mlx_x0/l4_archive.py"),
            "scripts/56_bench_v070_frontier_multimodel.py": _file_sha16("scripts/56_bench_v070_frontier_multimodel.py"),
        },
        "corpus": {
            "source": "unique_repo_python_and_zig_source_files",
            "n_files": n_files,
            "wraps": 0,
        },
        "theorem2b": t2b,
        "real_mla_deepseek_v2_lite_16k": mla_res,
        "real_mha_phi35_mini_8k": mha_res,
        "real_gqa_qwen25_7b_8k": gqa_res,
        "torch_deepseek_v3": torch_res,
        "total_elapsed_sec": round(time.perf_counter() - t_all0, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v0.7.0] Wrote receipt -> {args.out} ({receipt['total_elapsed_sec']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
