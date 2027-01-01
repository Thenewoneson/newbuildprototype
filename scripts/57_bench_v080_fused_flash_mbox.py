#!/usr/bin/env python3
"""HorizonKV v0.8.0 Live Multi-Architecture Benchmark & Receipt Generator.

Measures the three v0.8.0 kernel and systems upgrades live on real 4-bit MLX weights
using 100% unique non-repeating repository source code (zero corpus wrap-around):

  1. Fused Metal FlashDecode (`palimpsest_flash_decode_int8_v4`) with native 1-slot
     Zero-Drop Value Moment Residual + GPU-resident Gibbs Variational Calibration
     on dense 32-head MHA (`Phi-3.5-mini-4bit`, dim=96, 1,024 NVMe KV groups, T=8,192)
     and GQA (`Qwen2.5-7B-Instruct-1M-4bit`, dim=128, T=8,192).
  2. Disk-streamed `.mbox` NVMe moment boxes slashing permanent Host RAM on
     `value_residual=True` GQA/MHA sessions from tens/hundreds of MiB to < 1 MiB,
     with exact `nvme_blk_mib` / `nvme_box_mib` / `nvme_mbox_mib` / `host_l4_mib`
     accounting.
  3. Direct rotated-space WHT Stage-2 scoring (`invert_rht=False` + `rht_forward_any`)
     and RoPE-invariant content-only MLA Gibbs calibration on
     `DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` (27L, T=16,384).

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
from horizonkv.native import native_info


def _public_native_info() -> dict[str, Any]:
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


def _run_dry_check() -> dict[str, Any]:
    from horizonkv.wht_quant import rht_forward_any, wht_dequantize_any, wht_quantize_any

    rng = np.random.default_rng(8080)
    max_err = 0.0
    for dim in (64, 96, 128, 512):
        k = rng.normal(0.0, 0.7, size=(32, dim)).astype(np.float32)
        q = rng.normal(0.0, 0.5, size=(4, dim)).astype(np.float32)
        pk = wht_quantize_any(k, bits=4)
        s_ref = q @ wht_dequantize_any(pk, dim=dim, bits=4, invert_rht=True).T
        s_rot = rht_forward_any(q) @ wht_dequantize_any(pk, dim=dim, bits=4, invert_rht=False).T
        max_err = max(max_err, float(np.max(np.abs(s_ref - s_rot))))
    assert max_err < 1e-4, f"Rotated-space WHT parity error too large: {max_err}"
    return {"rotated_wht_max_err": round(max_err, 7)}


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
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from mlx_lm.models.cache import make_prompt_cache

    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    print(f"\n[v0.8.0] Loading real model {model_id} (prefix={prefix_tokens}, eval={eval_tokens})...", flush=True)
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

    arms_out: dict[str, Any] = {}
    for spec in arms_spec:
        arm_name = str(spec["name"])
        cq = str(spec["cold_quant"])
        vres = bool(spec["value_residual"])
        ri = int(spec["refresh_interval"])
        with tempfile.TemporaryDirectory(prefix=f"hkv_v080_{arm_name}_") as td:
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
                horizonkv.prefill(model_stock, prefix_ids[:-1], caches, mode="layerwise", q_chunk=512)
                mx.clear_cache()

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
                blk_bytes = 0
                box_bytes = 0
                mbox_bytes = 0
                for c in caches:
                    if hasattr(c, "_n_blocks") and hasattr(c, "_disk_blk_bytes"):
                        blk_bytes += int(c._n_blocks * c._disk_blk_bytes)
                        box_bytes += int(c._n_blocks * c._disk_box_bytes)
                    elif hasattr(c, "layer_state"):
                        for a in getattr(c.layer_state, "l4_archives", ()):
                            if a is not None and a.is_disk:
                                blk_bytes += int(a._n_blocks * a._disk_blk_bytes)
                                box_bytes += int(a._n_blocks * a._disk_box_bytes)
                                if getattr(a, "_mbox_on_disk", False):
                                    mbox_bytes += int(a._moment_n_blocks * a._disk_mbox_bytes)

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
                        "nvme_mbox_mib": round(mbox_bytes / (1024.0 ** 2), 2),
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
                    f"(stock={m['stock_ppl']:.4f}) | host={m['host_l4_mib']:.2f}MiB "
                    f"blk={m['nvme_blk_mib']:.1f}MiB mbox={m['nvme_mbox_mib']:.1f}MiB "
                    f"tot={m['nvme_total_mib']:.1f}MiB ({m['decode_tok_s']:.1f} tok/s)",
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
    parser = argparse.ArgumentParser(description="HorizonKV v0.8.0 Fused FlashDecode + .mbox + RoPE-Invariant MLA Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU-only CI validation without HF weights")
    parser.add_argument(
        "--models",
        type=str,
        default="mla,mha,gqa",
        help="Comma-separated subset of models to run: mla,mha,gqa",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "reports" / "v080_fused_flash_mbox_receipt.json",
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    dry = _run_dry_check()
    if args.dry_run:
        out = {
            "dry_run_ok": True,
            "version": horizonkv.__version__,
            "native": _public_native_info(),
            **dry,
            "elapsed_ms": round((time.perf_counter() - t_all0) * 1000.0, 2),
        }
        print(json.dumps(out, indent=2))
        return

    selected = {x.strip().lower() for x in args.models.split(",") if x.strip()}
    corpus_text, n_files = _load_repo_code_corpus()
    print(f"[v0.8.0] Loaded {n_files} unique repo code files ({len(corpus_text):,} chars).", flush=True)

    receipt: dict[str, Any] = {
        "benchmark": "horizonkv_v080_fused_flash_mbox_real_weights",
        "version": horizonkv.__version__,
        "git_sha": _git_sha(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "native": _public_native_info(),
        "source_hashes": {
            "palimpsest/mlx_x0/flash_decode.py": _file_sha16("palimpsest/mlx_x0/flash_decode.py"),
            "palimpsest/mlx_x0/engine.py": _file_sha16("palimpsest/mlx_x0/engine.py"),
            "palimpsest/mlx_x0/l4_archive.py": _file_sha16("palimpsest/mlx_x0/l4_archive.py"),
            "horizonkv/gqa_cache.py": _file_sha16("horizonkv/gqa_cache.py"),
            "horizonkv/mla.py": _file_sha16("horizonkv/mla.py"),
            "horizonkv/torch_mla.py": _file_sha16("horizonkv/torch_mla.py"),
            "horizonkv/wht_quant.py": _file_sha16("horizonkv/wht_quant.py"),
            "scripts/57_bench_v080_fused_flash_mbox.py": _file_sha16("scripts/57_bench_v080_fused_flash_mbox.py"),
        },
        "corpus": {
            "source": "unique_repo_python_and_zig_source_files",
            "n_files": n_files,
            "wraps": 0,
        },
        **dry,
    }

    if "mla" in selected:
        receipt["real_mla_deepseek_v2_lite_16k"] = _run_mlx_live_model_arm(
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
                {"name": "mla_drop_wht4_ri16", "cold_quant": "wht4", "value_residual": False, "refresh_interval": 16},
                {"name": "mla_res_wht4_ri16", "cold_quant": "wht4", "value_residual": True, "refresh_interval": 16},
            ],
        )

    if "mha" in selected:
        receipt["real_mha_phi35_mini_8k"] = _run_mlx_live_model_arm(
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
                {"name": "mha_drop_int8_ri1", "cold_quant": "int8", "value_residual": False, "refresh_interval": 1},
                {"name": "mha_res_int8_ri1", "cold_quant": "int8", "value_residual": True, "refresh_interval": 1},
            ],
        )

    if "gqa" in selected:
        receipt["real_gqa_qwen25_7b_8k"] = _run_mlx_live_model_arm(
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
                {"name": "gqa_drop_int8_ri1", "cold_quant": "int8", "value_residual": False, "refresh_interval": 1},
                {"name": "gqa_res_int8_ri1", "cold_quant": "int8", "value_residual": True, "refresh_interval": 1},
            ],
        )

    receipt["total_elapsed_sec"] = round(time.perf_counter() - t_all0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v0.8.0] Wrote receipt -> {args.out} ({receipt['total_elapsed_sec']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
