#!/usr/bin/env python3
"""HorizonKV v0.5.0 Zero-Drift Universal `horizonkv.prefill()` Benchmark (GQA + MLA).

Evaluates real pretrained Apple Silicon MLX models via the 1-line `horizonkv.attach()` +
`horizonkv.prefill()` API with ZERO calibration and ZERO precomputed tomography:
  1. `mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` (27L DeepSeek MLA, 16,384 tok):
     Stock vs `attach()` streaming vs `attach()` + `prefill(mode="layerwise")`.
  2. `mlx-community/Qwen2.5-7B-Instruct-1M-4bit` (28L 1M-native dense GQA, 32,768 tok,
     `l4_frac=1.0`, `dropped_kv_tokens=0`):
     Stock vs `attach()` streaming vs `attach()` + `prefill(mode="layerwise")`,
     plus cold `save_session()` / `load_session()` recall check.

Runs each model in an isolated child process so GPU memory is reclaimed cleanly between models.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_NEEDLE_SPECS = [
    (0.05, "amber-falcon-101", "741928"),
    (0.18, "cobalt-cedar-204", "385614"),
    (0.31, "crimson-otter-309", "912473"),
    (0.44, "emerald-lynx-412", "604819"),
    (0.57, "ivory-heron-518", "279541"),
    (0.70, "obsidian-crane-623", "853196"),
    (0.83, "saffron-viper-731", "468205"),
    (0.95, "velvet-bison-847", "519364"),
]


def _build_haystack_and_probes(
    tokenizer: Any,
    target_tokens: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Build deterministic WikiText/prose haystack with 8 planted passkey needles."""
    base_paragraphs = [
        (
            "In 1924 the northern meteorological survey established eleven coastal stations "
            "along the granite archipelago to log barometric pressure, sea surface salinity, "
            "tidal currents, and seasonal wind drift every six hours across the winter months. "
            "Engineers calibrated brass aneroid gauges against mercury columns each Tuesday "
            "morning before transmitting encoded weather summaries by shortwave telegraph.\n\n"
        ),
        (
            "Archive ledgers from the municipal foundry describe how bronze bell castings "
            "were cooled inside clay-lined pits packed with dry river sand for ninety-six hours "
            "to avoid internal stress fractures. Metallurgists recorded tin percentages, furnace "
            "charcoal weight, and acoustic resonance measurements after tuning each rim by hand.\n\n"
        ),
        (
            "Botanical expeditions across the highland watershed cataloged forty-two varieties "
            "of alpine moss thriving near glacial melt streams where summer temperatures rarely "
            "exceeded nine degrees Celsius. Specimens were pressed between linen sheets, indexed "
            "by elevation band, and shipped back to university herbaria in cedar trunks.\n\n"
        ),
        (
            "Railway civil engineers surveying the canyon corridor favored stone arch viaducts "
            "over timber trestles whenever quarry limestone lay within three kilometers of the "
            "grade. Surveyors checked pier settlement quarterly using optical levels mounted on "
            "iron benchmarks driven directly into bedrock.\n\n"
        ),
    ]
    filler_text = "".join(base_paragraphs)
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    repeats = (target_tokens // max(1, len(filler_ids))) + 4
    doc = (filler_ids * repeats)[:target_tokens]

    # Insert 8 needles from back to front so earlier positions stay exact
    probes: list[dict[str, Any]] = []
    for depth, key, val in _NEEDLE_SPECS:
        needle_str = f"\n[RECORD] The exact passkey for {key} is {val}.\n"
        n_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        pos = max(32, min(target_tokens - len(n_ids) - 64, int(target_tokens * depth)))
        doc[pos : pos + len(n_ids)] = n_ids
        probes.append({"depth": depth, "pos": pos, "key": key, "expected": val})
    return doc[:target_tokens], probes


def _greedy_probe_answer(
    model: Any,
    tokenizer: Any,
    caches: list[Any],
    key: str,
    *,
    max_new_tokens: int = 24,
) -> tuple[str, float]:
    """Query a copied/forked cache without mutating the base prompt cache."""
    import mlx.core as mx

    # Use explicit deepcopy so all 8 probes evaluate the exact same prefilled state
    q_caches = copy.deepcopy(caches)
    try:
        prompt = f"\nQuestion: What is the exact passkey for {key}? Answer with only the 6-digit passkey.\nAnswer:"
        q_ids = tokenizer.encode(prompt, add_special_tokens=False)
        logits = model(mx.array([q_ids], dtype=mx.int32), cache=q_caches)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        mx.eval(logits)
        gen = [tok]
        t0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            logits = model(mx.array([[tok]], dtype=mx.int32), cache=q_caches)
            tok = int(mx.argmax(logits[0, -1, :]).item())
            mx.eval(logits)
            gen.append(tok)
            if tok == getattr(tokenizer, "eos_token_id", -1):
                break
        dt_s = max(1e-6, time.perf_counter() - t0)
        dec_tps = (len(gen) - 1) / dt_s if len(gen) > 1 else 0.0
        pred = tokenizer.decode(gen).strip()
        return pred, dec_tps
    finally:
        from horizonkv.attach import close_cache

        close_cache(q_caches)


def _stock_kv_bytes(caches: list[Any]) -> int:
    total = 0
    for c in caches:
        if c is None:
            continue
        if hasattr(c, "nbytes"):
            try:
                total += int(c.nbytes)
                continue
            except Exception:
                pass
        for attr in ("keys", "values"):
            arr = getattr(c, attr, None)
            if arr is not None and hasattr(arr, "nbytes"):
                total += int(arr.nbytes)
    return total


def _run_single_arm(
    model_id: str,
    tokens: int,
    arm: str,
    *,
    hot_window: int,
    l4_frac: float,
    chunk_q: int,
    test_cold_resume: bool,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm import load

    import horizonkv
    from horizonkv.attach import attach, cache_stats, close_cache, load_session, prefill, save_session

    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    mx.reset_peak_memory()
    model, tokenizer = load(model_id)
    doc_ids, probe_specs = _build_haystack_and_probes(tokenizer, tokens)
    doc_arr = mx.array([doc_ids], dtype=mx.int32)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hkv_v050_{arm}_"))
    caches = None
    try:
        mx.reset_peak_memory()
        if arm == "stock":
            from mlx_lm.models.cache import make_prompt_cache

            caches = make_prompt_cache(model)
            t0 = time.perf_counter()
            for s0 in range(0, len(doc_ids), chunk_q):
                s1 = min(s0 + chunk_q, len(doc_ids))
                out = model(doc_arr[:, s0:s1], cache=caches)
                mx.eval(out)
            prefill_s = time.perf_counter() - t0
            kv_mib = round(_stock_kv_bytes(caches) / (1024.0**2), 2)
            host_mib = 0.0
            nvme_mib = 0.0
            dropped = 0
            unarchived = 0
        else:
            nvme_dir = tmp_dir / "nvme"
            attach(
                model,
                nvme_dir=nvme_dir,
                hot_window=hot_window,
                l2_slots=256,
                l4_frac=l4_frac,
                refresh_interval=16,
            )
            caches = model.make_cache()
            pf_mode = "streaming" if arm == "streaming" else "layerwise"
            t0 = time.perf_counter()
            out = prefill(model, doc_arr, caches, mode=pf_mode, q_chunk=chunk_q)
            mx.eval(out)
            prefill_s = time.perf_counter() - t0
            st = cache_stats(caches)
            kv_mib = round(float(st["gpu_kv_mib"]), 2)
            host_mib = round(float(st["l4_host_mib"]), 4)
            nvme_mib = round(float(st["l4_nvme_mib"]), 2)
            dropped = int(st["dropped_kv_tokens"])
            unarchived = int(st["unarchived_kv_groups"])

        peak_prefill_gib = round(float(mx.get_peak_memory()) / (1024.0**3), 2)

        probes_out: list[dict[str, Any]] = []
        dec_tps_list: list[float] = []
        hits = 0
        for p in probe_specs:
            pred, dec_tps = _greedy_probe_answer(model, tokenizer, caches, p["key"])
            hit = p["expected"] in pred
            hits += int(hit)
            if dec_tps > 0:
                dec_tps_list.append(dec_tps)
            probes_out.append({
                "depth": p["depth"],
                "pos": p["pos"],
                "key": p["key"],
                "expected": p["expected"],
                "pred": pred,
                "hit": hit,
            })

        peak_post_gib = round(float(mx.get_peak_memory()) / (1024.0**3), 2)

        cold_resume_info: dict[str, Any] | None = None
        if test_cold_resume and arm == "layerwise":
            save_dir = tmp_dir / "saved_session"
            t_sv = time.perf_counter()
            save_session(caches, save_dir)
            save_ms = round((time.perf_counter() - t_sv) * 1000.0, 2)
            t_op = time.perf_counter()
            reloaded = load_session(save_dir)
            open_ms = round((time.perf_counter() - t_op) * 1000.0, 2)
            try:
                p0 = probe_specs[3]
                pred_r, _ = _greedy_probe_answer(model, tokenizer, reloaded, p0["key"])
                cold_resume_info = {
                    "save_session_ms": save_ms,
                    "cold_open_ms": open_ms,
                    "probe_key": p0["key"],
                    "expected": p0["expected"],
                    "pred": pred_r,
                    "hit": p0["expected"] in pred_r,
                }
            finally:
                close_cache(reloaded)

        return {
            "arm": arm,
            "model": model_id,
            "tokens": tokens,
            "hot_window": hot_window,
            "l4_frac": l4_frac if arm != "stock" else None,
            "prefill_s": round(prefill_s, 2),
            "prefill_tok_s": round(tokens / max(1e-6, prefill_s), 1),
            "gpu_kv_mib": kv_mib,
            "l4_host_mib": host_mib,
            "l4_nvme_mib": nvme_mib,
            "dropped_kv_tokens": dropped,
            "unarchived_kv_groups": unarchived,
            "peak_gpu_prefill_gib": peak_prefill_gib,
            "peak_gpu_post_probes_gib": peak_post_gib,
            "mean_probe_decode_tok_s": round(sum(dec_tps_list) / max(1, len(dec_tps_list)), 1),
            "hits": hits,
            "total_probes": len(probe_specs),
            "recall_pct": round(hits / max(1, len(probe_specs)) * 100.0, 1),
            "probes": probes_out,
            "cold_resume": cold_resume_info,
        }
    finally:
        if caches is not None:
            try:
                close_cache(caches)
            except Exception:
                pass
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)
        del model, caches
        gc.collect()
        mx.clear_cache()


def _run_arm_subprocess(
    model_id: str,
    tokens: int,
    arm: str,
    *,
    hot_window: int,
    l4_frac: float,
    chunk_q: int,
    test_cold_resume: bool,
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model", model_id,
            "--tokens", str(tokens),
            "--arm", arm,
            "--hot-window", str(hot_window),
            "--l4-frac", str(l4_frac),
            "--chunk-q", str(chunk_q),
            "--out", str(out_path),
        ]
        if test_cold_resume:
            cmd.append("--test-cold-resume")
        subprocess.run(cmd, check=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    finally:
        out_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="HorizonKV v0.5.0 zero-drift universal prefill benchmark (MLA + GQA).")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--arm", type=str, default="layerwise")
    ap.add_argument("--hot-window", type=int, default=512)
    ap.add_argument("--l4-frac", type=float, default=1.0)
    ap.add_argument("--chunk-q", type=int, default=1024)
    ap.add_argument("--test-cold-resume", action="store_true")
    ap.add_argument("--mla-tokens", type=int, default=16384)
    ap.add_argument("--gqa-tokens", type=int, default=32768)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        res = _run_single_arm(
            args.model,
            args.tokens,
            args.arm,
            hot_window=args.hot_window,
            l4_frac=args.l4_frac,
            chunk_q=args.chunk_q,
            test_cold_resume=args.test_cold_resume,
        )
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  [{res['arm']:9s}] {res['model']} @ {res['tokens']:,}: "
            f"recall={res['hits']}/{res['total_probes']} ({res['recall_pct']:.1f}%) | "
            f"KV={res['gpu_kv_mib']:.2f} MiB | NVMe={res['l4_nvme_mib']:.2f} MiB | "
            f"dropped={res['dropped_kv_tokens']} | prefill={res['prefill_tok_s']:.1f} tok/s | "
            f"peak={res['peak_gpu_post_probes_gib']:.2f} GiB",
            flush=True,
        )
        return 0

    mla_model = "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx"
    gqa_model = "mlx-community/Qwen2.5-7B-Instruct-1M-4bit"

    print(f"=== 1. DeepSeek MLA ({mla_model}, T={args.mla_tokens:,}) ===", flush=True)
    mla_results = {}
    for arm in ("stock", "streaming", "layerwise"):
        mla_results[arm] = _run_arm_subprocess(
            mla_model,
            args.mla_tokens,
            arm,
            hot_window=512,
            l4_frac=1.0,
            chunk_q=1024,
            test_cold_resume=(arm == "layerwise"),
        )

    print(f"\n=== 2. Dense GQA zero-calibration ({gqa_model}, T={args.gqa_tokens:,}, l4_frac=1.0) ===", flush=True)
    gqa_results = {}
    for arm in ("stock", "streaming", "layerwise"):
        gqa_results[arm] = _run_arm_subprocess(
            gqa_model,
            args.gqa_tokens,
            arm,
            hot_window=512,
            l4_frac=1.0,
            chunk_q=1024,
            test_cold_resume=(arm == "layerwise"),
        )

    src_hashes = {}
    for rel in (
        "horizonkv/attach.py",
        "horizonkv/gqa_cache.py",
        "horizonkv/mla.py",
        "scripts/51_bench_v050_layerwise_gqa_mla.py",
    ):
        fp = REPO_ROOT / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]

    receipt = {
        "provenance": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_sha256": src_hashes,
            "methodology_note": (
                "Paired zero-calibration Apple Silicon MLX benchmark comparing Stock full-KV, "
                "horizonkv.attach() streaming prefill, and horizonkv.prefill(..., mode='layerwise') "
                "on 8 planted passkeys across 5%..95% depths (zero tomography, zero training)."
            ),
        },
        "deepseek_mla_16k": mla_results,
        "qwen25_7b_1m_gqa_32k": gqa_results,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"\nSaved receipt to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
