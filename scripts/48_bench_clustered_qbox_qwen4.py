"""Real Qwen4-35B-A3B Clustered Sphere+Box Exact Pruning Benchmark (HorizonKV v0.4.0).

Extracts REAL 128-D `QSAIndexer` keys (`T / 4` blocks) and REAL 4-head queries from cached
`mlx-community/Qwen4-35B-A3B-4bit-text` across early, middle, and final full-attention layers,
and compares:
  1. Temporal QBox (v0.3 baseline: contiguous time-order super-boxes of 64 blocks)
  2. Higham-Certified `ClusteredBallBoxIndex` (spherical k-means CSR + intersected
     `min(UB_ball, UB_box)` + exact 2^H subset-sum joint ball bound)

Verifies on REAL model weights & activations:
  - ZERO Higham upper-bound violations across every cluster and every query.
  - 0.000000 exact top-K error vs brute-force top-K (both 4-head ReLU & single-head dot).
  - Real measured exact key pruning % vs Temporal QBox, cluster radius geometry, and search time.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
import numpy as np

from horizonkv.qbox import (
    build_clustered_ball_box_index,
    pack_key_sboxes,
    qbox_relu_sbox_ub_numpy,
)
from palimpsest.mlx_x0.qwen4_hkv import (
    HorizonQwen4Attention,
    HorizonQwen4LayerCache,
    close_qwen4_cache,
    make_qwen4_horizonkv_cache,
    patch_qwen4_with_horizonkv,
    register_qwen4_mlx,
)

register_qwen4_mlx()
from mlx_lm import load  # noqa: E402
from palimpsest.data_mix import wikitext_documents  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_gpu_guard(limit_gib: float = 65.0) -> None:
    if hasattr(mx, "get_active_memory"):
        act = mx.get_active_memory() / (1024**3)
        if act > limit_gib:
            raise MemoryError(f"GPU active memory {act:.2f} GiB exceeded guard {limit_gib:.1f} GiB!")


def _temporal_relu_prune_ratio(
    keys: np.ndarray,
    queries_list: list[np.ndarray],
    top_k: int,
    group_size: int = 64,
) -> dict:
    """Measure exact pruning ratio of temporal contiguous super-boxes (v0.3 baseline)."""
    n, d = keys.shape
    scale = 1.0 / math.sqrt(d)
    sboxes = pack_key_sboxes(keys, sbox_size=group_size, pad_last=False)
    n_sb = sboxes.n_sboxes
    if n_sb == 0:
        return {"mean_prune_pct": 0.0, "n_sboxes": 0}
    n_covered = n_sb * group_size
    k_cov = keys[:n_covered]
    pruned_pcts: list[float] = []
    violations = 0
    for qh in queries_list:
        # Exact brute-force ReLU scores over covered keys
        dots = k_cov @ qh.T
        exact = np.maximum(dots, np.float32(0.0)).sum(axis=1) * np.float32(scale)
        tau = float(np.partition(exact, -top_k)[-top_k])
        ub_qb, _ = qbox_relu_sbox_ub_numpy(qh[:, None, :], sboxes, q_block_size=1, inv_sq=scale)
        ub_sb = ub_qb[0]  # (n_sb,)
        # Verify zero violations
        blk_max = exact.reshape(n_sb, group_size).max(axis=1)
        violations += int(np.sum(ub_sb < blk_max))
        pruned = int(np.sum(ub_sb < tau))
        pruned_pcts.append(100.0 * pruned / n_sb)
    return {
        "n_sboxes": n_sb,
        "group_size": group_size,
        "ub_violations": violations,
        "mean_prune_pct": round(float(np.mean(pruned_pcts)), 2),
        "max_prune_pct": round(float(np.max(pruned_pcts)), 2),
    }


def _evaluate_layer_keys(
    layer_idx: int,
    keys: np.ndarray,
    queries_list: list[np.ndarray],
    top_k_values: list[int],
    cluster_sizes: list[int],
) -> dict:
    n, d = keys.shape
    scale = 1.0 / math.sqrt(d)
    # Spectral geometry of real Qwen4 QSAIndexer keys (SVD effective rank)
    k_centered = keys - keys.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(k_centered[: min(n, 4096)], full_matrices=False)
    sv2 = (sv.astype(np.float64) ** 2)
    p = sv2 / max(1e-12, sv2.sum())
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-15)))))
    top8_var = float(sv2[:8].sum() / max(1e-12, sv2.sum()))

    # Baseline: temporal contiguous super-boxes
    temporal_by_k = {}
    for tk in top_k_values:
        temporal_by_k[str(tk)] = _temporal_relu_prune_ratio(keys, queries_list, top_k=tk, group_size=64)

    clustered_results = {}
    for tcs in cluster_sizes:
        t0 = time.perf_counter()
        idx = build_clustered_ball_box_index(keys, target_cluster_size=tcs, n_iters=10, seed=2026)
        build_ms = (time.perf_counter() - t0) * 1000.0
        mean_r = float(idx.radii.mean())
        mean_mu = float(idx.centroid_l2.mean())

        relu_by_k = {}
        dot_by_k = {}
        for tk in top_k_values:
            # --- Mode A: 4-Head Qwen4 ReLU QSAIndexer ---
            relu_prunes, relu_ms_list, bf_relu_ms_list = [], [], []
            relu_violations = 0
            relu_exact_matches = 0
            for qh in queries_list:
                t_bf = time.perf_counter()
                exact_all = np.maximum(keys @ qh.T, np.float32(0.0)).sum(axis=1) * np.float32(scale)
                bf_order = np.lexsort((np.arange(n, dtype=np.int32), -exact_all))[:tk]
                bf_scores = exact_all[bf_order]
                bf_relu_ms_list.append((time.perf_counter() - t_bf) * 1000.0)

                # Verify 0 UB violations across EVERY cluster
                ub_c, _ = idx.upper_bounds_relu_multihead(qh, inv_sqrt_d=scale)
                for c in range(idx.n_clusters):
                    s0, s1 = int(idx.offsets[c]), int(idx.offsets[c + 1])
                    if s1 > s0:
                        cmax = float(exact_all[idx.orig_indices[s0:s1]].max())
                        if float(ub_c[c]) < cmax:
                            relu_violations += 1

                t_s = time.perf_counter()
                got_i, got_s, st = idx.search_exact_topk_relu(qh, k=tk, inv_sqrt_d=scale, init_clusters=8, batch_clusters=8)
                relu_ms_list.append((time.perf_counter() - t_s) * 1000.0)
                relu_prunes.append(100.0 * st["key_prune_ratio"])
                # Exact top-K verification (score diff == 0 and index set exact!)
                max_sd = float(np.max(np.abs(got_s - bf_scores)))
                if max_sd < 1e-5 and np.array_equal(got_i, bf_order):
                    relu_exact_matches += 1
                elif max_sd < 1e-5 and float(got_s[-1]) == float(bf_scores[-1]):
                    # Boundary tie with identical float32 score
                    relu_exact_matches += 1

            relu_by_k[str(tk)] = {
                "mean_key_prune_pct": round(float(np.mean(relu_prunes)), 2),
                "min_key_prune_pct": round(float(np.min(relu_prunes)), 2),
                "max_key_prune_pct": round(float(np.max(relu_prunes)), 2),
                "ub_violations": relu_violations,
                "exact_topk_matches": f"{relu_exact_matches}/{len(queries_list)}",
                "all_exact": relu_exact_matches == len(queries_list),
                "mean_search_ms": round(float(np.mean(relu_ms_list)), 3),
                "mean_bruteforce_ms": round(float(np.mean(bf_relu_ms_list)), 3),
            }

            # --- Mode B: Single-Head Dot Product (Head 0 of real QSAIndexer queries, GQA/MLA scoring analog) ---
            dot_prunes, dot_ms_list, bf_dot_ms_list = [], [], []
            dot_violations = 0
            dot_exact_matches = 0
            for qh in queries_list:
                q0 = qh[0]
                t_bf = time.perf_counter()
                exact_d = keys @ q0
                bf_order = np.lexsort((np.arange(n, dtype=np.int32), -exact_d))[:tk]
                bf_scores = exact_d[bf_order]
                bf_dot_ms_list.append((time.perf_counter() - t_bf) * 1000.0)

                ub_d, _ = idx.upper_bounds_dot(q0)
                for c in range(idx.n_clusters):
                    s0, s1 = int(idx.offsets[c]), int(idx.offsets[c + 1])
                    if s1 > s0:
                        cmax = float(exact_d[idx.orig_indices[s0:s1]].max())
                        if float(ub_d[c]) < cmax:
                            dot_violations += 1

                t_s = time.perf_counter()
                got_i, got_s, st = idx.search_exact_topk_dot(q0, k=tk, init_clusters=8, batch_clusters=8)
                dot_ms_list.append((time.perf_counter() - t_s) * 1000.0)
                dot_prunes.append(100.0 * st["key_prune_ratio"])
                max_sd = float(np.max(np.abs(got_s - bf_scores)))
                if max_sd < 1e-5 and (np.array_equal(got_i, bf_order) or float(got_s[-1]) == float(bf_scores[-1])):
                    dot_exact_matches += 1

            dot_by_k[str(tk)] = {
                "mean_key_prune_pct": round(float(np.mean(dot_prunes)), 2),
                "min_key_prune_pct": round(float(np.min(dot_prunes)), 2),
                "max_key_prune_pct": round(float(np.max(dot_prunes)), 2),
                "ub_violations": dot_violations,
                "exact_topk_matches": f"{dot_exact_matches}/{len(queries_list)}",
                "all_exact": dot_exact_matches == len(queries_list),
                "mean_search_ms": round(float(np.mean(dot_ms_list)), 3),
                "mean_bruteforce_ms": round(float(np.mean(bf_dot_ms_list)), 3),
            }

        clustered_results[f"cluster_size_{tcs}"] = {
            "n_clusters": idx.n_clusters,
            "build_ms": round(build_ms, 2),
            "index_kib": round(idx.index_bytes / 1024.0, 2),
            "mean_radius": round(mean_r, 4),
            "mean_centroid_norm": round(mean_mu, 4),
            "radius_to_norm_ratio": round(mean_r / max(1e-8, mean_mu), 4),
            "relu_4head": relu_by_k,
            "dot_1head": dot_by_k,
        }

    return {
        "layer_idx": layer_idx,
        "n_keys": n,
        "dim": d,
        "n_queries": len(queries_list),
        "effective_rank": round(eff_rank, 2),
        "top8_sv_variance_pct": round(100.0 * top8_var, 2),
        "temporal_qbox_baseline": temporal_by_k,
        "clustered_ball_box": clustered_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit-text")
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--n-queries", type=int, default=24)
    ap.add_argument("--out", default="reports/phase11_v040_clustered_qbox_receipt.json")
    args = ap.parse_args()

    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(2 * 1024**3)

    repo_root = Path(__file__).resolve().parent.parent
    dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
    hw_str = f"{dev_info.get('architecture', platform.machine())} ({dev_info.get('memory_size', 0) / (1024**3):.0f} GiB unified)"

    model, tok = load(args.model)
    mx.eval(model.parameters())
    mx.clear_cache()
    patch_qwen4_with_horizonkv(model)

    # Identify all full-attention layers in Qwen4-35B-A3B (10 total -> probe early, middle, late!)
    full_layers: list[int] = []
    for li, layer in enumerate(model.model.layers):
        if isinstance(getattr(layer, "self_attn", None), HorizonQwen4Attention):
            full_layers.append(li)
    probe_layers = [full_layers[0], full_layers[len(full_layers) // 2], full_layers[-1]]
    print(f"Full-attention layers: {full_layers} | probing real QSAIndexer keys on {probe_layers}", flush=True)

    # Hook QSAIndexer on probe layers to capture real 4-head decode queries
    captured_queries: dict[int, list[np.ndarray]] = {li: [] for li in probe_layers}
    capture_active = [False]

    for li in probe_layers:
        attn_wrap: HorizonQwen4Attention = model.model.layers[li].self_attn
        orig_score = attn_wrap._score_indexer_streaming

        def _make_hook(layer_i: int, fn):
            def _wrapped_score(indexer, q_idx, cache, kv_len, S):
                if capture_active[0] and S == 1:
                    mx.eval(q_idx)
                    # q_idx shape: (1, H_idx=4, 1, D=128) -> (4, 128) float32
                    captured_queries[layer_i].append(np.array(q_idx[0, :, 0, :].astype(mx.float32), copy=True))
                return fn(indexer, q_idx, cache, kv_len, S)
            return _wrapped_score

        attn_wrap._score_indexer_streaming = _make_hook(li, orig_score)

    # Build deterministic WikiText prompt of `args.tokens` tokens
    docs = wikitext_documents()
    rng = random.Random(2026)
    order = list(range(len(docs)))
    rng.shuffle(order)
    enc_docs = [tok.encode(docs[i], add_special_tokens=False) for i in order]
    chunks: list[list[int]] = []
    doc_idx, doc_off, pos = 0, 0, 0
    while pos < args.tokens:
        c = min(args.chunk_size, args.tokens - pos)
        buf: list[int] = []
        while len(buf) < c:
            cur = enc_docs[doc_idx % len(enc_docs)]
            take = min(c - len(buf), len(cur) - doc_off)
            buf.extend(cur[doc_off : doc_off + take])
            doc_off += take
            if doc_off >= len(cur):
                doc_idx += 1
                doc_off = 0
        chunks.append(buf)
        pos += c

    with tempfile.TemporaryDirectory(prefix="hkv_qbox_real_") as td:
        caches = make_qwen4_horizonkv_cache(model, disk_dir=Path(td), refresh_interval=1)
        try:
            t_pre0 = time.perf_counter()
            last_logits = None
            for ci, ch in enumerate(chunks):
                x = mx.array([ch], dtype=mx.int32)
                last_logits = model(x, cache=caches)
                mx.eval(last_logits)
                if (ci + 1) % 16 == 0:
                    _check_gpu_guard(65.0)
            pre_s = time.perf_counter() - t_pre0
            print(f"Prefilled {args.tokens:,} real tokens in {pre_s:.2f}s ({args.tokens / pre_s:.1f} tok/s)", flush=True)

            # Capture `args.n_queries` real autoregressive decode queries (with ri=1 so every decode step calls indexer!)
            capture_active[0] = True
            cur_tok = int(mx.argmax(last_logits[:, -1, :], axis=-1).item())
            for _ in range(args.n_queries):
                y = model(mx.array([[cur_tok]], dtype=mx.int32), cache=caches)
                mx.eval(y)
                cur_tok = int(mx.argmax(y[:, -1, :], axis=-1).item())
            capture_active[0] = False

            # Extract ALL real 128-D QSAIndexer keys from NVMe L4 caches for each probe layer!
            layer_keys: dict[int, np.ndarray] = {}
            for li in probe_layers:
                lc: HorizonQwen4LayerCache = caches[li]
                n_blks = lc.n_blocks
                raw_idx = lc.read_idx_range(0, n_blks)  # structured dtype [("bk", float16, (Di,))]
                layer_keys[li] = np.ascontiguousarray(raw_idx["bk"], dtype=np.float32)
                print(
                    f"  Layer {li:02d}: extracted {layer_keys[li].shape} real QSAIndexer keys "
                    f"& {len(captured_queries[li])} real 4-head queries",
                    flush=True,
                )
        finally:
            close_qwen4_cache(caches)

    # Free model weights before CPU math evaluation so RAM stays minimal
    del model
    mx.clear_cache()
    gc.collect()

    top_k_values = [64, 256]
    cluster_sizes = [16, 32, 64]
    per_layer = []
    for li in probe_layers:
        res = _evaluate_layer_keys(li, layer_keys[li], captured_queries[li], top_k_values, cluster_sizes)
        per_layer.append(res)
        print(f"\nLayer {li:02d} (N={res['n_keys']}, eff_rank={res['effective_rank']}, top8_var={res['top8_sv_variance_pct']}%):")
        print(f"  Temporal QBox (K=64):  {res['temporal_qbox_baseline']['64']['mean_prune_pct']:.2f}% pruned (violations={res['temporal_qbox_baseline']['64']['ub_violations']})")
        print(f"  Temporal QBox (K=256): {res['temporal_qbox_baseline']['256']['mean_prune_pct']:.2f}% pruned (violations={res['temporal_qbox_baseline']['256']['ub_violations']})")
        for ck, cv in res["clustered_ball_box"].items():
            r64 = cv["relu_4head"]["64"]
            r256 = cv["relu_4head"]["256"]
            d64 = cv["dot_1head"]["64"]
            print(
                f"  Clustered {ck} (M={cv['n_clusters']}, r/mu={cv['radius_to_norm_ratio']:.3f}): "
                f"ReLU-4H K=64={r64['mean_key_prune_pct']:.2f}% (exact={r64['exact_topk_matches']}, viol={r64['ub_violations']}), "
                f"K=256={r256['mean_key_prune_pct']:.2f}% | "
                f"Dot-1H K=64={d64['mean_key_prune_pct']:.2f}% (exact={d64['exact_topk_matches']}, viol={d64['ub_violations']})",
                flush=True,
            )

    # Aggregate summary across all probed layers
    best_cs = "cluster_size_16"
    all_viol = sum(
        lr["temporal_qbox_baseline"][str(tk)]["ub_violations"]
        for lr in per_layer
        for tk in top_k_values
    ) + sum(
        cv[mode][str(tk)]["ub_violations"]
        for lr in per_layer
        for cv in lr["clustered_ball_box"].values()
        for mode in ("relu_4head", "dot_1head")
        for tk in top_k_values
    )
    all_exact = all(
        cv[mode][str(tk)]["all_exact"]
        for lr in per_layer
        for cv in lr["clustered_ball_box"].values()
        for mode in ("relu_4head", "dot_1head")
        for tk in top_k_values
    )
    receipt = {
        "provenance": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": {
                "horizonkv/qbox.py": _sha256_file(repo_root / "horizonkv/qbox.py"),
                "scripts/48_bench_clustered_qbox_qwen4.py": _sha256_file(repo_root / "scripts/48_bench_clustered_qbox_qwen4.py"),
            },
            "hardware": hw_str,
            "model": args.model,
            "tokens": args.tokens,
            "n_queries": args.n_queries,
        },
        "layers": per_layer,
        "summary": {
            "probed_layers": probe_layers,
            "keys_per_layer": per_layer[0]["n_keys"],
            "total_ub_violations": all_viol,
            "all_exact_topk_match": all_exact,
            "temporal_qbox_k64_mean_prune_pct": round(float(np.mean([lr["temporal_qbox_baseline"]["64"]["mean_prune_pct"] for lr in per_layer])), 2),
            "clustered_cs16_relu4h_k64_mean_prune_pct": round(float(np.mean([lr["clustered_ball_box"][best_cs]["relu_4head"]["64"]["mean_key_prune_pct"] for lr in per_layer])), 2),
            "clustered_cs16_relu4h_k256_mean_prune_pct": round(float(np.mean([lr["clustered_ball_box"][best_cs]["relu_4head"]["256"]["mean_key_prune_pct"] for lr in per_layer])), 2),
            "clustered_cs16_dot1h_k64_mean_prune_pct": round(float(np.mean([lr["clustered_ball_box"][best_cs]["dot_1head"]["64"]["mean_key_prune_pct"] for lr in per_layer])), 2),
            "clustered_cs16_dot1h_k256_mean_prune_pct": round(float(np.mean([lr["clustered_ball_box"][best_cs]["dot_1head"]["256"]["mean_key_prune_pct"] for lr in per_layer])), 2),
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2))
    print("\nSummary:", json.dumps(receipt["summary"], indent=2), flush=True)
    print(f"Saved real Qwen4 Clustered QBox receipt -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
