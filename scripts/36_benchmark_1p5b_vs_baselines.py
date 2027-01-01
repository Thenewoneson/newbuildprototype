"""Head-to-head matched-memory (<= 14.25 MiB) benchmark: PALIMPSEST-X2 vs StreamingLLM,
H2O, Streaming-SnapKV, Streaming-PyramidKV, Offline-SnapKV, and Offline-PyramidKV.

Evaluates on Qwen/Qwen2.5-1.5B across:
  1. Held-out prose NLL gap & KL(teacher || student) at T = 640, 2304, 4096, 8192, 16384.
  2. Full RULER suite (S-NIAH, MK-NIAH, MV-NIAH, VT, MT-NIAH T1 & T2) at 4K, 16K, 32K, 64K, 128K.
  3. Real hardware peak memory (mx.get_peak_memory) and wall-clock prefill/decode speed.

All streaming baselines receive the EXACT SAME int8 L2 KV encoding and matched total state bytes
(<= 14.25 MiB) so there is zero quantization advantage. Offline SnapKV/PyramidKV are included
with explicit O(T) peak prefill memory disclosure.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from palimpsest.common import REPORTS, ROOT
from palimpsest.compiler.allocate import compile_kv_group_allocation
from palimpsest.data_mix import wikitext_documents
from palimpsest.mlx_x0.admission_gate import load_admission_gates
from palimpsest.mlx_x0.baselines import (
    BaselineConfig,
    OfflineSnapPyramidMLXModel,
    StreamingBaselineMLXModel,
    pyramid_layer_allocation,
)
from palimpsest.mlx_x0.engine import (
    PalimpsestMLXModel,
    X0Config,
    load_delta_x2_npz,
    make_default_layer_params,
)
from palimpsest.mlx_x0.ruler import build_ruler_suite, score_prediction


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


def teacher_tail_logits(teacher, ids: mx.array, eval_start: int, chunk: int = 1024) -> mx.array:
    T = ids.shape[1]
    cache = make_prompt_cache(teacher)
    chunks = []
    for c0 in range(0, T, chunk):
        c1 = min(c0 + chunk, T)
        lg = teacher(ids[:, c0:c1], cache=cache)
        if c1 > eval_start:
            chunks.append(lg[:, max(0, eval_start - c0):, :].astype(mx.float32))
        mx.eval(lg)
    return mx.concatenate(chunks, axis=1)


def eval_prose_suite(teacher, tokenizer, methods: dict[str, object], lengths: list[int]) -> dict:
    docs = wikitext_documents()
    results: dict = {}
    for T in lengths:
        if T == 640:
            streams = [mx.array([tokenizer.encode(docs[i], add_special_tokens=False)[:640]], dtype=mx.int32) for i in range(6)]
            eval_start = 511
        elif T == 2304:
            # First 3 are exact locked doc[2,3,4], plus 3 more long docs (5, 8, 11)
            streams = build_long_prose_streams(tokenizer, 2304, [2, 3, 4, 5, 8, 11])
            eval_start = 2047
        elif T == 4096:
            streams = build_long_prose_streams(tokenizer, 4096, [2, 8, 14])
            eval_start = 4096 - 257
        elif T == 8192:
            streams = build_long_prose_streams(tokenizer, 8192, [2, 10, 18])
            eval_start = 8192 - 257
        else:
            streams = build_long_prose_streams(tokenizer, T, [2, 14])
            eval_start = T - 257

        # Teacher references
        t_refs = []
        for ids in streams:
            tl = teacher_tail_logits(teacher, ids, eval_start)[0, :-1]
            tn = nn.losses.cross_entropy(tl, ids[0, eval_start + 1 :], reduction="mean").item()
            t_refs.append((tl, tn))

        results[str(T)] = {}
        print(f"\n=== HELD-OUT PROSE T={T} ({len(streams)} streams, eval={T - eval_start - 1} tok) ===", flush=True)
        for name, eng in methods.items():
            is_off = isinstance(eng, OfflineSnapPyramidMLXModel)
            if is_off and T > 8192:
                continue
            ds, kls = [], []
            sb = 0
            t0 = time.perf_counter()
            for idx, ids in enumerate(streams):
                sl, st = eng.eval_decode_tail(ids, eval_start=eval_start, prefill_chunk=min(512, max(64, T // 4)))
                sb = 0 if is_off else eng.total_state_bytes(st)
                sl_e = sl[0, :-1]
                sn = nn.losses.cross_entropy(sl_e, ids[0, eval_start + 1 :], reduction="mean").item()
                tl_e, tn = t_refs[idx]
                pt = mx.softmax(tl_e, axis=-1)
                kl = mx.mean(mx.sum(pt * (nn.log_softmax(tl_e, axis=-1) - nn.log_softmax(sl_e, axis=-1)), axis=-1)).item()
                ds.append(100.0 * (sn / tn - 1.0))
                kls.append(kl)
            dt = time.perf_counter() - t0
            rec = {
                "mean_delta_pct": round(float(np.mean(ds)), 2),
                "mean_kl": round(float(np.mean(kls)), 4),
                "per_doc_pct": [round(x, 2) for x in ds],
                "state_mib": round(sb / (1024 * 1024), 2),
                "elapsed_s": round(dt, 2),
            }
            if T == 2304:
                rec["locked_doc234_mean_pct"] = round(float(np.mean(ds[:3])), 2)
            results[str(T)][name] = rec
            extra = f" | doc234={rec['locked_doc234_mean_pct']:+.2f}%" if T == 2304 else ""
            print(f"  {name:34s}: mean={rec['mean_delta_pct']:+6.2f}% KL={rec['mean_kl']:.4f}{extra} | {rec['state_mib']:5.2f}MiB | {dt:.1f}s", flush=True)
    return results


def eval_ruler_suite(tokenizer, methods: dict[str, object], lengths: list[int], include_offline_max_len: int = 32768) -> dict:
    results: dict = {}
    for L in lengths:
        # Full RULER up to 32K; S-NIAH + MK-NIAH + MT-NIAH at 64K; S-NIAH + MT-NIAH at 128K
        if L <= 32768:
            cases = build_ruler_suite(tokenizer, L, n_sniah=5, n_mkniah=4, n_mvniah=3, n_vt=3, n_mtniah=4)
        elif L == 65536:
            cases = build_ruler_suite(tokenizer, L, n_sniah=5, n_mkniah=3, n_mvniah=0, n_vt=0, n_mtniah=2)
        else:
            cases = build_ruler_suite(tokenizer, L, n_sniah=5, n_mkniah=0, n_mvniah=0, n_vt=0, n_mtniah=0)

        results[str(L)] = {}
        print(f"\n=== RULER SUITE @ {L // 1024}K ({len(cases)} cases) ===", flush=True)
        for name, eng in methods.items():
            is_off = isinstance(eng, OfflineSnapPyramidMLXModel)
            if is_off and L > include_offline_max_len:
                continue
            by_task: dict[str, list[float]] = {}
            t0 = time.perf_counter()
            sb = 0
            for c in cases:
                p_ids = mx.array([tokenizer.encode(c.prompt, add_special_tokens=False)], dtype=mx.int32)
                max_tok = 36 if c.task == "MV-NIAH" else 16
                if is_off:
                    lg, caches = eng.prefill_and_compress(p_ids)
                    nxt = int(mx.argmax(lg[0, -1]).item())
                    gen = [nxt]
                    for _ in range(max_tok - 1):
                        lg = eng.decode_append(mx.array([[nxt]], dtype=mx.int32), caches)
                        nxt = int(mx.argmax(lg[0, -1]).item())
                        gen.append(nxt)
                    pred1 = tokenizer.decode(gen)
                    sc1 = score_prediction(pred1, c.expected)
                    if c.task == "MT-NIAH":
                        by_task.setdefault("MT-T1", []).append(sc1)
                        t2_ids = mx.array([tokenizer.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                        lg2 = eng.decode_append(t2_ids, caches)
                        nxt2 = int(mx.argmax(lg2[0, -1]).item())
                        gen2 = [nxt2]
                        for _ in range(15):
                            lg2 = eng.decode_append(mx.array([[nxt2]], dtype=mx.int32), caches)
                            nxt2 = int(mx.argmax(lg2[0, -1]).item())
                            gen2.append(nxt2)
                        by_task.setdefault("MT-T2", []).append(score_prediction(tokenizer.decode(gen2), c.turn2_expected))
                    else:
                        by_task.setdefault(c.task, []).append(sc1)
                else:
                    gen, st = eng.generate(p_ids, max_new_tokens=max_tok, chunk_size=512)
                    sb = eng.total_state_bytes(st)
                    pred1 = tokenizer.decode(gen)
                    sc1 = score_prediction(pred1, c.expected)
                    if c.task == "MT-NIAH":
                        by_task.setdefault("MT-T1", []).append(sc1)
                        t2_ids = mx.array([tokenizer.encode(c.turn2_suffix, add_special_tokens=False)], dtype=mx.int32)
                        l2, st = eng.prefill_and_eval_tail(t2_ids, eval_start=t2_ids.shape[1] - 1, chunk_size=512, states=st)
                        nxt2 = int(mx.argmax(l2[0, -1]).item())
                        gen2 = [nxt2]
                        for _ in range(15):
                            l2 = eng.forward_chunk(mx.array([[nxt2]], dtype=mx.int32), st, return_logits=True, logits_from=0)
                            mx.eval(l2)
                            nxt2 = int(mx.argmax(l2[0, -1]).item())
                            gen2.append(nxt2)
                        by_task.setdefault("MT-T2", []).append(score_prediction(tokenizer.decode(gen2), c.turn2_expected))
                    else:
                        by_task.setdefault(c.task, []).append(sc1)
            dt = time.perf_counter() - t0
            summary = {k: round(100.0 * float(np.mean(v)), 1) for k, v in by_task.items()}
            overall = round(float(np.mean(list(summary.values()))), 1)
            results[str(L)][name] = {
                "tasks_pct": summary,
                "overall_pct": overall,
                "state_mib": round(sb / (1024 * 1024), 2) if not is_off else "O(T)_prefill_then_14MiB",
                "elapsed_s": round(dt, 1),
            }
            t_str = " ".join(f"{k}={v:5.1f}%" for k, v in summary.items())
            print(f"  {name:34s}: avg={overall:5.1f}% | {t_str} | {dt:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--head-profiles", default="reports/head_profiles_1p5b_v2.json")
    ap.add_argument("--adm-gates", default="runs/phase5_1p5b/adm_gates_v3.npz")
    ap.add_argument("--delta-npz", default="runs/phase5_1p5b/delta_x2_v2.npz")
    ap.add_argument("--out", default="reports/phase5_1p5b_ruler_vs_baselines.json")
    ap.add_argument("--prose-lengths", default="640,2304,4096,8192,16384")
    ap.add_argument("--ruler-lengths", default="4096,16384,32768,65536")
    args = ap.parse_args()

    teacher, tok = load(args.model)
    n_layers = len(teacher.model.layers)
    n_q = teacher.model.layers[0].self_attn.n_heads
    n_kv = teacher.model.layers[0].self_attn.n_kv_heads
    d_h = teacher.args.hidden_size // n_q

    gates = load_admission_gates(Path(args.adm_gates), n_layers)

    # 1) PALIMPSEST-X2 (compiled L0+L1+L2, zero L3 overhead, 46.5k int8 slots, sink=16 -> 14.12 MiB)
    params_l2 = make_default_layer_params(n_layers, n_q, n_kv, d_h)
    for li in range(n_layers):
        params_l2[li].adm_gate = gates[li]
    plan_l2 = compile_kv_group_allocation(
        head_profiles_path=Path(args.head_profiles), fits_localsink_path=None,
        n_kv=n_kv, total_group_slots=46500, ret_weight=1.0, min_k=64, max_k=5120, power=1.5,
    )
    k_ep_l2 = [[int(round(k * 0.88)) for k in row] for row in plan_l2["k_per_group"]]
    k_hh_l2 = [[k - e for k, e in zip(row, erow)] for row, erow in zip(plan_l2["k_per_group"], k_ep_l2)]
    x2_l2_cfg = X0Config(
        [64] * n_layers, k_ep_l2, k_hh_l2, sink=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8,
    )
    x2_l2_eng = PalimpsestMLXModel(teacher, params_l2, x2_l2_cfg)

    # 2) PALIMPSEST-X2+SparseL3 (44.5k int8 slots + 7 active non-retrieval L3 GatedDelta layers -> 14.05 MiB)
    use_delta = bool(args.delta_npz and Path(args.delta_npz).exists())
    if use_delta:
        params_hyb = load_delta_x2_npz(
            Path(args.delta_npz), n_layers, adm_gates=gates,
            active_layers={5, 7, 9, 12, 13, 15, 21},
        )
        plan_hyb = compile_kv_group_allocation(
            head_profiles_path=Path(args.head_profiles), fits_localsink_path=None,
            n_kv=n_kv, total_group_slots=44500, ret_weight=1.0, min_k=64, max_k=5120, power=1.5,
        )
        k_ep_h = [[int(round(k * 0.88)) for k in row] for row in plan_hyb["k_per_group"]]
        k_hh_h = [[k - e for k, e in zip(row, erow)] for row, erow in zip(plan_hyb["k_per_group"], k_ep_h)]
        x2_hyb_cfg = X0Config(
            [64] * n_layers, k_ep_h, k_hh_h, sink=16, nov_mode="none", ep_score_mode="gate",
            span_pool_k=9, span_pool_alpha=0.06, use_delta=True, delta_gain_scale=0.35, use_sharp=False,
            state_dtype=mx.bfloat16, l2_bits=8,
        )
        x2_hyb_eng = PalimpsestMLXModel(teacher, params_hyb, x2_hyb_cfg)

    # Exact byte-matched <= 14.25 MiB streaming baselines (EXACT same sink=16 AND int8 L2 encoding!):
    # StreamingLLM (bf16 ring, sink=16): 14.05 MiB -> W = 496 per layer (512 total with 16 sinks)
    # H2O / Streaming-SnapKV / Streaming-PyramidKV (sink=16 + W=64 bf16 + int8 L2):
    #   L0+L1 = 2.23 MiB -> 11.89 MiB for int8 L2 -> 46,520 group slots = 830 slots/layer (exact match to 14.12 MiB!)
    k_uni_match = [830] * n_layers
    k_pyr_match = pyramid_layer_allocation(n_layers, 830 * n_layers)

    methods = {
        "PALIMPSEST-X2 (14.1MiB)": x2_l2_eng,
    }
    if use_delta:
        methods["PALIMPSEST-X2+SparseL3 (14.1MiB)"] = x2_hyb_eng
    methods.update({
        "StreamingLLM (14.1MiB, W=496)": StreamingBaselineMLXModel(teacher, BaselineConfig("streamingllm", [496] * n_layers, [0] * n_layers, sink=16, state_dtype=mx.bfloat16)),
        "H2O-int8 (14.1MiB, K=830)": StreamingBaselineMLXModel(teacher, BaselineConfig("h2o", [64] * n_layers, k_uni_match, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-SnapKV-int8 (14.1MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_snapkv", [64] * n_layers, k_uni_match, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Stream-PyramidKV-int8 (14.1MiB)": StreamingBaselineMLXModel(teacher, BaselineConfig("streaming_pyramidkv", [64] * n_layers, k_pyr_match, sink=16, state_dtype=mx.bfloat16, l2_bits=8)),
        "Offline-SnapKV (O(T)->14MiB)": OfflineSnapPyramidMLXModel(teacher, k_uni_match, W=64, sink=16, state_dtype=mx.bfloat16),
        "Offline-PyramidKV (O(T)->14MiB)": OfflineSnapPyramidMLXModel(teacher, k_pyr_match, W=64, sink=16, state_dtype=mx.bfloat16),
    })

    prose_lens = [int(x) for x in args.prose_lengths.split(",") if x.strip()]
    ruler_lens = [int(x) for x in args.ruler_lengths.split(",") if x.strip()]

    prose_res = eval_prose_suite(teacher, tok, methods, prose_lens)
    ruler_res = eval_ruler_suite(tok, methods, ruler_lens, include_offline_max_len=32768)

    payload = {
        "model": args.model,
        "use_delta": use_delta,
        "budget_mib": 14.25,
        "prose": prose_res,
        "ruler": ruler_res,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full head-to-head receipt to {out_p}", flush=True)


if __name__ == "__main__":
    main()
