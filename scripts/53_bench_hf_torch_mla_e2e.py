#!/usr/bin/env python3
"""End-to-End HuggingFace DeepSeek-V3/V2 MLA + vLLM v1 HorizonKVConnector Benchmark.

Benchmarks real end-to-end `transformers.DeepseekV3ForCausalLM` (or a user-supplied
`--model` HuggingFace DeepSeek-V2/V3/R1 checkpoint) with `wrap_hf_deepseek_mla`,
Level-2 Super-Boxes (`SBOX-8`), `tier_policy`, cold `save_session()`/`load_session()`
exact logit parity, AND full multi-layer vLLM v1 `HorizonKVConnector` roundtrip
(using the vLLM 0.32.0+ keyword `HorizonKVConnector(vllm_config=..., role=..., kv_cache_config=...)`
constructor) on `--device cuda | mps | cpu`.

Runs 4 end-to-end checks and optionally writes a JSON receipt (`--out`):
  1. Exact short-context E2E parity (`T = --short-len`): Stock HF `DynamicCache` vs
     `wrap_hf_deepseek_mla(model)` -> prefill max abs logit diff & greedy `--gen-steps`
     exact token match.
  2. Long-context E2E KV compression & throughput (`T = --long-len`): Full Transformer
     prefill + `--gen-steps` decode comparing Stock `DynamicCache` KV bytes vs
     HorizonKV active GPU/device KV bytes (`kv_compression_x`), Host RAM bytes,
     NVMe disk bytes (`.blk` + `.box` + `.sbox`), and decode tok/s.
  3. Cold `save_session()` -> `load_session()` exact E2E resume: Persists the
     `--long-len` session to NVMe, cold-opens in a fresh wrapper, measures `save_ms`
     and `cold_open_ms`, and verifies exact next-token logit parity against live decode.
  4. vLLM v1 `HorizonKVConnector` multi-layer roundtrip on target device: Instantiates
     `HorizonKVConnector(vllm_config=..., role=KVConnectorRole.WORKER, kv_cache_config=...)`,
     saves all layers via `save_kv_layer` + `wait_for_save`, reloads cold via
     `start_load_kv` (`full_restore` paged KV scatter + `dc_box_demand`), verifying
     target-device placement and numerical parity.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import inspect
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM, DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from horizonkv.torch_mla import (
    TorchHorizonMLASession,
    prefill_torch_mla_layerwise_l4,
    torch_mla_absorbed_attention,
    wrap_hf_deepseek_mla,
)
from horizonkv.vllm_connector import (
    HorizonKVConnector,
    KVConnectorRole,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _resolve_device(device_arg: str) -> torch.device:
    req = str(device_arg).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Requested --device mps, but Apple MPS is not available.")
    return torch.device(req)


def _resolve_dtype(dtype_arg: Optional[str], device: torch.device) -> tuple[str, torch.dtype]:
    if dtype_arg is None:
        name = "bfloat16" if device.type == "cuda" else "float32"
    else:
        name = str(dtype_arg).strip().lower()
    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_arg!r}")
    return name, mapping[name]


def _filter_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _cache_kwarg_name(model: torch.nn.Module) -> str:
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _dynamic_cache_bytes(dc: Any) -> int:
    """Measure exact live tensor bytes held in a HuggingFace `DynamicCache` (Transformers 4.x & 5.x)."""
    total = 0
    if hasattr(dc, "layers") and dc.layers is not None:
        for layer in dc.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr, None)
                if isinstance(t, torch.Tensor):
                    total += int(t.numel() * t.element_size())
    elif hasattr(dc, "key_cache") and hasattr(dc, "value_cache"):
        for t in list(dc.key_cache) + list(dc.value_cache):
            if isinstance(t, torch.Tensor):
                total += int(t.numel() * t.element_size())
    return total


def _build_or_load_model(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    if args.model:
        t0 = time.perf_counter()
        # Prefer native transformers DeepseekV2/V3 implementation first (Transformers 5.x removed legacy
        # FX helpers imported by 2024 remote-code checkpoints; Issue #31); fall back to trust_remote_code.
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                dtype=dtype,
                trust_remote_code=False,
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                args.model,
                dtype=dtype,
                trust_remote_code=True,
            )
        model = model.to(device=device, dtype=dtype).eval()
        load_sec = time.perf_counter() - t0
        cfg = model.config
        info = {
            "source": "pretrained",
            "model_id": str(args.model),
            "model_class": model.__class__.__name__,
            "num_layers": int(getattr(cfg, "num_hidden_layers")),
            "hidden_size": int(getattr(cfg, "hidden_size")),
            "num_heads": int(getattr(cfg, "num_attention_heads")),
            "kv_lora_rank": int(getattr(cfg, "kv_lora_rank")),
            "qk_nope_head_dim": int(getattr(cfg, "qk_nope_head_dim")),
            "qk_rope_head_dim": int(getattr(cfg, "qk_rope_head_dim")),
            "v_head_dim": int(getattr(cfg, "v_head_dim")),
            "vocab_size": int(getattr(cfg, "vocab_size")),
            "model_init_sec": load_sec,
        }
        return model, info

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    q_lora_rank = min(args.hidden_size, max(args.kv_lora_rank, 128))
    max_pos = max(16384, args.long_len + args.gen_steps + 256)
    cfg = DeepseekV3Config(
        hidden_size=args.hidden_size,
        intermediate_size=args.hidden_size * 2,
        moe_intermediate_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_heads,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=args.kv_lora_rank,
        qk_nope_head_dim=args.qk_nope_head_dim,
        qk_rope_head_dim=args.qk_rope_head_dim,
        v_head_dim=args.v_head_dim,
        vocab_size=args.vocab_size,
        max_position_embeddings=max_pos,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=args.layers,
        rope_interleave=True,
        _attn_implementation="eager",
    )
    model = DeepseekV3ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    init_sec = time.perf_counter() - t0
    info = {
        "source": "synthetic",
        "model_id": "synthetic-DeepseekV3ForCausalLM",
        "model_class": model.__class__.__name__,
        "num_layers": int(args.layers),
        "hidden_size": int(args.hidden_size),
        "num_heads": int(args.num_heads),
        "q_lora_rank": int(q_lora_rank),
        "kv_lora_rank": int(args.kv_lora_rank),
        "qk_nope_head_dim": int(args.qk_nope_head_dim),
        "qk_rope_head_dim": int(args.qk_rope_head_dim),
        "v_head_dim": int(args.v_head_dim),
        "vocab_size": int(args.vocab_size),
        "model_init_sec": init_sec,
    }
    return model, info


@torch.no_grad()
def _run_prefill_and_greedy_decode(
    model: torch.nn.Module,
    cache_obj: Any,
    cache_kw: str,
    prompt_ids: torch.Tensor,
    *,
    gen_steps: int,
    chunk_size: int,
    device: torch.device,
    prefill_mode: str = "streaming",
    record_all_step_logits: bool = False,
    on_after_prefill: Optional[Any] = None,
) -> dict[str, Any]:
    T = int(prompt_ids.shape[1])
    _sync_device(device)
    t_pre0 = time.perf_counter()
    last_logits: Optional[torch.Tensor] = None
    use_layerwise = (
        prefill_mode == "layerwise"
        and isinstance(cache_obj, TorchHorizonMLASession)
        and int(cache_obj.offset) == 0
    )
    if use_layerwise:
        out_lw = prefill_torch_mla_layerwise_l4(
            model, prompt_ids, cache_obj, chunk_q=chunk_size, return_last_only=True
        )
        last_logits = out_lw[0, -1, :].detach().float().cpu()
    else:
        for s0 in range(0, T, chunk_size):
            s1 = min(s0 + chunk_size, T)
            out = model(prompt_ids[:, s0:s1], **{cache_kw: cache_obj, "use_cache": True})
            last_logits = out.logits[0, -1, :].detach().float().cpu()
    _sync_device(device)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    assert last_logits is not None

    hook_result: Any = None
    if on_after_prefill is not None:
        hook_result = on_after_prefill()

    next_tok_id = int(torch.argmax(last_logits).item())
    generated: list[int] = [next_tok_id]
    step_logits: list[torch.Tensor] = [last_logits] if record_all_step_logits else []
    first_decode_logits: Optional[torch.Tensor] = None

    _sync_device(device)
    t_dec0 = time.perf_counter()
    for step in range(gen_steps):
        inp = torch.tensor([[next_tok_id]], device=device, dtype=torch.long)
        out = model(inp, **{cache_kw: cache_obj, "use_cache": True})
        logits_cpu = out.logits[0, -1, :].detach().float().cpu()
        if step == 0:
            first_decode_logits = logits_cpu
        if record_all_step_logits:
            step_logits.append(logits_cpu)
        next_tok_id = int(torch.argmax(logits_cpu).item())
        if step + 1 < gen_steps:
            generated.append(next_tok_id)
    _sync_device(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    decode_tok_s = float(gen_steps) / max(decode_ms / 1000.0, 1e-9)

    return {
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "decode_tok_per_sec": decode_tok_s,
        "prefill_last_logits": last_logits,
        "first_decode_logits": first_decode_logits,
        "generated_tokens": generated,
        "step_logits": step_logits,
        "hook_result": hook_result,
    }


def _run_vllm_connector_roundtrip(
    *,
    work_dir: Path,
    model_info: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    dtype_name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Check 4: Full multi-layer vLLM v1 HorizonKVConnector save + full_restore + dc_box_demand."""
    nvme_dir = work_dir / "vllm_connector_store"
    d_c = int(model_info["kv_lora_rank"])
    d_pe = int(model_info["qk_rope_head_dim"])
    num_layers = int(model_info["num_layers"])
    num_heads = min(int(model_info["num_heads"]), 8)
    sink = int(args.sink)
    hot_window = int(args.hot_window)
    box_B = 16
    block_size = 16

    # Pick exact B=16-aligned sequence length with >= 256 cold tokens so SBOX-8 builds >= 2 superboxes
    min_T = sink + hot_window + max(256, 16 * box_B)
    T = min(args.long_len, max(1024, ((min_T + block_size - 1) // block_size) * block_size))
    T = (T // block_size) * block_size
    n_cold = T - sink - hot_window
    if n_cold < 128:
        T = ((sink + hot_window + 256 + block_size - 1) // block_size) * block_size
        n_cold = T - sink - hot_window
    n_blocks_cold = n_cold // box_B
    num_req_blocks = T // block_size
    total_pool_blocks = num_req_blocks + 16

    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed + 404)

    c_orig: list[torch.Tensor] = []
    pe_orig: list[torch.Tensor] = []
    needle_positions: list[int] = []
    needle_c_list: list[torch.Tensor] = []
    needle_pe_list: list[torch.Tensor] = []

    for li in range(num_layers):
        # Plant a distinct high-SNR needle per layer in the cold region (including block boundaries)
        blk_idx = max(1, min(n_blocks_cold - 2, ((li + 1) * n_blocks_cold) // (num_layers + 1)))
        pos = sink + blk_idx * box_B + (box_B - 1 if li % 2 == 0 else 0)
        needle_positions.append(pos)

        nc = F.normalize(torch.randn((d_c,), generator=g, dtype=torch.float32), dim=-1) * math.sqrt(float(d_c))
        npe = F.normalize(torch.randn((d_pe,), generator=g, dtype=torch.float32), dim=-1) * math.sqrt(float(d_pe))
        c_t = torch.randn((T, d_c), generator=g, dtype=torch.float32) * 0.5
        pe_t = torch.randn((T, d_pe), generator=g, dtype=torch.float32) * 0.5
        c_t[pos] = nc * 2.5
        pe_t[pos] = npe * 2.5
        c_orig.append(c_t.to(device=device, dtype=dtype))
        pe_orig.append(pe_t.to(device=device, dtype=dtype))
        needle_c_list.append(nc.to(device=device, dtype=dtype))
        needle_pe_list.append(npe.to(device=device, dtype=dtype))

    token_ids = [70000 + i for i in range(T)]
    layer_names = [f"model.layers.{li}.self_attn.attn" for li in range(num_layers)]
    mock_kcc = SimpleNamespace(num_layers=num_layers, num_blocks=total_pool_blocks)

    def _make_vllm_cfg(mode: str, allow_demand: bool = False) -> Any:
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    kv_lora_rank=d_c,
                    qk_rope_head_dim=d_pe,
                    num_hidden_layers=num_layers,
                ),
                dtype=dtype,
                model=model_info["model_id"],
            ),
            cache_config=SimpleNamespace(block_size=block_size),
            device_config=SimpleNamespace(device_type=device.type),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={
                    "nvme_dir": str(nvme_dir),
                    "sink": sink,
                    "hot_window": hot_window,
                    "box_block_size": box_B,
                    "sbox_size": int(args.sbox_size),
                    "box_index_mode": str(args.box_index_mode),
                    "tier_policy": str(args.tier_policy),
                    "host_ram_budget_mib": args.host_ram_budget_mib,
                    "box_top_blocks": 8,
                    "top_tokens": 32,
                    "k_per_query": 4,
                    "max_cand_blocks": 16,
                    "max_l4_tokens": 128,
                    "mode": mode,
                    "allow_external_demand_attention": allow_demand,
                    "device": str(device),
                    "dtype": dtype_name,
                }
            ),
        )

    # 1. Save all layers via keyword vllm_config=... constructor (Issue #11 API)
    _sync_device(device)
    t_save0 = time.perf_counter()
    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("full_restore"),
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as writer:
        writer.schedule_save("req-e2e-save", token_ids, session_id="e2e-vllm-sess")
        meta = writer.build_connector_meta(scheduler_output=None)
        writer.bind_connector_metadata(meta)
        for s0 in range(0, T, 256):
            s1 = min(s0 + 256, T)
            for li, lname in enumerate(layer_names):
                writer.save_kv_layer(
                    lname,
                    (c_orig[li][s0:s1], pe_orig[li][s0:s1]),
                    attn_metadata={"request_id": "req-e2e-save"},
                )
        save_tel = writer.wait_for_save()
        writer.clear_connector_metadata()
    _sync_device(device)
    vllm_save_ms = (time.perf_counter() - t_save0) * 1000.0

    sdir = Path(save_tel["sessions"]["req-e2e-save"]["session_dir"])
    sbox_files_created = sum(
        1 for li in range(num_layers) if (sdir / f"layer_{li:03d}.mla.sbox").is_file()
    )

    # 2. Cold reload A: full_restore into non-contiguous paged KV caches on target device
    perm = torch.randperm(total_pool_blocks, generator=g).tolist()
    alloc_block_ids = perm[:num_req_blocks]
    free_block_ids = perm[num_req_blocks:]
    kv_caches = {
        lname: torch.zeros((total_pool_blocks, block_size, d_c + d_pe), device=device, dtype=dtype)
        for lname in layer_names
    }

    full_hot_sink_max_diff = 0.0
    full_cold_max_diff = 0.0
    full_min_cos = 1.0
    full_all_on_device = True
    free_blocks_untouched = True

    _sync_device(device)
    t_fr0 = time.perf_counter()
    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("full_restore"),
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as restorer:
        matched, _ = restorer.get_num_new_matched_tokens("req-e2e-fr", token_ids + [99999], 0)
        assert matched == T
        restorer.update_state_after_alloc("req-e2e-fr", blocks=alloc_block_ids, num_external_tokens=matched)
        restorer.bind_connector_metadata(restorer.build_connector_meta(scheduler_output=None))
        restorer.start_load_kv(forward_context={"kv_caches": kv_caches}, return_restored_tensors=True)
        for li, lname in enumerate(layer_names):
            c_out, pe_out, pos_out, _ = restorer.wait_for_layer_load(lname)
            if (
                c_out.device.type != device.type
                or pe_out.device.type != device.type
                or pos_out.device.type != device.type
                or kv_caches[lname].device.type != device.type
            ):
                full_all_on_device = False
            if float(kv_caches[lname][free_block_ids].abs().max().item()) != 0.0:
                free_blocks_untouched = False

            scattered = kv_caches[lname][alloc_block_ids].reshape(T, d_c + d_pe)
            c_paged = scattered[:, :d_c]
            pe_paged = scattered[:, d_c:]

            sink_diff = max(
                float((c_paged[:sink].float() - c_orig[li][:sink].float()).abs().max().item()),
                float((pe_paged[:sink].float() - pe_orig[li][:sink].float()).abs().max().item()),
            )
            hot_diff = max(
                float((c_paged[-hot_window:].float() - c_orig[li][-hot_window:].float()).abs().max().item()),
                float((pe_paged[-hot_window:].float() - pe_orig[li][-hot_window:].float()).abs().max().item()),
            )
            full_hot_sink_max_diff = max(full_hot_sink_max_diff, sink_diff, hot_diff)

            cold_sl = slice(sink, T - hot_window)
            cold_diff = max(
                float((c_paged[cold_sl].float() - c_orig[li][cold_sl].float()).abs().max().item()),
                float((pe_paged[cold_sl].float() - pe_orig[li][cold_sl].float()).abs().max().item()),
            )
            full_cold_max_diff = max(full_cold_max_diff, cold_diff)

            ref_cat = torch.cat([c_orig[li].float(), pe_orig[li].float()], dim=-1).reshape(1, -1)
            cos_v = float(F.cosine_similarity(scattered.float().reshape(1, -1), ref_cat).item())
            full_min_cos = min(full_min_cos, cos_v)
    _sync_device(device)
    full_restore_ms = (time.perf_counter() - t_fr0) * 1000.0

    # 3. Cold reload B: dc_box_demand sparse retrieval on target device
    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
    demand_all_on_device = True
    demand_prune_ratios: list[float] = []
    demand_needle_hits = 0
    demand_min_cos = 1.0

    _sync_device(device)
    t_dm0 = time.perf_counter()
    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("dc_box_demand", allow_demand=True),
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as worker:
        matched, _ = worker.get_num_new_matched_tokens("req-e2e-dm", token_ids + [99999], 0)
        assert matched == T
        worker.update_state_after_alloc("req-e2e-dm", blocks=None, num_external_tokens=matched)
        worker.bind_connector_metadata(worker.build_connector_meta(scheduler_output=None))
        worker.start_load_kv(forward_context=None)

        for li, lname in enumerate(layer_names):
            q_abs = (
                F.normalize(torch.randn((num_heads, 1, d_c), generator=g, dtype=torch.float32), dim=-1)
                * math.sqrt(float(d_c))
            ).to(device=device, dtype=dtype)
            q_pe = (
                F.normalize(torch.randn((num_heads, 1, d_pe), generator=g, dtype=torch.float32), dim=-1)
                * math.sqrt(float(d_pe))
            ).to(device=device, dtype=dtype)
            q_abs[0, 0] = needle_c_list[li]
            q_pe[0, 0] = needle_pe_list[li]

            c_kv, k_pe, positions, stats = worker.wait_for_layer_load(
                lname,
                q_nope_abs=q_abs,
                q_pe=q_pe,
            )
            if (
                c_kv.device.type != device.type
                or k_pe.device.type != device.type
                or positions.device.type != device.type
            ):
                demand_all_on_device = False
            demand_prune_ratios.append(float(stats.get("prune_ratio", 0.0)))

            pos_set = set(positions.detach().cpu().tolist())
            if needle_positions[li] in pos_set:
                demand_needle_hits += 1

            out_dc = torch_mla_absorbed_attention(q_abs, q_pe, c_kv, k_pe, scale=attn_scale)
            out_ref = torch_mla_absorbed_attention(q_abs, q_pe, c_orig[li], pe_orig[li], scale=attn_scale)
            cos_v = float(
                F.cosine_similarity(
                    out_dc[0, 0].float().unsqueeze(0),
                    out_ref[0, 0].float().unsqueeze(0),
                ).item()
            )
            demand_min_cos = min(demand_min_cos, cos_v)
    _sync_device(device)
    demand_ms = (time.perf_counter() - t_dm0) * 1000.0

    passed = (
        full_all_on_device
        and free_blocks_untouched
        and demand_all_on_device
        and full_hot_sink_max_diff < (1e-4 if dtype == torch.float32 else 2e-2)
        and full_min_cos > 0.999
        and demand_needle_hits == num_layers
        and demand_min_cos > 0.999
    )

    return {
        "keyword_vllm_config_api": True,
        "device": str(device),
        "num_layers": num_layers,
        "tokens": T,
        "sbox_size": int(args.sbox_size),
        "sbox_files_created": sbox_files_created,
        "save_ms": vllm_save_ms,
        "nvme_bytes": int(save_tel["nvme_bytes"]),
        "save_host_bytes": int(save_tel["host_bytes"]),
        "full_restore_ms": full_restore_ms,
        "full_restore_all_on_target_device": full_all_on_device,
        "full_restore_free_blocks_untouched": free_blocks_untouched,
        "full_restore_hot_sink_max_abs_diff": full_hot_sink_max_diff,
        "full_restore_cold_int8_max_abs_diff": full_cold_max_diff,
        "full_restore_min_cosine": full_min_cos,
        "dc_box_demand_ms": demand_ms,
        "dc_box_demand_all_on_target_device": demand_all_on_device,
        "dc_box_mean_prune_ratio": (
            sum(demand_prune_ratios) / len(demand_prune_ratios) if demand_prune_ratios else 0.0
        ),
        "dc_box_needle_hits": f"{demand_needle_hits}/{num_layers}",
        "dc_box_min_attn_cosine": demand_min_cos,
        "passed": passed,
    }


def _collect_provenance(
    args: argparse.Namespace,
    device: torch.device,
    dtype_name: str,
    model_info: dict[str, Any],
) -> dict[str, Any]:
    src_hashes: dict[str, str] = {}
    for rel in (
        "horizonkv/torch_mla.py",
        "horizonkv/vllm_connector.py",
        "scripts/53_bench_hf_torch_mla_e2e.py",
    ):
        fp = REPO_ROOT / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]

    prov: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_hip": getattr(torch.version, "hip", None),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "device": str(device),
        "dtype": dtype_name,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "source_sha256": src_hashes,
        "argv": list(sys.argv),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        prov["gpu_name"] = props.name
        gcn_arch = getattr(props, "gcnArchName", None)
        if gcn_arch:
            prov["gpu_arch"] = gcn_arch

    if model_info["source"] == "pretrained":
        prov["methodology_note"] = (
            f"End-to-end HuggingFace pretrained checkpoint ({model_info['model_id']}, "
            f"{model_info['model_class']}) benchmark executing full Transformer MLA + MLP layers: "
            f"(1) exact short-context parity vs Stock HF DynamicCache at T={args.short_len}, "
            f"(2) long-context KV compression & decode throughput at T={args.long_len}, "
            f"(3) cold NVMe save_session/load_session exact next-token logit resume, and "
            f"(4) vLLM v1 HorizonKVConnector keyword-API multi-layer roundtrip on {device}."
        )
    else:
        prov["methodology_note"] = (
            f"End-to-end real HuggingFace transformers.DeepseekV3ForCausalLM architecture "
            f"({model_info['num_layers']}L, H={model_info['num_heads']}, hidden={model_info['hidden_size']}, "
            f"kv_lora_rank={model_info['kv_lora_rank']}, qk_rope_head_dim={model_info['qk_rope_head_dim']}, "
            f"random weights, full Transformer MLA+MLP forward passes): "
            f"(1) exact short-context parity vs Stock HF DynamicCache at T={args.short_len}, "
            f"(2) long-context KV compression & decode throughput at T={args.long_len}, "
            f"(3) cold NVMe save_session/load_session exact next-token logit resume, and "
            f"(4) vLLM v1 HorizonKVConnector keyword-API multi-layer roundtrip on {device}."
        )
    return prov


def _print_summary(receipt: dict[str, Any]) -> None:
    prov = receipt["provenance"]
    mi = receipt["model"]
    c1 = receipt["check_1_short_context_parity"]
    c2 = receipt["check_2_long_context_compression"]
    c3 = receipt["check_3_cold_session_resume"]
    c4 = receipt["check_4_vllm_connector_roundtrip"]

    print("=" * 88)
    print(
        f"HorizonKV End-to-End HF DeepseekV3 MLA + vLLM v1 Benchmark "
        f"({mi['model_id']}, {mi['num_layers']}L, {prov['device']}/{prov['dtype']})"
    )
    print(
        f"  PyTorch {prov['torch_version']} | Transformers {prov['transformers_version']} | "
        f"MPS={prov['mps_available']} | CUDA={prov['torch_cuda']}"
    )
    print("=" * 88)
    print(
        f"  [1] Short-Context Parity (T={c1['short_len']}, gen={c1['gen_steps']}): "
        f"prefill_max_diff={c1['prefill_max_abs_logit_diff']:.3e} | "
        f"decode_max_diff={c1['decode_max_abs_logit_diff']:.3e} | "
        f"tokens={c1['exact_tokens_matched']}/{c1['gen_steps']} "
        f"[{'PASS' if c1['passed'] else 'FAIL'}]"
    )
    print(
        f"  [2] Long-Context E2E (T={c2['long_len']}, hot={c2['hot_window']}, SBOX-{c2['sbox_size']}):"
    )
    print(
        f"      Stock DynamicCache KV : {c2['stock_kv_mib']:.3f} MiB "
        f"| prefill={c2['stock_prefill_ms']:.1f} ms | decode={c2['stock_decode_tok_per_sec']:.1f} tok/s"
    )
    print(
        f"      HorizonKV Active KV   : {c2['hkv_gpu_kv_mib']:.3f} MiB "
        f"({c2['kv_compression_x']:.2f}x compression) "
        f"| prefill={c2['hkv_prefill_ms']:.1f} ms | decode={c2['hkv_decode_tok_per_sec']:.1f} tok/s"
    )
    print(
        f"      Host RAM / NVMe Disk  : host={c2['hkv_host_ram_mib']:.4f} MiB ({c2['hkv_host_ram_bytes']:,} B) "
        f"| nvme={c2['hkv_disk_mib']:.3f} MiB (.sbox={c2['hkv_sbox_disk_mib']:.4f} MiB)"
    )
    print(
        f"  [3] Cold Save/Resume (T={c3['resumed_seq_len']}): "
        f"save={c3['save_ms']:.2f} ms | cold_open={c3['cold_open_ms']:.2f} ms | "
        f"max_logit_diff={c3['cold_resume_max_logit_diff']:.3e} | "
        f"top1_match={c3['cold_resume_top1_match']} "
        f"[{'PASS' if c3['passed'] else 'FAIL'}]"
    )
    print(
        f"  [4] vLLM v1 HorizonKVConnector ({c4['num_layers']}L x {c4['tokens']} tok on {c4['device']}): "
        f"save={c4['save_ms']:.2f} ms (.sbox={c4['sbox_files_created']}/{c4['num_layers']}) | "
        f"full_restore={c4['full_restore_ms']:.2f} ms (hot_diff={c4['full_restore_hot_sink_max_abs_diff']:.2e}, "
        f"cos={c4['full_restore_min_cosine']:.5f}) | "
        f"dc_box={c4['dc_box_demand_ms']:.2f} ms (prune={c4['dc_box_mean_prune_ratio']*100:.1f}%, "
        f"needles={c4['dc_box_needle_hits']}, cos={c4['dc_box_min_attn_cosine']:.5f}) "
        f"[{'PASS' if c4['passed'] else 'FAIL'}]"
    )
    print("-" * 88)
    print(
        f"  OVERALL: {'ALL 4 CHECKS PASSED' if receipt['all_passed'] else 'FAILED'} "
        f"(total wall time: {receipt['total_wall_sec']:.2f} s)"
    )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end HF DeepseekV3ForCausalLM + wrap_hf_deepseek_mla + vLLM v1 HorizonKVConnector benchmark."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Target device (default: auto -> cuda -> mps -> cpu)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional HF model ID or local path (e.g. deepseek-ai/DeepSeek-V2-Lite-Chat); omits to use synthetic DeepseekV3ForCausalLM",
    )
    parser.add_argument(
        "--synthetic-model",
        action="store_true",
        help="Explicitly use synthetic multi-layer transformers.DeepseekV3ForCausalLM (default when --model is omitted)",
    )
    parser.add_argument("--layers", type=int, default=8, help="Synthetic model layers (default: 8)")
    parser.add_argument("--hidden-size", type=int, default=512, help="Synthetic model hidden_size (default: 512)")
    parser.add_argument("--num-heads", type=int, default=8, help="Synthetic model num_attention_heads (default: 8)")
    parser.add_argument("--kv-lora-rank", type=int, default=256, help="Synthetic model kv_lora_rank (default: 256)")
    parser.add_argument("--qk-nope-head-dim", type=int, default=64, help="Synthetic model qk_nope_head_dim (default: 64)")
    parser.add_argument("--qk-rope-head-dim", type=int, default=32, help="Synthetic model qk_rope_head_dim (default: 32)")
    parser.add_argument("--v-head-dim", type=int, default=64, help="Synthetic model v_head_dim (default: 64)")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Synthetic model vocab_size (default: 4096)")
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["float32", "bfloat16", "float16"],
        help="Model/cache dtype (default: float32 on cpu/mps for exact parity, bfloat16 on cuda)",
    )
    parser.add_argument("--short-len", type=int, default=64, help="Check 1 short prompt length (default: 64)")
    parser.add_argument("--long-len", type=int, default=4096, help="Check 2/3 long prompt length (default: 4096)")
    parser.add_argument("--gen-steps", type=int, default=16, help="Greedy decode steps for Check 1 & Check 2 (default: 16)")
    parser.add_argument("--hot-window", type=int, default=128, help="HorizonKV L1_hot window size (default: 128)")
    parser.add_argument("--sink", type=int, default=16, help="HorizonKV L0 attention sink tokens (default: 16)")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Prefill chunk size (default: 1024, or auto-reduced to 256 on tight CUDA VRAM after pretrained model load)",
    )
    parser.add_argument(
        "--prefill-mode",
        type=str,
        default="auto",
        choices=["auto", "layerwise", "streaming"],
        help="HorizonKV Check 2 long-context prefill mode (default: auto -> layerwise when long_len > hot_window)",
    )
    parser.add_argument(
        "--cold-quant",
        type=str,
        default="int8",
        choices=["int8", "wht4", "wht3"],
        help="Cold NVMe block codec (default: int8)",
    )
    parser.add_argument(
        "--value-residual",
        action="store_true",
        help="Enable 0 B extra-storage Zero-Drop Latent Moment Residual on MLA",
    )
    parser.add_argument("--sbox-size", type=int, default=8, help="Level-2 Super-Box size (default: 8)")
    parser.add_argument(
        "--box-index-mode",
        type=str,
        default="disk",
        choices=["disk", "ram", "gpu", "auto"],
        help="Stage-1 box index placement (default: disk)",
    )
    parser.add_argument(
        "--tier-policy",
        type=str,
        default="nvme",
        choices=["nvme", "ram_first", "auto"],
        help="Cold tier policy (default: nvme)",
    )
    parser.add_argument(
        "--host-ram-budget-mib",
        type=float,
        default=None,
        help="Optional Host RAM budget in MiB for ram_first/auto tier policies (default: None)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    device = _resolve_device(args.device)
    dtype_name, dtype = _resolve_dtype(args.dtype, device)
    model, model_info = _build_or_load_model(args, device, dtype)
    cache_kw = _cache_kwarg_name(model)
    vocab_size = int(model_info["vocab_size"])

    if args.chunk_size is None:
        eff_chunk_size = 1024
        if device.type == "cuda" and torch.cuda.is_available() and model_info["source"] == "pretrained":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
                if free_b < 6 * (1024 ** 3):
                    eff_chunk_size = 256
            except Exception:
                eff_chunk_size = 256
    else:
        eff_chunk_size = max(1, int(args.chunk_size))
    args.chunk_size = eff_chunk_size

    # Deterministic input sequences generated on CPU for cross-device reproducibility
    tok_gen = torch.Generator(device="cpu")
    tok_gen.manual_seed(args.seed + 101)
    short_ids = torch.randint(0, vocab_size, (1, args.short_len), generator=tok_gen, dtype=torch.long).to(device)
    long_ids = torch.randint(0, vocab_size, (1, args.long_len), generator=tok_gen, dtype=torch.long).to(device)

    # On Apple Silicon MPS, run Stage-1 box scan & Stage-2 int8 candidate verify on CPU unified memory
    # (fast Zig SIMD + avoids MPS float64/kernel-launch overhead while keeping all attention & active KV on MPS).
    eff_box_scan_device = "cpu" if device.type == "mps" else "auto"
    eff_score_device = "cpu" if device.type == "mps" else "auto"
    tier_kwargs = _filter_supported_kwargs(
        wrap_hf_deepseek_mla,
        {
            "tier_policy": args.tier_policy,
            "host_ram_budget_mib": args.host_ram_budget_mib,
            "cold_quant": args.cold_quant,
            "value_residual": bool(args.value_residual),
        },
    )

    work_dir = Path(tempfile.mkdtemp(prefix="hkv_hf_torch_mla_e2e_"))
    try:
        # ------------------------------------------------------------------
        # Stock HF DynamicCache baselines (run BEFORE wrapping model in-place)
        # ------------------------------------------------------------------
        stock_short_dc = DynamicCache()
        stock_short_res = _run_prefill_and_greedy_decode(
            model,
            stock_short_dc,
            cache_kw,
            short_ids,
            gen_steps=args.gen_steps,
            chunk_size=args.chunk_size,
            device=device,
            record_all_step_logits=True,
        )
        del stock_short_dc

        stock_long_dc = DynamicCache()
        stock_long_res = _run_prefill_and_greedy_decode(
            model,
            stock_long_dc,
            cache_kw,
            long_ids,
            gen_steps=args.gen_steps,
            chunk_size=args.chunk_size,
            device=device,
            record_all_step_logits=False,
        )
        stock_long_kv_bytes = _dynamic_cache_bytes(stock_long_dc)
        del stock_long_dc
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Check 1: Exact short-context E2E parity (Stock DynamicCache vs HorizonKV)
        # ------------------------------------------------------------------
        short_dir = work_dir / "short_session"
        short_hot_window = max(int(args.hot_window), int(args.short_len) + int(args.gen_steps) + 16)
        sess_short = wrap_hf_deepseek_mla(
            model,
            session_dir=short_dir,
            sink=args.sink,
            hot_window=short_hot_window,
            device=device,
            dtype=dtype,
            box_block_size=16,
            sbox_size=args.sbox_size,
            box_index_mode=args.box_index_mode,
            box_scan_device=eff_box_scan_device,
            score_device=eff_score_device,
            refresh_interval=1,
            async_prefetch=False,
            l4_query_max_len=0,
            unlink_on_close=True,
            **tier_kwargs,
        )
        try:
            hkv_short_res = _run_prefill_and_greedy_decode(
                model,
                sess_short,
                cache_kw,
                short_ids,
                gen_steps=args.gen_steps,
                chunk_size=args.chunk_size,
                device=device,
                record_all_step_logits=True,
            )
        finally:
            sess_short.close()

        prefill_max_diff = float(
            (hkv_short_res["prefill_last_logits"] - stock_short_res["prefill_last_logits"]).abs().max().item()
        )
        prefill_cosine = float(
            F.cosine_similarity(
                hkv_short_res["prefill_last_logits"].unsqueeze(0),
                stock_short_res["prefill_last_logits"].unsqueeze(0),
            ).item()
        )
        stock_logit_scale = max(float(stock_short_res["prefill_last_logits"].abs().max().item()), 1.0)
        decode_step_diffs = [
            float((a - b).abs().max().item())
            for a, b in zip(hkv_short_res["step_logits"][1:], stock_short_res["step_logits"][1:])
        ]
        decode_max_diff = max(decode_step_diffs) if decode_step_diffs else 0.0
        exact_tokens_matched = sum(
            1
            for a, b in zip(hkv_short_res["generated_tokens"], stock_short_res["generated_tokens"])
            if a == b
        )
        if dtype == torch.float32:
            short_tol = 1e-4
            diff_ok = prefill_max_diff < short_tol
        else:
            # Dtype-aware ULP noise floor (Issue #31): bf16 has 7-bit mantissa (eps=7.8e-3), so
            # absolute diff scales with logit magnitude while cosine remains > 0.999.
            dtype_eps = float(torch.finfo(dtype).eps)
            short_tol = max(0.05, 12.0 * dtype_eps * stock_logit_scale)
            diff_ok = (prefill_max_diff <= short_tol) and (prefill_cosine >= 0.999)
        check_1 = {
            "short_len": int(args.short_len),
            "gen_steps": int(args.gen_steps),
            "prefill_max_abs_logit_diff": prefill_max_diff,
            "prefill_logit_cosine": prefill_cosine,
            "prefill_tol_used": short_tol,
            "decode_max_abs_logit_diff": decode_max_diff,
            "exact_tokens_matched": int(exact_tokens_matched),
            "stock_tokens": stock_short_res["generated_tokens"],
            "hkv_tokens": hkv_short_res["generated_tokens"],
            "passed": (exact_tokens_matched == args.gen_steps) and diff_ok,
        }

        # ------------------------------------------------------------------
        # Check 2 & Check 3: Long-context KV compression + Cold save/resume parity
        # ------------------------------------------------------------------
        long_dir = work_dir / "long_session"
        sess_long = wrap_hf_deepseek_mla(
            model,
            session_dir=long_dir,
            sink=args.sink,
            hot_window=args.hot_window,
            device=device,
            dtype=dtype,
            box_block_size=16,
            box_top_blocks=32,
            top_tokens=64,
            k_per_query=16,
            max_l4_tokens=256,
            max_cand_blocks=48,
            sbox_size=args.sbox_size,
            box_index_mode=args.box_index_mode,
            box_scan_device=eff_box_scan_device,
            score_device=eff_score_device,
            refresh_interval=16,
            async_prefetch=False,
            l4_query_max_len=0,
            unlink_on_close=False,
            **tier_kwargs,
        )

        def _save_snapshot() -> float:
            _sync_device(device)
            ts0 = time.perf_counter()
            sess_long.save_session(long_dir)
            _sync_device(device)
            return (time.perf_counter() - ts0) * 1000.0

        eff_long_prefill_mode = (
            "layerwise"
            if (args.prefill_mode == "layerwise" or (args.prefill_mode == "auto" and args.long_len > args.hot_window))
            else "streaming"
        )
        try:
            hkv_long_res = _run_prefill_and_greedy_decode(
                model,
                sess_long,
                cache_kw,
                long_ids,
                gen_steps=args.gen_steps,
                chunk_size=args.chunk_size,
                device=device,
                prefill_mode=eff_long_prefill_mode,
                record_all_step_logits=False,
                on_after_prefill=_save_snapshot,
            )
            save_ms = float(hkv_long_res["hook_result"])
            hkv_gpu_kv_bytes = int(sess_long.gpu_kv_bytes())
            hkv_host_ram_bytes = int(sess_long.host_bytes())
            hkv_blk_bytes = int(sess_long.blk_disk_bytes())
            hkv_box_bytes = int(sess_long.box_disk_bytes())
            hkv_sbox_bytes = int(sess_long.sbox_disk_bytes())
            hkv_disk_bytes = int(sess_long.disk_bytes())
            hkv_cold_tokens_per_layer = int(sess_long[0].n_cold)
        finally:
            sess_long.close()
            del sess_long
            gc.collect()

        kv_compression_x = float(stock_long_kv_bytes) / float(max(1, hkv_gpu_kv_bytes))
        check_2 = {
            "long_len": int(args.long_len),
            "prefill_mode": eff_long_prefill_mode,
            "gen_steps": int(args.gen_steps),
            "sink": int(args.sink),
            "hot_window": int(args.hot_window),
            "sbox_size": int(args.sbox_size),
            "tier_policy": str(args.tier_policy),
            "host_ram_budget_mib": args.host_ram_budget_mib,
            "cold_tokens_per_layer": hkv_cold_tokens_per_layer,
            "stock_kv_bytes": stock_long_kv_bytes,
            "stock_kv_mib": stock_long_kv_bytes / (1024.0 * 1024.0),
            "hkv_gpu_kv_bytes": hkv_gpu_kv_bytes,
            "hkv_gpu_kv_mib": hkv_gpu_kv_bytes / (1024.0 * 1024.0),
            "kv_compression_x": kv_compression_x,
            "hkv_host_ram_bytes": hkv_host_ram_bytes,
            "hkv_host_ram_mib": hkv_host_ram_bytes / (1024.0 * 1024.0),
            "hkv_disk_bytes": hkv_disk_bytes,
            "hkv_disk_mib": hkv_disk_bytes / (1024.0 * 1024.0),
            "hkv_blk_disk_mib": hkv_blk_bytes / (1024.0 * 1024.0),
            "hkv_box_disk_mib": hkv_box_bytes / (1024.0 * 1024.0),
            "hkv_sbox_disk_mib": hkv_sbox_bytes / (1024.0 * 1024.0),
            "stock_prefill_ms": stock_long_res["prefill_ms"],
            "hkv_prefill_ms": hkv_long_res["prefill_ms"],
            "stock_decode_ms": stock_long_res["decode_ms"],
            "hkv_decode_ms": hkv_long_res["decode_ms"],
            "stock_decode_tok_per_sec": stock_long_res["decode_tok_per_sec"],
            "hkv_decode_tok_per_sec": hkv_long_res["decode_tok_per_sec"],
            "passed": (kv_compression_x > 1.0) and (hkv_cold_tokens_per_layer > 0),
        }

        # Check 3: Cold open saved T=long_len session in a fresh wrapper and verify next-token parity
        _sync_device(device)
        t_open0 = time.perf_counter()
        sess_resumed = wrap_hf_deepseek_mla(
            model,
            session_dir=long_dir,
            device=device,
            dtype=dtype,
            box_index_mode=args.box_index_mode,
            box_scan_device=eff_box_scan_device,
            score_device=eff_score_device,
            refresh_interval=16,
            async_prefetch=False,
            l4_query_max_len=0,
            resume=True,
            **tier_kwargs,
        )
        _sync_device(device)
        cold_open_ms = (time.perf_counter() - t_open0) * 1000.0

        try:
            resumed_seq_len = int(sess_resumed.get_seq_length())
            cold_open_host_bytes = int(sess_resumed.host_bytes())
            first_next_tok_id = int(hkv_long_res["generated_tokens"][0])
            first_tok_tensor = torch.tensor([[first_next_tok_id]], device=device, dtype=torch.long)
            with torch.no_grad():
                _sync_device(device)
                t_c1 = time.perf_counter()
                resumed_out = model(first_tok_tensor, **{cache_kw: sess_resumed, "use_cache": True})
                _sync_device(device)
                cold_first_decode_ms = (time.perf_counter() - t_c1) * 1000.0
                resumed_logits = resumed_out.logits[0, -1, :].detach().float().cpu()
        finally:
            sess_resumed.close()
            del sess_resumed

        live_logits = hkv_long_res["first_decode_logits"]
        assert live_logits is not None
        cold_diff = float((resumed_logits - live_logits).abs().max().item())
        live_top1 = int(torch.argmax(live_logits).item())
        resumed_top1 = int(torch.argmax(resumed_logits).item())
        cold_tol = 1e-5 if dtype == torch.float32 else 1e-4
        check_3 = {
            "resumed_seq_len": resumed_seq_len,
            "save_ms": save_ms,
            "cold_open_ms": cold_open_ms,
            "cold_first_decode_ms": cold_first_decode_ms,
            "cold_open_host_bytes": cold_open_host_bytes,
            "cold_resume_max_logit_diff": cold_diff,
            "live_top1_token": live_top1,
            "resumed_top1_token": resumed_top1,
            "cold_resume_top1_match": (live_top1 == resumed_top1),
            "passed": (resumed_seq_len == args.long_len) and (cold_diff <= cold_tol) and (live_top1 == resumed_top1),
        }

        # Free model weights before Check 4 if running a large checkpoint
        del model
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Check 4: vLLM v1 HorizonKVConnector multi-layer roundtrip on target device
        # ------------------------------------------------------------------
        check_4 = _run_vllm_connector_roundtrip(
            work_dir=work_dir,
            model_info=model_info,
            device=device,
            dtype=dtype,
            dtype_name=dtype_name,
            args=args,
        )

        total_wall_sec = time.perf_counter() - t_wall0
        all_passed = bool(check_1["passed"] and check_2["passed"] and check_3["passed"] and check_4["passed"])

        receipt = {
            "provenance": _collect_provenance(args, device, dtype_name, model_info),
            "model": model_info,
            "check_1_short_context_parity": check_1,
            "check_2_long_context_compression": check_2,
            "check_3_cold_session_resume": check_3,
            "check_4_vllm_connector_roundtrip": check_4,
            "all_passed": all_passed,
            "total_wall_sec": total_wall_sec,
        }
        _print_summary(receipt)

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"Saved JSON receipt to {args.out}")

        if not all_passed:
            sys.exit(1)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
