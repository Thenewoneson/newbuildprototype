#!/usr/bin/env python3
"""HorizonKV v0.5.0 3-Tier Memory Pareto Benchmark (NVMe 0-RAM vs Hybrid RAM-Index vs Host-RAM First).

Reuses a single 32-layer x 610,000-token persistent `.mla.blk`/`.mla.box`/`.mla.sbox` session
(20.94 GiB dense fp16 equivalent, 12.08 GiB NVMe) and evaluates cold resume across all 3 tier
policies on the exact same session and 256 planted needles:
  1. `tier_policy="nvme"` (`box_index_mode="disk"`, `host_ram_budget_mib=0`): strict 0 B Host RAM
  2. `tier_policy="auto"` (`host_ram_budget_mib=512`, `box_index_mode="auto"`): hybrid NVMe blocks + RAM `.mla.sbox` (~168 MiB RAM)
  3. `tier_policy="ram_first"` (`host_ram_budget_mib=16384`): full Host-RAM cold hydration (~10.61 GiB RAM, 0 B NVMe I/O per query)

Also verifies live lazy RAM -> NVMe spill on a 1L x 32,768-token session with an 8 MiB RAM cap.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from horizonkv.torch_mla import TorchHorizonMLASession
from scripts.bench_cuda_mla import run_cold_resume_benchmark, run_prefill_and_save


def _run_lazy_spill_verification(tmp_root: Path) -> dict[str, Any]:
    """Prove live lazy RAM -> NVMe spill preserves 100% needle recall and frees Host RAM."""
    spill_dir = tmp_root / "lazy_spill_1l"
    spill_dir.mkdir(parents=True, exist_ok=True)
    d_c, d_pe, H, T = 512, 64, 16, 32768
    g = torch.Generator().manual_seed(2026)

    sess = TorchHorizonMLASession(
        num_layers=1,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=4,
        hot_window=128,
        dtype=torch.bfloat16,
        device="cpu",
        disk_dir=spill_dir,
        sbox_size=8,
        box_index_mode="auto",
        tier_policy="ram_first",
        host_ram_budget_mib=8.0,
        unlink_on_close=True,
    )
    try:
        # Phase 1: 4,096 tokens (~2.3 MiB cold) -> stays in Host RAM (0 B disk!)
        c1 = torch.randn(4096, d_c, generator=g, dtype=torch.bfloat16)
        pe1 = torch.randn(4096, d_pe, generator=g, dtype=torch.bfloat16)
        # Plant needle at pos=200 (inside RAM phase)
        n_c = torch.randn(d_c, generator=g, dtype=torch.float32)
        n_c = (n_c / n_c.norm() * (d_c ** 0.5) * 1.4).to(torch.bfloat16)
        n_pe = torch.randn(d_pe, generator=g, dtype=torch.float32)
        n_pe = (n_pe / n_pe.norm() * (d_pe ** 0.5) * 1.4).to(torch.bfloat16)
        c1[200] = n_c
        pe1[200] = n_pe
        sess.layers[0].update(c1, pe1)
        st_before = sess.stats()
        pre_tier = st_before["active_tier"]
        pre_host_mib = round(st_before["host_bytes"] / (1024.0**2), 3)
        pre_disk_mib = round(st_before["disk_bytes"] / (1024.0**2), 3)

        # Phase 2: append 28,672 more tokens (total ~18.1 MiB > 8 MiB budget) -> auto spills to NVMe!
        for _ in range(7):
            c_blk = torch.randn(4096, d_c, generator=g, dtype=torch.bfloat16)
            pe_blk = torch.randn(4096, d_pe, generator=g, dtype=torch.bfloat16)
            sess.layers[0].update(c_blk, pe_blk)
        st_after = sess.stats()
        post_tier = st_after["active_tier"]
        post_host_mib = round(st_after["host_bytes"] / (1024.0**2), 3)
        post_disk_mib = round(st_after["disk_bytes"] / (1024.0**2), 3)

        q_c = n_c.unsqueeze(0).unsqueeze(0).expand(H, 1, d_c).contiguous()
        q_pe = n_pe.unsqueeze(0).unsqueeze(0).expand(H, 1, d_pe).contiguous()
        _, _, pos_ret = sess.layers[0].query_cold(q_c, q_pe, return_positions=True)
        needle_recalled_post_spill = 200 in set(pos_ret.tolist())
        return {
            "tokens_before_spill": 4096,
            "tokens_after_spill": T,
            "host_ram_budget_mib": 8.0,
            "tier_before_spill": pre_tier,
            "host_mib_before_spill": pre_host_mib,
            "disk_mib_before_spill": pre_disk_mib,
            "tier_after_spill": post_tier,
            "host_mib_after_spill": post_host_mib,
            "disk_mib_after_spill": post_disk_mib,
            "needle_recalled_post_spill": needle_recalled_post_spill,
        }
    finally:
        sess.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="HorizonKV v0.5.0 3-tier memory Pareto benchmark.")
    ap.add_argument("--tokens", type=int, default=610000)
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="hkv_v050_tier_pareto_"))
    session_dir = tmp_root / "session_sbox8"
    session_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    try:
        base_ns = SimpleNamespace(
            tokens=args.tokens,
            layers=args.layers,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_heads=16,
            sink=16,
            hot_window=512,
            box_block_size=16,
            box_top_blocks=32,
            top_tokens=64,
            k_per_query=8,
            max_l4_tokens=256,
            max_cand_blocks=64,
            chunk_size=16384,
            refresh_interval=16,
            async_prefetch=False,
            num_needles=8,
            box_scan_device="auto",
            score_device="auto",
            keep_box_page_cache=False,
            sbox_size=8,
            box_index_mode="disk",
            sbox_top_superboxes=0,
            tier_policy="nvme",
            host_ram_budget_mib=None,
            use_o_direct="false",
            seed=2026,
        )

        print(f"=== Prefilling {args.layers}L x {args.tokens:,} tok SBOX-8 session ===", flush=True)
        prefill_stats = run_prefill_and_save(base_ns, session_dir, device, dtype)

        tier_specs = [
            ("nvme_disk_0ram", "nvme", 0.0, "disk"),
            ("hybrid_ram_sbox", "auto", 512.0, "auto"),
            ("ram_first_full", "ram_first", 16384.0, "auto"),
        ]
        tiers_out: dict[str, Any] = {}
        for key, policy, budget, idx_mode in tier_specs:
            ns = SimpleNamespace(**vars(base_ns))
            ns.tier_policy = policy
            ns.host_ram_budget_mib = budget
            ns.box_index_mode = idx_mode
            print(f"\n=== Benchmarking tier={key} (policy={policy}, budget={budget} MiB, idx={idx_mode}) ===", flush=True)
            res = run_cold_resume_benchmark(ns, session_dir, device, dtype)
            # Strip per-needle array to keep receipt compact while keeping exact aggregates
            tiers_out[key] = {k: v for k, v in res.items() if k != "needles"}
            gc.collect()
            print(
                f"  -> active_tier={res['active_tier']} | open={res['resume_open_ms']:.1f}ms | "
                f"q0={res['cold_first_query_ms']:.1f}ms | later={res['later_queries_mean_ms']:.1f}ms | "
                f"RAM={res['host_ram_mib']:.2f} MiB | NVMe_idx={res['mean_nvme_box_read_mib_all_layers']:.2f} MiB | "
                f"needles={res['needle_hits']} spans={res['cross_block_span_hits']}",
                flush=True,
            )

        lazy_spill = _run_lazy_spill_verification(tmp_root)
        print(
            f"\n=== Lazy RAM -> NVMe spill: {lazy_spill['tier_before_spill']} ({lazy_spill['host_mib_before_spill']} MiB RAM) "
            f"-> {lazy_spill['tier_after_spill']} ({lazy_spill['disk_mib_after_spill']} MiB NVMe), "
            f"recalled={lazy_spill['needle_recalled_post_spill']} ===",
            flush=True,
        )

        disk_t = tiers_out["nvme_disk_0ram"]
        hyb_t = tiers_out["hybrid_ram_sbox"]
        ram_t = tiers_out["ram_first_full"]
        speedups = {
            "ram_vs_nvme_disk_later_x": round(float(disk_t["later_queries_mean_ms"]) / max(1e-6, float(ram_t["later_queries_mean_ms"])), 2),
            "ram_vs_hybrid_later_x": round(float(hyb_t["later_queries_mean_ms"]) / max(1e-6, float(ram_t["later_queries_mean_ms"])), 2),
            "hybrid_vs_nvme_disk_later_x": round(float(disk_t["later_queries_mean_ms"]) / max(1e-6, float(hyb_t["later_queries_mean_ms"])), 2),
        }

        src_hashes = {}
        for rel in ("horizonkv/torch_mla.py", "scripts/bench_cuda_mla.py", "scripts/52_bench_v050_tier_pareto.py"):
            fp = REPO_ROOT / rel
            if fp.exists():
                src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]

        receipt = {
            "provenance": {
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "source_sha256": src_hashes,
                "methodology_note": (
                    "3-tier Host-RAM/NVMe Pareto comparison on identical 32L x 610,000-token synthetic "
                    "absorbed-MLA SBOX-8 session (zero Transformer compute), plus live lazy RAM->NVMe spill check."
                ),
            },
            "prefill": prefill_stats,
            "tiers": tiers_out,
            "speedups": speedups,
            "lazy_spill_verification": lazy_spill,
        }
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(f"\nSaved receipt to {args.out}")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
