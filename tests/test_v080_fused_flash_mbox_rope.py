"""Comprehensive unit & parity tests for HorizonKV v0.8.0:
  - Fused Metal FlashDecode with native 1-slot Zero-Drop Value Moment Residual (DK=128 & DK=96)
  - GPU-resident Gibbs Variational Residual Calibration + can_flash dispatch on GQA/MHA
  - Disk-streamed `.mbox` NVMe moment boxes: O(1) Host RAM (< 1 MiB), AEAD save/load, tamper detection,
    isolated delta append, deep-copy isolation, and repeated-save generation GC
  - Direct rotated-space WHT Stage-2 MLA scoring (invert_rht=False + rht_forward_any)
  - RoPE-invariant content-only MLA Gibbs calibration on MLX and PyTorch
  - Thread-safe Windows `_pwrite_all` lock-scope concurrency regression check
"""

from __future__ import annotations

import copy
import math
import os
import threading
from pathlib import Path

import numpy as np
import pytest


def _quant_i8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amax = np.abs(x).max(axis=-1)
    sc = np.clip(amax / 127.0, 1e-4, 65504.0).astype(np.float16)
    q = np.clip(np.round(x / sc.astype(np.float32)[..., None]), -127.0, 127.0).astype(np.int8)
    return q, sc


@pytest.mark.parametrize("H,G,DK", [(16, 4, 128), (12, 4, 96), (8, 8, 64)])
def test_metal_flash_decode_with_value_residual_exact_fp64_parity(H: int, G: int, DK: int) -> None:
    mx = pytest.importorskip("mlx.core")
    from palimpsest.mlx_x0.flash_decode import flash_decode_int8_metal

    rng = np.random.default_rng(801 + H + DK)
    N_REP = H // G
    scale = 1.0 / math.sqrt(float(DK))

    n_sk, n_rg, n_med = 4, 12, 8
    l2_per_g, l4_per_g = 10, 14
    dedupe_cut = 100
    sink_min_pos = 4

    q_np = rng.normal(0.0, 0.7, size=(H, DK)).astype(np.float32)
    sk_k = rng.normal(0.0, 0.5, size=(G, n_sk, DK)).astype(np.float32)
    sk_v = rng.normal(0.0, 0.5, size=(G, n_sk, DK)).astype(np.float32)
    rg_k = rng.normal(0.0, 0.5, size=(G, n_rg, DK)).astype(np.float32)
    rg_v = rng.normal(0.0, 0.5, size=(G, n_rg, DK)).astype(np.float32)
    kc = rng.normal(0.0, 0.5, size=(G, DK)).astype(np.float32)
    vc = rng.normal(0.0, 0.5, size=(G, DK)).astype(np.float32)

    med_kf = rng.normal(0.0, 0.5, size=(G, n_med, DK)).astype(np.float32)
    med_vf = rng.normal(0.0, 0.5, size=(G, n_med, DK)).astype(np.float32)
    med_k, med_ks = _quant_i8(med_kf)
    med_v, med_vs = _quant_i8(med_vf)

    l2_kf = rng.normal(0.0, 0.5, size=(G * l2_per_g, DK)).astype(np.float32)
    l2_vf = rng.normal(0.0, 0.5, size=(G * l2_per_g, DK)).astype(np.float32)
    l2_k, l2_ks = _quant_i8(l2_kf)
    l2_v, l2_vs = _quant_i8(l2_vf)
    l2_pos = np.tile(np.arange(10, 10 + l2_per_g, dtype=np.int32), G)
    l2_off = np.arange(0, (G + 1) * l2_per_g, l2_per_g, dtype=np.int32)

    l4_kf = rng.normal(0.0, 0.5, size=(G * l4_per_g, DK)).astype(np.float32)
    l4_vf = rng.normal(0.0, 0.5, size=(G * l4_per_g, DK)).astype(np.float32)
    l4_k, l4_ks = _quant_i8(l4_kf)
    l4_v, l4_vs = _quant_i8(l4_vf)
    l4_pos = np.tile(np.arange(40, 40 + l4_per_g, dtype=np.int32), G)
    l4_off = np.arange(0, (G + 1) * l4_per_g, l4_per_g, dtype=np.int32)

    res_v_np = rng.normal(0.0, 1.2, size=(H, DK)).astype(np.float32)
    res_lz_np = np.linspace(-2.0, 6.5, H, dtype=np.float32)
    # Mix active residuals and disabled (-inf) heads
    res_lz_np[::3] = -np.inf

    # Convert bf16 buffers first so reference uses exact bf16-rounded inputs
    sk_k_mx = mx.array(sk_k, dtype=mx.bfloat16)
    sk_v_mx = mx.array(sk_v, dtype=mx.bfloat16)
    rg_k_mx = mx.array(rg_k, dtype=mx.bfloat16)
    rg_v_mx = mx.array(rg_v, dtype=mx.bfloat16)
    kc_mx = mx.array(kc, dtype=mx.bfloat16)
    vc_mx = mx.array(vc, dtype=mx.bfloat16)
    mx.eval(sk_k_mx, sk_v_mx, rg_k_mx, rg_v_mx, kc_mx, vc_mx)

    sk_k_r = np.array(sk_k_mx.astype(mx.float32))
    sk_v_r = np.array(sk_v_mx.astype(mx.float32))
    rg_k_r = np.array(rg_k_mx.astype(mx.float32))
    rg_v_r = np.array(rg_v_mx.astype(mx.float32))
    kc_r = np.array(kc_mx.astype(mx.float32))
    vc_r = np.array(vc_mx.astype(mx.float32))

    # Float64 exact reference
    ref = np.zeros((H, DK), dtype=np.float64)
    for h in range(H):
        g = h // N_REP
        ks_list = [
            kc_r[g : g + 1],
            sk_k_r[g],
            rg_k_r[g],
            med_k[g].astype(np.float64) * med_ks[g].astype(np.float64)[:, None],
            l2_k[g * l2_per_g : (g + 1) * l2_per_g].astype(np.float64)
            * l2_ks[g * l2_per_g : (g + 1) * l2_per_g].astype(np.float64)[:, None],
            l4_k[g * l4_per_g : (g + 1) * l4_per_g].astype(np.float64)
            * l4_ks[g * l4_per_g : (g + 1) * l4_per_g].astype(np.float64)[:, None],
        ]
        vs_list = [
            vc_r[g : g + 1],
            sk_v_r[g],
            rg_v_r[g],
            med_v[g].astype(np.float64) * med_vs[g].astype(np.float64)[:, None],
            l2_v[g * l2_per_g : (g + 1) * l2_per_g].astype(np.float64)
            * l2_vs[g * l2_per_g : (g + 1) * l2_per_g].astype(np.float64)[:, None],
            l4_v[g * l4_per_g : (g + 1) * l4_per_g].astype(np.float64)
            * l4_vs[g * l4_per_g : (g + 1) * l4_per_g].astype(np.float64)[:, None],
        ]
        K_all = np.concatenate(ks_list, axis=0).astype(np.float64)
        V_all = np.concatenate(vs_list, axis=0).astype(np.float64)
        sc = (K_all @ q_np[h].astype(np.float64)) * scale
        m = float(sc.max())
        ew = np.exp(sc - m)
        l_sum = float(ew.sum())
        o_sum = ew @ V_all
        rlz = float(res_lz_np[h])
        if math.isfinite(rlz):
            m_new = max(m, rlz)
            w_act = math.exp(m - m_new)
            w_res = math.exp(rlz - m_new)
            ref[h] = (w_act * o_sum + w_res * res_v_np[h].astype(np.float64)) / (w_act * l_sum + w_res)
        else:
            ref[h] = o_sum / l_sum

    out = flash_decode_int8_metal(
        mx.array(q_np),
        sk_k_mx,
        sk_v_mx,
        rg_k_mx,
        rg_v_mx,
        kc_mx,
        vc_mx,
        mx.array(med_k),
        mx.array(med_v),
        mx.array(med_ks),
        mx.array(med_vs),
        mx.array(l2_k),
        mx.array(l2_v),
        mx.array(l2_ks),
        mx.array(l2_vs),
        mx.array(l2_pos),
        mx.array(l2_off),
        n_sk,
        n_rg,
        n_med,
        dedupe_cut,
        sink_min_pos,
        l4_k=mx.array(l4_k),
        l4_v=mx.array(l4_v),
        l4_ks=mx.array(l4_ks),
        l4_vs=mx.array(l4_vs),
        l4_pos=mx.array(l4_pos),
        l4_off=mx.array(l4_off),
        scale=scale,
        res_v=mx.array(res_v_np),
        res_log_z=mx.array(res_lz_np),
    )
    mx.eval(out)
    out_np = np.array(out).reshape(H, DK)
    max_err = float(np.max(np.abs(out_np.astype(np.float64) - ref)))
    assert max_err < 1e-4, f"Fused Metal residual parity failed for DK={DK}: max_err={max_err}"

    # Verify all-(-inf) matches res_v=None exactly
    out_none = flash_decode_int8_metal(
        mx.array(q_np),
        sk_k_mx,
        sk_v_mx,
        rg_k_mx,
        rg_v_mx,
        kc_mx,
        vc_mx,
        mx.array(med_k),
        mx.array(med_v),
        mx.array(med_ks),
        mx.array(med_vs),
        mx.array(l2_k),
        mx.array(l2_v),
        mx.array(l2_ks),
        mx.array(l2_vs),
        mx.array(l2_pos),
        mx.array(l2_off),
        n_sk,
        n_rg,
        n_med,
        dedupe_cut,
        sink_min_pos,
        l4_k=mx.array(l4_k),
        l4_v=mx.array(l4_v),
        l4_ks=mx.array(l4_ks),
        l4_vs=mx.array(l4_vs),
        l4_pos=mx.array(l4_pos),
        l4_off=mx.array(l4_off),
        scale=scale,
    )
    out_neg_inf = flash_decode_int8_metal(
        mx.array(q_np),
        sk_k_mx,
        sk_v_mx,
        rg_k_mx,
        rg_v_mx,
        kc_mx,
        vc_mx,
        mx.array(med_k),
        mx.array(med_v),
        mx.array(med_ks),
        mx.array(med_vs),
        mx.array(l2_k),
        mx.array(l2_v),
        mx.array(l2_ks),
        mx.array(l2_vs),
        mx.array(l2_pos),
        mx.array(l2_off),
        n_sk,
        n_rg,
        n_med,
        dedupe_cut,
        sink_min_pos,
        l4_k=mx.array(l4_k),
        l4_v=mx.array(l4_v),
        l4_ks=mx.array(l4_ks),
        l4_vs=mx.array(l4_vs),
        l4_pos=mx.array(l4_pos),
        l4_off=mx.array(l4_off),
        scale=scale,
        res_v=mx.array(res_v_np),
        res_log_z=mx.full((H,), float("-inf"), dtype=mx.float32),
    )
    mx.eval(out_none, out_neg_inf)
    assert float(np.max(np.abs(np.array(out_none) - np.array(out_neg_inf)))) == 0.0


def test_disk_streamed_mbox_host_ram_and_parity(tmp_path: Path) -> None:
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(802)
    D, B, N = 96, 16, 1024  # 64 blocks
    scale = 1.0 / math.sqrt(float(D))

    kf = rng.normal(0.0, 0.8, size=(N, D)).astype(np.float32)
    vf = rng.normal(0.0, 0.8, size=(N, D)).astype(np.float32)
    k_i8, ks_f16 = _quant_i8(kf)
    v_i8, vs_f16 = _quant_i8(vf)
    pos = np.arange(N, dtype=np.int32)

    arch_ram = GroupL4Archive(
        d_h=D,
        disk_path=None,
        box_block_size=B,
        enable_moment_residual=True,
        cold_quant="wht4",
    )
    arch_disk = GroupL4Archive(
        d_h=D,
        disk_path=tmp_path / "grp0",
        box_block_size=B,
        enable_moment_residual=True,
        cold_quant="wht4",
    )
    try:
        arch_ram.append_evicted(k_i8, v_i8, ks_f16, vs_f16, pos)
        arch_disk.append_evicted(k_i8, v_i8, ks_f16, vs_f16, pos)

        # Disk mode must stream .mbox from NVMe, slashing permanent Host RAM by >95%
        assert arch_disk._mbox_on_disk
        assert arch_disk._moment_boxes is None
        assert arch_disk._moment_n_blocks == N // B
        assert arch_disk.host_bytes() < 4096, f"Expected O(1) <4 KiB host RAM, got {arch_disk.host_bytes()}"
        assert arch_disk.host_bytes() * 20 < arch_ram.host_bytes()
        assert arch_disk.disk_bytes() >= arch_disk._moment_n_blocks * arch_disk._disk_mbox_bytes

        # Vectorized Gibbs residual over disk .mbox must match RAM reference to float32 precision
        q_mat = rng.normal(0.0, 0.5, size=(4, 1, D)).astype(np.float32)
        excl = np.arange(16, 48, dtype=np.int32)
        out_disk = arch_disk.compute_pruned_tail_residual_gibbs(
            q_mat, excl, dedupe_cut=900, attn_scale=scale
        )
        out_ram = arch_ram.compute_pruned_tail_residual_gibbs(
            q_mat, excl, dedupe_cut=900, attn_scale=scale
        )
        assert out_disk is not None and out_ram is not None
        for arr_d, arr_r in zip(out_disk, out_ram):
            np.testing.assert_allclose(arr_d, arr_r, rtol=1e-5, atol=1e-5)
    finally:
        arch_ram.close()
        arch_disk.close()


def test_gqa_fused_flash_decode_residual_session_save_reload_encrypted_and_gc(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from horizonkv.crypto import L4IntegrityError, generate_l4_key
    from horizonkv.gqa_cache import HorizonGQACache, load_gqa_session, save_gqa_session

    rng = np.random.default_rng(803)
    H, G, D = 8, 2, 96
    scale = 1.0 / math.sqrt(float(D))
    T_pre = 256
    key = generate_l4_key()

    cache = HorizonGQACache(
        n_q=H,
        n_kv=G,
        head_dim=D,
        layer_idx=0,
        hot_window=32,
        sink=4,
        k_ep=16,
        k_hh=0,
        disk_dir=tmp_path / "live_nvme",
        refresh_interval=4,
        top_tokens=32,
        box_block_size=16,
        box_top_blocks=4,
        value_residual=True,
        cold_quant="wht4",
        encrypt_l4=True,
        encryption_key=key,
    )
    try:
        # Prefill 256 tokens so L4 spills multiple blocks + .mbox records
        q_pre = mx.array(rng.normal(0.0, 0.5, size=(H, T_pre, D)).astype(np.float32))
        k_pre = mx.array(rng.normal(0.0, 0.5, size=(G, T_pre, D)).astype(np.float32))
        v_pre = mx.array(rng.normal(0.0, 0.5, size=(G, T_pre, D)).astype(np.float32))
        _ = cache.layer_state.forward_chunk(q_pre, k_pre, q_pre, k_pre, v_pre, query_l4=False, scale=scale)
        cache.offset = T_pre
        mx.eval(*cache.layer_state.eval_tensors())

        h_bytes_256 = cache.host_bytes()
        assert h_bytes_256 < 12288, f"Expected tiny O(1) host bytes for 2 groups, got {h_bytes_256}"
        assert all(a is not None and a._moment_n_blocks > 0 for a in cache.layer_state.l4_archives)
        assert all(a._moment_boxes is None for a in cache.layer_state.l4_archives if a is not None)

        # Decode step 0 (refresh): must populate _l4_cache and _l4_res_* via fused Metal FlashDecode
        q0 = mx.array(rng.normal(0.0, 0.5, size=(H, 1, D)).astype(np.float32))
        k0 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))
        v0 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))
        out0 = cache.layer_state.forward_chunk(q0, k0, q0, k0, v0, query_l4=True, scale=scale)
        cache.offset += 1
        mx.eval(out0)

        assert cache.layer_state._l4_cache is not None
        assert cache.layer_state._l4_res_v is not None
        assert cache.layer_state._l4_res_k is not None
        assert cache.layer_state._l4_res_log_neff is not None
        res_bytes = (
            int(cache.layer_state._l4_res_k.nbytes)
            + int(cache.layer_state._l4_res_v.nbytes)
            + int(cache.layer_state._l4_res_log_neff.nbytes)
        )
        assert cache.working_set_bytes() >= res_bytes

        # Deep copy must isolate archives and clear transient _l4_res_*
        cloned = copy.deepcopy(cache)
        try:
            assert cloned.layer_state._l4_cache is None
            assert cloned.layer_state._l4_res_v is None
            assert all(a._moment_n_blocks == b._moment_n_blocks for a, b in zip(cloned.layer_state.l4_archives, cache.layer_state.l4_archives))
        finally:
            cloned.close()

        # Intermediate step 1 (age 1 < ri=4) must use GPU Gibbs recalibration with 0 extra NVMe reads!
        io_before = cache.l4_io_stats()["l4_read_bytes"]
        q1 = mx.array(rng.normal(0.0, 0.5, size=(H, 1, D)).astype(np.float32))
        k1 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))
        v1 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))
        out1 = cache.layer_state.forward_chunk(q1, k1, q1, k1, v1, query_l4=True, scale=scale)
        cache.offset += 1
        mx.eval(out1)
        io_after = cache.l4_io_stats()["l4_read_bytes"]
        assert io_after == io_before, f"Expected 0 NVMe bytes on cached Gibbs step, read {io_after - io_before}"

        # Save encrypted session (twice to test gen_* GC on .mbox files too!)
        sdir = tmp_path / "sess_enc"
        save_gqa_session([cache], sdir, encryption_key=key)
        save_gqa_session([cache], sdir, encryption_key=key)
        mbox_files = list(sdir.rglob("*.mbox"))
        assert len(mbox_files) == G, f"Expected {G} live .mbox files after GC, found {len(mbox_files)}"

        # Reload encrypted session and verify exact parity with live cache on next decode token
        reloaded_list = load_gqa_session(sdir, encryption_key=key, require_encryption=True)
        reloaded: HorizonGQACache = reloaded_list[0]
        try:
            assert reloaded.layer_state._l4_res_v is not None
            q2 = mx.array(rng.normal(0.0, 0.5, size=(H, 1, D)).astype(np.float32))
            k2 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))
            v2 = mx.array(rng.normal(0.0, 0.5, size=(G, 1, D)).astype(np.float32))

            o_live = cache.layer_state.forward_chunk(q2, k2, q2, k2, v2, query_l4=True, scale=scale)
            o_rel = reloaded.layer_state.forward_chunk(q2, k2, q2, k2, v2, query_l4=True, scale=scale)
            mx.eval(o_live, o_rel)
            np.testing.assert_allclose(np.array(o_live), np.array(o_rel), rtol=1e-5, atol=1e-5)

            # Appending more tokens to reloaded cache writes to private delta .mbox without mutating checkpoint
            q_more = mx.array(rng.normal(0.0, 0.5, size=(H, 64, D)).astype(np.float32))
            k_more = mx.array(rng.normal(0.0, 0.5, size=(G, 64, D)).astype(np.float32))
            v_more = mx.array(rng.normal(0.0, 0.5, size=(G, 64, D)).astype(np.float32))
            _ = reloaded.layer_state.forward_chunk(q_more, k_more, q_more, k_more, v_more, query_l4=False, scale=scale)
            assert reloaded.layer_state.l4_archives[0]._delta_mbox_slot is not None
            # Force a fresh residual refresh reading across base + delta .mbox
            reloaded.layer_state._clear_l4_cache()
            o_after = reloaded.layer_state.forward_chunk(q2, k2, q2, k2, v2, query_l4=True, scale=scale)
            mx.eval(o_after)
            assert np.all(np.isfinite(np.array(o_after)))
        finally:
            reloaded.close()

        # Tamper with an encrypted .mbox byte and confirm L4IntegrityError on residual refresh
        tampered = mbox_files[0]
        raw_b = bytearray(tampered.read_bytes())
        raw_b[-1] ^= 0xFF
        tampered.write_bytes(bytes(raw_b))
        bad_list = load_gqa_session(sdir, encryption_key=key, require_encryption=True)
        bad_c: HorizonGQACache = bad_list[0]
        try:
            bad_c.layer_state._clear_l4_cache()
            with pytest.raises(L4IntegrityError):
                bad_c.layer_state.forward_chunk(q2, k2, q2, k2, v2, query_l4=True, scale=scale)
        finally:
            bad_c.close()
    finally:
        cache.close()


def test_wht_rotated_space_stage2_scoring_parity() -> None:
    from horizonkv.wht_quant import rht_forward_any, wht_dequantize_any, wht_quantize_any

    rng = np.random.default_rng(804)
    for dim in (64, 96, 128, 512):
        keys = rng.normal(0.0, 0.8, size=(48, dim)).astype(np.float32)
        queries = rng.normal(0.0, 0.6, size=(6, dim)).astype(np.float32)
        for bits in (4, 3):
            packed = wht_quantize_any(keys, bits=bits)
            k_spatial = wht_dequantize_any(packed, dim=dim, bits=bits, invert_rht=True)
            k_rot = wht_dequantize_any(packed, dim=dim, bits=bits, invert_rht=False)
            q_rot = rht_forward_any(queries)
            sc_spatial = queries @ k_spatial.T
            sc_rotated = q_rot @ k_rot.T
            np.testing.assert_allclose(sc_rotated, sc_spatial, rtol=1e-4, atol=1e-4)


def test_mla_rope_invariant_content_gibbs_mlx_and_torch(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    torch = pytest.importorskip("torch")
    from horizonkv.mla import HorizonMLACache
    from horizonkv.torch_mla import TorchHorizonMLACache

    rng = np.random.default_rng(805)
    d_c, d_pe, H = 128, 32, 4
    T = 640
    scale = 1.0 / math.sqrt(float(d_c + d_pe))

    c_hist = rng.normal(0.0, 0.5, size=(T, d_c)).astype(np.float32)
    pe_hist = rng.normal(0.0, 0.3, size=(T, d_pe)).astype(np.float32)
    q_abs_np = rng.normal(0.0, 0.4, size=(1, H, 1, d_c)).astype(np.float32)
    q_pe_a_np = rng.normal(0.0, 0.5, size=(1, H, 1, d_pe)).astype(np.float32)
    # Orthogonal/rotated q_pe_b simulating RoPE phase advancement
    q_pe_b_np = -q_pe_a_np + rng.normal(0.0, 0.9, size=(1, H, 1, d_pe)).astype(np.float32)

    # 1. MLX MLA: rotating q_pe on cached Gibbs step must change res_log_z by 0.0
    m_cache = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        disk_path=tmp_path / "mlx_mla",
        box_block_size=16,
        box_top_blocks=4,
        top_tokens=32,
        refresh_interval=8,
        dtype=mx.float32,
        value_residual=True,
        cold_quant="wht4",
    )
    c_cur_np = rng.normal(0.0, 0.2, size=(1, d_c)).astype(np.float32)
    pe_cur_np = rng.normal(0.0, 0.2, size=(1, d_pe)).astype(np.float32)
    try:
        m_cache.update(mx.array(c_hist), mx.array(pe_hist))
        # Step 0 triggers refresh and populates content-only Gibbs residual
        _ = m_cache.update_and_attend(
            mx.array(q_abs_np), mx.array(q_pe_a_np), mx.array(c_cur_np), mx.array(pe_cur_np), scale=scale
        )
        assert m_cache._dec_res_log_z is not None
        rlz_0 = m_cache._dec_res_log_z
        # Now _dec_res_fresh is False; cached intermediate steps must be strictly RoPE-invariant!
        rv_a, rlz_a = m_cache.get_active_latent_residual(mx.array(q_abs_np), mx.array(q_pe_a_np), scale=scale)
        rv_b, rlz_b = m_cache.get_active_latent_residual(mx.array(q_abs_np), mx.array(q_pe_b_np), scale=scale)
        assert rv_a is not None and rlz_a is not None and rlz_b is not None
        mx.eval(rlz_0, rlz_a, rlz_b)
        np.testing.assert_allclose(np.array(rlz_a), np.array(rlz_0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.array(rlz_a), np.array(rlz_b), rtol=0.0, atol=0.0)
        # Changing content query q_abs MUST recalibrate res_log_z
        q_abs_2 = mx.array(rng.normal(0.0, 0.8, size=(1, H, 1, d_c)).astype(np.float32))
        _, rlz_c = m_cache.get_active_latent_residual(q_abs_2, mx.array(q_pe_a_np), scale=scale)
        assert rlz_c is not None
        mx.eval(rlz_c)
        assert float(np.max(np.abs(np.array(rlz_c) - np.array(rlz_a)))) > 1e-4
    finally:
        m_cache.close()

    # 2. PyTorch MLA: same strict RoPE invariance on intermediate steps
    t_cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        disk_path=tmp_path / "torch_mla",
        box_block_size=16,
        box_top_blocks=4,
        top_tokens=32,
        refresh_interval=8,
        dtype=torch.float32,
        value_residual=True,
        cold_quant="wht4",
    )
    try:
        t_cache.update(torch.from_numpy(c_hist), torch.from_numpy(pe_hist))
        qa_t = torch.from_numpy(q_abs_np)
        qpa_t = torch.from_numpy(q_pe_a_np)
        qpb_t = torch.from_numpy(q_pe_b_np)
        _ = t_cache.fetch_active_latents(qa_t, qpa_t)
        trv_0, trlz_0 = t_cache.get_active_latent_residual(qa_t, qpa_t, scale=scale)
        assert trv_0 is not None and trlz_0 is not None
        assert t_cache._dec_res_log_z is not None
        trv_a, trlz_a = t_cache.get_active_latent_residual(qa_t, qpa_t, scale=scale)
        trv_b, trlz_b = t_cache.get_active_latent_residual(qa_t, qpb_t, scale=scale)
        assert trv_a is not None and trlz_a is not None and trlz_b is not None
        torch.testing.assert_close(trlz_a, trlz_0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(trlz_a, trlz_b, rtol=0.0, atol=0.0)
        qa2_t = torch.from_numpy(rng.normal(0.0, 0.8, size=(1, H, 1, d_c)).astype(np.float32))
        _, trlz_c = t_cache.get_active_latent_residual(qa2_t, qpa_t, scale=scale)
        assert trlz_c is not None
        assert float((trlz_c - trlz_a).abs().max()) > 1e-4
    finally:
        t_cache.close()


def test_torch_mla_windows_pwrite_lock_scope_thread_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import horizonkv.torch_mla as tmla

    # Force the Windows fallback branch (os.lseek + os.write under _WRITE_FD_LOCK)
    monkeypatch.delattr(os, "pwrite", raising=False)
    fpath = tmp_path / "concurrent_win_pwrite.bin"
    fd = tmla._open_tracked(str(fpath), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        n_threads = 8
        chunk_sz = 4096
        errors: list[Exception] = []

        def _worker(tid: int) -> None:
            try:
                payload = bytes([tid + 1]) * chunk_sz
                for rep in range(16):
                    off = (rep * n_threads + tid) * chunk_sz
                    tmla._pwrite_all(fd, payload, off, drop_cache=False)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"Concurrent Windows _pwrite_all failed: {errors}"
    finally:
        tmla._close_tracked(fd)

    data = fpath.read_bytes()
    assert len(data) == 16 * n_threads * chunk_sz
    for rep in range(16):
        for tid in range(n_threads):
            off = (rep * n_threads + tid) * chunk_sz
            assert data[off : off + chunk_sz] == bytes([tid + 1]) * chunk_sz
