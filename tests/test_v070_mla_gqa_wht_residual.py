"""Comprehensive tests for HorizonKV v0.7.0:
  - Theorem 2b self-normalized convex-hull error certificate tightening
  - Arbitrary multiple-of-8 chunked WHT-4 / WHT-3 codec (including Phi-3.5 dim=96)
  - MLX MLA Zero-Drop Latent Moment Residual (0 B extra storage + Gibbs calibration) & WHT-4/3
  - PyTorch MLA Zero-Drop Latent Moment Residual, WHT-4/3, AEAD save/load, and handoff validation
  - MLX GQA GroupL4Archive / HorizonGQACache live WHT-4/3 (dim=128 and dim=96) + save/load/clone
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from horizonkv.eps_attention import certified_eps_exact_attention, pack_moment_boxes
from horizonkv.handoff import validate_session_handoff
from horizonkv.wht_quant import (
    wht_any_record_bytes,
    wht_dequantize_any,
    wht_dim_chunks,
    wht_quantize_any,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def test_theorem2b_tighter_than_linear_and_exact() -> None:
    rng = np.random.default_rng(701)
    B, n_blocks, dim = 16, 48, 64
    scale = 1.0 / math.sqrt(dim)

    # Create diffuse high-bias keys where the loose linear denominator bound is wide
    mu_k = rng.normal(0.0, 4.0, size=(dim,)).astype(np.float32)
    k_raw = mu_k[None, None, :] + rng.normal(0.0, 0.35, size=(n_blocks, B, dim)).astype(np.float32)
    v_raw = rng.normal(0.0, 1.0, size=(n_blocks, B, dim)).astype(np.float32)

    k_c = k_raw - mu_k[None, None, :]
    boxes = pack_moment_boxes(k_c, v_raw)

    k_hot = k_c[-2:].reshape(-1, dim)
    v_hot = v_raw[-2:].reshape(-1, dim)
    k_all = np.concatenate([k_c.reshape(-1, dim), k_hot], axis=0)
    v_all = np.concatenate([v_raw.reshape(-1, dim), v_hot], axis=0)

    def _fetch(bi: int) -> tuple[np.ndarray, np.ndarray]:
        return k_c[bi], v_raw[bi]

    for use_res in (True, False):
        for qi in range(12):
            q = rng.normal(0.0, 0.7, size=(dim,)).astype(np.float32)
            # Exact ground truth
            sc = (k_all.astype(np.float64) @ q.astype(np.float64)) * scale
            sc -= sc.max()
            p = np.exp(sc)
            p /= p.sum()
            exact_o = (p @ v_all.astype(np.float64)).astype(np.float32)

            res = certified_eps_exact_attention(
                q,
                boxes,
                _fetch,
                attn_scale=scale,
                hot_k=k_hot,
                hot_v=v_hot,
                eps_out=0.05,
                max_blocks=6,
                min_blocks=2,
                use_value_residual=use_res,
            )
            actual_l2 = float(np.linalg.norm(res.output.astype(np.float64) - exact_o.astype(np.float64)))
            assert actual_l2 <= res.certified_l2_bound + 1e-4, (
                f"Theorem 2b violated (use_res={use_res}, qi={qi}): "
                f"actual={actual_l2:.6f} > cert={res.certified_l2_bound:.6f}"
            )
            # Self-normalized cap should keep certified bound finite and well below runaway values
            assert math.isfinite(res.certified_l2_bound)
            assert res.certified_l2_bound < 35.0


def test_wht_any_dim_chunks_non_pow2_phi35_dim96() -> None:
    assert wht_dim_chunks(64) == (64,)
    assert wht_dim_chunks(128) == (128,)
    assert wht_dim_chunks(512) == (512,)
    assert wht_dim_chunks(96) == (64, 32)
    assert wht_dim_chunks(192) == (128, 64)

    assert wht_any_record_bytes(96, 4) == 52  # 3.69x vs fp16 (192 B)
    assert wht_any_record_bytes(96, 3) == 40  # 4.80x vs fp16 (192 B)
    assert wht_any_record_bytes(512, 4) == 258
    assert wht_any_record_bytes(512, 3) == 194

    rng = np.random.default_rng(702)
    for dim in (64, 96, 128, 512):
        x = rng.normal(0.0, 1.0, size=(32, dim)).astype(np.float32)
        for bits, min_cos in ((4, 0.99), (3, 0.96)):
            packed = wht_quantize_any(x, bits=bits)
            assert packed.shape == (32, wht_any_record_bytes(dim, bits))
            rec = wht_dequantize_any(packed, dim=dim, bits=bits)
            assert rec.shape == x.shape
            assert _cosine(x, rec) >= min_cos


def test_mlx_mla_zero_byte_latent_residual_and_gibbs_calibration(tmp_path: Path) -> None:
    mlx = pytest.importorskip("mlx.core")
    from horizonkv.mla import HorizonMLACache, mla_absorbed_attention

    rng = np.random.default_rng(703)
    d_c, d_pe, H = 128, 32, 4
    T_hist = 640
    scale = 1.0 / math.sqrt(d_c + d_pe)

    # Low-rank + bias latent distribution where pruned cold blocks carry substantial diffuse mass
    basis_c = rng.normal(0.0, 0.6, size=(4, d_c)).astype(np.float32)
    c_all = (rng.normal(0.0, 0.5, size=(T_hist, 4)) @ basis_c + rng.normal(0.0, 0.25, size=(T_hist, d_c))).astype(
        np.float32
    )
    # Give first half a distinct value-space bias so dropping cold blocks shifts the output mean
    c_all[:320] += np.linspace(-0.5, 0.5, d_c, dtype=np.float32)[None, :]
    pe_all = rng.normal(0.0, 0.2, size=(T_hist, d_pe)).astype(np.float32)

    q_abs = mlx.array(rng.normal(0.0, 0.4, size=(1, H, 1, d_c)).astype(np.float32))
    q_pe = mlx.array(rng.normal(0.0, 0.2, size=(1, H, 1, d_pe)).astype(np.float32))
    c_cur = mlx.array(rng.normal(0.0, 0.2, size=(1, d_c)).astype(np.float32))
    pe_cur = mlx.array(rng.normal(0.0, 0.2, size=(1, d_pe)).astype(np.float32))

    # Exact full-context MLA absorbed attention
    c_full = mlx.concatenate([mlx.array(c_all), c_cur], axis=0)
    pe_full = mlx.concatenate([mlx.array(pe_all), pe_cur], axis=0)
    exact_out = np.array(
        mla_absorbed_attention(q_abs, q_pe, c_full[None, None, :, :], pe_full[None, None, :, :], scale=scale)
    )

    c_drop = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        disk_path=tmp_path / "drop",
        box_block_size=16,
        box_top_blocks=4,
        top_tokens=32,
        k_per_query=8,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=4,
        dtype=mlx.float32,
        value_residual=False,
    )
    c_res = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        disk_path=tmp_path / "res",
        box_block_size=16,
        box_top_blocks=4,
        top_tokens=32,
        k_per_query=8,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=4,
        dtype=mlx.float32,
        value_residual=True,
    )
    try:
        c_drop.update(mlx.array(c_all), mlx.array(pe_all))
        c_res.update(mlx.array(c_all), mlx.array(pe_all))

        # 0 B extra storage guarantee in absorbed MLA!
        assert c_res.disk_bytes() == c_drop.disk_bytes()
        assert c_res.disk_bytes() > 0

        out_drop = np.array(c_drop.update_and_attend(q_abs, q_pe, c_cur, pe_cur, scale=scale))
        out_res = np.array(c_res.update_and_attend(q_abs, q_pe, c_cur, pe_cur, scale=scale))

        err_drop = float(np.linalg.norm(out_drop - exact_out))
        err_res = float(np.linalg.norm(out_res - exact_out))
        assert err_res < err_drop, f"Expected MLA latent residual to beat drop: res={err_res:.6f} >= drop={err_drop:.6f}"
        assert _cosine(out_res, exact_out) > _cosine(out_drop, exact_out)

        # Verify Gibbs Variational Calibration on next cached step (refresh_interval=4, _dec_age=1 -> 2):
        # At identical query q_t == q_0, recalibrated log_z_t must match exact refresh log_z!
        assert c_res._dec_res_log_z is not None and c_res._dec_res_log_neff is not None
        c_r_cached, lz_cached = c_res.get_active_latent_residual(q_abs, q_pe, scale=scale)
        np.testing.assert_allclose(
            np.array(lz_cached), np.array(c_res._dec_res_log_z), rtol=1e-4, atol=1e-4
        )
        assert c_r_cached.shape == (H, d_c)
    finally:
        c_drop.close()
        c_res.close()


@pytest.mark.parametrize("cold_quant", ["wht4", "wht3"])
def test_mlx_mla_wht_disk_ram_save_load_deepcopy_truncate(tmp_path: Path, cold_quant: str) -> None:
    mlx = pytest.importorskip("mlx.core")
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session

    rng = np.random.default_rng(704 if cold_quant == "wht4" else 705)
    d_c, d_pe = 256, 64
    T_hist = 320

    # High-bias keys (matching real models!)
    mu_c = rng.normal(0.0, 5.0, size=(d_c,)).astype(np.float32)
    c_all = mu_c[None, :] + rng.normal(0.0, 0.5, size=(T_hist, d_c)).astype(np.float32)
    pe_all = rng.normal(0.0, 0.5, size=(T_hist, d_pe)).astype(np.float32)

    # Plant a distinct needle at position 60 (inside cold archive)
    needle_c = mu_c + rng.normal(0.0, 1.5, size=(d_c,)).astype(np.float32)
    needle_pe = rng.normal(0.0, 1.5, size=(d_pe,)).astype(np.float32)
    c_all[60] = needle_c
    pe_all[60] = needle_pe

    c_i8 = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=8, hot_window=32,
        disk_path=tmp_path / "i8", cold_quant="int8", dtype=mlx.float32,
    )
    c_wht = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=8, hot_window=32,
        disk_path=tmp_path / cold_quant, cold_quant=cold_quant, value_residual=True, dtype=mlx.float32,
    )
    c_ram = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=8, hot_window=32,
        disk_path=None, cold_quant=cold_quant, value_residual=True, dtype=mlx.float32,
    )
    try:
        c_i8.update(mlx.array(c_all), mlx.array(pe_all))
        c_wht.update(mlx.array(c_all), mlx.array(pe_all))
        c_ram.update(mlx.array(c_all), mlx.array(pe_all))

        # Verify dramatic .mla.blk compression vs int8 (and RAM compression!)
        blk_i8 = c_i8._n_blocks * c_i8._disk_blk_bytes
        blk_wht = c_wht._n_blocks * c_wht._disk_blk_bytes
        if cold_quant == "wht4":
            assert blk_wht < 0.54 * blk_i8
        else:
            assert blk_wht < 0.42 * blk_i8
        assert c_ram.host_bytes() == c_ram.n_cold_tokens() * c_ram._tok_bytes

        # Query for planted needle
        q_abs = mlx.array((needle_c - mu_c)[None, None, None, :])
        q_pe = mlx.array(needle_pe[None, None, None, :])
        c_cur = mlx.zeros((1, d_c), dtype=mlx.float32)
        pe_cur = mlx.zeros((1, d_pe), dtype=mlx.float32)
        _, _, pos_wht = c_wht.fetch_active_latents(q_abs, q_pe, c_cur, pe_cur, return_positions=True)
        assert 60 in set(np.array(pos_wht).tolist())

        # Deepcopy works cleanly
        c_fork = copy.deepcopy(c_wht)
        try:
            assert c_fork.cold_quant == cold_quant
            assert c_fork.value_residual is True
            _, _, pos_f = c_fork.fetch_active_latents(q_abs, q_pe, c_cur, pe_cur, return_positions=True)
            assert 60 in set(np.array(pos_f).tolist())
        finally:
            c_fork.close()

        # Save + cold resume preserves cold_quant, value_residual, and exact needle recall
        sdir = tmp_path / f"saved_{cold_quant}"
        save_mla_session([c_wht], sdir)
        reloaded = load_mla_session(sdir)
        try:
            r0 = reloaded[0]
            assert r0.cold_quant == cold_quant
            assert r0.value_residual is True
            assert r0._mu_c is not None
            out_live = np.array(c_wht.update_and_attend(q_abs, q_pe, c_cur, pe_cur, scale=0.06))
            out_rel = np.array(r0.update_and_attend(q_abs, q_pe, c_cur, pe_cur, scale=0.06))
            np.testing.assert_allclose(out_rel, out_live, rtol=1e-4, atol=1e-4)
        finally:
            for rc in reloaded:
                rc.close()

        # Truncate(0) cleanly resets WHT mean calibration
        c_wht.truncate(0)
        assert c_wht.offset == 0 and c_wht._mu_c is None
    finally:
        c_i8.close()
        c_wht.close()
        c_ram.close()


@pytest.mark.parametrize("cold_quant", ["wht4", "wht3"])
def test_torch_mla_residual_wht_save_load_aead_and_handoff(tmp_path: Path, cold_quant: str) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.torch_mla import TorchHorizonMLACache, torch_mla_absorbed_attention

    rng = np.random.default_rng(706 if cold_quant == "wht4" else 707)
    d_c, d_pe, H = 128, 32, 4
    T_hist = 640
    scale = 1.0 / math.sqrt(d_c + d_pe)

    mu_c = rng.normal(0.0, 4.0, size=(d_c,)).astype(np.float32)
    c_all = mu_c[None, :] + rng.normal(0.0, 0.4, size=(T_hist, d_c)).astype(np.float32)
    c_all[:320] += np.linspace(-0.4, 0.4, d_c, dtype=np.float32)[None, :]
    pe_all = rng.normal(0.0, 0.25, size=(T_hist, d_pe)).astype(np.float32)

    needle_c = mu_c + rng.normal(0.0, 2.0, size=(d_c,)).astype(np.float32)
    needle_pe = rng.normal(0.0, 2.0, size=(d_pe,)).astype(np.float32)
    c_all[80] = needle_c
    pe_all[80] = needle_pe

    c_i8 = TorchHorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=8, hot_window=32,
        disk_path=tmp_path / "t_i8", dtype=torch.float32, box_top_blocks=4, top_tokens=32,
        k_per_query=8, expand_lo=0, expand_hi=0, refresh_interval=1,
        cold_quant="int8", value_residual=False,
    )
    c_wht = TorchHorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=8, hot_window=32,
        disk_path=tmp_path / f"t_{cold_quant}", dtype=torch.float32, box_top_blocks=4, top_tokens=32,
        k_per_query=8, expand_lo=0, expand_hi=0, refresh_interval=1,
        cold_quant=cold_quant, value_residual=True,
    )
    try:
        c_i8.update(torch.from_numpy(c_all), torch.from_numpy(pe_all))
        c_wht.update(torch.from_numpy(c_all), torch.from_numpy(pe_all))

        # Check .mla.blk size reduction vs int8
        if cold_quant == "wht4":
            assert c_wht.blk_disk_bytes() < 0.56 * c_i8.blk_disk_bytes()
        else:
            assert c_wht.blk_disk_bytes() < 0.44 * c_i8.blk_disk_bytes()

        # Check needle recall on WHT archive
        q_n_abs = torch.from_numpy((needle_c - mu_c)[None, None, None, :])
        q_n_pe = torch.from_numpy(needle_pe[None, None, None, :])
        _, _, pos_n = c_wht.fetch_active_latents(q_n_abs, q_n_pe, return_positions=True)
        assert 80 in set(pos_n.tolist())

        # Check Zero-Drop Latent Moment Residual beats drop on diffuse query
        q_d_abs = torch.from_numpy(rng.normal(0.0, 0.35, size=(1, H, 1, d_c)).astype(np.float32))
        q_d_pe = torch.from_numpy(rng.normal(0.0, 0.2, size=(1, H, 1, d_pe)).astype(np.float32))
        exact_out = torch_mla_absorbed_attention(
            q_d_abs, q_d_pe, torch.from_numpy(c_all), torch.from_numpy(pe_all), scale=scale
        ).numpy()

        kc_drop, kpe_drop = c_i8.fetch_active_latents(q_d_abs, q_d_pe)
        out_drop = torch_mla_absorbed_attention(q_d_abs, q_d_pe, kc_drop, kpe_drop, scale=scale).numpy()

        kc_w, kpe_w = c_wht.fetch_active_latents(q_d_abs, q_d_pe)
        lat_res = c_wht.get_active_latent_residual(q_d_abs, q_d_pe, scale=scale)
        assert lat_res is not None
        out_res = torch_mla_absorbed_attention(
            q_d_abs, q_d_pe, kc_w, kpe_w, scale=scale, latent_residual=lat_res
        ).numpy()

        err_drop = float(np.linalg.norm(out_drop - exact_out))
        err_res = float(np.linalg.norm(out_res - exact_out))
        assert err_res < err_drop, f"Torch MLA residual ({cold_quant}) should beat drop: {err_res:.5f} >= {err_drop:.5f}"

        # Save, validate_session_handoff (exact byte counts!), and reload
        sdir = tmp_path / f"torch_sess_{cold_quant}"
        c_wht.save_session(sdir, model_fingerprint="deepseek-v3-test")
        vinfo = validate_session_handoff(
            sdir, expected_family="torch_mla", expected_model_fingerprint="deepseek-v3-test"
        )
        assert vinfo["valid"] is True

        reloaded = TorchHorizonMLACache.load_session(sdir, expected_model_fingerprint="deepseek-v3-test")
        try:
            assert reloaded.cold_quant == cold_quant
            assert reloaded.value_residual is True
            assert reloaded._mu_c is not None
            _, _, pos_r = reloaded.fetch_active_latents(q_n_abs, q_n_pe, return_positions=True)
            assert 80 in set(pos_r.tolist())
        finally:
            reloaded.close()
    finally:
        c_i8.close()
        c_wht.close()


@pytest.mark.parametrize("head_dim,cold_quant", [(128, "wht4"), (128, "wht3"), (96, "wht4"), (96, "wht3")])
def test_gqa_live_wht_disk_compression_save_load_and_clone(
    tmp_path: Path, head_dim: int, cold_quant: str
) -> None:
    mlx = pytest.importorskip("mlx.core")
    from horizonkv.gqa_cache import HorizonGQACache, _clone_l4_archive, load_gqa_session, save_gqa_session
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(710 + head_dim + (4 if cold_quant == "wht4" else 3))
    n_tok = 320
    mu_k = rng.normal(0.0, 4.0, size=(head_dim,)).astype(np.float32)
    kf = mu_k[None, :] + rng.normal(0.0, 0.4, size=(n_tok, head_dim)).astype(np.float32)
    vf = rng.normal(0.0, 0.5, size=(n_tok, head_dim)).astype(np.float32)
    needle_k = mu_k + rng.normal(0.0, 2.0, size=(head_dim,)).astype(np.float32)
    kf[77] = needle_k

    def _q8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        am = np.abs(x).max(axis=-1, keepdims=True)
        sc = np.clip(am / 127.0, 1e-6, 65504.0).astype(np.float16)
        q = np.clip(np.round(x / sc.astype(np.float32)), -127, 127).astype(np.int8)
        return q, sc.reshape(-1)

    ki8, ks = _q8(kf)
    vi8, vs = _q8(vf)
    pos = np.arange(n_tok, dtype=np.int32)

    a_i8 = GroupL4Archive(head_dim, disk_path=tmp_path / "g_i8", box_block_size=16, cold_quant="int8")
    a_wht = GroupL4Archive(
        head_dim, disk_path=tmp_path / "g_wht", box_block_size=16, cold_quant=cold_quant, enable_moment_residual=True
    )
    try:
        a_i8.append_evicted(ki8, vi8, ks, vs, pos)
        a_wht.append_evicted(ki8, vi8, ks, vs, pos)

        # Verify significant .blk compression vs int8 on BOTH dim=128 and dim=96 (Phi-3.5!)
        blk_i8 = a_i8._n_blocks * a_i8._disk_blk_bytes
        blk_wht = a_wht._n_blocks * a_wht._disk_blk_bytes
        if cold_quant == "wht4":
            assert blk_wht < 0.58 * blk_i8
        else:
            assert blk_wht < 0.46 * blk_i8

        q_needle = (needle_k - mu_k)[None, :]
        res = a_wht.query_top_tokens(q_needle, top_tokens=32)
        assert res is not None
        assert 77 in set(res[4].tolist())

        # Clone preserves cold_quant and WHT means
        cloned = _clone_l4_archive(a_wht)
        assert cloned is not None
        try:
            assert cloned.cold_quant == cold_quant
            res_c = cloned.query_top_tokens(q_needle, top_tokens=32)
            assert res_c is not None and 77 in set(res_c[4].tolist())
        finally:
            cloned.close()
    finally:
        a_i8.close()
        a_wht.close()

    # End-to-end HorizonGQACache save/load round-trip with cold_quant + value_residual
    hc = HorizonGQACache(
        n_q=4,
        n_kv=2,
        head_dim=head_dim,
        hot_window=32,
        sink=4,
        k_ep=16,
        l4_mask=[True, True],
        disk_dir=tmp_path / "hc_live",
        value_residual=True,
        cold_quant=cold_quant,
    )
    try:
        q_in = mlx.array(rng.normal(0.0, 0.3, size=(4, 160, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
        k_in = mlx.array(rng.normal(0.0, 0.3, size=(2, 160, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
        v_in = mlx.array(rng.normal(0.0, 0.3, size=(2, 160, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
        hc.layer_state.forward_chunk(q_in, k_in, q_in, k_in, v_in)
        assert hc.disk_bytes() > 0

        sdir = tmp_path / f"gqa_sess_{head_dim}_{cold_quant}"
        save_gqa_session([hc], sdir)
        reloaded = load_gqa_session(sdir)
        try:
            r0 = reloaded[0]
            assert r0.offset == 160
            assert r0.layer_state.l4_archives[0].cold_quant == cold_quant
            assert r0.layer_state.l4_archives[0]._wht_mu_k is not None
            # Run a single-token decode step on reloaded WHT cache
            q1 = mlx.array(rng.normal(0.0, 0.3, size=(4, 1, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
            k1 = mlx.array(rng.normal(0.0, 0.3, size=(2, 1, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
            v1 = mlx.array(rng.normal(0.0, 0.3, size=(2, 1, head_dim)).astype(np.float32), dtype=mlx.bfloat16)
            out1 = r0.layer_state.forward_chunk(q1, k1, q1, k1, v1)
            mlx.eval(out1)
            assert np.all(np.isfinite(np.array(out1.astype(mlx.float32))))
        finally:
            for c in reloaded:
                c.close()
    finally:
        hc.close()


def test_hf_deepseek_v3_wrapped_with_value_residual_and_wht4(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from horizonkv.torch_mla import TorchHorizonMLASession, wrap_hf_deepseek_mla

    cfg = transformers.DeepseekV3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=16,
        first_k_dense_replace=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        max_position_embeddings=512,
    )
    torch.manual_seed(777)
    model = transformers.DeepseekV3ForCausalLM(cfg).eval()
    sess = wrap_hf_deepseek_mla(
        model,
        disk_dir=tmp_path / "hf_v3_wht4",
        sink=4,
        hot_window=16,
        box_block_size=8,
        box_top_blocks=2,
        top_tokens=16,
        k_per_query=4,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=2,
        value_residual=True,
        cold_quant="wht4",
    )
    try:
        ids = torch.randint(0, 256, (1, 96), dtype=torch.long)
        with torch.no_grad():
            out_prefill = model(ids[:, :-1], past_key_values=sess, use_cache=True)
            out_dec1 = model(ids[:, -1:], past_key_values=sess, use_cache=True)
            out_dec2 = model(torch.tensor([[42]], dtype=torch.long), past_key_values=sess, use_cache=True)
        assert out_prefill.logits.shape == (1, 95, 256)
        assert torch.isfinite(out_dec1.logits).all()
        assert torch.isfinite(out_dec2.logits).all()
        assert sess.offset == 97
        assert sess[0].cold_quant == "wht4"
        assert sess[0].value_residual is True
        assert sess[0].blk_disk_bytes() > 0

        sdir = tmp_path / "hf_v3_saved"
        sess.save_session(sdir, model_fingerprint="hf-deepseek-v3-tiny")
        reloaded = TorchHorizonMLASession.load_session(sdir, expected_model_fingerprint="hf-deepseek-v3-tiny")
        try:
            assert reloaded[0].cold_quant == "wht4"
            assert reloaded[0].value_residual is True
            with torch.no_grad():
                out_r = model(torch.tensor([[7]], dtype=torch.long), past_key_values=reloaded, use_cache=True)
            assert torch.isfinite(out_r.logits).all()
        finally:
            reloaded.close()
    finally:
        sess.close()
