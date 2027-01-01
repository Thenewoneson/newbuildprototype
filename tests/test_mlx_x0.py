"""Unit tests for the fused MLX Metal kernels and O(1)-memory X0 engine."""

from __future__ import annotations

import math
import os
import shutil
from unittest.mock import patch

import numpy as np
import pytest

mlx = pytest.importorskip("mlx.core")

from palimpsest.mlx_x0.engine import X0Config, X0LayerParams, X0LayerState
from palimpsest.mlx_x0.kernels import gated_delta_adm_metal, gated_delta_scan_metal


def test_metal_gated_delta_read_and_adm_parity():
    torch = pytest.importorskip("torch")
    from palimpsest.operators.fitting import GatedDeltaFitter

    torch.manual_seed(42)
    B, G, N_REP, T, DK, DV = 1, 2, 6, 192, 128, 128
    fitter = GatedDeltaFitter(G * N_REP, G, DK, device=torch.device("cpu"))
    k_raw = torch.randn(B, G, T, DK)
    q_raw = torch.randn(B, G * N_REP, T, DK)
    v = torch.randn(B, G, T, DV)
    S0 = torch.randn(B, G, DK, DV) * 0.05

    with torch.no_grad():
        pk, pq = fitter.features(k_raw, q_raw)
        ga, be = fitter.gates(k_raw)
        out_pt, S_pt = fitter.scan(S0.clone(), pk, pq, v, ga, be, torch.ones(B, T))
        S_a = S0[0].clone()
        errs = []
        for t in range(T):
            pred = torch.bmm(pk[0, :, t].unsqueeze(1), S_a).squeeze(1)
            err = v[0, :, t] - pred
            errs.append(err)
            S_a = ga[0, :, t].unsqueeze(2) * S_a + (be[0, :, t].unsqueeze(1) * pk[0, :, t]).unsqueeze(2) * err.unsqueeze(1)
        errs_pt = torch.stack(errs, dim=1)

    out_mx, S_mx = gated_delta_scan_metal(
        mlx.array(S0[0].numpy()),
        mlx.array(pk[0].numpy()),
        mlx.array(pq[0].reshape(G, N_REP, T, DK).numpy()),
        mlx.array(v[0].numpy()),
        mlx.array(ga[0].numpy()),
        mlx.array(be[0].numpy()),
    )
    err_mx, S_adm_mx = gated_delta_adm_metal(
        mlx.array(S0[0].numpy()),
        mlx.array(pk[0].numpy()),
        mlx.array(v[0].numpy()),
        mlx.array(ga[0].numpy()),
        mlx.array(be[0].numpy()),
    )
    mlx.eval(out_mx, S_mx, err_mx, S_adm_mx)

    out_scaled = np.array(out_mx).reshape(1, G * N_REP, T, DV) * fitter.gain.detach().numpy()[None, :, None, :]
    assert float(np.max(np.abs(out_scaled - out_pt.numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(S_mx) - S_pt[0].numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(err_mx) - errs_pt.numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(S_adm_mx) - S_a.numpy()))) < 1e-4


def test_x0_layer_state_bounded_and_disjoint():
    rng = np.random.default_rng(7)
    G, H, D = 2, 12, 128
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g,
        r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.ones((H, D), dtype=mlx.float32),
        a_wk=eye_g,
        a_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        a_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        a_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        a_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
    )
    cfg = X0Config(w_per_layer=[32], k_ep_per_layer=[24], k_hh_per_layer=[24], nov_mode="kept")
    st = X0LayerState(params, H, G, D, W=32, K_ep=24, K_hh=24, cfg=cfg)
    bytes_init = st.state_bytes()

    # Stream 4 chunks of 64 tokens (256 tokens >> W + K_ep + K_hh)
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, st.ep_pos, st.hh_pos, st.ring_pos)
        assert out.shape == (H, 64, D)
        assert not bool(mlx.any(mlx.isnan(out)).item())

    # Single-token decode step
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    out1 = st.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(out1)
    assert out1.shape == (H, 1, D)
    assert st.t == 257
    assert st.state_bytes() == bytes_init  # strictly O(1) constant state bytes!

    # Verify strict disjointness: no position in both ep_pos and hh_pos, none in sinks (<4), none in ring
    ring_set = set(np.array(st.ring_pos).tolist())
    for g in range(G):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        hh_set = {int(p) for p in np.array(st.hh_pos[g]).tolist() if p >= 0}
        assert len(ep_set & hh_set) == 0
        assert len(ep_set & ring_set) == 0
        assert len(hh_set & ring_set) == 0
        assert all(p >= 4 for p in ep_set | hh_set)


def test_metal_gated_delta_vjp_parity():
    torch = pytest.importorskip("torch")
    from palimpsest.mlx_x0.kernels import gated_delta_scan_diff

    torch.manual_seed(11)
    BG, N_REP, T, D = 2, 4, 48, 128
    S0_t = torch.randn(BG, D, D, requires_grad=True)
    pk_t = torch.nn.functional.normalize(torch.randn(BG, T, D), dim=-1).detach().requires_grad_(True)
    pq_t = torch.nn.functional.normalize(torch.randn(BG, N_REP, T, D), dim=-1).detach().requires_grad_(True)
    v_t = torch.randn(BG, T, D, requires_grad=True)
    ga_t = torch.sigmoid(torch.randn(BG, T, D) + 2.0).detach().requires_grad_(True)
    be_t = (2.0 * torch.sigmoid(torch.randn(BG, T))).detach().requires_grad_(True)

    S = S0_t
    outs = []
    for t in range(T):
        pred = torch.bmm(pk_t[:, t : t + 1, :], S).squeeze(1)
        err = v_t[:, t, :] - pred
        S = ga_t[:, t, :].unsqueeze(2) * S + (be_t[:, t].unsqueeze(1) * pk_t[:, t, :]).unsqueeze(2) * err.unsqueeze(1)
        outs.append(torch.matmul(pq_t[:, :, t, :], S))
    out_t = torch.stack(outs, dim=2)
    loss_t = (out_t * out_t).sum() * 0.5 + (S * S).sum() * 0.25
    loss_t.backward()

    def loss_mx(S0, pk, pq, v, ga, be):
        out, Sf = gated_delta_scan_diff(S0, pk, pq, v, ga, be)
        return 0.5 * mlx.sum(out * out) + 0.25 * mlx.sum(Sf * Sf)

    vg = mlx.value_and_grad(loss_mx, argnums=(0, 1, 2, 3, 4, 5))
    val_mx, grads_mx = vg(
        mlx.array(S0_t.detach().numpy()),
        mlx.array(pk_t.detach().numpy()),
        mlx.array(pq_t.detach().numpy()),
        mlx.array(v_t.detach().numpy()),
        mlx.array(ga_t.detach().numpy()),
        mlx.array(be_t.detach().numpy()),
    )
    mlx.eval(val_mx, *grads_mx)

    assert abs(float(val_mx.item()) - float(loss_t.item())) / max(1.0, abs(float(loss_t.item()))) < 1e-4
    ref_grads = [S0_t.grad, pk_t.grad, pq_t.grad, v_t.grad, ga_t.grad, be_t.grad]
    for g_mx, g_pt in zip(grads_mx, ref_grads):
        a, b = np.array(g_mx), g_pt.numpy()
        rel = float(np.linalg.norm(a - b) / max(1e-6, np.linalg.norm(b)))
        assert rel < 5e-3


def test_x2_per_group_int8_zero_state_v2_gate_and_sparse_l3():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate

    rng = np.random.default_rng(19)
    G, H, D = 4, 28, 128
    in_dim = 4 * D + FEAT_SCALARS
    hid = 32
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, hid)).astype(np.float32)),
        b1=mlx.zeros((G, hid), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, hid)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0,  # sparse L3 disabled on this layer
        adm_gate=gate,
    )
    k_ep = [128, 32, 64, 16]
    k_hh = [16, 8, 8, 8]
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=True, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg)
    assert not st.use_delta
    assert st.S.size == 0 and st.S_adm.size == 0
    bytes_init = st.state_bytes()

    # Stream chunks larger than W (C=96 > W=32) to test zero-blind-spot prefill + v2 gate exit
    for _ in range(3):
        q = mlx.array(rng.standard_normal((H, 96, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 96, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 96, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, *st.eval_tensors())
        assert out.shape == (H, 96, D)
        assert not bool(mlx.any(mlx.isnan(out)).item())

    assert st.t == 288
    assert st.state_bytes() == bytes_init
    ring_set = set(np.array(st.ring_pos).tolist())
    for g in range(G):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        hh_set = {int(p) for p in np.array(st.hh_pos[g]).tolist() if p >= 0}
        assert len(ep_set) == k_ep[g]
        assert len(ep_set & hh_set) == 0
        assert len(ep_set & ring_set) == 0
        assert all(p >= 16 for p in ep_set | hh_set)


def test_streaming_baselines_int8_bounded():
    from palimpsest.mlx_x0.baselines import BaselineConfig, StreamingKVBaselineState, pyramid_layer_allocation

    ks = pyramid_layer_allocation(28, 28 * 830)
    assert sum(ks) == 28 * 830
    assert ks[0] > ks[-1]

    rng = np.random.default_rng(23)
    G, H, D = 2, 12, 128
    for method in ("streamingllm", "h2o", "streaming_snapkv", "streaming_pyramidkv"):
        K = 0 if method == "streamingllm" else 48
        cfg = BaselineConfig(method=method, w_per_layer=[32], k_per_layer=[K], sink=16, state_dtype=mlx.bfloat16, l2_bits=8)
        st = StreamingKVBaselineState(H, G, D, W=32, K=K, cfg=cfg)
        b0 = st.state_bytes()
        for _ in range(3):
            q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
            k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
            v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
            out = st.forward_chunk(q, k, v)
            mlx.eval(out)
            assert out.shape == (H, 64, D)
            assert not bool(mlx.any(mlx.isnan(out)).item())
        assert st.state_bytes() == b0


def test_compile_kv_group_allocation_7b_safe(tmp_path):
    import json
    from palimpsest.compiler.allocate import compile_kv_group_allocation

    heads = []
    for l in range(28):
        for h in range(28):
            heads.append({"layer": l, "head": h, "retrieval_mass_synth": 1.0 if (l == 22 and h < 7) else 0.05})
    hp_path = tmp_path / "hp_7b.json"
    hp_path.write_text(json.dumps({"summary": {"n_layers": 28}, "heads": heads}))
    plan = compile_kv_group_allocation(hp_path, None, n_kv=4, total_group_slots=93000, min_k=64, max_k=10240, power=1.5)
    assert plan["n_layers"] == 28 and plan["n_kv"] == 4
    assert plan["total_group_slots"] <= 93000
    assert plan["k_per_group"][22][0] > plan["k_per_group"][22][1]


def test_l1_med_ring_disjoint_and_ergodic_l3_clamp():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate
    from palimpsest.mlx_x0.engine import _inverse_rope, extract_rope_inv_freq

    # 1. Verify extract_rope_inv_freq supports Llama3RoPE-style _freqs and exact inversion
    class DummyLlama3RoPE:
        def __init__(self, d):
            self._freqs = 500000.0 ** (mlx.arange(0, d, 2, dtype=mlx.float32) / float(d)) * 2.0

    d = 128
    inv_f = extract_rope_inv_freq(DummyLlama3RoPE(d), d)
    assert inv_f.shape == (d // 2,)
    x = mlx.random.normal((8, d))
    pos = mlx.arange(10000, 10008, dtype=mlx.int32)
    ang = pos.astype(mlx.float32)[:, None] * inv_f[None, :]
    c, s = mlx.cos(ang), mlx.sin(ang)
    x_rot = mlx.concatenate([x[:, : d // 2] * c - x[:, d // 2 :] * s, x[:, d // 2 :] * c + x[:, : d // 2] * s], axis=-1)
    x_rec = _inverse_rope(x_rot, pos, inv_f)
    mlx.eval(x, x_rec)
    assert float(mlx.max(mlx.abs(x - x_rec)).item()) < 1e-4

    # 2. Verify L1_med chronological int8 FIFO disjointness vs L0, L1_hot, and L2_ep + delta_rel_cap
    rng = np.random.default_rng(91)
    G, H, D = 2, 12, 128
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.full((H, D), 5.0, dtype=mlx.float32),  # huge gain to exercise delta_rel_cap!
        r_beta_scale=1.0,
        adm_gate=gate,
    )
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[[48, 24]], k_hh_per_layer=[[0, 0]],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=True, delta_rel_cap=0.20,
        use_sharp=False, state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=[48, 24], K_hh=[0, 0], cfg=cfg, inv_freq=inv_f)
    b0 = st.state_bytes()
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, *st.eval_tensors())
        assert not bool(mlx.any(mlx.isnan(out)).item())
    # Single-token decode step
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    out1 = st.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(out1, *st.eval_tensors())
    assert st.t == 257
    assert st.state_bytes() == b0
    ring_set = set(np.array(st.ring_pos).tolist())
    med_set = set(np.array(st.med_pos).tolist())
    assert len(ring_set) == 32 and len(med_set) == 64
    assert len(ring_set & med_set) == 0
    for g, kep in enumerate([48, 24]):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        assert len(ep_set) == kep
        assert len(ep_set & ring_set) == 0
        assert len(ep_set & med_set) == 0
        assert all(p >= 16 for p in ep_set)


def test_longbench_official_metrics():
    from palimpsest.mlx_x0.longbench import score_longbench_item

    assert score_longbench_item("hotpotqa", "The Deftones.", ["Deftones"]) == 1.0
    assert score_longbench_item("passage_retrieval_en", "Paragraph 15", ["Paragraph 15"]) == 1.0
    assert score_longbench_item("passage_retrieval_en", "Paragraph 3", ["Paragraph 15"]) == 0.0
    assert score_longbench_item("repobench-p", "return x + 1\n# trailing", ["return x + 1"]) == 1.0


def test_flash_decode_int8_parity_and_decode_slack():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate

    rng = np.random.default_rng(101)
    G, H, D = 4, 16, 128
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h, r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32), r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32), r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0, adm_gate=gate,
    )
    k_ep = [64, 32, 96, 16]
    k_hh = [16, 16, 16, 16]
    cfg_ref = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=False, fast_bf16_backbone=False,
    )
    cfg_fast = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=False,
    )
    st_ref = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_ref)
    st_fast = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_fast)

    # Identical prefill chunks
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        o1 = st_ref.forward_chunk(q, k, q, k, v)
        o2 = st_fast.forward_chunk(q, k, q, k, v)
        mlx.eval(o1, o2)

    # Single-token decode parity check (both compute exact same attention over same L0/L1/L2)
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    o_ref = st_ref.forward_chunk(q1, k1.astype(mlx.float32), q1, k1.astype(mlx.float32), v1.astype(mlx.float32))
    o_fast = st_fast.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(o_ref, o_fast)
    assert float(mlx.max(mlx.abs(o_fast - o_ref)).item()) < 2e-3

    # Verify decode_slack batches promotion cleanly and stays strictly disjoint & O(1)
    cfg_slack = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, decode_slack=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True,
    )
    st_s = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_slack)
    b0 = st_s.state_bytes()
    q_p = mlx.array(rng.standard_normal((H, 256, D)).astype(np.float32))
    k_p = mlx.array(rng.standard_normal((G, 256, D)).astype(np.float32))
    v_p = mlx.array(rng.standard_normal((G, 256, D)).astype(np.float32))
    mlx.eval(st_s.forward_chunk(q_p, k_p, q_p, k_p, v_p))
    for _ in range(25):
        q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
        k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
        v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
        out = st_s.forward_chunk(q1, k1, q1, k1, v1)
        mlx.eval(out)
        assert not bool(mlx.any(mlx.isnan(out)).item())
    assert st_s.state_bytes() == b0
    assert st_s.ring_pos.shape[0] <= 32 + 16


def test_l4_virtual_attention_1bit_sign_and_disjointness():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate
    from palimpsest.mlx_x0.engine import _quant_int8_tok
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive, L4Config

    # 1. Per-token 1-bit sign retrieval across 5,000 completely random i.i.d. vectors:
    #    MUST find the exact planted target token at rank #1!
    rng = np.random.default_rng(77)
    D, N_tok = 128, 5000
    arch = GroupL4Archive(D, page_size=32)
    k_raw = rng.standard_normal((N_tok, D)).astype(np.float32)
    v_raw = rng.standard_normal((N_tok, D)).astype(np.float32)
    ki8, ksf = _quant_int8_tok(mlx.array(k_raw))
    vi8, vsf = _quant_int8_tok(mlx.array(v_raw))
    mlx.eval(ki8, ksf, vi8, vsf)
    arch.append_evicted(
        np.array(ki8), np.array(vi8), np.array(ksf).reshape(-1), np.array(vsf).reshape(-1),
        np.arange(100, 100 + N_tok, dtype=np.int32),
    )
    assert arch.n_tokens() == N_tok
    target_tok = 3141
    kf = np.array(ki8, dtype=np.float32) * np.array(ksf, dtype=np.float32)
    q_match = kf[target_tok : target_tok + 1, :]
    res = arch.query_top_tokens(q_match, top_tokens=1)
    assert res is not None and int(res[4][0]) == (100 + target_tok)

    # 2. Full X0LayerState + L4 disjointness: L0, L1_hot, L1_med, L2_ep, L2_hh, L4 strictly disjoint!
    G, H = 2, 8
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h, r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32), r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32), r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0, adm_gate=gate,
    )
    l4_cfg = L4Config(enabled=True, top_tokens=64)
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[[32, 16]], k_hh_per_layer=[[16, 16]],
        sink=16, w_med=32, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, l4_cfg=l4_cfg,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=[32, 16], K_hh=[16, 16], cfg=cfg, l4_mask=[True, False])
    gpu_b0 = st.state_bytes()
    for ci in range(6):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v, query_l4=(ci == 5))
        mlx.eval(out, *st.eval_tensors())
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    out1 = st.forward_chunk(q1, k1, q1, k1, v1, query_l4=True)
    mlx.eval(out1)
    assert not bool(mlx.any(mlx.isnan(out1)).item())
    assert st.base_state_bytes() == gpu_b0  # fixed GPU state strictly O(1)
    assert st.working_set_bytes() > 0       # active paged-in L4 working set honestly accounted
    assert st.state_bytes() == st.base_state_bytes() + st.working_set_bytes()
    assert st.l4_archives[0].n_tokens() > 100 and st.l4_archives[1] is None

    # Check 100% disjointness across L0, L1_hot, L1_med, L2_ep, L2_hh, and L4 for group 0!
    ring_s = set(np.array(st.ring_pos).tolist())
    med_s = set(np.array(st.med_pos).tolist())
    ep_s = {int(x) for x in np.array(st.ep_pos[0]).tolist() if x >= 0}
    hh_s = {int(x) for x in np.array(st.hh_pos[0]).tolist() if x >= 0}
    l4_s = st.l4_archives[0].all_positions()
    assert len(l4_s & ep_s) == 0
    assert len(l4_s & hh_s) == 0
    assert len(l4_s & ring_s) == 0
    assert len(l4_s & med_s) == 0
    assert all(p >= 16 for p in l4_s)
    # Every single token from [0..st.t) accounted for without loss!
    all_s = set(range(16)) | ring_s | med_s | ep_s | hh_s | l4_s
    assert all_s == set(range(st.t))

    # Also verify Per-Query-Head Top-K Union + contiguous [-1..+4] neighbor expansion!
    arch2 = GroupL4Archive(d_h=64)
    # Append out-of-order positions deliberately so _ensure_sorted() is exercised
    pos_shuffled = np.arange(100, 1100, dtype=np.int32)
    rng.shuffle(pos_shuffled)
    k_raw2 = rng.standard_normal((1000, 64)).astype(np.float32)
    v_raw2 = rng.standard_normal((1000, 64)).astype(np.float32)
    # Plant a distinct high-alignment target at document position 555
    t_idx = int(np.where(pos_shuffled == 555)[0][0])
    q_needle = rng.standard_normal((1, 64)).astype(np.float32)
    q_needle = q_needle / np.linalg.norm(q_needle) * 10.0
    k_raw2[t_idx] = q_needle[0]
    ki2, ks2 = _quant_int8_tok(mlx.array(k_raw2))
    vi2, vs2 = _quant_int8_tok(mlx.array(v_raw2))
    mlx.eval(ki2, ks2, vi2, vs2)
    arch2.append_evicted(np.array(ki2), np.array(vi2), np.array(ks2), np.array(vs2), pos_shuffled)
    res_u = arch2.query_per_head_topk_union(q_needle, k_per_q=4, expand_lo=-1, expand_hi=4)
    assert res_u is not None
    ret_pos_u = set(res_u[4].tolist())
    # Target 555 AND its entire contiguous [-1..+4] span [554..559] must all be paged in!
    for p_exp in range(554, 560):
        assert p_exp in ret_pos_u


def test_l4_nvme_direct_io_box_bound_parity(tmp_path):
    """Verify NVMe Direct-I/O (F_NOCACHE) + Exact B=16 Min-Max Box-Bound L4 matches RAM parity with ~0 host RAM."""
    import mlx.core as mlx
    from palimpsest.mlx_x0.engine import _quant_int8_tok
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(777)
    N = 16389  # not a multiple of 16 -> exercises both full 16-tok disk blocks AND <16 RAM tail!
    D = 128
    k_raw = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    v_raw = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    pos = np.arange(16, 16 + N, dtype=np.int32)

    # Plant 8 needles spanning block boundaries (including index 15, 16, 8191, and inside tail!)
    planted_idx = [15, 16, 1024, 4095, 8191, 12345, 16367, 16386]
    queries = []
    for idx in planted_idx:
        q = rng.standard_normal((D,)).astype(np.float32)
        q = q / np.linalg.norm(q) * 8.0
        k_raw[idx] = q
        queries.append(q)
    q_mat = np.stack(queries, axis=0)  # (8, D)

    ki, ks = _quant_int8_tok(mlx.array(k_raw))
    vi, vs = _quant_int8_tok(mlx.array(v_raw))
    mlx.eval(ki, ks, vi, vs)
    ki_np, vi_np = np.array(ki), np.array(vi)
    ks_np, vs_np = np.array(ks)[:, 0], np.array(vs)[:, 0]

    arch_ram = GroupL4Archive(d_h=D)
    arch_disk = GroupL4Archive(d_h=D, disk_path=tmp_path / "L00_g00", box_block_size=16, box_top_blocks=32)
    try:
        # Append in irregular chunk sizes to stress tail + multi-block flush
        for s0 in range(0, N, 500):
            s1 = min(s0 + 500, N)
            arch_ram.append_evicted(ki_np[s0:s1], vi_np[s0:s1], ks_np[s0:s1], vs_np[s0:s1], pos[s0:s1])
            arch_disk.append_evicted(ki_np[s0:s1], vi_np[s0:s1], ks_np[s0:s1], vs_np[s0:s1], pos[s0:s1])

        assert arch_disk.n_tokens() == N
        assert arch_disk.host_bytes() < 4096  # Strictly O(1) < 4 KiB host RAM even at 16K+ tokens!
        assert arch_disk.disk_bytes() > 4 * 1024 * 1024  # Exact packed blocks + boxes on NVMe
        assert arch_disk.all_positions() == arch_ram.all_positions()

        res_ram = arch_ram.query_per_head_topk_union(q_mat, k_per_q=8, expand_lo=-1, expand_hi=4)
        res_disk = arch_disk.query_per_head_topk_union(q_mat, k_per_q=8, expand_lo=-1, expand_hi=4)
        assert res_ram is not None and res_disk is not None
        pos_disk = set(res_disk[4].tolist())
        # Every single planted needle AND its entire [-1..+4] cross-block span must be retrieved!
        for idx in planted_idx:
            p0 = int(pos[idx])
            for dp in range(-1, 5):
                p_exp = p0 + dp
                if 16 <= p_exp < 16 + N:
                    assert p_exp in pos_disk, f"Missing position {p_exp} around needle idx={idx}"

        # Also test query_top_tokens + truncate rollback across block boundary
        res_top = arch_disk.query_top_tokens(q_mat, top_tokens=64)
        assert res_top is not None and res_top[0].shape[0] == 64
        top_pos = set(res_top[4].tolist())
        for idx in planted_idx:
            assert int(pos[idx]) in top_pos

        arch_disk.truncate(10005)
        assert arch_disk.n_tokens() == 10005
        assert arch_disk.host_bytes() == 5 * (2 * D + 8)
    finally:
        arch_disk.close()


def test_l4_adversarial_fp32_ub_soundness_and_certified_bnb(tmp_path):
    """Verify FP32 UB soundness on adversarial 127/128 3-coord inputs + certified branch-and-bound."""
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive, _compute_sound_box_bounds, _fp16_scale_ceil

    # 1. Sound scale + IEEE-754 outward-rounding guard across subnormal/tiny/random magnitudes
    rng = np.random.default_rng(2026)
    test_scales = np.array([0.0, 1e-9, 1e-6, 1.0 / 128.0, 0.3333, 12.75], dtype=np.float16)
    k_rand = rng.integers(-127, 128, size=(6, 16, 128), dtype=np.int8)
    ks_rand = np.broadcast_to(test_scales[:, None], (6, 16)).copy()
    bmin, bmax, bscale = _compute_sound_box_bounds(k_rand, ks_rand)
    x_exact = k_rand.astype(np.float32) * ks_rand.astype(np.float32)[:, :, None]
    s32 = bscale.astype(np.float32)[:, None]
    assert np.all(bmin.astype(np.float32) * s32 <= x_exact.min(axis=1))
    assert np.all(bmax.astype(np.float32) * s32 >= x_exact.max(axis=1))
    assert np.all(_fp16_scale_ceil(np.array([0.0, 1e-8, 0.9921875])).astype(np.float32) * 127.0 >= np.array([0.0, 1e-8, 0.9921875]))

    # 2. Exact adversarial 127/128 3-coord test: BF16 rounded 381 -> 380 (< real_dot); FP32 has 0 violations!
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, :3] = 1.0
    k_adv = np.zeros((65 * 16, 128), dtype=np.int8)
    k_adv[:, :3] = 127
    s_adv = np.full(len(k_adv), 1.0 / 128.0, dtype=np.float16)
    pos_adv = np.arange(len(k_adv), dtype=np.int32)
    arch_num = GroupL4Archive(128, disk_path=tmp_path / "numeric")
    try:
        arch_num.append_evicted(k_adv, k_adv, s_adv, s_adv, pos_adv)
        mm = mlx.matmul
        vals = []

        def record(a, b):
            x = mm(a, b)
            vals.append(x)
            return x

        with patch.object(mlx, "matmul", record):
            arch_num._select_candidate_blocks_disk(q, top_blocks_per_q=64)
        box = np.frombuffer(os.pread(arch_num._box_fd, arch_num._box_bytes, 0), dtype=arch_num._box_dtype)
        scale = float(box["bscale"][0])
        real_dot = float(k_adv[0].astype(np.float32) @ q[0]) / 128.0
        runtime_ub = float((vals[0] + vals[1])[0, 0].item()) * scale
        float32_ub = float(box["bmax"][0].astype(np.float32) @ q[0]) * scale
        assert real_dot == pytest.approx(381.0 / 128.0)
        assert runtime_ub >= real_dot, f"FP32 UB underestimated: runtime_ub={runtime_ub} < real_dot={real_dot}"
        assert float32_ub >= real_dot
    finally:
        arch_num.close()

    # 3. Certified branch-and-bound finds true top-1 even when 64 distractors have higher block UB!
    q2 = np.zeros((1, 128), dtype=np.float32)
    q2[0, :2] = 1.0
    k_dis = np.zeros((65 * 16, 128), dtype=np.int8)
    k_dis[:, 2] = 127
    k_dis[0, :2] = 100
    k_dis[16::16, 0] = 127
    k_dis[17::16, 1] = 127
    arch_bnb = GroupL4Archive(128, disk_path=tmp_path / "bnb", box_top_blocks=64)
    try:
        arch_bnb.append_evicted(k_dis, k_dis, s_adv, s_adv, pos_adv)
        res = arch_bnb.query_per_head_topk_union(q2, k_per_q=32, expand_lo=0, expand_hi=0, certified=True)
        assert res is not None
        selected = res[4].tolist()
        assert 0 in selected, f"Certified BnB missed true top-1 token 0: {selected[:10]}"
        assert arch_bnb.last_query_stats["certified"] is True
        assert arch_bnb.last_query_stats["blocks_visited"] == 65
    finally:
        arch_bnb.close()


def test_l4_disk_unordered_chronological_span_and_pread_counters(tmp_path):
    """Verify unordered disk [-1..+4] returns exact [19..24] + real os.pread byte counters + QD=16 reads."""
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    # 1. Exact shuffled-eviction chronological span test (matches RAM mode!)
    q = np.zeros((1, 128), dtype=np.float32)
    q[0, :2] = 1.0
    p = np.arange(64, dtype=np.int32).reshape(8, 8).T.reshape(-1).copy()
    k = np.zeros((len(p), 128), dtype=np.int8)
    k[p == 20, :2] = 127
    s = np.full(len(p), 1.0 / 128.0, dtype=np.float16)

    arch_ram = GroupL4Archive(128, disk_path=None)
    arch_disk = GroupL4Archive(128, disk_path=tmp_path / "shuffled")
    try:
        arch_ram.append_evicted(k, k, s, s, p)
        arch_disk.append_evicted(k, k, s, s, p)
        ram_span = arch_ram.query_per_head_topk_union(q, k_per_q=1, expand_lo=-1, expand_hi=4)[4].tolist()
        disk_span = arch_disk.query_per_head_topk_union(q, k_per_q=1, expand_lo=-1, expand_hi=4)[4].tolist()
        assert ram_span == [19, 20, 21, 22, 23, 24]
        assert disk_span == [19, 20, 21, 22, 23, 24]
        assert arch_disk.pos_index_host_bytes() == 64 * 8
        assert arch_disk.staging_host_bytes() == 16 * (2 * 128 + 8)
    finally:
        arch_disk.close()

    # 2. Real os.pread byte counters (box + cand + span > 0 when span crosses into an uncached block)
    #    plus QD=16 scattered block reads (> 4 non-contiguous runs) and 0 B pos_index on chronological stream!
    D, B = 64, 16
    n_blks = 40
    N = n_blks * B
    k2 = np.zeros((N, D), dtype=np.int8)
    s2 = np.full(N, 1.0 / 128.0, dtype=np.float16)
    pos2 = np.arange(N, dtype=np.int32)
    # Plant 8 scattered needles at block boundaries (last token of even blocks 0, 4, 8, ..., 28)
    # so [-1..+4] crosses into uncached odd blocks (1, 5, 9, ..., 29) -> forces non-zero span pread!
    q_mat = np.zeros((8, D), dtype=np.float32)
    for qi in range(8):
        tok_idx = (qi * 4) * B + (B - 1)  # last token of block 0, 4, 8, ..., 28
        k2[tok_idx, qi] = 127
        q_mat[qi, qi] = 10.0

    arch_cnt = GroupL4Archive(D, disk_path=tmp_path / "counted", box_block_size=B, box_top_blocks=2)
    try:
        arch_cnt.append_evicted(k2, k2, s2, s2, pos2)
        assert arch_cnt._is_chronological is True
        assert arch_cnt.pos_index_host_bytes() == 0
        assert arch_cnt.host_bytes() == 0
        assert arch_cnt.staging_host_bytes() == B * (2 * D + 8)

        res = arch_cnt.query_per_head_topk_union(q_mat, k_per_q=1, expand_lo=-1, expand_hi=4)
        assert res is not None
        assert arch_cnt.last_pread_box_bytes == n_blks * arch_cnt._box_bytes
        assert arch_cnt.last_pread_cand_bytes > 0
        assert arch_cnt.last_pread_span_bytes > 0
        assert arch_cnt.last_pread_total_bytes == (
            arch_cnt.last_pread_box_bytes + arch_cnt.last_pread_cand_bytes + arch_cnt.last_pread_span_bytes
        )
        # Verify scattered >4-run QD=16 pread directly
        scattered_ids = np.array([0, 3, 7, 11, 15, 19, 25, 31], dtype=np.int32)
        blks_s, rb = arch_cnt._read_blocks_disk_counted(scattered_ids)
        assert blks_s.shape[0] == scattered_ids.size
        assert rb == scattered_ids.size * arch_cnt._blk_bytes
        for i, bid in enumerate(scattered_ids.tolist()):
            assert int(blks_s["pos"][i, 0]) == bid * B
    finally:
        arch_cnt.close()


def test_flash_decode_int8_custom_scale_parity():
    """Verify flash_decode_int8_metal honors custom `scale` (e.g. Gemma-2 query_pre_attn_scalar)."""
    from palimpsest.mlx_x0.engine import _quant_int8_tok
    from palimpsest.mlx_x0.flash_decode import flash_decode_int8_metal

    rng = np.random.default_rng(314)
    H, G, DK = 8, 2, 128
    n_rep = H // G
    n_sk, n_rg, n_med, n_l2, n_l4 = 4, 8, 6, 10, 6
    dedupe_cut = 100

    q = mlx.array(rng.standard_normal((H, DK)).astype(np.float32))
    sink_k = mlx.array(rng.standard_normal((G, n_sk, DK)).astype(np.float32)).astype(mlx.bfloat16)
    sink_v = mlx.array(rng.standard_normal((G, n_sk, DK)).astype(np.float32)).astype(mlx.bfloat16)
    ring_k = mlx.array(rng.standard_normal((G, n_rg, DK)).astype(np.float32)).astype(mlx.bfloat16)
    ring_v = mlx.array(rng.standard_normal((G, n_rg, DK)).astype(np.float32)).astype(mlx.bfloat16)
    k_curr = mlx.array(rng.standard_normal((G, DK)).astype(np.float32)).astype(mlx.bfloat16)
    v_curr = mlx.array(rng.standard_normal((G, DK)).astype(np.float32)).astype(mlx.bfloat16)

    med_k_f = mlx.array(rng.standard_normal((G, n_med, DK)).astype(np.float32))
    med_v_f = mlx.array(rng.standard_normal((G, n_med, DK)).astype(np.float32))
    mk_l, mks_l, mv_l, mvs_l = [], [], [], []
    for g in range(G):
        mk, mks = _quant_int8_tok(med_k_f[g])
        mv, mvs = _quant_int8_tok(med_v_f[g])
        mk_l.append(mk); mks_l.append(mks[:, 0]); mv_l.append(mv); mvs_l.append(mvs[:, 0])
    med_k = mlx.stack(mk_l, axis=0)
    med_v = mlx.stack(mv_l, axis=0)
    med_ks = mlx.stack(mks_l, axis=0)
    med_vs = mlx.stack(mvs_l, axis=0)

    l2_k, l2_ks = _quant_int8_tok(mlx.array(rng.standard_normal((G * n_l2, DK)).astype(np.float32)))
    l2_v, l2_vs = _quant_int8_tok(mlx.array(rng.standard_normal((G * n_l2, DK)).astype(np.float32)))
    l2_pos = mlx.arange(10, 10 + G * n_l2, dtype=mlx.int32)
    l2_off = mlx.array([0, n_l2, 2 * n_l2], dtype=mlx.int32)

    l4_k, l4_ks = _quant_int8_tok(mlx.array(rng.standard_normal((G * n_l4, DK)).astype(np.float32)))
    l4_v, l4_vs = _quant_int8_tok(mlx.array(rng.standard_normal((G * n_l4, DK)).astype(np.float32)))
    l4_pos = mlx.arange(50, 50 + G * n_l4, dtype=mlx.int32)
    l4_off = mlx.array([0, n_l4, 2 * n_l4], dtype=mlx.int32)

    custom_scale = 1.0 / math.sqrt(256.0)  # Gemma-2 style (differs from 1/sqrt(128))
    out_custom = flash_decode_int8_metal(
        q, sink_k, sink_v, ring_k, ring_v, k_curr, v_curr,
        med_k, med_v, med_ks, med_vs,
        l2_k, l2_v, l2_ks[:, 0], l2_vs[:, 0], l2_pos, l2_off,
        n_sk=n_sk, n_rg=n_rg, n_med=n_med, dedupe_cut=dedupe_cut, sink_min_pos=n_sk,
        l4_k=l4_k, l4_v=l4_v, l4_ks=l4_ks[:, 0], l4_vs=l4_vs[:, 0], l4_pos=l4_pos, l4_off=l4_off,
        scale=custom_scale,
    )
    out_default = flash_decode_int8_metal(
        q, sink_k, sink_v, ring_k, ring_v, k_curr, v_curr,
        med_k, med_v, med_ks, med_vs,
        l2_k, l2_v, l2_ks[:, 0], l2_vs[:, 0], l2_pos, l2_off,
        n_sk=n_sk, n_rg=n_rg, n_med=n_med, dedupe_cut=dedupe_cut, sink_min_pos=n_sk,
        l4_k=l4_k, l4_v=l4_v, l4_ks=l4_ks[:, 0], l4_vs=l4_vs[:, 0], l4_pos=l4_pos, l4_off=l4_off,
    )
    mlx.eval(out_custom, out_default)

    # Exact float32 reference attention with custom_scale
    ref_parts = []
    for g in range(G):
        ks_g = mlx.concatenate([
            k_curr[g : g + 1].astype(mlx.float32),
            sink_k[g].astype(mlx.float32),
            ring_k[g].astype(mlx.float32),
            med_k[g].astype(mlx.float32) * med_ks[g, :, None].astype(mlx.float32),
            l2_k[g * n_l2 : (g + 1) * n_l2].astype(mlx.float32) * l2_ks[g * n_l2 : (g + 1) * n_l2].astype(mlx.float32),
            l4_k[g * n_l4 : (g + 1) * n_l4].astype(mlx.float32) * l4_ks[g * n_l4 : (g + 1) * n_l4].astype(mlx.float32),
        ], axis=0)
        vs_g = mlx.concatenate([
            v_curr[g : g + 1].astype(mlx.float32),
            sink_v[g].astype(mlx.float32),
            ring_v[g].astype(mlx.float32),
            med_v[g].astype(mlx.float32) * med_vs[g, :, None].astype(mlx.float32),
            l2_v[g * n_l2 : (g + 1) * n_l2].astype(mlx.float32) * l2_vs[g * n_l2 : (g + 1) * n_l2].astype(mlx.float32),
            l4_v[g * n_l4 : (g + 1) * n_l4].astype(mlx.float32) * l4_vs[g * n_l4 : (g + 1) * n_l4].astype(mlx.float32),
        ], axis=0)
        qg = q[g * n_rep : (g + 1) * n_rep]
        scores = mlx.matmul(qg, ks_g.T) * custom_scale
        probs = mlx.softmax(scores, axis=-1)
        ref_parts.append(mlx.matmul(probs, vs_g)[:, None, :])
    ref = mlx.concatenate(ref_parts, axis=0)
    mlx.eval(ref)

    err = float(mlx.max(mlx.abs(out_custom - ref)).item())
    diff_from_default = float(mlx.max(mlx.abs(out_custom - out_default)).item())
    assert err < 2e-3, f"Custom scale flash_decode parity error {err:.6f}"
    assert diff_from_default > 1e-2, "Custom scale did not take effect!"


def test_engine_multi_token_l4_causality_and_refresh_interval(tmp_path):
    """Verify multi-token L4 queries have zero future-token leakage and refresh_interval preserves _l4_cache."""
    from palimpsest.mlx_x0.engine import make_default_layer_params
    from palimpsest.mlx_x0.l4_archive import L4Config

    G, H, D = 1, 2, 64
    params = make_default_layer_params(1, H, G, D)[0]
    params.delta_scale = 0.0

    def _make_state(disk_subdir):
        l4_cfg = L4Config(
            enabled=True, top_tokens=1, k_per_query=1, expand_lo=0, expand_hi=0,
            refresh_interval=16, disk_dir=(tmp_path / disk_subdir) if disk_subdir else None,
            box_block_size=16, box_top_blocks=1,
        )
        cfg = X0Config(
            w_per_layer=[16], k_ep_per_layer=[[4]], k_hh_per_layer=[[0]],
            sink=4, nov_mode="none", ep_score_mode="nov_only",
            use_delta=False, use_sharp=False, state_dtype=mlx.bfloat16, l2_bits=8,
            use_flash_decode=True, fast_bf16_backbone=False, l4_cfg=l4_cfg,
        )
        st = X0LayerState(params, H, G, D, W=16, K_ep=[4], K_hh=[0], cfg=cfg, l4_mask=[True])
        # Prefill 144 tokens: two distinct cold needles at positions 10 and 90
        k_pre = np.zeros((G, 144, D), dtype=np.float32)
        v_pre = np.zeros((G, 144, D), dtype=np.float32)
        k_pre[0, 10, 0] = 10.0; v_pre[0, 10, 0] = 1.0
        k_pre[0, 90, 1] = 10.0; v_pre[0, 90, 1] = 5.0
        q_pre = mlx.zeros((H, 144, D), dtype=mlx.float32)
        mlx.eval(st.forward_chunk(q_pre, mlx.array(k_pre), q_pre, mlx.array(k_pre), mlx.array(v_pre), query_l4=False))
        return st

    q1 = np.zeros((H, 1, D), dtype=np.float32); q1[:, 0, 0] = 1.0
    q2 = np.zeros((H, 1, D), dtype=np.float32); q2[:, 0, 1] = 1.0
    kz = mlx.zeros((G, 2, D), dtype=mlx.float32)
    vz = mlx.zeros((G, 2, D), dtype=mlx.float32)

    for tag in (None, "causal_disk"):
        st_a = _make_state(f"{tag}_a" if tag else None)
        st_b = _make_state(f"{tag}_b" if tag else None)
        try:
            qa = mlx.array(np.concatenate([q1, q1], axis=1))
            qb = mlx.array(np.concatenate([q1, q2], axis=1))
            oa = st_a.forward_chunk(qa, kz, qa, kz, vz, query_l4=True)
            ob = st_b.forward_chunk(qb, kz, qb, kz, vz, query_l4=True)
            mlx.eval(oa, ob)
            prefix_delta = float(mlx.max(mlx.abs(oa[:, 0, :] - ob[:, 0, :])).item())
            assert prefix_delta == 0.0, f"Future-token L4 leakage ({tag}): prefix_delta={prefix_delta}"

            # Verify refresh_interval > 1 does NOT wipe _l4_cache on single-token promotion
            assert st_a._l4_cache is not None
            cached_ref = st_a._l4_cache
            k1 = mlx.zeros((G, 1, D), dtype=mlx.bfloat16)
            v1 = mlx.zeros((G, 1, D), dtype=mlx.bfloat16)
            q1_mx = mlx.array(q1)
            mlx.eval(st_a.forward_chunk(q1_mx, k1, q1_mx, k1, v1, query_l4=True))
            assert st_a._l4_cache is cached_ref, "_l4_cache was prematurely cleared on minor promotion!"
        finally:
            st_a.close_l4()
            st_b.close_l4()


def test_mla_fp32_ub_causality_accounting_and_self_contained_session(tmp_path):
    """Verify MLA FP32 UB soundness, S>1 causality, full memory accounting, L<=512 follow-up, & self-contained session."""
    import mlx.nn as nn
    from horizonkv.mla import (
        HorizonMLACache,
        HorizonMLAAttention,
        load_mla_session,
        mla_absorbed_attention,
        save_mla_session,
    )

    # 1. FP32 UB soundness on adversarial 127/128 3-coord MLA inputs
    d_c, d_pe = 64, 16
    c_adv = np.zeros((32 * 16 + 16, d_c), dtype=np.float32)
    pe_adv = np.zeros((32 * 16 + 16, d_pe), dtype=np.float32)
    c_adv[:, :3] = 127.0 / 128.0
    cache_ub = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=0, hot_window=16,
        disk_path=tmp_path / "mla_ub", box_block_size=16, box_top_blocks=16, dtype=mlx.float32,
    )
    try:
        cache_ub.update(mlx.array(c_adv), mlx.array(pe_adv))
        qc_adv = np.zeros((1, d_c), dtype=np.float32); qc_adv[0, :3] = 1.0
        qpe_adv = np.zeros((1, d_pe), dtype=np.float32)
        mm = mlx.matmul
        vals = []

        def rec(a, b):
            x = mm(a, b)
            vals.append(x)
            return x

        with patch.object(mlx, "matmul", rec):
            cache_ub._select_candidate_blocks_disk(qc_adv, qpe_adv, top_blocks_per_q=16)
        box = np.frombuffer(os.pread(cache_ub._box_fd, cache_ub._box_bytes, 0), dtype=cache_ub._box_dtype)
        c_scale = float(box["c_scale"][0])
        runtime_ub = float((vals[0] + vals[1])[0, 0].item()) * c_scale
        real_dot = float(c_adv[0] @ qc_adv[0])
        assert runtime_ub >= real_dot - 1e-6
        assert runtime_ub >= 381.0 / 128.0 - 1e-6
    finally:
        cache_ub.close()

    # 2. Multi-query (S>1) causality + full memory accounting + self-contained mid-decode session reload
    src_dir = tmp_path / "live_nvme"
    sess_dir = tmp_path / "saved_session"
    d_c2, d_pe2 = 32, 16
    c_data = np.zeros((144, d_c2), dtype=np.float32)
    c_data[10, 0] = 10.0
    c_data[90, 1] = 10.0
    pe_data = np.zeros((144, d_pe2), dtype=np.float32)

    cache = HorizonMLACache(
        kv_lora_rank=d_c2, qk_rope_head_dim=d_pe2, sink=0, hot_window=16,
        disk_path=src_dir / "L00", box_block_size=16, box_top_blocks=1,
        k_per_query=1, top_tokens=1, expand_lo=0, expand_hi=0,
        refresh_interval=16, dtype=mlx.bfloat16,
    )
    try:
        cache.update(mlx.array(c_data), mlx.array(pe_data))
        assert cache.working_set_bytes() == 0
        assert cache.gpu_kv_bytes() == cache.hot_kv_bytes()

        q1 = np.zeros((1, 1, 1, d_c2), dtype=np.float32); q1[0, 0, 0, 0] = 1.0
        q2 = np.zeros((1, 1, 1, d_c2), dtype=np.float32); q2[0, 0, 0, 1] = 1.0

        def _attend(q_c_arr):
            m = q_c_arr.shape[2]
            qp = mlx.zeros((1, 1, m, d_pe2), dtype=mlx.float32)
            kc, kpe, amask = cache.fetch_active_latents(
                q_c_arr, qp, mlx.zeros((m, d_c2), dtype=mlx.bfloat16), mlx.zeros((m, d_pe2), dtype=mlx.bfloat16),
                return_mask=True,
            )
            y = mla_absorbed_attention(q_c_arr, qp, kc[None, None], kpe[None, None], scale=0.1, mask=amask)
            mlx.eval(y)
            return y[0, 0, 0]

        y_aa = _attend(mlx.array(np.concatenate([q1, q1], axis=2)))
        y_ab = _attend(mlx.array(np.concatenate([q1, q2], axis=2)))
        prefix_delta = float(mlx.max(mlx.abs(y_aa.astype(mlx.float32) - y_ab.astype(mlx.float32))).item())
        assert prefix_delta == 0.0, f"MLA S>1 causality violated: prefix_delta={prefix_delta}"

        # Warm single-token decode working set with q1, advance by 1 token, check full memory accounting
        cache._dec_c = None; cache._dec_pe = None; cache._dec_age = 0
        _attend(mlx.array(q1))
        assert cache.working_set_bytes() > 0
        assert cache.gpu_kv_bytes() == cache.hot_kv_bytes() + cache.working_set_bytes()
        cache.update(mlx.zeros((1, d_c2), dtype=mlx.bfloat16), mlx.zeros((1, d_pe2), dtype=mlx.bfloat16))
        saved_hot_bits = np.array(cache.hot_c.view(mlx.uint16), dtype=np.uint16).copy()
        saved_dec_bits = np.array(cache._dec_c.view(mlx.uint16), dtype=np.uint16).copy()

        # Save self-contained mid-decode session, then run live next step with q2 (reuses warmed _dec_c!)
        fp = {"model_id": "synthetic-mla-test"}
        save_mla_session([cache], sess_dir, model_fingerprint=fp)
        live_next = _attend(mlx.array(q2))
        live_age = cache._dec_age
    finally:
        cache.close()

    # Delete original NVMe directory completely to prove saved session is 100% self-contained!
    shutil.rmtree(src_dir, ignore_errors=True)
    assert not src_dir.exists()

    # Fingerprint mismatch must fail loudly
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_mla_session(sess_dir, expected_fingerprint={"model_id": "wrong-model"})

    reloaded = load_mla_session(sess_dir, expected_fingerprint=fp)
    try:
        r0 = reloaded[0]
        assert r0.offset == 145
        assert r0._dec_c is not None and r0._dec_pe is not None
        assert r0._dec_age == live_age - 1
        assert np.array_equal(np.array(r0.hot_c.view(mlx.uint16), dtype=np.uint16), saved_hot_bits)
        assert np.array_equal(np.array(r0._dec_c.view(mlx.uint16), dtype=np.uint16), saved_dec_bits)
        qp1 = mlx.zeros((1, 1, 1, d_pe2), dtype=mlx.float32)
        kc_r, kpe_r, mask_r = r0.fetch_active_latents(
            mlx.array(q2), qp1, mlx.zeros((1, d_c2), dtype=mlx.bfloat16), mlx.zeros((1, d_pe2), dtype=mlx.bfloat16),
            return_mask=True,
        )
        resumed_next = mla_absorbed_attention(mlx.array(q2), qp1, kc_r[None, None], kpe_r[None, None], scale=0.1, mask=mask_r)
        mlx.eval(resumed_next)
        assert float(mlx.max(mlx.abs(resumed_next[0, 0, 0].astype(mlx.float32) - live_next.astype(mlx.float32))).item()) == 0.0
    finally:
        for rc in reloaded:
            rc.close()

    # 3. Verify HorizonMLAAttention executes L4 cold lookup on follow-up chunks up to L=128 (<=512) when offset > hot_window!
    class TinyMLA(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 2
            self.q_lora_rank = None
            self.kv_lora_rank = 32
            self.qk_nope_head_dim = 16
            self.qk_rope_head_dim = 16
            self.v_head_dim = 16
            self.q_head_dim = 32
            self.scale = 32 ** -0.5
            self.q_proj = nn.Linear(32, 64, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(32, 48, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(32)
            self.kv_b_proj = nn.Linear(32, 64, bias=False)
            self.o_proj = nn.Linear(32, 32, bias=False)
            self.rope = nn.RoPE(16, traditional=True)

    wrapped = HorizonMLAAttention(TinyMLA())
    mlx.eval(wrapped.parameters())
    c_follow = HorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=32,
        disk_path=tmp_path / "mla_followup", box_block_size=16,
    )
    try:
        # Prefill 96 tokens so offset=96 > hot_window=32 and cold NVMe blocks exist
        y0 = wrapped(mlx.random.normal((1, 96, 32)).astype(mlx.bfloat16), cache=c_follow)
        mlx.eval(y0)
        assert c_follow.n_cold_tokens() > 0
        # Follow-up chunk of L=96 (> 64, <= 512) must trigger cold NVMe L4 queries!
        c_follow.last_pread_total_bytes = 0
        y1 = wrapped(mlx.random.normal((1, 96, 32)).astype(mlx.bfloat16), cache=c_follow)
        mlx.eval(y1)
        assert y1.shape == (1, 96, 32)
        assert c_follow.offset == 192
        assert c_follow.last_pread_total_bytes > 0
    finally:
        c_follow.close()


def test_longbench_official_first_line_truncation_and_script44_lazy_import():
    """Verify LongBench first-line truncation applies ONLY to official THUDM tasks & script 44 lazy-imports Qwen4."""
    import importlib.util
    import sys
    from pathlib import Path
    from palimpsest.mlx_x0.longbench import FIRST_LINE_TRUNCATE_DATASETS, score_longbench_item

    assert FIRST_LINE_TRUNCATE_DATASETS == frozenset({"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"})
    # QA tasks outside the official set (e.g. hotpotqa, qasper, 2wikimqa, multifieldqa_en) must NOT truncate
    assert score_longbench_item("hotpotqa", "Deftones\nextra rambling words here", ["Deftones"]) < 1.0
    assert score_longbench_item("qasper", "yes\nextra explanation words", ["yes"]) < 1.0
    # Official first-line tasks DO truncate
    assert score_longbench_item("triviaqa", "Deftones\nextra rambling words here", ["Deftones"]) == 1.0
    assert score_longbench_item("samsum", "Alice met Bob\nextra line", ["Alice met Bob"]) == 1.0

    # Verify scripts/44_eval_groundbreaking_proofs.py does NOT import qwen4_hkv at top-level
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "44_eval_groundbreaking_proofs.py"
    sys.modules.pop("palimpsest.mlx_x0.qwen4_hkv", None)
    spec = importlib.util.spec_from_file_location("_test_script44_lazy", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "palimpsest.mlx_x0.qwen4_hkv" not in sys.modules


def test_l4_adversarial_canceling_bnb_and_nan_guard(tmp_path):
    """Verify certified=True BnB never falsely prunes on canceling float32 dot products or NaN UBs."""
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(20260405)
    D, B, n_blks = 128, 16, 40
    N = n_blks * B
    half = D // 2

    # Construct near-canceling large-magnitude vectors where split GEMMs without Higham margin
    # can produce fl(UB) < fl(q @ k) by several ULPs
    q = np.empty((1, D), dtype=np.float32)
    q[0, :half] = rng.uniform(80.0, 120.0, size=half).astype(np.float32)
    q[0, half:] = -q[0, :half]

    k = np.zeros((N, D), dtype=np.int8)
    s = np.full((N,), 1.0, dtype=np.float16)
    pos = np.arange(N, dtype=np.int32)

    # All distractor blocks have large canceling dot products ~= 0
    for b in range(n_blks):
        k[b * B : (b + 1) * B, :half] = 120
        k[b * B : (b + 1) * B, half:] = 120

    # Plant the true top-1 needle in the LAST block (block 39, token 39*16+7) with tiny excess over 0
    needle_idx = (n_blks - 1) * B + 7
    k[needle_idx, 0] = 121  # exact excess = +q[0, 0] ~= +100, tiny compared to ||q||*||k|| ~= 1.2e6

    arch = GroupL4Archive(D, disk_path=tmp_path / "cancel_bnb", box_block_size=B, box_top_blocks=4)
    try:
        arch.append_evicted(k, k, s, s, pos)
        ub_all, _ = arch._compute_all_ub_disk(q)
        exact_dots = (k.astype(np.float32) * s.astype(np.float32)[:, None]) @ q[0]
        block_max = exact_dots.reshape(n_blks, B).max(axis=1)
        assert np.all(ub_all[0] >= block_max), "Sound FP32 UB underestimated canceling dot product!"

        res = arch.query_per_head_topk_union(q, k_per_q=1, expand_lo=0, expand_hi=0, certified=True)
        assert res is not None
        assert needle_idx in res[4].tolist(), f"Certified BnB pruned true top-1 needle {needle_idx}: {res[4].tolist()}"
        assert arch.last_query_stats["certified"] is True

        # Verify NaN in ub_all is NEVER falsely pruned in certified BnB
        orig_ub = arch._compute_all_ub_disk

        def _ub_with_nan(qg_rot, chunk_blocks=16384):
            u, b_bytes = orig_ub(qg_rot, chunk_blocks=chunk_blocks)
            u = u.copy()
            u[:, n_blks - 1] = np.nan  # corrupt needle block's UB to NaN
            return u, b_bytes

        with patch.object(arch, "_compute_all_ub_disk", _ub_with_nan):
            res_nan = arch.query_per_head_topk_union(q, k_per_q=1, expand_lo=0, expand_hi=0, certified=True)
        assert res_nan is not None
        assert needle_idx in res_nan[4].tolist(), "Certified BnB falsely pruned a block with NaN UB!"
    finally:
        arch.close()


def test_l4_span_parity_with_gaps_and_ram_truncate_after_query(tmp_path):
    """Verify RAM, Disk-ordered, and Disk-unordered agree 100% on [-1..+4] with gaps + RAM truncate arrival order."""
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(505)
    D = 64
    # Positions with deliberate gaps (as produced by L2->L4 eviction):
    # [10..15], gap to [50..55], gap to [100..120], gap to [200..215] -> 49 tokens (exercises blocks + tail)
    pos_ord = np.concatenate([
        np.arange(10, 16, dtype=np.int32),
        np.arange(50, 56, dtype=np.int32),
        np.arange(100, 121, dtype=np.int32),
        np.arange(200, 216, dtype=np.int32),
    ])
    N = int(pos_ord.size)
    k_ord = np.zeros((N, D), dtype=np.int8)
    v_ord = rng.integers(-50, 50, size=(N, D), dtype=np.int8)
    s_ord = np.full((N,), 0.25, dtype=np.float16)
    # Plant needle at pos=14 (right near gap: [13, 14, 15] exist, 16..18 missing, 50 must NOT be pulled!)
    idx14 = int(np.where(pos_ord == 14)[0][0])
    k_ord[idx14, 0] = 127
    # Plant second needle at pos=102 (full span [101..106] exists)
    idx102 = int(np.where(pos_ord == 102)[0][0])
    k_ord[idx102, 1] = 127

    perm = rng.permutation(N)
    pos_uo = pos_ord[perm]
    k_uo = k_ord[perm]
    v_uo = v_ord[perm]
    s_uo = s_ord[perm]

    q = np.zeros((2, D), dtype=np.float32)
    q[0, 0] = 10.0
    q[1, 1] = 10.0

    arch_ram_ord = GroupL4Archive(D, disk_path=None)
    arch_ram_uo = GroupL4Archive(D, disk_path=None)
    arch_disk_ord = GroupL4Archive(D, disk_path=tmp_path / "disk_ord", box_block_size=16, box_top_blocks=8)
    arch_disk_uo = GroupL4Archive(D, disk_path=tmp_path / "disk_uo", box_block_size=16, box_top_blocks=8)
    try:
        arch_ram_ord.append_evicted(k_ord, v_ord, s_ord, s_ord, pos_ord)
        arch_ram_uo.append_evicted(k_uo, v_uo, s_uo, s_uo, pos_uo)
        arch_disk_ord.append_evicted(k_ord, v_ord, s_ord, s_ord, pos_ord)
        arch_disk_uo.append_evicted(k_uo, v_uo, s_uo, s_uo, pos_uo)

        expected = [13, 14, 15, 101, 102, 103, 104, 105, 106]
        for label, arch in (
            ("ram_ord", arch_ram_ord),
            ("ram_uo", arch_ram_uo),
            ("disk_ord", arch_disk_ord),
            ("disk_uo", arch_disk_uo),
        ):
            res = arch.query_per_head_topk_union(q, k_per_q=1, expand_lo=-1, expand_hi=4)
            assert res is not None
            got = res[4].tolist()
            assert got == expected, f"{label} span mismatch: got={got}, expected={expected}"

        # Also test query_top_tokens streaming with small chunk_toks < N & unordered sorting + last_query_stats
        for arch in (arch_ram_uo, arch_disk_uo):
            rt = arch.query_top_tokens(q, top_tokens=6, chunk_toks=10)
            assert rt is not None and rt[4].size == 6
            assert rt[4].tolist() == sorted(rt[4].tolist())
            assert 14 in rt[4].tolist() and 102 in rt[4].tolist()
            assert "blocks_total" in arch.last_query_stats

        # Verify RAM truncate(snap_n) AFTER querying rolls back strictly by arrival order (not mutated by sort!)
        snap_n = 20
        expected_prefix = set(pos_uo[:snap_n].tolist())
        arch_ram_uo.truncate(snap_n)
        assert arch_ram_uo.n_tokens() == snap_n
        assert arch_ram_uo.all_positions() == expected_prefix
        assert arch_ram_uo._pos[:snap_n].tolist() == pos_uo[:snap_n].tolist()
    finally:
        arch_disk_ord.close()
        arch_disk_uo.close()


def test_qwen4_lru_cache_snapshots_immutable_sessions_quant_and_tiled_causality(tmp_path):
    """Comprehensive regression test for HorizonQwen4LayerCache & HorizonQwen4Attention fixes."""
    import copy
    import mlx.nn as nn
    from mlx_lm.server import LRUPromptCache
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4Attention,
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    G, D, Di, r = 2, 32, 16, 4
    rng = np.random.default_rng(2026)

    def _make_blks(nb: int, fill: float):
        k = mlx.full((1, G, nb * r, D), fill, dtype=mlx.bfloat16)
        v = mlx.full((1, G, nb * r, D), fill * 0.5, dtype=mlx.bfloat16)
        idx = mlx.full((1, nb, Di), fill * 0.25, dtype=mlx.float16)
        return k, v, idx

    # 1. Direct LRUPromptCache().insert_cache(...) & fetch_nearest_cache(...) + interface methods
    c_lru = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=tmp_path / "lru" / "L00", hot_window=0, refresh_interval=16,
    )
    try:
        assert c_lru.hot_window == 1  # clamped from 0 -> max(1, hot_window)
        assert c_lru.empty() is True and c_lru.size() == 0 and c_lru.is_trimmable() is False
        k0, v0, idx0 = _make_blks(4, 1.0)
        c_lru.append_blocks(k0, v0, idx0)
        c_lru.update_hot(k0, v0, 16)
        c_lru.offset = 16
        assert c_lru.empty() is False and c_lru.size() == 16
        assert c_lru.nbytes == c_lru.gpu_kv_bytes() + c_lru.host_bytes()
        assert c_lru.nbytes > 0

        lru = LRUPromptCache(max_size=4)
        lru.insert_cache("m0", [1, 2, 3, 4], [c_lru])
        assert lru.nbytes == c_lru.nbytes
        fetched, rest = lru.fetch_nearest_cache("m0", [1, 2, 3, 4, 5])
        assert fetched is not None and rest == [5]
        try:
            assert fetched[0].n_blocks == 4 and fetched[0].offset == 16
            # Mutating fetched deepcopy must not affect cached original
            k1, v1, idx1 = _make_blks(2, 2.0)
            fetched[0].append_blocks(k1, v1, idx1)
            assert c_lru.n_blocks == 4 and fetched[0].n_blocks == 6
        finally:
            close_qwen4_cache(fetched)
    finally:
        c_lru.close()

    # 2. Sibling snapshot isolation (both Disk and RAM modes) + Parent-close safety (no EBADF!)
    for mode in ("disk", "ram"):
        dp = (tmp_path / f"snap_{mode}" / "L00") if mode == "disk" else None
        parent = HorizonQwen4LayerCache(
            n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
            disk_path=dp, hot_window=16, unlink_on_close=True,
        )
        k_base, v_base, idx_base = _make_blks(66, 1.0)  # 66 blocks -> 1 sbox + 2 tail blocks
        parent.append_blocks(k_base, v_base, idx_base)
        parent.offset = 66 * r

        s1 = parent.snapshot()
        s2 = parent.snapshot()
        try:
            # Close (and unlink!) parent immediately -> snapshots must stay 100% functional!
            parent.close()
            assert s1.read_kv_blocks_raw(np.array([0, 65], dtype=np.int32)).shape == (2,)
            assert s1.read_sbox_range(0, 1).shape == (1,)

            # Append distinct values to s1 and s2 (including crossing a new super-box boundary!)
            k_a, v_a, idx_a = _make_blks(64, 2.0)
            k_b, v_b, idx_b = _make_blks(64, -3.0)
            s1.append_blocks(k_a, v_a, idx_a)
            s2.append_blocks(k_b, v_b, idx_b)

            # Verify base + overlay isolation: neither sibling overwrote the other!
            r1_base, _ = s1.read_kv_blocks(np.array([0], dtype=np.int32))
            r1_ov, _ = s1.read_kv_blocks(np.array([66], dtype=np.int32))
            r2_ov, _ = s2.read_kv_blocks(np.array([66], dtype=np.int32))
            mlx.eval(r1_base, r1_ov, r2_ov)
            assert abs(float(mlx.mean(r1_base.astype(mlx.float32)).item()) - 1.0) < 0.05
            assert abs(float(mlx.mean(r1_ov.astype(mlx.float32)).item()) - 2.0) < 0.05
            assert abs(float(mlx.mean(r2_ov.astype(mlx.float32)).item()) - (-3.0)) < 0.05

            # Verify sbox reads spanning base (0) and overlay (1) + read_idx_sboxes straddling base_n_blocks!
            assert s1.n_sboxes == 2 and s2.n_sboxes == 2
            sb1 = s1.read_sbox_range(0, 2)
            sb2 = s2.read_sbox_range(0, 2)
            assert sb1.shape == (2,) and sb2.shape == (2,)
            idx_recs, blk_ids = s1.read_idx_sboxes(np.array([0, 1], dtype=np.int32))
            assert idx_recs.shape == (128,) and blk_ids.shape == (128,)
            assert abs(float(np.mean(idx_recs["bk"][:64].astype(np.float32))) - 0.25) < 1e-2
            assert abs(float(np.mean(idx_recs["bk"][66:].astype(np.float32))) - 0.5) < 1e-2
        finally:
            s1.close()
            s2.close()

    # 3. Immutable load_qwen4_session + corrupt validation + missing .sbox rebuild + re-save with overlay
    sess_dir = tmp_path / "sess_orig"
    sess_dir2 = tmp_path / "sess_resaved"
    c_src = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=tmp_path / "live" / "L00", hot_window=16,
    )
    try:
        k_s, v_s, idx_s = _make_blks(66, 1.5)
        c_src.append_blocks(k_s, v_s, idx_s)
        c_src.update_hot(k_s[:, :, -16:, :], v_s[:, :, -16:, :], 66 * r)
        c_src.offset = 66 * r
        save_qwen4_session([c_src], sess_dir, model_id="test-qwen4")
    finally:
        c_src.close()

    kv_orig_bytes = (sess_dir / "L00.kv").read_bytes()
    idx_orig_bytes = (sess_dir / "L00.idx").read_bytes()
    sbox_orig_bytes = (sess_dir / "L00.sbox").read_bytes()

    reloaded = load_qwen4_session(sess_dir, expected_model_id="test-qwen4")
    try:
        rc = reloaded[0]
        assert rc._readonly_base is True and rc._base_n_blocks == 66
        k_new, v_new, idx_new = _make_blks(4, -2.0)
        rc.append_blocks(k_new, v_new, idx_new)
        rc.offset += 4 * r
        # Original saved session files on disk MUST remain 100% immutable!
        assert (sess_dir / "L00.kv").read_bytes() == kv_orig_bytes
        assert (sess_dir / "L00.idx").read_bytes() == idx_orig_bytes
        assert (sess_dir / "L00.sbox").read_bytes() == sbox_orig_bytes
        # Re-saving merges base + overlay cleanly!
        save_qwen4_session(reloaded, sess_dir2, model_id="test-qwen4")
    finally:
        close_qwen4_cache(reloaded)

    reloaded2 = load_qwen4_session(sess_dir2, expected_model_id="test-qwen4")
    try:
        assert reloaded2[0].n_blocks == 70
        k_chk, _ = reloaded2[0].read_kv_blocks(np.array([0, 69], dtype=np.int32))
        mlx.eval(k_chk)
        assert abs(float(mlx.mean(k_chk[:, :, :4, :].astype(mlx.float32)).item()) - 1.5) < 0.05
        assert abs(float(mlx.mean(k_chk[:, :, 4:, :].astype(mlx.float32)).item()) - (-2.0)) < 0.05
    finally:
        close_qwen4_cache(reloaded2)

    # Missing .sbox rebuilds cleanly in memory without mutating sess_dir2 on disk
    (sess_dir2 / "L00.sbox").unlink()
    reloaded3 = load_qwen4_session(sess_dir2)
    try:
        assert not (sess_dir2 / "L00.sbox").exists()  # immutable: did not mutate session dir!
        assert reloaded3[0].n_sboxes == 1 and reloaded3[0]._sbox_tail_n == 6
        assert reloaded3[0].read_sbox_range(0, 1).shape == (1,)
    finally:
        close_qwen4_cache(reloaded3)

    # Truncated .kv must fail loudly with ValueError
    (sess_dir2 / "L00.kv").write_bytes(b"short")
    with pytest.raises(ValueError, match="Truncated .kv"):
        load_qwen4_session(sess_dir2)

    # 4. int8 quant scale clamp on zero (0.0), tiny (3e-6), and huge (1e7) values -> zero NaN/inf!
    c_q = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=None)
    k_ext = np.zeros((1, G, 4, D), dtype=np.float32)
    k_ext[0, :, 0, :] = 0.0
    k_ext[0, :, 1, :] = 3e-6
    k_ext[0, :, 2, :] = 1e7
    k_ext[0, :, 3, :] = -1e7
    c_q.append_blocks(mlx.array(k_ext), mlx.array(k_ext), mlx.zeros((1, 1, Di), dtype=mlx.float32))
    kd, vd = c_q.read_kv_blocks(np.array([0], dtype=np.int32))
    mlx.eval(kd, vd)
    assert not bool(mlx.any(mlx.isnan(kd)).item()) and not bool(mlx.any(mlx.isinf(kd)).item())
    assert not bool(mlx.any(mlx.isnan(vd)).item()) and not bool(mlx.any(mlx.isinf(vd)).item())

    # 5. Synthetic HorizonQwen4Attention: Case A/B dtype match, refresh_interval > hot_window,
    #    AND forced tiled-path (u_blks_all > tile_threshold) causality test!
    class DummyIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 2
            self.head_dim = Di
            self.compress_ratio = r
            self.token_budget = 16
            self.block_topk = 4
            self.index_qk_proj = nn.Linear(32, self.n_heads * Di + Di, bias=False)
            self.q_layernorm = nn.RMSNorm(Di)
            self.k_layernorm = nn.RMSNorm(Di)
            self.rope = nn.RoPE(Di)
            self.block_rope = nn.RoPE(Di)

    class DummyQwen4Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = G
            self.scale = D ** -0.5
            self.q_proj = nn.Linear(32, self.n_heads * D * 2, bias=False)
            self.k_proj = nn.Linear(32, self.n_kv_heads * D, bias=False)
            self.v_proj = nn.Linear(32, self.n_kv_heads * D, bias=False)
            self.o_proj = nn.Linear(self.n_heads * D, 32, bias=False)
            self.q_norm = nn.RMSNorm(D)
            self.k_norm = nn.RMSNorm(D)
            self.rope = nn.RoPE(D)
            self.indexer = DummyIndexer()

    wrapped = HorizonQwen4Attention(DummyQwen4Attn())
    wrapped.set_dtype(mlx.float16)
    mlx.eval(wrapped.parameters())

    # 5a. Case A & Case B dtype casting (q=fp16, cache.dtype=bf16 -> output must stay fp16, no fp32 promotion!)
    #     AND refresh_interval (32) > hot_window (4) -> must refresh once n_new_since > hot_window!
    c_rh = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=None, hot_window=4, refresh_interval=32, dtype=mlx.bfloat16,
    )
    x_pre_fp16 = mlx.array(rng.normal(size=(1, 12, 32)).astype(np.float16))
    y_case_a = wrapped(x_pre_fp16, cache=c_rh)
    mlx.eval(y_case_a)
    assert y_case_a.dtype == mlx.float16  # Case A preserved fp16 without fp32 promotion

    # Prefill past token_budget=16 so Case B activates
    y_case_c = wrapped(mlx.array(rng.normal(size=(1, 12, 32)).astype(np.float16)), cache=c_rh)
    mlx.eval(y_case_c)
    # Run 7 single-token decode steps (refresh_interval=32 >> hot_window=4):
    # Step 0 has _dec_k from prompt priming (_dec_max_pos=23), steps 1..4 use hot_k (n_new_since=1..4),
    # step 5 has n_new_since=5 > hot_window=4 -> MUST force refresh!
    refreshes_before = c_rh._refresh_count
    for _ in range(7):
        y_dec = wrapped(mlx.array(rng.normal(size=(1, 1, 32)).astype(np.float16)), cache=c_rh)
        mlx.eval(y_dec)
        assert y_dec.dtype == mlx.float16
        assert not bool(mlx.any(mlx.isnan(y_dec)).item())
    assert c_rh._refresh_count > refreshes_before, "Case B failed to refresh when n_new_since > hot_window!"

    # 5b. Forced tiled-path causality test (u_blks_all > tile_threshold):
    #     Perturbing tokens in tile 2 (t >= 4) MUST produce exact 0.0 delta on tile 0 (t < 4)
    #     AND tiled output must match untiled output!
    wrapped.set_dtype(mlx.float32)
    mlx.eval(wrapped.parameters())
    x_prefix = mlx.array(rng.normal(size=(1, 48, 32)).astype(np.float32))
    x_chunk_a = mlx.array(rng.normal(size=(1, 12, 32)).astype(np.float32))
    x_chunk_b_np = np.array(x_chunk_a)
    x_chunk_b_np[:, 4:, :] = rng.normal(scale=5.0, size=(1, 8, 32)).astype(np.float32)
    x_chunk_b = mlx.array(x_chunk_b_np)

    def _run_chunk(chunk_x, tile_sz: int, tile_th: int):
        c_t = HorizonQwen4LayerCache(
            n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
            disk_path=None, hot_window=16, dtype=mlx.float32,
        )
        wrapped._tile_size = tile_sz
        wrapped._tile_threshold = tile_th
        mlx.eval(wrapped(x_prefix, cache=c_t))
        y = wrapped(chunk_x, cache=c_t)
        mlx.eval(y)
        return y

    y_tiled_a = _run_chunk(x_chunk_a, tile_sz=4, tile_th=2)
    y_tiled_b = _run_chunk(x_chunk_b, tile_sz=4, tile_th=2)
    y_untiled_a = _run_chunk(x_chunk_a, tile_sz=128, tile_th=8192)
    causal_delta = float(mlx.max(mlx.abs(y_tiled_a[:, :4, :] - y_tiled_b[:, :4, :])).item())
    tile_parity = float(mlx.max(mlx.abs(y_tiled_a - y_untiled_a)).item())
    assert causal_delta == 0.0, f"Forced tiled path leaked future tokens: delta={causal_delta}"
    assert tile_parity < 1e-4, f"Forced tiled path diverged from untiled path: diff={tile_parity}"

    # 5c. _score_indexer_sbox canceling float32 soundness check (Higham margin keeps UB >= exact dot)
    c_sb = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=None)
    half_i = Di // 2
    idx_cancel = np.empty((1, 64, Di), dtype=np.float16)
    idx_cancel[0, :, :half_i] = 10.0
    idx_cancel[0, :, half_i:] = 10.0
    c_sb.append_blocks(
        mlx.zeros((1, G, 64 * r, D), dtype=mlx.bfloat16),
        mlx.zeros((1, G, 64 * r, D), dtype=mlx.bfloat16),
        mlx.array(idx_cancel),
    )
    q_cancel = np.empty((1, 2, 1, Di), dtype=np.float32)
    q_cancel[0, :, 0, :half_i] = rng.uniform(50.0, 100.0, size=(2, half_i)).astype(np.float32)
    q_cancel[0, :, 0, half_i:] = -q_cancel[0, :, 0, :half_i]
    ids_sb, best_sb = wrapped._score_indexer_sbox(
        wrapped._orig.indexer, mlx.array(q_cancel), c_sb, offset=64 * r - 1, S=1, top_sboxes=1,
    )
    mlx.eval(ids_sb, best_sb)
    assert ids_sb.shape[-1] == 4 and not bool(mlx.any(mlx.isnan(best_sb)).item())


def test_engine_pure_l4_spillover_can_flash_fallback_l4_invalidation_and_edge_fixes(tmp_path):
    """Verify pure L0+L1+L4 spillover, can_flash fallback, _l4_cache invalidation, ep_decay, hh_dup, quant & flash guards."""
    from palimpsest.mlx_x0.engine import _quant_int8_tok, make_default_layer_params
    from palimpsest.mlx_x0.flash_decode import flash_decode_int8_metal
    from palimpsest.mlx_x0.l4_archive import L4Config

    rng = np.random.default_rng(808)

    # 1. Pure L0+L1+L4 (K_ep=[0], K_hh=[0]) spillover: zero token loss, 100% disjoint!
    G, H, D = 1, 2, 64
    params = make_default_layer_params(1, H, G, D)[0]
    params.delta_scale = 0.0
    l4_cfg = L4Config(enabled=True, top_tokens=32, k_per_query=4, expand_lo=-1, expand_hi=4, refresh_interval=16)
    cfg_pure = X0Config(
        w_per_layer=[16], k_ep_per_layer=[[0]], k_hh_per_layer=[[0]],
        sink=4, nov_mode="none", use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True,
        fast_bf16_backbone=False, l4_cfg=l4_cfg,
    )
    st_pure = X0LayerState(params, H, G, D, W=16, K_ep=[0], K_hh=[0], cfg=cfg_pure, l4_mask=[True])
    q_p = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
    k_p = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
    v_p = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
    mlx.eval(st_pure.forward_chunk(q_p, k_p, q_p, k_p, v_p, query_l4=False))
    # Tokens [0..3] in sink, [48..63] in ring, [4..47] (44 tokens!) MUST all be in L4!
    assert st_pure.l4_archives[0] is not None
    assert st_pure.l4_archives[0].all_positions() == set(range(4, 48))

    # 2. Multi-turn _l4_cache invalidation on C > 1 with query_l4=False
    #    AND _query_l4_packed honors expand_lo/expand_hi (-1..+4) during C==1 refresh!
    q_turn1 = mlx.array(rng.standard_normal((H, 4, D)).astype(np.float32))
    k_turn1 = mlx.array(rng.standard_normal((G, 4, D)).astype(np.float32))
    v_turn1 = mlx.array(rng.standard_normal((G, 4, D)).astype(np.float32))
    mlx.eval(st_pure.forward_chunk(q_turn1, k_turn1, q_turn1, k_turn1, v_turn1, query_l4=True))
    assert st_pure._l4_cache is not None
    # Turn 2 non-query prefill chunk (C > 1, query_l4=False) MUST invalidate stale turn-1 _l4_cache!
    mlx.eval(st_pure.forward_chunk(q_turn1, k_turn1, q_turn1, k_turn1, v_turn1, query_l4=False))
    assert st_pure._l4_cache is None
    # Verify _query_l4_packed expands [-1..+4] around the top hit (pos=20 -> [19..24]!)
    k_match = st_pure.l4_archives[0]._k[16].astype(np.float32) * float(st_pure.l4_archives[0]._ks[16])  # pos=20
    q_one = mlx.broadcast_to(mlx.array(k_match)[None, None, :] * 10.0, (H, 1, D))
    packed = st_pure._query_l4_packed(q_one, top_tokens=32)
    assert packed is not None
    packed_pos = set(np.array(packed[4]).tolist())
    assert set(range(19, 25)).issubset(packed_pos), f"_query_l4_packed missed [-1..+4] span: {sorted(packed_pos)}"

    # 3. can_flash fallback when any_hh=True (hh_score updates during C==1!) and when d_h unsupported (d_h=80)
    cfg_hh = X0Config(
        w_per_layer=[8], k_ep_per_layer=[[4]], k_hh_per_layer=[[4]],
        sink=4, nov_mode="none", use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=False,
    )
    st_hh = X0LayerState(params, H, G, D, W=8, K_ep=[4], K_hh=[4], cfg=cfg_hh)
    mlx.eval(st_hh.forward_chunk(q_p[:, :32], k_p[:, :32], q_p[:, :32], k_p[:, :32], v_p[:, :32]))
    hh_before = np.array(st_hh.hh_score[0]).copy()
    with patch("palimpsest.mlx_x0.engine.flash_decode_int8_metal", side_effect=AssertionError("Must not call flash when any_hh=True!")):
        out_hh = st_hh.forward_chunk(
            q_p[:, :1], k_p[:, :1].astype(mlx.bfloat16), q_p[:, :1],
            k_p[:, :1].astype(mlx.bfloat16), v_p[:, :1].astype(mlx.bfloat16),
        )
        mlx.eval(out_hh, st_hh.hh_score[0])
    assert not np.array_equal(np.array(st_hh.hh_score[0]), hh_before), "hh_score was not updated during C==1 decode!"

    # Unsupported d_h=80 (not divisible by 32): can_flash must fall back cleanly
    D80 = 80
    p80 = make_default_layer_params(1, H, G, D80)[0]
    p80.delta_scale = 0.0
    cfg80 = X0Config(
        w_per_layer=[8], k_ep_per_layer=[[4]], k_hh_per_layer=[[0]],
        sink=4, nov_mode="none", ep_score_mode="nov_only", use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=False,
    )
    st80 = X0LayerState(p80, H, G, D80, W=8, K_ep=[4], K_hh=[0], cfg=cfg80)
    q80 = mlx.array(rng.standard_normal((H, 16, D80)).astype(np.float32))
    k80 = mlx.array(rng.standard_normal((G, 16, D80)).astype(np.float32))
    v80 = mlx.array(rng.standard_normal((G, 16, D80)).astype(np.float32))
    mlx.eval(st80.forward_chunk(q80, k80, q80, k80, v80))
    with patch("palimpsest.mlx_x0.engine.flash_decode_int8_metal", side_effect=AssertionError("Must not call flash when d_h=80!")):
        o80 = st80.forward_chunk(q80[:, :1], k80[:, :1].astype(mlx.bfloat16), q80[:, :1], k80[:, :1].astype(mlx.bfloat16), v80[:, :1].astype(mlx.bfloat16))
        mlx.eval(o80)
    assert o80.shape == (H, 1, D80) and not bool(mlx.any(mlx.isnan(o80)).item())

    # 4. _quant_int8_tok extreme clamp (0.0, 3e-6, 1e7) -> zero NaN/inf!
    x_ext = mlx.array([[0.0] * 16, [3e-6] * 16, [1e7] * 16], dtype=mlx.float32)
    qi, si = _quant_int8_tok(x_ext)
    mlx.eval(qi, si)
    deq = qi.astype(mlx.float32) * si.astype(mlx.float32)
    mlx.eval(deq)
    assert not bool(mlx.any(mlx.isnan(deq)).item()) and not bool(mlx.any(mlx.isinf(deq)).item())
    assert float(mlx.min(si.astype(mlx.float32)).item()) > 0.0

    # 5. ep_decay < 1.0 strictly decays negative scores (never increases them!)
    cfg_dec = X0Config(
        w_per_layer=[4], k_ep_per_layer=[[4]], k_hh_per_layer=[[0]],
        sink=2, nov_mode="none", ep_score_mode="nov_only", ep_decay=0.5,
        use_delta=False, use_sharp=False, state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st_dec = X0LayerState(params, H, G, D, W=4, K_ep=[4], K_hh=[0], cfg=cfg_dec)
    st_dec.ep_pos[0] = mlx.array([2, 3, 4, 5], dtype=mlx.int32)
    st_dec.ep_score[0] = mlx.array([-2.0, -1.0, 1.0, 2.0], dtype=mlx.float32)
    st_dec.ring_k = mlx.zeros((G, 4, D), dtype=mlx.bfloat16)
    st_dec.ring_v = mlx.zeros((G, 4, D), dtype=mlx.bfloat16)
    st_dec.ring_pos = mlx.array([6, 7, 8, 9], dtype=mlx.int32)
    st_dec.ring_ep = mlx.full((G, 4), -100.0, dtype=mlx.float32)
    st_dec.ring_hh = mlx.zeros((G, 4), dtype=mlx.float32)
    st_dec.t = 10
    st_dec.n_sink = 2
    mlx.eval(st_dec.forward_chunk(q_p[:, :2], k_p[:, :2], q_p[:, :2], k_p[:, :2], v_p[:, :2]))
    sc_after = np.array(st_dec.ep_score[0])
    pos_after = np.array(st_dec.ep_pos[0])
    by_p = {int(p): float(s) for p, s in zip(pos_after, sc_after)}
    assert by_p[2] < -2.0 and by_p[3] < -1.0 and by_p[4] < 1.0 and by_p[5] < 2.0

    # 6. hh_dup clears hh_pos to -1 so duplicate slots never persist when hh isn't full
    cfg_dup = X0Config(
        w_per_layer=[4], k_ep_per_layer=[[2]], k_hh_per_layer=[[4]],
        sink=2, nov_mode="none", ep_score_mode="nov_only",
        use_delta=False, use_sharp=False, state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st_dup = X0LayerState(params, H, G, D, W=4, K_ep=[2], K_hh=[4], cfg=cfg_dup)
    st_dup.ep_pos[0] = mlx.array([5, -1], dtype=mlx.int32)
    st_dup.ep_score[0] = mlx.array([10.0, -1e30], dtype=mlx.float32)
    st_dup.hh_pos[0] = mlx.array([5, -1, -1, -1], dtype=mlx.int32)  # duplicate pos=5!
    st_dup.hh_score[0] = mlx.array([1.0, -1e30, -1e30, -1e30], dtype=mlx.float32)
    st_dup.ring_k = mlx.zeros((G, 4, D), dtype=mlx.bfloat16)
    st_dup.ring_v = mlx.zeros((G, 4, D), dtype=mlx.bfloat16)
    st_dup.ring_pos = mlx.array([6, 7, 8, 9], dtype=mlx.int32)
    st_dup.ring_ep = mlx.full((G, 4), -100.0, dtype=mlx.float32)
    st_dup.ring_hh = mlx.zeros((G, 4), dtype=mlx.float32)
    st_dup.t = 10
    st_dup.n_sink = 2
    mlx.eval(st_dup.forward_chunk(q_p[:, :1], k_p[:, :1], q_p[:, :1], k_p[:, :1], v_p[:, :1]))
    ep_set = {int(p) for p in np.array(st_dup.ep_pos[0]).tolist() if p >= 0}
    hh_set = {int(p) for p in np.array(st_dup.hh_pos[0]).tolist() if p >= 0}
    assert len(ep_set & hh_set) == 0, f"Duplicate persisted between ep and hh: {ep_set & hh_set}"

    # 7. flash_decode_int8_metal guards: invalid DK/H%G assertions, extreme negative score (-INFINITY init),
    #    and meta[0..2] clamping against buffer lengths
    with pytest.raises(AssertionError):
        flash_decode_int8_metal(
            mlx.zeros((2, 80), dtype=mlx.float32),
            mlx.zeros((1, 0, 80), dtype=mlx.bfloat16), mlx.zeros((1, 0, 80), dtype=mlx.bfloat16),
            mlx.zeros((1, 0, 80), dtype=mlx.bfloat16), mlx.zeros((1, 0, 80), dtype=mlx.bfloat16),
            mlx.zeros((1, 80), dtype=mlx.bfloat16), mlx.zeros((1, 80), dtype=mlx.bfloat16),
            mlx.zeros((1, 0, 80), dtype=mlx.int8), mlx.zeros((1, 0, 80), dtype=mlx.int8),
            mlx.ones((1, 0), dtype=mlx.float16), mlx.ones((1, 0), dtype=mlx.float16),
            mlx.zeros((0, 80), dtype=mlx.int8), mlx.zeros((0, 80), dtype=mlx.int8),
            mlx.ones((0,), dtype=mlx.float16), mlx.ones((0,), dtype=mlx.float16),
            mlx.full((0,), -1, dtype=mlx.int32), mlx.zeros((2,), dtype=mlx.int32),
            n_sk=0, n_rg=0, n_med=0, dedupe_cut=0, sink_min_pos=0,
        )
    with pytest.raises(AssertionError):
        flash_decode_int8_metal(
            mlx.zeros((3, 64), dtype=mlx.float32),  # H=3 not divisible by G=2
            mlx.zeros((2, 0, 64), dtype=mlx.bfloat16), mlx.zeros((2, 0, 64), dtype=mlx.bfloat16),
            mlx.zeros((2, 0, 64), dtype=mlx.bfloat16), mlx.zeros((2, 0, 64), dtype=mlx.bfloat16),
            mlx.zeros((2, 64), dtype=mlx.bfloat16), mlx.zeros((2, 64), dtype=mlx.bfloat16),
            mlx.zeros((2, 0, 64), dtype=mlx.int8), mlx.zeros((2, 0, 64), dtype=mlx.int8),
            mlx.ones((2, 0), dtype=mlx.float16), mlx.ones((2, 0), dtype=mlx.float16),
            mlx.zeros((0, 64), dtype=mlx.int8), mlx.zeros((0, 64), dtype=mlx.int8),
            mlx.ones((0,), dtype=mlx.float16), mlx.ones((0,), dtype=mlx.float16),
            mlx.full((0,), -1, dtype=mlx.int32), mlx.zeros((3,), dtype=mlx.int32),
            n_sk=0, n_rg=0, n_med=0, dedupe_cut=0, sink_min_pos=0,
        )
    # Extreme negative score (< -1e30) + oversized n_sk/n_rg/n_med (clamped safely to buffer len 0) -> exact v_curr!
    q_neg = mlx.full((2, 64), 1e17, dtype=mlx.float32)
    k_neg = mlx.full((1, 64), -1e17, dtype=mlx.bfloat16)
    v_exp = mlx.full((1, 64), 3.5, dtype=mlx.bfloat16)
    out_ext = flash_decode_int8_metal(
        q_neg,
        mlx.zeros((1, 0, 64), dtype=mlx.bfloat16), mlx.zeros((1, 0, 64), dtype=mlx.bfloat16),
        mlx.zeros((1, 0, 64), dtype=mlx.bfloat16), mlx.zeros((1, 0, 64), dtype=mlx.bfloat16),
        k_neg, v_exp,
        mlx.zeros((1, 0, 64), dtype=mlx.int8), mlx.zeros((1, 0, 64), dtype=mlx.int8),
        mlx.ones((1, 0), dtype=mlx.float16), mlx.ones((1, 0), dtype=mlx.float16),
        mlx.zeros((0, 64), dtype=mlx.int8), mlx.zeros((0, 64), dtype=mlx.int8),
        mlx.ones((0,), dtype=mlx.float16), mlx.ones((0,), dtype=mlx.float16),
        mlx.full((0,), -1, dtype=mlx.int32), mlx.zeros((2,), dtype=mlx.int32),
        n_sk=999, n_rg=999, n_med=999, dedupe_cut=100, sink_min_pos=4,
    )
    mlx.eval(out_ext)
    assert not bool(mlx.any(mlx.isnan(out_ext)).item())
    assert abs(float(mlx.mean(out_ext).item()) - 3.5) < 1e-2

    # 8. prefill_layerwise_l4 guards: rejects l2_bits != 8 and prefill_and_eval_tail skips when eval_start < 512
    from palimpsest.mlx_x0.engine import PalimpsestMLXModel

    class _DummyArgs:
        head_dim = 64
        hidden_size = 128
        tie_word_embeddings = False

    class _DummyRoPE:
        base = 10000.0

    class _DummyAttn:
        n_heads = 2
        n_kv_heads = 1
        head_dim = 64
        rope = _DummyRoPE()

    class _DummyLayer:
        self_attn = _DummyAttn()

    class _DummyInner:
        layers = [_DummyLayer()]

    class _DummyModel:
        args = _DummyArgs()
        model = _DummyInner()

    cfg_l4_16 = X0Config(
        w_per_layer=[8], k_ep_per_layer=[[4]], k_hh_per_layer=[[0]],
        l2_bits=16, l4_cfg=L4Config(enabled=True, layer_prefill=True),
    )
    pm16 = PalimpsestMLXModel(_DummyModel(), [params], cfg_l4_16)
    with pytest.raises(ValueError, match="8-bit"):
        pm16.prefill_layerwise_l4(mlx.zeros((1, 1200), dtype=mlx.int32))

    cfg_l4_8 = X0Config(
        w_per_layer=[8], k_ep_per_layer=[[4]], k_hh_per_layer=[[0]],
        l2_bits=8, l4_cfg=L4Config(enabled=True, layer_prefill=True),
    )
    pm8 = PalimpsestMLXModel(_DummyModel(), [params], cfg_l4_8)
    with (
        patch.object(pm8, "prefill_layerwise_l4", side_effect=AssertionError("Must not call layerwise when eval_start < 512!")),
        patch.object(pm8, "forward_chunk", return_value=mlx.zeros((1, 4, 8), dtype=mlx.float32)),
    ):
        lgs, _ = pm8.prefill_and_eval_tail(mlx.zeros((1, 1100), dtype=mlx.int32), eval_start=100, chunk_size=1100)
        assert lgs.shape == (1, 4, 8)






